from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Mapping

import gymnasium as gym
import numpy as np

from rewind.config import EnvironmentConfig
from rewind.control_config import ControllerConfig
from rewind.controller import CONTROLLER_VERSION, ScriptedFetchController
from rewind.disturbance import DisturbanceEvent, DisturbanceExecutor
from rewind.environment import assert_finite_observation, make_environment
from rewind.episode_store import (
    FEATURE_SCHEMA_ID,
    PROFILE_ROOT_COUNTS,
    ROOT_POOL_SIZE,
    ROOT_POOL_START,
    EpisodeStore,
    EpisodeStoreError,
    LossLabelConfig,
    audit_episode_store,
    build_split_manifest,
    canonical_json,
    derive_loss_of_grasp_labels,
    deterministic_episode_id,
    feature_vector,
    read_jsonl,
    verify_split_manifest,
    _write_json_atomic,
)
from rewind.recovery import ReactiveRecoveryPolicy
from rewind.simulator import SimulatorAdapter, SimulatorSnapshot
from rewind.state import FetchState

LABEL_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "failure_labels.toml"


def load_loss_label_config(path: Path = LABEL_CONFIG_PATH) -> LossLabelConfig:
    import tomllib

    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
        values = document["loss_of_grasp"]
        return LossLabelConfig(
            forecast_horizon_steps=values["forecast_horizon_steps"],
            minimum_verified_lift_m=values["minimum_verified_lift_m"],
            relative_drop_m=values["relative_drop_m"],
            physical_separation_m=values["physical_separation_m"],
            sustained_steps=values["sustained_steps"],
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise EpisodeStoreError(f"Invalid loss-of-grasp label configuration at {path}: {error}") from error


def _jsonable_hash(document: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(document)).hexdigest()


def _study_success(observations: np.ndarray, verified_lift: bool, hold_steps: int, threshold_m: float) -> tuple[bool, int]:
    goal_distance = np.linalg.norm(observations[:, 3:6] - observations[:, 28:31], axis=1)
    flags = goal_distance < threshold_m
    hold_count = 0
    for flag in flags[::-1]:
        if not flag:
            break
        hold_count += 1
    return bool(verified_lift and hold_count >= hold_steps), hold_count


def _new_controller(
    environment: gym.Env,
    observation: Mapping[str, Any],
    control_period_s: float,
    goal_threshold_m: float,
    controller_config: ControllerConfig,
    state: Mapping[str, Any] | None = None,
) -> ScriptedFetchController:
    current_state = FetchState.from_observation(observation, control_period_s)
    controller = ScriptedFetchController(
        controller_config,
        current_state,
        environment.action_space,
        goal_threshold_m,
    )
    if state is not None:
        controller.load_state_dict(dict(state))
    return controller


def _runtime_contract(environment_config: EnvironmentConfig) -> dict[str, Any]:
    environment = make_environment(environment_config)
    try:
        action_low = np.asarray(environment.action_space.low, dtype=np.float64)
        action_high = np.asarray(environment.action_space.high, dtype=np.float64)
        control_period_s = float(environment.unwrapped.dt)
        goal_threshold_m = float(environment.unwrapped.distance_threshold)
        if (
            action_low.shape != (4,)
            or action_high.shape != (4,)
            or not np.isfinite(action_low).all()
            or not np.isfinite(action_high).all()
            or np.any(action_low > action_high)
            or not np.isfinite(control_period_s)
            or control_period_s <= 0
            or not np.isfinite(goal_threshold_m)
            or goal_threshold_m <= 0
        ):
            raise RuntimeError("Environment runtime values do not match the Fetch experience-store contract.")
        return {
            "action_bounds": {"low": action_low.tolist(), "high": action_high.tolist()},
            "control_period_s": control_period_s,
            "goal_threshold_m": goal_threshold_m,
        }
    finally:
        environment.close()


def _training_roots(
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    split_manifest: Mapping[str, Any],
    target_count: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidates = [row for row in split_manifest["roots"] if row["split"] == "train"]
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    environment = make_environment(environment_config)
    try:
        for root in candidates:
            observation, _ = environment.reset(seed=int(root["seed"]))
            assert_finite_observation(observation)
            state = FetchState.from_observation(observation, float(environment.unwrapped.dt))
            lift = float(state.desired_goal[2] - state.object_position[2])
            if lift >= controller_config.minimum_airborne_goal_lift_m:
                accepted.append({**root, "initial_goal_lift_m": lift})
                if len(accepted) == target_count:
                    break
            else:
                rejected.append({"root_scene_id": root["root_scene_id"], "seed": root["seed"], "reason": "goal_below_airborne_threshold"})
    finally:
        environment.close()
    if len(accepted) < target_count:
        raise RuntimeError(
            f"Only {len(accepted)} training roots met the public airborne-goal criterion; {target_count} required."
        )
    return accepted, rejected


def _collect_clean_episode(
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    root: Mapping[str, Any],
    runtime: Mapping[str, Any],
    run_id: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, tuple[int, SimulatorSnapshot]]]:
    environment = make_environment(environment_config)
    adapter = SimulatorAdapter(environment, environment_config)
    try:
        observation, _ = environment.reset(seed=int(root["seed"]))
        assert_finite_observation(observation)
        control_period_s = float(runtime["control_period_s"])
        goal_threshold_m = float(runtime["goal_threshold_m"])
        state = FetchState.from_observation(observation, control_period_s)
        if float(state.desired_goal[2] - state.object_position[2]) < controller_config.minimum_airborne_goal_lift_m:
            raise RuntimeError("Selected training root no longer meets the public airborne-goal criterion.")
        controller = _new_controller(environment, observation, control_period_s, goal_threshold_m, controller_config)

        observations = [feature_vector(state)]
        requested_actions: list[np.ndarray] = []
        applied_actions: list[np.ndarray] = []
        rewards: list[float] = []
        terminated_flags: list[bool] = []
        truncated_flags: list[bool] = []
        native_success_flags: list[bool] = []
        controller_stages: list[str] = []
        recovery_skills: list[str] = []
        event_active_flags: list[bool] = []
        verified_lift_flags = [bool(controller.has_lifted)]
        snapshots: dict[str, tuple[int, SimulatorSnapshot]] = {}
        first_verified_lift_index: int | None = None
        terminated = truncated = False
        native_success_any = False

        for state_index in range(environment_config.max_episode_steps):
            phase = None
            if state_index == 0:
                phase = "before_interaction"
            elif "during_interaction" not in snapshots and controller.stage.value in {"descend", "close"}:
                phase = "during_interaction"
            if controller.has_lifted:
                if first_verified_lift_index is None:
                    first_verified_lift_index = state_index
                for offset in (0, 4, 8):
                    after_lift_phase = f"after_lift_{offset:02d}"
                    if state_index == first_verified_lift_index + offset and after_lift_phase not in snapshots:
                        phase = after_lift_phase
                        break
            if phase is not None:
                snapshot = adapter.capture(
                    seed=int(root["seed"]),
                    last_observation=observation,
                    controller=controller,
                    action_prefix=np.asarray(requested_actions, dtype=np.float32).reshape((-1, 4)),
                    disturbance_schedule=[],
                )
                snapshots[phase] = (state_index, snapshot)

            requested = np.asarray(controller.act(state), dtype=np.float32)
            stage = controller.stage.value
            observation, reward, terminated, truncated, info = environment.step(requested)
            assert_finite_observation(observation)
            next_state = FetchState.from_observation(observation, control_period_s)
            controller.observe(next_state)
            reward_value = float(reward)
            if not np.isfinite(reward_value):
                raise RuntimeError("Environment returned a non-finite reward.")
            native_success = bool(info.get("is_success", False))
            native_success_any = native_success_any or native_success
            observations.append(feature_vector(next_state))
            requested_actions.append(requested.copy())
            applied_actions.append(requested.copy())
            rewards.append(reward_value)
            terminated_flags.append(bool(terminated))
            truncated_flags.append(bool(truncated))
            native_success_flags.append(native_success)
            controller_stages.append(stage)
            recovery_skills.append("CONTINUE")
            event_active_flags.append(False)
            verified_lift_flags.append(bool(controller.has_lifted))
            state = next_state
            if terminated or truncated:
                break

        arrays = {
            "observations": np.asarray(observations, dtype=np.float32),
            "requested_actions": np.asarray(requested_actions, dtype=np.float32).reshape((-1, 4)),
            "applied_actions": np.asarray(applied_actions, dtype=np.float32).reshape((-1, 4)),
            "rewards": np.asarray(rewards, dtype=np.float32),
            "terminated": np.asarray(terminated_flags, dtype=np.bool_),
            "truncated": np.asarray(truncated_flags, dtype=np.bool_),
            "native_is_success": np.asarray(native_success_flags, dtype=np.bool_),
            "controller_stages": np.asarray(controller_stages, dtype="U32"),
            "recovery_skills": np.asarray(recovery_skills, dtype="U24"),
            "event_active": np.asarray(event_active_flags, dtype=np.bool_),
            "verified_lift": np.asarray(verified_lift_flags, dtype=np.bool_),
        }
        transition_count = len(rewards)
        complete = bool(terminated or truncated)
        study_success, final_hold_steps = _study_success(
            arrays["observations"],
            bool(controller.has_lifted),
            controller_config.study_hold_steps,
            goal_threshold_m,
        )
        trajectory_id = deterministic_episode_id(str(root["root_scene_id"]), "clean", "clean")
        record = {
            "trajectory_id": trajectory_id,
            "root_scene_id": root["root_scene_id"],
            "seed": int(root["seed"]),
            "split": root["split"],
            "cohort": root.get("cohort", "candidate_pool"),
            "branch_role": "clean",
            "policy": "scripted_baseline",
            "phase": "clean",
            "branch_step": None,
            "parent_id": None,
            "pair_id": None,
            "event": None,
            "run_id": run_id,
            "environment_id": environment_config.id,
            "controller_version": CONTROLLER_VERSION,
            "episode_outcome": {
                "status": "complete" if complete else "incomplete",
                "valid": complete,
                "study_success": study_success if complete else None,
                "has_lifted": bool(controller.has_lifted),
                "native_is_success_any": native_success_any,
                "native_is_success_final": bool(native_success_flags[-1]) if native_success_flags else False,
                "final_hold_consecutive_steps": final_hold_steps,
                "final_goal_distance_m": float(
                    np.linalg.norm(arrays["observations"][-1, 3:6] - arrays["observations"][-1, 28:31])
                ),
                "failure_stage": controller.failure_stage,
                "failure_reason": controller.failure_reason,
            },
            "snapshot_phases": {phase: index for phase, (index, _) in snapshots.items()},
        }
        return record, arrays, snapshots
    finally:
        adapter.close()


def _event_for_snapshot(origin_state_index: int, phase: str) -> DisturbanceEvent:
    return DisturbanceEvent(
        kind="gripper_open",
        start_step=origin_state_index + 1,
        duration_steps=1,
    )


def _run_branch_episode(
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    root: Mapping[str, Any],
    runtime: Mapping[str, Any],
    clean_record: Mapping[str, Any],
    clean_arrays: Mapping[str, np.ndarray],
    snapshot: SimulatorSnapshot,
    phase: str,
    policy_role: str,
    event: DisturbanceEvent,
    run_id: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]], list[dict[str, Any]]]:
    origin_state_index = int(snapshot.metadata["step_counter"])
    if policy_role not in {"disturbed_baseline", "disturbed_recovery"}:
        raise ValueError(f"Unsupported training branch role: {policy_role!r}.")
    source_environment = make_environment(environment_config)
    source = SimulatorAdapter(source_environment, environment_config)
    branch, observation = source.fork(snapshot, restore_method="action_prefix_replay")
    try:
        environment = branch.environment
        control_period_s = float(runtime["control_period_s"])
        goal_threshold_m = float(runtime["goal_threshold_m"])
        state = FetchState.from_observation(observation, control_period_s)
        controller = _new_controller(
            environment,
            observation,
            control_period_s,
            goal_threshold_m,
            controller_config,
            snapshot.metadata.get("controller_state"),
        )
        executor = DisturbanceExecutor(branch.simulator, environment.action_space, [event])
        policy = (
            ReactiveRecoveryPolicy(
                controller,
                environment.action_space,
                state.object_relative_position,
            )
            if policy_role == "disturbed_recovery"
            else None
        )
        suffix_observations: list[np.ndarray] = []
        suffix_requested: list[np.ndarray] = []
        suffix_applied: list[np.ndarray] = []
        suffix_rewards: list[float] = []
        suffix_terminated: list[bool] = []
        suffix_truncated: list[bool] = []
        suffix_native_success: list[bool] = []
        suffix_controller_stages: list[str] = []
        suffix_recovery_skills: list[str] = []
        suffix_event_active: list[bool] = []
        suffix_verified_lift: list[bool] = []
        native_success_any = bool(np.any(clean_arrays["native_is_success"][:origin_state_index]))
        terminated = truncated = False

        for control_step in range(origin_state_index + 1, environment_config.max_episode_steps + 1):
            if policy is None:
                requested = controller.act(state)
                recovery_skill = "CONTINUE"
            else:
                requested, recovery_skill, _ = policy.act(
                    state,
                    environment_config.max_episode_steps - control_step + 1,
                    control_step,
                )
            stage = controller.stage.value
            transition, requested, applied = executor.step(environment, requested, control_step)
            observation, reward, terminated, truncated, info = transition
            assert_finite_observation(observation)
            next_state = FetchState.from_observation(observation, control_period_s)
            if policy is None:
                controller.observe(next_state)
            else:
                policy.observe(next_state)
            reward_value = float(reward)
            if not np.isfinite(reward_value):
                raise RuntimeError("Environment returned a non-finite branch reward.")
            native_success = bool(info.get("is_success", False))
            native_success_any = native_success_any or native_success
            suffix_observations.append(feature_vector(next_state))
            suffix_requested.append(np.asarray(requested, dtype=np.float32).copy())
            suffix_applied.append(np.asarray(applied, dtype=np.float32).copy())
            suffix_rewards.append(reward_value)
            suffix_terminated.append(bool(terminated))
            suffix_truncated.append(bool(truncated))
            suffix_native_success.append(native_success)
            suffix_controller_stages.append(stage)
            suffix_recovery_skills.append(recovery_skill)
            suffix_event_active.append(executor.active_at(control_step))
            suffix_verified_lift.append(bool(controller.has_lifted))
            state = next_state
            if terminated or truncated:
                break
        if not terminated and not truncated:
            raise RuntimeError("Branch did not reach the configured environment horizon.")

        prefix_state_count = origin_state_index + 1
        prefix_transition_count = origin_state_index
        arrays = {
            "observations": np.concatenate(
                (np.asarray(clean_arrays["observations"][:prefix_state_count]), np.asarray(suffix_observations)), axis=0
            ).astype(np.float32),
            "requested_actions": np.concatenate(
                (np.asarray(clean_arrays["requested_actions"][:prefix_transition_count]), np.asarray(suffix_requested).reshape((-1, 4))),
                axis=0,
            ).astype(np.float32),
            "applied_actions": np.concatenate(
                (np.asarray(clean_arrays["applied_actions"][:prefix_transition_count]), np.asarray(suffix_applied).reshape((-1, 4))),
                axis=0,
            ).astype(np.float32),
            "rewards": np.concatenate(
                (np.asarray(clean_arrays["rewards"][:prefix_transition_count]), np.asarray(suffix_rewards, dtype=np.float32))
            ),
            "terminated": np.concatenate(
                (np.asarray(clean_arrays["terminated"][:prefix_transition_count]), np.asarray(suffix_terminated, dtype=np.bool_))
            ),
            "truncated": np.concatenate(
                (np.asarray(clean_arrays["truncated"][:prefix_transition_count]), np.asarray(suffix_truncated, dtype=np.bool_))
            ),
            "native_is_success": np.concatenate(
                (
                    np.asarray(clean_arrays["native_is_success"][:prefix_transition_count]),
                    np.asarray(suffix_native_success, dtype=np.bool_),
                )
            ),
            "controller_stages": np.concatenate(
                (
                    np.asarray(clean_arrays["controller_stages"][:prefix_transition_count]),
                    np.asarray(suffix_controller_stages, dtype="U32"),
                )
            ),
            "recovery_skills": np.concatenate(
                (
                    np.asarray(clean_arrays["recovery_skills"][:prefix_transition_count]),
                    np.asarray(suffix_recovery_skills, dtype="U24"),
                )
            ),
            "event_active": np.concatenate(
                (
                    np.asarray(clean_arrays["event_active"][:prefix_transition_count]),
                    np.asarray(suffix_event_active, dtype=np.bool_),
                )
            ),
            "verified_lift": np.concatenate(
                (
                    np.asarray(clean_arrays["verified_lift"][:prefix_state_count]),
                    np.asarray(suffix_verified_lift, dtype=np.bool_),
                )
            ),
        }
        complete = bool(terminated or truncated)
        study_success, final_hold_steps = _study_success(
            arrays["observations"],
            bool(controller.has_lifted),
            controller_config.study_hold_steps,
            goal_threshold_m,
        )
        pair_id = f"{root['root_scene_id']}--{phase}--gripper-open"
        trajectory_id = deterministic_episode_id(str(root["root_scene_id"]), policy_role, phase)
        record = {
            "trajectory_id": trajectory_id,
            "root_scene_id": root["root_scene_id"],
            "seed": int(root["seed"]),
            "split": root["split"],
            "cohort": root.get("cohort", "candidate_pool"),
            "branch_role": policy_role,
            "policy": "scripted_baseline" if policy_role == "disturbed_baseline" else "reactive_recovery",
            "phase": phase,
            "branch_step": origin_state_index,
            "parent_id": clean_record["trajectory_id"],
            "pair_id": pair_id,
            "event": {
                **event.to_dict(),
                "event_start_step_1_based": event.start_step,
                "units": "control steps; normalized gripper override",
            },
            "run_id": run_id,
            "environment_id": environment_config.id,
            "controller_version": CONTROLLER_VERSION,
            "episode_outcome": {
                "status": "complete" if complete else "incomplete",
                "valid": complete,
                "study_success": study_success if complete else None,
                "has_lifted": bool(controller.has_lifted),
                "native_is_success_any": native_success_any,
                "native_is_success_final": bool(arrays["native_is_success"][-1]),
                "final_hold_consecutive_steps": final_hold_steps,
                "final_goal_distance_m": float(
                    np.linalg.norm(arrays["observations"][-1, 3:6] - arrays["observations"][-1, 28:31])
                ),
                "failure_stage": controller.failure_stage,
                "failure_reason": controller.failure_reason,
            },
            "recovery_triggers": [] if policy is None else policy.triggers,
            "recovery_handoffs": [] if policy is None else policy.handoffs,
        }
        return record, arrays, [] if policy is None else policy.triggers, [] if policy is None else policy.handoffs
    finally:
        branch.close()
        source.close()


def _write_labels_for_entries(store: EpisodeStore, label_config: LossLabelConfig) -> None:
    manifest_rows = read_jsonl(store.directory / "manifest.jsonl")
    for entry in manifest_rows:
        record, arrays = store.load_episode(entry["trajectory_id"])
        event = record.get("event")
        event_kind = "none" if event is None else str(event["kind"])
        labels = derive_loss_of_grasp_labels(
            trajectory_id=record["trajectory_id"],
            root_scene_id=record["root_scene_id"],
            split=record["split"],
            branch_role=record["branch_role"],
            event_kind=event_kind,
            arrays=arrays,
            config=label_config,
            episode_failure_stage=record.get("episode_outcome", {}).get("failure_stage"),
            branch_step=record.get("branch_step"),
        )
        store.write_labels(labels)


def _pair_completed_branches(store: EpisodeStore) -> None:
    rows = read_jsonl(store.directory / "manifest.jsonl")
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        pair_id = row.get("pair_id")
        role = row.get("branch_role")
        if pair_id and role in {"disturbed_baseline", "disturbed_recovery"}:
            grouped.setdefault(pair_id, {})[role] = row
    for pair_id, branches in grouped.items():
        if set(branches) != {"disturbed_baseline", "disturbed_recovery"}:
            continue
        baseline = branches["disturbed_baseline"]
        recovery = branches["disturbed_recovery"]
        baseline_success = baseline["episode_outcome"]["study_success"] is True
        recovery_success = recovery["episode_outcome"]["study_success"] is True
        pair_outcome = (
            "mild"
            if baseline_success and recovery_success
            else "recoverable"
            if not baseline_success and recovery_success
            else "unrecoverable"
            if not baseline_success and not recovery_success
            else "recovery_harm"
        )
        store.write_pair(
            {
                "pair_id": pair_id,
                "root_scene_id": baseline["root_scene_id"],
                "split": baseline["split"],
                "seed": baseline["seed"],
                "branch_step": baseline["branch_step"],
                "event": baseline["event"],
                "baseline_trajectory_id": baseline["trajectory_id"],
                "recovery_trajectory_id": recovery["trajectory_id"],
                "baseline_study_success": baseline_success,
                "recovery_study_success": recovery_success,
                "pair_outcome": pair_outcome,
            }
        )


def _selected_training_roots(
    store: EpisodeStore,
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    target_count: int,
) -> list[dict[str, Any]]:
    selection_path = store.directory / "selection.json"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        selected = selection.get("selected_training_roots")
        if (
            selection.get("profile") != store.metadata.get("profile")
            or not isinstance(selected, list)
            or len(selected) != target_count
            or any(row.get("split") != "train" for row in selected)
        ):
            raise EpisodeStoreError("Resumed root selection does not match the frozen profile and split.")
        return selected
    selected, rejected = _training_roots(environment_config, controller_config, store.split_manifest, target_count)
    _write_json_atomic(
        selection_path,
        {
            "selected_training_roots": selected,
            "rejected_airborne_goal_candidates": rejected,
            "target_training_root_count": target_count,
            "profile": store.metadata["profile"],
            "split_checksum_sha256": store.split_manifest["checksum_sha256"],
            "validation_calibration_roots_reserved": store.split_manifest["calibration_root_ids"],
            "fresh_heldout_disturbance_roots_reserved_not_run": store.split_manifest[
                "heldout_disturbance_root_ids"
            ],
            "evaluation_seed_ids_loaded": False,
        },
    )
    return selected


def _stored_snapshots(store: EpisodeStore, root_scene_id: str) -> dict[str, tuple[int, SimulatorSnapshot]]:
    snapshots = {}
    for row in read_jsonl(store.directory / "snapshot_index.jsonl"):
        if row.get("root_scene_id") != root_scene_id:
            continue
        path = store.directory / row["path"]
        snapshot = SimulatorSnapshot.load(path)
        snapshots[row["phase"]] = (int(row["state_index"]), snapshot)
    return snapshots


def _collect_root_variants(
    store: EpisodeStore,
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    runtime: Mapping[str, Any],
    root: Mapping[str, Any],
    run_id: str,
    attempted_cases: set[str],
    label_config: LossLabelConfig,
) -> tuple[int, int]:
    clean_id = deterministic_episode_id(str(root["root_scene_id"]), "clean", "clean")
    clean_attempt_id = f"{root['root_scene_id']}--clean"
    if clean_id in store.entries:
        clean_record, clean_arrays = store.load_episode(clean_id)
        snapshots = _stored_snapshots(store, str(root["root_scene_id"]))
        if clean_attempt_id not in attempted_cases:
            store.append_attempt(
                {
                    "attempt_id": clean_attempt_id,
                    "root_scene_id": root["root_scene_id"],
                    "split": root["split"],
                    "branch_role": "clean",
                    "status": "completed",
                    "trajectory_id": clean_id,
                    "recovered_committed_write": True,
                }
            )
            attempted_cases.add(clean_attempt_id)
    else:
        store.append_attempt(
            {
                "attempt_id": clean_attempt_id,
                "root_scene_id": root["root_scene_id"],
                "split": root["split"],
                "branch_role": "clean",
                "status": "started",
            }
        )
        try:
            clean_record, clean_arrays, snapshots = _collect_clean_episode(
                environment_config, controller_config, root, runtime, run_id
            )
            for phase, (state_index, snapshot) in snapshots.items():
                store.record_snapshot(
                    snapshot_id=f"{root['root_scene_id']}-{phase}",
                    root_scene_id=str(root["root_scene_id"]),
                    split=str(root["split"]),
                    state_index=state_index,
                    phase=phase,
                    snapshot=snapshot,
                )
            store.write_episode(clean_record, clean_arrays)
            store.entries[clean_id] = next(
                row for row in read_jsonl(store.directory / "manifest.jsonl") if row["trajectory_id"] == clean_id
            )
            store.write_labels(
                derive_loss_of_grasp_labels(
                    trajectory_id=clean_id,
                    root_scene_id=str(root["root_scene_id"]),
                    split=str(root["split"]),
                    branch_role="clean",
                    event_kind="none",
                    arrays=clean_arrays,
                    config=label_config,
                    episode_failure_stage=clean_record["episode_outcome"].get("failure_stage"),
                )
            )
            store.append_attempt(
                {
                    "attempt_id": clean_attempt_id,
                    "root_scene_id": root["root_scene_id"],
                    "split": root["split"],
                    "branch_role": "clean",
                    "status": "completed",
                    "trajectory_id": clean_id,
                }
            )
            attempted_cases.add(clean_attempt_id)
        except Exception as error:
            failure = {
                "attempt_id": clean_attempt_id,
                "root_scene_id": root["root_scene_id"],
                "split": root["split"],
                "branch_role": "clean",
                "error_type": type(error).__name__,
                "error": str(error),
            }
            store.append_attempt({**failure, "status": "technical_failure"})
            store.append_technical_failure(failure)
            return 0, 1

    completed = 0
    technical_failures = 0
    for phase in ("before_interaction", "during_interaction", "after_lift_00", "after_lift_04", "after_lift_08"):
        if phase not in snapshots:
            continue
        origin_state_index, snapshot = snapshots[phase]
        event = _event_for_snapshot(origin_state_index, phase)
        pair_id = f"{root['root_scene_id']}--{phase}--gripper-open"
        for policy_role in ("disturbed_baseline", "disturbed_recovery"):
            trajectory_id = deterministic_episode_id(str(root["root_scene_id"]), policy_role, phase)
            attempt_id = f"{pair_id}--{policy_role}"
            if trajectory_id in store.entries:
                completed += 1
                if attempt_id not in attempted_cases:
                    store.append_attempt(
                        {
                            "attempt_id": attempt_id,
                            "root_scene_id": root["root_scene_id"],
                            "split": root["split"],
                            "phase": phase,
                            "branch_role": policy_role,
                            "status": "completed",
                            "trajectory_id": trajectory_id,
                            "recovered_committed_write": True,
                        }
                    )
                    attempted_cases.add(attempt_id)
                continue
            if attempt_id in attempted_cases:
                continue
            store.append_attempt(
                {
                    "attempt_id": attempt_id,
                    "root_scene_id": root["root_scene_id"],
                    "split": root["split"],
                    "phase": phase,
                    "branch_role": policy_role,
                    "status": "started",
                }
            )
            try:
                record, arrays, triggers, handoffs = _run_branch_episode(
                    environment_config,
                    controller_config,
                    root,
                    runtime,
                    clean_record,
                    clean_arrays,
                    snapshot,
                    phase,
                    policy_role,
                    event,
                    run_id,
                )
                record["pair_id"] = pair_id
                if policy_role == "disturbed_recovery":
                    record["recovery_triggers"] = triggers
                    record["recovery_handoffs"] = handoffs
                store.write_episode(record, arrays)
                store.write_labels(
                    derive_loss_of_grasp_labels(
                        trajectory_id=trajectory_id,
                        root_scene_id=str(root["root_scene_id"]),
                        split=str(root["split"]),
                        branch_role=policy_role,
                        event_kind=event.kind,
                        arrays=arrays,
                        config=label_config,
                        episode_failure_stage=record["episode_outcome"].get("failure_stage"),
                        branch_step=record["branch_step"],
                    )
                )
                completed += 1
                store.append_attempt(
                    {
                        "attempt_id": attempt_id,
                        "root_scene_id": root["root_scene_id"],
                        "split": root["split"],
                        "phase": phase,
                        "branch_role": policy_role,
                        "status": "completed",
                        "trajectory_id": trajectory_id,
                    }
                )
                attempted_cases.add(attempt_id)
            except Exception as error:
                technical_failures += 1
                failure = {
                    "attempt_id": attempt_id,
                    "root_scene_id": root["root_scene_id"],
                    "split": root["split"],
                    "phase": phase,
                    "branch_role": policy_role,
                    "event": event.to_dict(),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                store.append_attempt({**failure, "status": "technical_failure"})
                store.append_technical_failure(failure)
            attempted_cases.add(attempt_id)
    _pair_completed_branches(store)
    return completed, technical_failures


def _verify_deterministic_regeneration(
    store: EpisodeStore,
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    runtime: Mapping[str, Any],
    run_id: str,
) -> dict[str, Any]:
    clean_entries = [
        row for row in read_jsonl(store.directory / "manifest.jsonl") if row.get("branch_role") == "clean"
    ]
    if not clean_entries:
        return {"verified": False, "reason": "no completed clean episode exists"}
    first = clean_entries[0]
    root = {
        "root_scene_id": first["root_scene_id"],
        "seed": first["seed"],
        "split": first["split"],
        "cohort": first.get("cohort", "candidate_pool"),
    }
    _, regenerated_arrays, _ = _collect_clean_episode(
        environment_config, controller_config, root, runtime, run_id
    )
    _, stored_arrays = store.load_episode(first["trajectory_id"])
    regenerated_hash = EpisodeStore._array_digest(regenerated_arrays)
    stored_hash = EpisodeStore._array_digest(stored_arrays)
    return {
        "verified": regenerated_hash == stored_hash,
        "root_scene_id": first["root_scene_id"],
        "stored_arrays_sha256": stored_hash,
        "regenerated_arrays_sha256": regenerated_hash,
    }


def collect_episode_store(
    *,
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    profile: str,
    output_directory: Path,
    run_id: str,
    resume: bool = False,
) -> dict[str, Any]:
    if profile not in PROFILE_ROOT_COUNTS:
        raise ValueError(f"profile must be one of {', '.join(PROFILE_ROOT_COUNTS)}.")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string.")
    target_root_count = PROFILE_ROOT_COUNTS[profile]
    label_config = load_loss_label_config()
    runtime = _runtime_contract(environment_config)
    split_manifest = build_split_manifest(ROOT_POOL_START, ROOT_POOL_SIZE)
    metadata = {
        "schema_id": "rewind-episode-store-v1",
        "store_id": Path(output_directory).name,
        "profile": profile,
        "target_training_roots": target_root_count,
        "task_id": environment_config.id,
        "max_episode_steps": environment_config.max_episode_steps,
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_allowlist": [
            "gripper_position",
            "object_position",
            "object_relative_position",
            "gripper_finger_positions",
            "object_rotation",
            "object_relative_velocity_m_s",
            "object_angular_velocity_rad_s",
            "gripper_velocity_m_s",
            "gripper_finger_velocity_m_s",
            "achieved_goal",
            "desired_goal",
        ],
        "action_schema_id": "fetch-action4-v1",
        "action_bounds": runtime["action_bounds"],
        "control_period_s": runtime["control_period_s"],
        "study_thresholds": {
            "minimum_lift_m": controller_config.minimum_lift_m,
            "maximum_grasp_relative_drift_m": controller_config.maximum_grasp_relative_drift_m,
            "goal_distance_threshold_m": runtime["goal_threshold_m"],
            "final_hold_count": controller_config.study_hold_steps,
        },
        "loss_label_config": label_config.to_dict(),
        "controller_version": CONTROLLER_VERSION,
        "controller_config_hash": _jsonable_hash(controller_config.to_dict()),
        "development_demo_scenes_included": False,
        "official_evaluation_seed_ids_loaded": False,
        "cpu_first": True,
        "snapshots_separate_from_learner_arrays": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    # Resume equality excludes only the creation timestamp; preserve the first value in store.json.
    store_directory = Path(output_directory).resolve()
    if resume and (store_directory / "store.json").is_file():
        previous = json.loads((store_directory / "store.json").read_text(encoding="utf-8"))
        metadata["created_at_utc"] = previous.get("created_at_utc")
    store = EpisodeStore(store_directory, metadata, split_manifest, resume=resume)
    if not verify_split_manifest(json.loads((store.directory / "splits.json").read_text(encoding="utf-8"))):
        raise EpisodeStoreError("Stored split manifest checksum verification failed before collection.")

    previous_summary = {}
    summary_path = store.directory / "collection_summary.json"
    if resume and summary_path.is_file():
        previous_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    started = time.perf_counter()
    initial_trajectory_count = len(store.entries)
    selected_roots = _selected_training_roots(store, environment_config, controller_config, target_root_count)
    attempts = {
        row.get("attempt_id")
        for row in read_jsonl(store.directory / "attempts.jsonl")
        if row.get("status") == "completed"
    }
    branch_count = technical_failure_count = 0
    for index, root in enumerate(selected_roots, start=1):
        completed, failures = _collect_root_variants(
            store,
            environment_config,
            controller_config,
            runtime,
            root,
            run_id,
            attempts,
            label_config,
        )
        branch_count += completed
        technical_failure_count += failures
        print(f"Collected training root {index}/{target_root_count}: {root['root_scene_id']}")

    _write_labels_for_entries(store, label_config)
    _pair_completed_branches(store)
    scaler = store.fit_training_scaler()
    current_elapsed_s = time.perf_counter() - started
    new_trajectory_count = len(store.entries) - initial_trajectory_count
    if resume and new_trajectory_count == 0:
        elapsed_s = float(previous_summary.get("elapsed_seconds", current_elapsed_s))
        resume_validation_elapsed_s = float(previous_summary.get("resume_validation_elapsed_seconds", 0.0)) + current_elapsed_s
    else:
        elapsed_s = float(previous_summary.get("elapsed_seconds", 0.0)) + current_elapsed_s
        resume_validation_elapsed_s = float(previous_summary.get("resume_validation_elapsed_seconds", 0.0))
    total_bytes = sum(path.stat().st_size for path in store.directory.rglob("*") if path.is_file())
    clean_count = sum(entry.get("branch_role") == "clean" for entry in store.entries.values())
    branch_count = sum(entry.get("branch_role") != "clean" for entry in store.entries.values())
    technical_failure_count += int(previous_summary.get("technical_branch_failures", 0))
    summary = {
        "profile": profile,
        "target_training_roots": target_root_count,
        "completed_clean_roots": clean_count,
        "completed_branch_episodes": branch_count,
        "technical_branch_failures": technical_failure_count,
        "elapsed_seconds": elapsed_s,
        "resume_validation_elapsed_seconds": resume_validation_elapsed_s,
        "store_bytes": total_bytes,
        "mean_seconds_per_clean_root": elapsed_s / max(clean_count, 1),
        "mean_bytes_per_clean_root": total_bytes / max(clean_count, 1),
        "estimated_200_root_cpu_seconds": elapsed_s / max(clean_count, 1) * 200,
        "estimated_500_root_cpu_seconds": elapsed_s / max(clean_count, 1) * 500,
        "estimated_200_root_bytes": total_bytes / max(clean_count, 1) * 200,
        "estimated_500_root_bytes": total_bytes / max(clean_count, 1) * 500,
        "scaler_fit_split": scaler["fit_split"],
        "scaler_training_root_count": len(scaler["training_root_scene_ids"]),
        "evaluation_seed_ids_loaded": False,
    }
    _write_json_atomic(store.directory / "collection_summary.json", summary)
    regeneration = _verify_deterministic_regeneration(
        store, environment_config, controller_config, runtime, run_id
    )
    audit = audit_episode_store(store.directory, require_both_classes=(profile != "smoke"))
    audit["deterministic_regeneration"] = regeneration
    audit["checks"]["deterministic_regeneration"] = bool(regeneration["verified"])
    required_roots_complete = clean_count >= target_root_count
    both_classes = audit["checks"]["both_training_label_classes"]
    audit["checks"]["required_training_root_count"] = required_roots_complete
    audit["gate_passed"] = bool(audit["gate_passed"] and regeneration["verified"] and required_roots_complete)
    _write_json_atomic(store.directory / "audit.json", audit)
    actual_store_bytes = sum(path.stat().st_size for path in store.directory.rglob("*") if path.is_file())
    summary["store_bytes"] = actual_store_bytes
    summary["mean_bytes_per_clean_root"] = actual_store_bytes / max(clean_count, 1)
    summary["estimated_200_root_bytes"] = actual_store_bytes / max(clean_count, 1) * 200
    summary["estimated_500_root_bytes"] = actual_store_bytes / max(clean_count, 1) * 500
    _write_json_atomic(store.directory / "collection_summary.json", summary)
    return {
        "dataset_directory": store.directory,
        "store_id": store.metadata["store_id"],
        "profile": profile,
        "summary": summary,
        "audit": audit,
        "selected_training_roots": len(selected_roots),
        "study_success_count": sum(
            entry.get("episode_outcome", {}).get("study_success") is True
            for entry in store.entries.values()
            if entry.get("branch_role") == "clean"
        ),
        "training_label_classes_complete": both_classes,
    }


def audit_episode_store_with_regeneration(
    directory: Path,
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    run_id: str,
) -> dict[str, Any]:
    result = audit_episode_store(directory, require_both_classes=True)
    runtime = _runtime_contract(environment_config)
    store_directory = Path(directory).resolve()
    metadata = json.loads((store_directory / "store.json").read_text(encoding="utf-8"))
    if metadata.get("task_id") != environment_config.id:
        raise EpisodeStoreError("Audit environment does not match the stored task ID.")
    store = EpisodeStore(
        store_directory,
        metadata,
        json.loads((store_directory / "splits.json").read_text(encoding="utf-8")),
        resume=True,
    )
    regenerated = _verify_deterministic_regeneration(
        store, environment_config, controller_config, runtime, run_id
    )
    result["deterministic_regeneration"] = regenerated
    result["checks"]["deterministic_regeneration"] = bool(regenerated["verified"])
    result["gate_passed"] = bool(result["gate_passed"] and regenerated["verified"])
    _write_json_atomic(store_directory / "audit.json", result)
    return result