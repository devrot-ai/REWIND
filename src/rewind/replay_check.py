from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from rewind.config import EnvironmentConfig
from rewind.control_config import ControllerConfig
from rewind.controller import CONTROLLER_VERSION, ScriptedFetchController, Stage
from rewind.environment import make_environment
from rewind.baseline import SeedSelection, select_airborne_seeds
from rewind.simulator import (
    SimulatorAdapter,
    SimulatorSnapshot,
    capture_physics_states,
    compare_observations,
)
from rewind.state import FetchState

REPLAY_TOLERANCE = 1e-8
REPLAY_SUFFIX_STEPS = 20
BRANCH_STEPS = 20
CHECKPOINT_STAGES = ("before_contact", "finger_closure", "transport")


@dataclass(frozen=True)
class ReplayCheckRun:
    summary: dict[str, Any]
    replay_rows: list[dict[str, Any]]
    branch_rows: list[dict[str, Any]]
    seed_selection: dict[str, Any]
    artifact_paths: tuple[Path, ...]


@dataclass(frozen=True)
class _Checkpoint:
    episode_index: int
    seed: int
    label: str
    boundary_index: int
    snapshot: SimulatorSnapshot


def _new_controller(
    environment: Any,
    observation: Mapping[str, Any],
    controller_config: ControllerConfig,
    control_period_s: float,
    goal_threshold_m: float,
    snapshot: SimulatorSnapshot,
) -> ScriptedFetchController:
    state = FetchState.from_observation(observation, control_period_s)
    controller = ScriptedFetchController(
        controller_config,
        initial_state=state,
        action_space=environment.action_space,
        goal_threshold_m=goal_threshold_m,
    )
    controller_state = snapshot.metadata.get("controller_state")
    if not isinstance(controller_state, dict):
        raise ValueError("Closed-loop replay requires saved controller memory.")
    controller.load_state_dict(controller_state)
    return controller


def _copy_observation(observation: Mapping[str, Any]) -> dict[str, np.ndarray]:
    return {key: np.asarray(value).copy() for key, value in observation.items()}


def _compare_transition(
    observation: Mapping[str, Any],
    reward: float,
    terminated: bool,
    truncated: bool,
    is_success: bool,
    physics_states: Mapping[str, np.ndarray],
    expected: Mapping[str, Any],
    tolerance: float,
) -> tuple[str | None, float]:
    first_divergence: str | None = None
    maximum_error = 0.0

    def compare_numeric(field: str, actual: Any, reference: Any) -> None:
        nonlocal first_divergence, maximum_error
        actual_array = np.asarray(actual, dtype=np.float64)
        reference_array = np.asarray(reference, dtype=np.float64)
        if actual_array.shape != reference_array.shape:
            maximum_error = float("inf")
            if first_divergence is None:
                first_divergence = field
            return
        error = 0.0 if actual_array.size == 0 else float(np.max(np.abs(actual_array - reference_array)))
        maximum_error = max(maximum_error, error)
        if error > tolerance and first_divergence is None:
            first_divergence = field

    observation_field, observation_error = compare_observations(observation, expected["observation"], tolerance)
    maximum_error = max(maximum_error, observation_error)
    if observation_field is not None:
        first_divergence = observation_field
    compare_numeric("reward", reward, expected["reward"])
    if bool(terminated) != expected["terminated"] and first_divergence is None:
        first_divergence = "terminated"
    if bool(truncated) != expected["truncated"] and first_divergence is None:
        first_divergence = "truncated"
    if bool(is_success) != expected["is_success"] and first_divergence is None:
        first_divergence = "info.is_success"
    for key in ("integration_state", "full_physics_state"):
        compare_numeric(f"mujoco.{key}", physics_states[key], expected["physics_states"][key])
    return first_divergence, maximum_error


def _replay_suffix(
    source_adapter: SimulatorAdapter,
    checkpoint: _Checkpoint,
    reference_steps: list[dict[str, Any]],
    controller_config: ControllerConfig,
    control_period_s: float,
    goal_threshold_m: float,
    mode: str,
    restore_method: str = "exact_state",
    try_prefix_fallback: bool = True,
) -> dict[str, Any]:
    adapter, observation = source_adapter.fork(checkpoint.snapshot, restore_method=restore_method)
    first_divergence: str | None = None
    divergence_step: int | None = None
    maximum_error = 0.0
    compared_steps = 0
    action_divergence: tuple[int, float] | None = None
    controller = None
    state = FetchState.from_observation(observation, control_period_s)
    if mode == "closed_loop":
        controller = _new_controller(
            adapter.environment,
            observation,
            controller_config,
            control_period_s,
            goal_threshold_m,
            checkpoint.snapshot,
        )

    start = checkpoint.boundary_index
    reference_suffix = reference_steps[start : start + REPLAY_SUFFIX_STEPS]
    try:
        for offset, expected in enumerate(reference_suffix, start=1):
            reference_action = expected["action"]
            if mode == "same_action":
                action = reference_action.copy()
            else:
                if controller is None:
                    raise RuntimeError("Closed-loop replay was not initialized with controller memory.")
                action = controller.act(state)
                action_error = float(np.max(np.abs(action.astype(np.float64) - reference_action.astype(np.float64))))
                maximum_error = max(maximum_error, action_error)
                if action_error > REPLAY_TOLERANCE and action_divergence is None:
                    action_divergence = (offset, action_error)
                    if first_divergence is None:
                        first_divergence = "controller.action"
                        divergence_step = offset

            next_observation, reward, terminated, truncated, info = adapter.environment.step(action)
            next_state = FetchState.from_observation(next_observation, control_period_s)
            if controller is not None:
                controller.observe(next_state)
            physics_states = capture_physics_states(adapter)
            field, error = _compare_transition(
                next_observation,
                float(reward),
                bool(terminated),
                bool(truncated),
                bool(info.get("is_success", False)),
                physics_states,
                expected,
                REPLAY_TOLERANCE,
            )
            maximum_error = max(maximum_error, error)
            if field is not None and first_divergence is None:
                first_divergence = field
                divergence_step = offset
            observation = next_observation
            state = next_state
            compared_steps += 1
            if terminated or truncated:
                break
    finally:
        adapter.close()

    if action_divergence is not None and first_divergence is None:
        divergence_step, maximum_error = action_divergence
        first_divergence = "controller.action"
    result = {
        "episode_index": checkpoint.episode_index,
        "seed": checkpoint.seed,
        "checkpoint": checkpoint.label,
        "snapshot_step": checkpoint.boundary_index,
        "method": mode,
        "restore_method": restore_method,
        "steps_requested": min(REPLAY_SUFFIX_STEPS, len(reference_steps) - start),
        "steps_compared": compared_steps,
        "tolerance": REPLAY_TOLERANCE,
        "passed": first_divergence is None and compared_steps > 0,
        "first_divergence_step": "" if divergence_step is None else divergence_step,
        "first_divergence_field": "" if first_divergence is None else first_divergence,
        "maximum_error": maximum_error,
    }
    if restore_method == "exact_state" and not result["passed"] and try_prefix_fallback:
        fallback = _replay_suffix(
            source_adapter,
            checkpoint,
            reference_steps,
            controller_config,
            control_period_s,
            goal_threshold_m,
            mode,
            restore_method="action_prefix_replay",
            try_prefix_fallback=False,
        )
        fallback["exact_state_passed"] = False
        fallback["exact_state_first_divergence_step"] = result["first_divergence_step"]
        fallback["exact_state_first_divergence_field"] = result["first_divergence_field"]
        fallback["exact_state_maximum_error"] = result["maximum_error"]
        return fallback
    result["exact_state_passed"] = result["passed"] if restore_method == "exact_state" else "not_attempted"
    result["exact_state_first_divergence_step"] = ""
    result["exact_state_first_divergence_field"] = ""
    result["exact_state_maximum_error"] = 0.0
    return result


def _capture_checkpoints(
    adapter: SimulatorAdapter,
    seed: int,
    episode_index: int,
    observation: Mapping[str, Any],
    controller: ScriptedFetchController,
    captured_labels: set[str],
    boundary_index: int,
    action_prefix: list[np.ndarray],
) -> list[tuple[str, SimulatorSnapshot]]:
    stage = controller.stage
    label: str | None = None
    if stage is Stage.OPEN and "before_contact" not in captured_labels:
        label = "before_contact"
    elif stage is Stage.CLOSE and controller.stage_steps >= 1 and "finger_closure" not in captured_labels:
        label = "finger_closure"
    elif stage is Stage.TRANSPORT and controller.has_lifted and "transport" not in captured_labels:
        label = "transport"
    if label is None:
        return []

    captured_labels.add(label)
    snapshot = adapter.capture(
        seed=seed,
        last_observation=observation,
        controller=controller,
        action_prefix=action_prefix,
        disturbance_schedule=[],
    )
    snapshot.metadata["checkpoint"] = label
    snapshot.metadata["episode_index"] = episode_index
    snapshot.metadata["boundary_index"] = boundary_index
    if label == "transport" and not controller.has_lifted:
        raise RuntimeError("Transport snapshot was captured before the measured grasp criterion passed.")
    return [(label, snapshot)]


def _collect_episode(
    adapter: SimulatorAdapter,
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    seed: int,
    episode_index: int,
    control_period_s: float,
    goal_threshold_m: float,
) -> tuple[list[dict[str, Any]], list[_Checkpoint]]:
    observation, _ = adapter.environment.reset(seed=seed)
    state = FetchState.from_observation(observation, control_period_s)
    controller = ScriptedFetchController(
        controller_config,
        initial_state=state,
        action_space=adapter.environment.action_space,
        goal_threshold_m=goal_threshold_m,
    )
    steps: list[dict[str, Any]] = []
    actions: list[np.ndarray] = []
    checkpoints: list[_Checkpoint] = []
    captured_labels: set[str] = set()

    for _ in range(environment_config.max_episode_steps):
        boundary_index = len(steps)
        for label, snapshot in _capture_checkpoints(
            adapter,
            seed,
            episode_index,
            observation,
            controller,
            captured_labels,
            boundary_index,
            actions,
        ):
            checkpoints.append(_Checkpoint(episode_index, seed, label, boundary_index, snapshot))

        action = controller.act(state)
        action = np.asarray(action, dtype=np.float32)
        next_observation, reward, terminated, truncated, info = adapter.environment.step(action)
        next_state = FetchState.from_observation(next_observation, control_period_s)
        controller.observe(next_state)
        steps.append(
            {
                "action": action.copy(),
                "observation": _copy_observation(next_observation),
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "is_success": bool(info.get("is_success", False)),
                "physics_states": capture_physics_states(adapter),
            }
        )
        actions.append(action.copy())
        observation = next_observation
        state = next_state
        if terminated or truncated:
            break

    if not steps or not steps[-1]["terminated"] and not steps[-1]["truncated"]:
        raise RuntimeError("Replay-check episode did not reach termination or the configured time limit.")
    return steps, checkpoints


def _branch_step_row(
    order: str,
    label: str,
    episode_index: int,
    seed: int,
    local_step: int,
    episode_step: int,
    controller: ScriptedFetchController,
    action: np.ndarray,
    observation: Mapping[str, Any],
    reward: float,
    terminated: bool,
    truncated: bool,
    info: Mapping[str, Any],
) -> dict[str, Any]:
    raw = np.asarray(observation["observation"], dtype=np.float64)
    achieved = np.asarray(observation["achieved_goal"], dtype=np.float64)
    desired = np.asarray(observation["desired_goal"], dtype=np.float64)
    return {
        "execution_order": order,
        "branch": label,
        "episode_index": episode_index,
        "seed": seed,
        "branch_step": local_step,
        "episode_step": episode_step,
        "controller_stage": controller.stage.value,
        "action_x": float(action[0]),
        "action_y": float(action[1]),
        "action_z": float(action[2]),
        "action_gripper": float(action[3]),
        "gripper_x_m": float(raw[0]),
        "gripper_y_m": float(raw[1]),
        "gripper_z_m": float(raw[2]),
        "object_x_m": float(raw[3]),
        "object_y_m": float(raw[4]),
        "object_z_m": float(raw[5]),
        "finger_left_m": float(raw[9]),
        "finger_right_m": float(raw[10]),
        "goal_x_m": float(desired[0]),
        "goal_y_m": float(desired[1]),
        "goal_z_m": float(desired[2]),
        "goal_error_m": float(np.linalg.norm(achieved - desired)),
        "reward": reward,
        "native_is_success": bool(info.get("is_success", False)),
        "terminated": terminated,
        "truncated": truncated,
    }


def _execute_branch(
    source_adapter: SimulatorAdapter,
    snapshot: SimulatorSnapshot,
    label: str,
    execution_order: str,
    episode_index: int,
    controller_config: ControllerConfig,
    control_period_s: float,
    goal_threshold_m: float,
) -> tuple[SimulatorAdapter, ScriptedFetchController, dict[str, np.ndarray], list[dict[str, Any]], SimulatorSnapshot]:
    adapter, observation = source_adapter.fork(snapshot, restore_method="action_prefix_replay")
    controller = _new_controller(
        adapter.environment,
        observation,
        controller_config,
        control_period_s,
        goal_threshold_m,
        snapshot,
    )
    rows: list[dict[str, Any]] = []
    state = FetchState.from_observation(observation, control_period_s)
    action_prefix = [action.copy() for action in snapshot.arrays["action_prefix"]]
    remaining = int(snapshot.metadata["remaining_horizon"])
    for local_step in range(1, min(BRANCH_STEPS, remaining) + 1):
        if label == "A_continue":
            action = controller.act(state)
        else:
            action = np.zeros(adapter.environment.action_space.shape, dtype=np.float32)
            action[3] = controller.config.open_action
        next_observation, reward, terminated, truncated, info = adapter.environment.step(action)
        next_state = FetchState.from_observation(next_observation, control_period_s)
        if label == "A_continue":
            controller.observe(next_state)
        action_prefix.append(np.asarray(action, dtype=np.float32).copy())
        rows.append(
            _branch_step_row(
                execution_order,
                label,
                episode_index,
                int(snapshot.metadata["seed"]),
                local_step,
                int(snapshot.metadata["step_counter"]) + local_step,
                controller,
                np.asarray(action),
                next_observation,
                float(reward),
                bool(terminated),
                bool(truncated),
                info,
            )
        )
        observation = next_observation
        state = next_state
        if terminated or truncated:
            break
    final_snapshot = adapter.capture(
        seed=int(snapshot.metadata["seed"]),
        last_observation=observation,
        controller=controller,
        action_prefix=action_prefix,
        disturbance_schedule=snapshot.metadata["disturbance_schedule"],
    )
    return adapter, controller, _copy_observation(observation), rows, final_snapshot


def _run_branch_order(
    source_adapter: SimulatorAdapter,
    snapshot: SimulatorSnapshot,
    execution_order: str,
    episode_index: int,
    controller_config: ControllerConfig,
    control_period_s: float,
    goal_threshold_m: float,
    source_action_prefix: list[np.ndarray],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    snapshot_digest = snapshot.digest()
    source_observation = _copy_observation(
        source_adapter.simulator._get_obs()
    )
    source_state = source_adapter.capture(
        seed=int(snapshot.metadata["seed"]),
        last_observation=source_observation,
        action_prefix=source_action_prefix,
        disturbance_schedule=snapshot.metadata["disturbance_schedule"],
    )
    source_digest = source_state.digest()
    branches: dict[str, tuple[SimulatorAdapter, ScriptedFetchController, dict[str, np.ndarray], list[dict[str, Any]], SimulatorSnapshot]] = {}
    first_label, second_label = (
        ("A_continue", "B_open") if execution_order == "A_then_B" else ("B_open", "A_continue")
    )
    first = _execute_branch(
        source_adapter,
        snapshot,
        first_label,
        execution_order,
        episode_index,
        controller_config,
        control_period_s,
        goal_threshold_m,
    )
    branches[first_label] = first
    first_final_digest = first[4].digest()

    second = _execute_branch(
        source_adapter,
        snapshot,
        second_label,
        execution_order,
        episode_index,
        controller_config,
        control_period_s,
        goal_threshold_m,
    )
    branches[second_label] = second
    first_after_second = first[0].capture(
        seed=int(snapshot.metadata["seed"]),
        last_observation=first[2],
        controller=first[1],
        action_prefix=first[4].arrays["action_prefix"],
        disturbance_schedule=snapshot.metadata["disturbance_schedule"],
    )
    source_after = source_adapter.capture(
        seed=int(snapshot.metadata["seed"]),
        last_observation=source_observation,
        action_prefix=source_action_prefix,
        disturbance_schedule=snapshot.metadata["disturbance_schedule"],
    )

    isolation = {
        "execution_order": execution_order,
        "first_branch_unchanged_after_second": first_final_digest == first_after_second.digest(),
        "source_environment_unchanged": source_digest == source_after.digest(),
        "origin_snapshot_unchanged": snapshot_digest == snapshot.digest(),
    }
    rows = branches["A_continue"][3] + branches["B_open"][3]
    for adapter, _, _, _, _ in branches.values():
        adapter.close()
    return rows, isolation


def _max_branch_difference(rows: list[dict[str, Any]]) -> float:
    by_order_and_branch: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        by_order_and_branch.setdefault((row["execution_order"], row["branch"]), []).append(row)
    differences: list[float] = []
    for order in ("A_then_B", "B_then_A"):
        first = by_order_and_branch.get((order, "A_continue"), [])
        second = by_order_and_branch.get((order, "B_open"), [])
        for left, right in zip(first, second):
            for field in (
                "gripper_x_m",
                "gripper_y_m",
                "gripper_z_m",
                "object_x_m",
                "object_y_m",
                "object_z_m",
                "finger_left_m",
                "finger_right_m",
                "goal_error_m",
            ):
                differences.append(abs(float(left[field]) - float(right[field])))
    return max(differences, default=0.0)


def _compare_order_histories(rows: list[dict[str, Any]], label: str) -> tuple[bool, float]:
    first = [row for row in rows if row["execution_order"] == "A_then_B" and row["branch"] == label]
    second = [row for row in rows if row["execution_order"] == "B_then_A" and row["branch"] == label]
    if len(first) != len(second):
        return False, float("inf")
    numeric_fields = (
        "action_x",
        "action_y",
        "action_z",
        "action_gripper",
        "gripper_x_m",
        "gripper_y_m",
        "gripper_z_m",
        "object_x_m",
        "object_y_m",
        "object_z_m",
        "finger_left_m",
        "finger_right_m",
        "goal_error_m",
        "reward",
    )
    maximum_error = 0.0
    for left, right in zip(first, second):
        for field in numeric_fields:
            maximum_error = max(maximum_error, abs(float(left[field]) - float(right[field])))
        for field in ("controller_stage", "native_is_success", "terminated", "truncated"):
            if left[field] != right[field]:
                return False, max(maximum_error, float("inf"))
    return maximum_error <= REPLAY_TOLERANCE, maximum_error


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def run_replay_check(
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    episodes: int,
    seed: int,
    run_directory: Path,
) -> ReplayCheckRun:
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes <= 0:
        raise ValueError("episodes must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if not run_directory.is_dir():
        raise ValueError(f"Run artifact directory does not exist: {run_directory}")

    environment = make_environment(environment_config)
    adapter = SimulatorAdapter(environment, environment_config)
    replay_rows: list[dict[str, Any]] = []
    checkpoints: list[_Checkpoint] = []
    branch_rows: list[dict[str, Any]] = []
    isolation_results: list[dict[str, Any]] = []
    snapshot_paths: list[Path] = []
    seed_selection: SeedSelection | None = None
    try:
        control_period_s = float(adapter.simulator.dt)
        goal_threshold_m = float(adapter.simulator.distance_threshold)
        seed_selection = select_airborne_seeds(
            environment,
            start_seed=seed,
            episodes=episodes,
            minimum_goal_lift_m=controller_config.minimum_airborne_goal_lift_m,
            maximum_attempts=controller_config.maximum_seed_attempts,
            control_period_s=control_period_s,
        )
        for episode_index, record in enumerate(seed_selection.accepted, start=1):
            reference_steps, episode_checkpoints = _collect_episode(
                adapter,
                environment_config,
                controller_config,
                record.seed,
                episode_index,
                control_period_s,
                goal_threshold_m,
            )
            checkpoints.extend(episode_checkpoints)
            for checkpoint in episode_checkpoints:
                snapshot_path = run_directory / "snapshots" / (
                    f"episode-{episode_index:02d}-{checkpoint.label}.npz"
                )
                snapshot_path.parent.mkdir(parents=True, exist_ok=True)
                checkpoint.snapshot.save(snapshot_path)
                snapshot_paths.append(snapshot_path)
                for mode in ("same_action", "closed_loop"):
                    replay_rows.append(
                        _replay_suffix(
                            adapter,
                            checkpoint,
                            reference_steps,
                            controller_config,
                            control_period_s,
                            goal_threshold_m,
                            mode,
                        )
                    )
                if checkpoint.label == "transport" and not isolation_results:
                    for order in ("A_then_B", "B_then_A"):
                        rows, isolation = _run_branch_order(
                            adapter,
                            checkpoint.snapshot,
                            order,
                            checkpoint.episode_index,
                            controller_config,
                            control_period_s,
                            goal_threshold_m,
                            [step["action"] for step in reference_steps],
                        )
                        branch_rows.extend(rows)
                        isolation_results.append(isolation)
    finally:
        adapter.close()

    transport_checkpoint = next((item for item in checkpoints if item.label == "transport"), None)

    seed_document = seed_selection.to_dict() if seed_selection is not None else {}
    seed_path = run_directory / "seed-selection.json"
    seed_path.write_text(json.dumps(seed_document, indent=2) + "\n", encoding="utf-8")

    replay_columns = (
        "episode_index",
        "seed",
        "checkpoint",
        "snapshot_step",
        "method",
        "steps_requested",
        "steps_compared",
        "tolerance",
        "passed",
        "first_divergence_step",
        "first_divergence_field",
        "maximum_error",
        "restore_method",
        "exact_state_passed",
        "exact_state_first_divergence_step",
        "exact_state_first_divergence_field",
        "exact_state_maximum_error",
    )
    branch_columns = (
        "execution_order",
        "branch",
        "episode_index",
        "seed",
        "branch_step",
        "episode_step",
        "controller_stage",
        "action_x",
        "action_y",
        "action_z",
        "action_gripper",
        "gripper_x_m",
        "gripper_y_m",
        "gripper_z_m",
        "object_x_m",
        "object_y_m",
        "object_z_m",
        "finger_left_m",
        "finger_right_m",
        "goal_x_m",
        "goal_y_m",
        "goal_z_m",
        "goal_error_m",
        "reward",
        "native_is_success",
        "terminated",
        "truncated",
    )
    replay_path = run_directory / "replay-comparisons.csv"
    branch_path = run_directory / "branch-history.csv"
    _write_csv(replay_path, replay_rows, replay_columns)
    _write_csv(branch_path, branch_rows, branch_columns)

    branch_difference = _max_branch_difference(branch_rows)
    branch_histories_match = all(_compare_order_histories(branch_rows, label)[0] for label in ("A_continue", "B_open"))
    isolation_passed = bool(isolation_results) and all(
        result["first_branch_unchanged_after_second"]
        and result["source_environment_unchanged"]
        and result["origin_snapshot_unchanged"]
        for result in isolation_results
    )
    contact_checkpoint = transport_checkpoint is not None and bool(
        transport_checkpoint.snapshot.metadata["controller_state"]["has_lifted"]
    )
    replay_passed = (
        len(replay_rows) == len(checkpoints) * 2
        and all(row["passed"] and row["steps_compared"] == row["steps_requested"] for row in replay_rows)
        and all(
            any(item.label == label for item in checkpoints)
            for label in CHECKPOINT_STAGES
        )
    )
    exact_state_fallback_rows = [
        row
        for row in replay_rows
        if row["restore_method"] == "action_prefix_replay" and row["exact_state_passed"] is False
    ]
    branch_passed = (
        contact_checkpoint
        and len(isolation_results) == 2
        and isolation_passed
        and branch_histories_match
        and branch_difference > 1e-6
    )
    summary = {
        "environment_id": environment_config.id,
        "controller_version": CONTROLLER_VERSION,
        "development_episodes": episodes,
        "development_seed_ids": [record.seed for record in seed_selection.accepted] if seed_selection else [],
        "evaluation_seeds_run": 0,
        "checkpoints_captured": len(checkpoints),
        "checkpoint_stages": sorted({checkpoint.label for checkpoint in checkpoints}),
        "replay_suffix_steps": REPLAY_SUFFIX_STEPS,
        "replay_tolerance_float64": REPLAY_TOLERANCE,
        "replay_comparisons": len(replay_rows),
        "replay_comparisons_passed": sum(bool(row["passed"]) for row in replay_rows),
        "action_prefix_fallback_comparisons": len(exact_state_fallback_rows),
        "restore_methods_used": sorted({row["restore_method"] for row in replay_rows}),
        "first_exact_state_divergence": (
            {
                "checkpoint": exact_state_fallback_rows[0]["checkpoint"],
                "method": exact_state_fallback_rows[0]["method"],
                "step": exact_state_fallback_rows[0]["exact_state_first_divergence_step"],
                "field": exact_state_fallback_rows[0]["exact_state_first_divergence_field"],
                "maximum_error": exact_state_fallback_rows[0]["exact_state_maximum_error"],
            }
            if exact_state_fallback_rows
            else None
        ),
        "branch_start_was_measured_grasp": contact_checkpoint,
        "branch_action": "20 consecutive normalized open-gripper actions with zero Cartesian motion",
        "branch_steps": BRANCH_STEPS,
        "branch_execution_orders": isolation_results,
        "branch_histories_match_across_orders": branch_histories_match,
        "branch_maximum_observation_difference": branch_difference,
        "branch_difference_fields": [
            "gripper_xyz_m",
            "object_xyz_m",
            "finger_positions_m",
            "goal_error_m",
        ],
        "replay_gate_passed": replay_passed,
        "branch_gate_passed": branch_passed,
        "gate_passed": replay_passed and branch_passed,
        "artifact_paths": [
            str(path.relative_to(run_directory))
            for path in (replay_path, branch_path, seed_path, *snapshot_paths)
        ],
    }
    return ReplayCheckRun(
        summary=summary,
        replay_rows=replay_rows,
        branch_rows=branch_rows,
        seed_selection=seed_document,
        artifact_paths=(replay_path, branch_path, seed_path, *snapshot_paths),
    )