from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import html
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import time
import tomllib
from typing import Any, Mapping, Sequence

import numpy as np

from rewind.config import load_config
from rewind.control_config import ControllerConfig, load_controller_config
from rewind.controller import CONTROLLER_VERSION, ScriptedFetchController
from rewind.disturbance import DisturbanceEvent, DisturbanceExecutor
from rewind.dynamics import DynamicsPredictor, load_predictor
from rewind.episode_store import feature_vector, verify_split_manifest
from rewind.environment import make_environment
from rewind.planner import PlannerSettings, rank_counterfactual_actions
from rewind.recovery import RecoverySkill, SkillName
from rewind.risk import load_risk_predictor, predict_risk_step
from rewind.state import FetchState


class BenchmarkError(ValueError):
    """Raised when Phase 09 protocol inputs do not satisfy the frozen contract."""


POLICIES = ("A", "B", "C", "D", "E")
DISTURBED_CONDITIONS = {"familiar_disturbed", "heldout_disturbance", "heldout_disturbance_smoke"}


@dataclass(frozen=True)
class Scenario:
    root_scene_id: str
    seed: int
    condition: str
    cohort: str
    event: DisturbanceEvent | None

    @property
    def scenario_id(self) -> str:
        return f"{self.root_scene_id}:{self.condition}"


class _RiskAlarm:
    def __init__(self, threshold: float, dwell_steps: int, release_ratio: float, cooldown_steps: int) -> None:
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise BenchmarkError("Frozen risk threshold must be a finite probability in [0, 1].")
        self.threshold = threshold
        self.release_threshold = threshold * release_ratio
        self.dwell_steps = dwell_steps
        self.cooldown_steps = cooldown_steps
        self.active = False
        self.high_steps = 0
        self.last_alert_step = -cooldown_steps

    def update(self, score: float, step: int) -> bool:
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise BenchmarkError("Risk model produced a non-finite or out-of-range score.")
        if self.active:
            if score < self.release_threshold:
                self.active = False
            return self.active
        self.high_steps = self.high_steps + 1 if score >= self.threshold else 0
        if self.high_steps >= self.dwell_steps and step - self.last_alert_step >= self.cooldown_steps:
            self.active = True
            self.last_alert_step = step
            self.high_steps = 0
        return self.active


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _training_run_id(checkpoint_path: Path) -> str | None:
    return checkpoint_path.parent.name if checkpoint_path.parent.parent.name == "runs" else None


def verify_frozen_inputs(
    project_root: Path,
    protocol_path: Path,
    *,
    allow_missing_research_assets: bool = False,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    if Path(protocol_path).resolve() != (root / "configs" / "benchmark.toml").resolve():
        raise BenchmarkError("The frozen protocol path must be configs/benchmark.toml.")
    try:
        lock = json.loads((root / "configs" / "phase09-freeze.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BenchmarkError("Missing or malformed configs/phase09-freeze.json; execution is locked.") from error
    if lock.get("protocol_id") != "rewind-phase09-controlled-benchmark-v1":
        raise BenchmarkError("Frozen lock manifest has an unexpected protocol identifier.")
    expected_hashes = lock.get("sha256")
    if not isinstance(expected_hashes, dict) or not expected_hashes:
        raise BenchmarkError("Frozen lock manifest has no checksum table.")
    actual_hashes: dict[str, str] = {}
    skipped_assets: list[str] = []
    optional_assets = {
        "artifacts/datasets/phase04-pilot-final-20261226/splits.json",
        "artifacts/runs/20261226T101139-64778611d0aa4d03a56b481a74941d92/dynamics-mlp.pt",
        "artifacts/runs/20261226T101159-87ef9e810de14d6080d766cca394bf59/risk-model.pt",
    }
    for relative_path, expected_hash in expected_hashes.items():
        candidate = (root / relative_path).resolve()
        if root not in candidate.parents:
            raise BenchmarkError(f"Frozen protocol input escapes the repository: {relative_path}.")
        if not candidate.is_file() and allow_missing_research_assets and relative_path in optional_assets:
            skipped_assets.append(relative_path)
            continue
        if not candidate.is_file():
            raise BenchmarkError(f"Frozen protocol input is missing: {relative_path}.")
        actual = _sha256(candidate)
        if actual != expected_hash:
            raise BenchmarkError(
                f"Frozen protocol input checksum mismatch: {relative_path}; expected {expected_hash}, got {actual}."
            )
        actual_hashes[relative_path] = actual
    return {
        "protocol_id": lock["protocol_id"],
        "sha256": actual_hashes,
        "lock_manifest_sha256": _sha256(root / "configs" / "phase09-freeze.json"),
        "optional_research_assets_not_present": skipped_assets,
    }


def _consume_frozen_test_lock(project_root: Path, output_directory: Path, lock_info: Mapping[str, Any]) -> dict[str, Any]:
    marker = Path(project_root).resolve() / "artifacts" / "phase09-frozen-test-consumed.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "protocol_id": lock_info["protocol_id"],
        "lock_manifest_sha256": lock_info["lock_manifest_sha256"],
        "output_directory": str(Path(output_directory).resolve()),
        "test_cohort_opened": True,
    }
    try:
        with marker.open("x", encoding="utf-8") as file:
            file.write(json.dumps(record, sort_keys=True) + "\n")
    except FileExistsError as error:
        raise BenchmarkError("The frozen test cohort was already opened; this checkout forbids reruns.") from error
    return {**record, "marker_sha256": _sha256(marker)}


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with Path(path).open("rb") as file:
            result = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise BenchmarkError(f"Could not read benchmark TOML {path}: {error}") from error
    if not isinstance(result, dict):
        raise BenchmarkError(f"Benchmark TOML is not a table: {path}.")
    return result


def _root_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if root.resolve() not in path.parents:
        raise BenchmarkError(f"Configured path escapes the repository: {relative}.")
    return path


def _event(table: Mapping[str, Any]) -> DisturbanceEvent:
    return DisturbanceEvent.from_dict(
        {
            "kind": table["kind"],
            "start_step": int(table["start_step"]),
            "duration_steps": int(table["duration_steps"]),
            "force_newtons": list(table.get("force_newtons", [0.0, 0.0, 0.0])),
            "object_body_name": "object0",
            "open_action": float(table.get("open_action", 1.0)),
            "delay_steps": 0,
        }
    )


def _load_scenarios(root: Path, protocol: Mapping[str, Any], profile: str) -> list[Scenario]:
    sampling = protocol["sampling"]
    if profile == "smoke":
        development = json.loads(_root_path(root, sampling["development_seed_file"]).read_text(encoding="utf-8"))
        seeds = development.get("accepted_seed_ids", [])
        if not seeds:
            raise BenchmarkError("Development seed file has no frozen accepted seed IDs.")
        seed = int(seeds[0])
        scene = f"development-{seed}"
        return [
            Scenario(scene, seed, "clean", "development_demo", None),
            Scenario(scene, seed, "familiar_disturbed", "development_demo", _event(protocol["disturbances"]["familiar"])),
            Scenario(scene, seed, "heldout_disturbance_smoke", "development_demo", _event(protocol["disturbances"]["heldout"])),
        ]
    if profile != "frozen-test":
        raise BenchmarkError("profile must be 'smoke' or 'frozen-test'.")
    evaluation = json.loads(_root_path(root, sampling["familiar_test_seed_file"]).read_text(encoding="utf-8"))
    final_seeds = [int(value) for value in evaluation.get("accepted_seed_ids", [])]
    if len(final_seeds) != 20 or len(set(final_seeds)) != 20:
        raise BenchmarkError("Frozen final cohort must contain exactly 20 unique reserved evaluation seeds.")
    split_file = _root_path(root, protocol["models"]["dataset"]) / "splits.json"
    try:
        split = json.loads(split_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BenchmarkError(f"Could not load frozen root split manifest: {error}") from error
    if not verify_split_manifest(split) or split.get("checksum_sha256") != protocol["models"]["split_checksum_sha256"]:
        raise BenchmarkError("Frozen Phase 04 split manifest failed checksum validation.")
    heldout = split.get("heldout_disturbance_roots", [])
    if len(heldout) != 20 or any(item.get("split") != "test" for item in heldout):
        raise BenchmarkError("Frozen test must contain exactly 20 held-out disturbance roots assigned to test.")
    scenarios: list[Scenario] = []
    for seed in final_seeds:
        scene = f"evaluation-{seed}"
        scenarios.extend(
            [
                Scenario(scene, seed, "clean", "reserved_evaluation", None),
                Scenario(scene, seed, "familiar_disturbed", "reserved_evaluation", _event(protocol["disturbances"]["familiar"])),
            ]
        )
    scenarios.extend(
        scenario
        for item in heldout
        for scenario in (
            Scenario(str(item["root_scene_id"]), int(item["seed"]), "heldout_clean", "fresh_heldout_disturbance_control", None),
            Scenario(
                str(item["root_scene_id"]), int(item["seed"]), "heldout_disturbance",
                "fresh_heldout_disturbance", _event(protocol["disturbances"]["heldout"]),
            ),
        )
    )
    return scenarios


def _history(observations: Sequence[np.ndarray], actions: Sequence[np.ndarray], limit: int) -> tuple[np.ndarray, np.ndarray]:
    states = np.asarray(observations[-limit:], dtype=np.float32)
    count = len(states) - 1
    past_actions = (
        np.asarray(actions[-count:], dtype=np.float32).reshape((-1, 4))
        if count
        else np.empty((0, 4), dtype=np.float32)
    )
    return states, past_actions


def _risk_prefix(observations: Sequence[np.ndarray], actions: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    states = np.asarray(observations, dtype=np.float32)
    past_actions = (
        np.asarray(actions, dtype=np.float32).reshape((-1, 4))
        if actions
        else np.empty((0, 4), dtype=np.float32)
    )
    if len(past_actions) != len(states) - 1:
        raise BenchmarkError("Risk predictor input must end at the current state and contain only its prior commands.")
    return states, past_actions


def _object_finger_contact(simulator: Any, object_body_id: int, finger_body_ids: set[int]) -> bool:
    for index in range(int(simulator.data.ncon)):
        contact = simulator.data.contact[index]
        body_a = int(simulator.model.geom_bodyid[contact.geom1])
        body_b = int(simulator.model.geom_bodyid[contact.geom2])
        if (body_a == object_body_id and body_b in finger_body_ids) or (body_b == object_body_id and body_a in finger_body_ids):
            return True
    return False


def _contact_body_ids(simulator: Any) -> tuple[int, set[int]]:
    import mujoco

    object_id = int(mujoco.mj_name2id(simulator.model, mujoco.mjtObj.mjOBJ_BODY, "object0"))
    if object_id < 0:
        raise BenchmarkError("Evaluator could not locate the named object0 body for contact stratification.")
    fingers = set()
    for body_id in range(int(simulator.model.nbody)):
        name = mujoco.mj_id2name(simulator.model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        if "finger" in name.lower():
            fingers.add(body_id)
    return object_id, fingers


def _warmup_models(
    *,
    project_root: Path,
    environment_config: Any,
    controller_config: ControllerConfig,
    predictor: DynamicsPredictor,
    risk_checkpoint: Mapping[str, Any],
    risk_networks: Mapping[str, Any],
    risk_model: str,
    planner_settings: PlannerSettings,
) -> dict[str, Any]:
    seed_file = Path(project_root) / "configs" / "development_seeds.json"
    seed_document = json.loads(seed_file.read_text(encoding="utf-8"))
    seed = int(seed_document["accepted_seed_ids"][0])
    environment = make_environment(environment_config)
    try:
        observation, _ = environment.reset(seed=seed)
        dt = float(environment.unwrapped.dt)
        state = FetchState.from_observation(observation, dt)
        features = feature_vector(state)
        controller = ScriptedFetchController(
            controller_config, state, environment.action_space, float(environment.unwrapped.distance_threshold)
        )
        histories = np.asarray([features], dtype=np.float32)
        no_actions = np.empty((0, 4), dtype=np.float32)
        predict_risk_step(risk_checkpoint, risk_networks, risk_model, histories, no_actions, state_index=0)
        predictor.predict_step(histories, no_actions, np.zeros(4, dtype=np.float32))
        for _ in range(3):
            rank_counterfactual_actions(
                initial_observations=histories,
                previous_requested_actions=no_actions,
                controller=controller,
                action_space=environment.action_space,
                predictor=predictor,
                remaining_steps=int(environment_config.max_episode_steps),
                previous_skill=SkillName.CONTINUE,
                active_skill=None,
                interventions_allowed=True,
                settings=planner_settings,
            )
    finally:
        environment.close()
    return {
        "development_seed": seed,
        "risk_inference_calls": 1,
        "dynamics_prediction_calls": 1,
        "planner_ranking_calls": 3,
        "executed_environment_actions": 0,
    }


def _run_episode(
    *,
    scenario: Scenario,
    policy: str,
    environment_config: Any,
    controller_config: ControllerConfig,
    protocol: Mapping[str, Any],
    predictor: DynamicsPredictor,
    risk_checkpoint: Mapping[str, Any],
    risk_networks: Mapping[str, Any],
    planner_settings: PlannerSettings,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    environment = make_environment(environment_config)
    trace: list[dict[str, Any]] = []
    planner_times: list[float] = []
    risk_times: list[float] = []
    decision_times: list[float] = []
    prediction_errors: list[dict[str, float | bool]] = []
    try:
        observation, _ = environment.reset(seed=scenario.seed)
        simulator = environment.unwrapped
        dt = float(simulator.dt)
        expected_dt = float(protocol["environment"]["expected_control_period_s"])
        if not math.isclose(dt, expected_dt, abs_tol=1e-9):
            raise BenchmarkError(f"Measured control period {dt} differs from frozen {expected_dt} seconds.")
        expected_bounds = np.asarray(protocol["environment"]["action_bounds"], dtype=np.float64)
        if (
            expected_bounds.shape != (2,)
            or not np.allclose(environment.action_space.low, expected_bounds[0], rtol=0.0, atol=1e-9)
            or not np.allclose(environment.action_space.high, expected_bounds[1], rtol=0.0, atol=1e-9)
        ):
            raise BenchmarkError("Runtime action bounds differ from the frozen Phase 09 bounds.")
        threshold_m = float(simulator.distance_threshold)
        state = FetchState.from_observation(observation, dt)
        initial_goal_lift_m = float(state.desired_goal[2] - state.object_position[2])
        observations = [feature_vector(state)]
        requested_actions: list[np.ndarray] = []
        controller = ScriptedFetchController(controller_config, state, environment.action_space, threshold_m)
        executor = DisturbanceExecutor(
            simulator, environment.action_space, () if scenario.event is None else (scenario.event,)
        )
        object_id, finger_ids = _contact_body_ids(simulator)
        warning = protocol["warning"]
        alarm = _RiskAlarm(
            float(warning["threshold"]),
            int(warning["minimum_dwell_steps"]),
            float(warning["release_threshold_ratio"]),
            int(warning["cooldown_steps"]),
        )
        trigger = protocol["relative_trigger"]
        active_skill: RecoverySkill | None = None
        previous_skill = SkillName.CONTINUE
        interventions = warning_state_count = planner_decisions = fallback_count = prediction_failures = 0
        last_intervention = -int(planner_settings.cooldown_steps)
        last_trigger = -int(trigger["cooldown_steps"])
        trigger_streak = 0
        next_replan = 0
        commitment_until = 0
        warning_active = False
        native_success = False
        terminated = truncated = False

        for state_index in range(int(environment_config.max_episode_steps)):
            remaining = int(environment_config.max_episode_steps) - state_index
            controller.observe(state)
            if active_skill is not None and active_skill.done:
                active_skill = None
                previous_skill = SkillName.CONTINUE
                commitment_until = state_index

            score = None
            risk_elapsed_ms = 0.0
            if policy in {"C", "D"}:
                risk_observations, past_actions = _risk_prefix(observations, requested_actions)
                started = time.perf_counter()
                score = predict_risk_step(
                    risk_checkpoint, risk_networks, str(warning["model"]), risk_observations, past_actions,
                    state_index=len(observations) - 1,
                )
                risk_elapsed_ms = (time.perf_counter() - started) * 1000.0
                risk_times.append(risk_elapsed_ms)
                warning_active = alarm.update(score, state_index) if controller.has_lifted else False
                warning_state_count += int(warning_active)

            trigger_ready = False
            if policy in {"B", "E"} and controller.has_lifted and controller.grasp_relative_position is not None:
                displacement = float(np.linalg.norm(state.object_relative_position - controller.grasp_relative_position))
                trigger_streak = trigger_streak + 1 if displacement >= float(trigger["displacement_m"]) else 0
                trigger_ready = (
                    trigger_streak >= int(trigger["sustained_steps"])
                    and state_index - last_trigger >= int(trigger["cooldown_steps"])
                )
            else:
                trigger_streak = 0

            critical_stage = active_skill is not None and not active_skill.done and active_skill.stage in {"close", "lift"}
            can_replan = (
                active_skill is None
                or active_skill.done
                or (state_index >= commitment_until and not critical_stage)
            )
            interventions_allowed = (
                interventions < planner_settings.maximum_interventions
                and state_index - last_intervention >= planner_settings.cooldown_steps
            )
            should_rank = (
                (policy == "D" and warning_active or policy == "E" and trigger_ready)
                and state_index >= next_replan
                and interventions_allowed
                and can_replan
            )
            decision: dict[str, Any] | None = None
            if should_rank:
                history, past_actions = _history(observations, requested_actions, predictor.history_length)
                started = time.perf_counter()
                ranked = rank_counterfactual_actions(
                    initial_observations=history,
                    previous_requested_actions=past_actions,
                    controller=controller,
                    action_space=environment.action_space,
                    predictor=predictor,
                    remaining_steps=remaining,
                    previous_skill=previous_skill,
                    active_skill=active_skill,
                    interventions_allowed=True,
                    settings=planner_settings,
                )
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                planner_times.append(elapsed_ms)
                decision_times.append(elapsed_ms + risk_elapsed_ms)
                planner_decisions += 1
                selected = SkillName.RETRY_FROM_ABOVE if ranked.fallback_used else SkillName(ranked.chosen_skill)
                fallback_count += int(ranked.fallback_used)
                decision = {
                    "proposed_skill": selected.value,
                    "fallback_used": bool(ranked.fallback_used),
                    "fallback_reason": ranked.fallback_reason,
                    "ranking_horizon_steps": ranked.ranking_horizon_steps,
                    "candidates": [asdict(candidate) for candidate in ranked.candidates],
                    "latency_ms": elapsed_ms,
                }
                if selected is not SkillName.CONTINUE and RecoverySkill.eligible(selected, state, controller, remaining):
                    active_skill = RecoverySkill(
                        selected, controller, environment.action_space, state.object_relative_position, state
                    )
                    interventions += 1
                    last_intervention = state_index
                    previous_skill = selected
                    commitment_until = state_index + planner_settings.skill_commitment_steps
                next_replan = state_index + planner_settings.replan_interval_steps
                if policy == "E":
                    last_trigger = state_index
                    trigger_streak = 0
            elif policy in {"B", "C"} and active_skill is None and interventions_allowed:
                fixed_trigger = (policy == "B" and trigger_ready) or (policy == "C" and warning_active)
                fixed_skill = SkillName.RETRY_FROM_ABOVE
                if fixed_trigger and RecoverySkill.eligible(fixed_skill, state, controller, remaining):
                    active_skill = RecoverySkill(
                        fixed_skill, controller, environment.action_space, state.object_relative_position, state
                    )
                    interventions += 1
                    last_intervention = state_index
                    previous_skill = fixed_skill
                    commitment_until = state_index + planner_settings.skill_commitment_steps
                    next_replan = state_index + planner_settings.replan_interval_steps
                    if policy == "B":
                        last_trigger = state_index
                        trigger_streak = 0

            if active_skill is not None and not active_skill.done:
                action = active_skill.act(state, remaining)
                executed_skill = active_skill.name.value
                executed_stage = active_skill.stage
            else:
                action = controller.act(state)
                executed_skill = SkillName.CONTINUE.value
                executed_stage = controller.stage.value

            history, past_actions = _history(observations, requested_actions, predictor.history_length)
            try:
                predicted = predictor.predict_step(history, past_actions, action)
                if not np.isfinite(predicted).all():
                    predicted = None
                    prediction_failures += 1
            except Exception:
                predicted = None
                prediction_failures += 1
            transition, requested, applied = executor.step(environment, action, state_index + 1)
            next_observation, reward, terminated, truncated, info = transition
            next_state = FetchState.from_observation(next_observation, dt)
            next_features = feature_vector(next_state)
            if predicted is not None:
                prediction_errors.append(
                    {
                        "cube_cm": float(np.linalg.norm(predicted[3:6] - next_features[3:6]) * 100.0),
                        "gripper_cm": float(np.linalg.norm(predicted[0:3] - next_features[0:3]) * 100.0),
                        "contact": _object_finger_contact(simulator, object_id, finger_ids),
                    }
                )
            requested_actions.append(np.asarray(requested, dtype=np.float32))
            observations.append(next_features)
            native_success = bool((info or {}).get("is_success", native_success))
            trace.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "root_scene_id": scenario.root_scene_id,
                    "seed": scenario.seed,
                    "policy": policy,
                    "condition": scenario.condition,
                    "initial_goal_lift_m": initial_goal_lift_m,
                    "state_index": state_index + 1,
                    "time_seconds": (state_index + 1) * dt,
                    "gripper_x_m": float(next_features[0]), "gripper_y_m": float(next_features[1]), "gripper_z_m": float(next_features[2]),
                    "cube_x_m": float(next_features[3]), "cube_y_m": float(next_features[4]), "cube_z_m": float(next_features[5]),
                    "controller_stage": controller.stage.value,
                    "executed_skill": executed_skill,
                    "executed_stage": executed_stage,
                    "risk_score": "" if score is None else score,
                    "warning_active": int(warning_active),
                    "disturbance_active": int(executor.active_at(state_index + 1)),
                    "requested_action": json.dumps(np.asarray(requested).tolist(), separators=(",", ":")),
                    "applied_action": json.dumps(np.asarray(applied).tolist(), separators=(",", ":")),
                    "reward": float(reward),
                    "decision": "" if decision is None else json.dumps(decision, allow_nan=False),
                }
            )
            controller.observe(next_state)
            if active_skill is not None:
                active_skill.observe(next_state)
            state = next_state
            if terminated or truncated:
                break

        hold_steps = int(protocol["environment"]["study_hold_steps"])
        tail = observations[-(hold_steps + 1) :]
        in_goal_steps = sum(int(np.linalg.norm(row[3:6] - row[28:31]) < threshold_m) for row in tail[1:])
        study_success = bool(
            controller.has_lifted
            and len(tail) == hold_steps + 1
            and all(np.linalg.norm(row[3:6] - row[28:31]) < threshold_m for row in tail[1:])
        )
        censored = bool(terminated and len(observations) - 1 < int(environment_config.max_episode_steps) and not study_success)
        model_errors = {}
        for label, predicate in (
            ("all", lambda row: True),
            ("contact", lambda row: bool(row["contact"])),
            ("free_motion", lambda row: not bool(row["contact"])),
        ):
            values = [row for row in prediction_errors if predicate(row)]
            model_errors[label] = {
                "transition_count": len(values),
                "cube_position_error_cm_mean": None if not values else float(np.mean([row["cube_cm"] for row in values])),
                "gripper_position_error_cm_mean": None if not values else float(np.mean([row["gripper_cm"] for row in values])),
                "contact_definition": "evaluator-only MuJoCo object0-to-finger contact",
            }
        result = {
            "scenario_id": scenario.scenario_id,
            "root_scene_id": scenario.root_scene_id,
            "seed": scenario.seed,
            "cohort": scenario.cohort,
            "condition": scenario.condition,
            "initial_goal_lift_m": initial_goal_lift_m,
            "policy": policy,
            "study_success": study_success,
            "native_is_success": native_success,
            "verified_lift": bool(controller.has_lifted),
            "steps": len(observations) - 1,
            "deadline_steps": int(environment_config.max_episode_steps),
            "control_period_s": dt,
            "goal_threshold_m": threshold_m,
            "final_goal_distance_m": float(np.linalg.norm(observations[-1][3:6] - observations[-1][28:31])),
            "final_in_goal_hold_steps": in_goal_steps,
            "intervention_count": interventions,
            "warning_active_state_count": warning_state_count,
            "planner_decision_count": planner_decisions,
            "fallback_count": fallback_count,
            "prediction_failures": prediction_failures,
            "technical_failure": False,
            "censored": censored,
            "model_errors": model_errors,
            "risk_model_inference_ms": risk_times,
            "planner_latency_ms": planner_times,
            "decision_latency_ms": decision_times,
            "status": "completed",
        }
        return result, trace
    finally:
        environment.close()


def _ratio(numerator: int, denominator: int) -> dict[str, Any]:
    return {"numerator": int(numerator), "denominator": int(denominator), "rate": None if denominator == 0 else numerator / denominator}


def _root_bootstrap(pairs: Sequence[tuple[str, float]], seed: int, replicates: int) -> dict[str, Any]:
    groups: dict[str, list[float]] = {}
    for root_id, delta in pairs:
        groups.setdefault(root_id, []).append(float(delta))
    if not groups:
        return {"root_count": 0, "paired_unit_count": 0, "estimate_percentage_points": None, "ci95_percentage_points": [None, None]}
    values = np.asarray([np.mean(groups[root_id]) for root_id in sorted(groups)], dtype=np.float64)
    sampled = np.random.default_rng(seed).choice(values, size=(replicates, len(values)), replace=True).mean(axis=1)
    low, high = np.percentile(sampled, [2.5, 97.5])
    return {
        "root_count": len(values),
        "paired_unit_count": len(pairs),
        "estimate_percentage_points": float(values.mean() * 100.0),
        "ci95_percentage_points": [float(low * 100.0), float(high * 100.0)],
    }


def _summarize(rows: Sequence[Mapping[str, Any]], protocol: Mapping[str, Any]) -> dict[str, Any]:
    by_condition: dict[str, Any] = {}
    for condition in sorted({str(row["condition"]) for row in rows}):
        by_condition[condition] = {}
        for policy in POLICIES:
            assigned = [row for row in rows if row["condition"] == condition and row["policy"] == policy]
            complete = [row for row in assigned if row["status"] == "completed" and not row["technical_failure"]]
            success_count = sum(bool(row["study_success"]) for row in complete)
            by_condition[condition][policy] = {
                "n_assigned": len(assigned), "n_completed": len(complete), "n_success": success_count,
                "success_rate_all_assigned": _ratio(success_count, len(assigned)),
                "success_rate_completed": _ratio(success_count, len(complete)),
                "technical_failures": sum(bool(row["technical_failure"]) for row in assigned),
                "censored": sum(bool(row.get("censored")) for row in assigned),
                "interventions_total": sum(int(row.get("intervention_count", 0)) for row in complete),
                "interventions_per_completed_episode": None if not complete else sum(int(row.get("intervention_count", 0)) for row in complete) / len(complete),
                "episodes_with_intervention": sum(int(int(row.get("intervention_count", 0)) > 0) for row in complete),
                "intervention_rate": _ratio(
                    sum(int(int(row.get("intervention_count", 0)) > 0) for row in complete), len(complete)
                ),
                "model_prediction_failures": sum(int(row.get("prediction_failures", 0)) for row in complete),
            }
    pairs: dict[tuple[str, str, str], dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        key = (str(row["root_scene_id"]), str(row["condition"]), str(row["scenario_id"]))
        pairs.setdefault(key, {})[str(row["policy"])] = row
    disturbed: list[tuple[str, float]] = []
    clean: list[tuple[str, float]] = []
    rescue: dict[str, Any] = {}
    harm: dict[str, Any] = {}
    for (root_id, condition, _), matched in pairs.items():
        if "B" not in matched or "D" not in matched:
            continue
        difference = int(bool(matched["D"]["study_success"])) - int(bool(matched["B"]["study_success"]))
        if condition in DISTURBED_CONDITIONS:
            disturbed.append((root_id, float(difference)))
        elif condition in {"clean", "heldout_clean"}:
            clean.append((root_id, float(difference)))
    seed = int(protocol["protocol"]["bootstrap_seed"])
    reps = int(protocol["protocol"]["bootstrap_replicates"])
    for policy in ("B", "C", "D", "E"):
        where_a_failed: list[Mapping[str, Any]] = []
        where_a_succeeded: list[Mapping[str, Any]] = []
        for (_, condition, _), matched in pairs.items():
            if (
                condition not in DISTURBED_CONDITIONS
                or "A" not in matched
                or policy not in matched
                or matched["A"].get("technical_failure")
                or matched[policy].get("technical_failure")
            ):
                continue
            (where_a_succeeded if matched["A"]["study_success"] else where_a_failed).append(matched[policy])
        rescue[policy] = _ratio(sum(bool(row["study_success"]) for row in where_a_failed), len(where_a_failed))
        harm[policy] = _ratio(sum(not bool(row["study_success"]) for row in where_a_succeeded), len(where_a_succeeded))
    return {
        "by_condition_and_policy": by_condition,
        "primary_disturbed_D_minus_B": _root_bootstrap(disturbed, seed, reps),
        "clean_D_minus_B": _root_bootstrap(clean, seed + 1, reps),
        "rescue_rate_where_A_failed": rescue,
        "harm_rate_where_A_succeeded": harm,
    }


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    return None if not values else float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise BenchmarkError(f"Refusing to write an empty CSV: {path}.")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, allow_nan=False, separators=(",", ":"))
                if isinstance(value, (dict, list, tuple)) else value
                for key, value in row.items()
            })


def _read_episode_csv(path: Path) -> list[dict[str, Any]]:
    required = {
        "root_scene_id", "scenario_id", "condition", "policy", "study_success", "status",
        "technical_failure", "censored", "intervention_count", "prediction_failures",
        "risk_model_inference_ms", "planner_latency_ms",
    }
    with Path(path).open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise BenchmarkError("Episode CSV is missing fields required to regenerate the benchmark report.")
        rows: list[dict[str, Any]] = []
        for line_number, row in enumerate(reader, start=2):
            try:
                for field in ("study_success", "technical_failure", "censored"):
                    value = row[field]
                    row[field] = None if value == "" else value.lower() == "true"
                for field in ("intervention_count", "prediction_failures"):
                    row[field] = 0 if row[field] == "" else int(row[field])
                for field in ("risk_model_inference_ms", "planner_latency_ms"):
                    row[field] = [] if row[field] == "" else json.loads(row[field])
                rows.append(row)
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                raise BenchmarkError(f"Malformed episode CSV row {line_number}: {error}") from error
    if not rows:
        raise BenchmarkError("Episode CSV contains no assigned policy episodes.")
    return rows


def recompute_benchmark_summary(episode_csv: Path, protocol_path: Path) -> dict[str, Any]:
    raw_path = Path(episode_csv).resolve()
    protocol = _read_toml(Path(protocol_path))
    rows = _read_episode_csv(raw_path)
    return {
        "schema_id": "rewind-phase09-recomputed-summary-v1",
        "raw_episode_csv": str(raw_path),
        "raw_episode_csv_sha256": _sha256(raw_path),
        "assigned_rows": len(rows),
        "unique_root_scenes": len({str(row["root_scene_id"]) for row in rows}),
        "analysis": _summarize(rows, protocol),
    }


def _write_success_svg(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    conditions = sorted({str(row["condition"]) for row in rows})
    colors = {"A": "#555555", "B": "#2c7fb8", "C": "#41ab5d", "D": "#d7301f", "E": "#756bb1"}
    left, top, chart_width, chart_height = 100, 90, 800, 320
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="500" viewBox="0 0 960 500">', '<rect width="100%" height="100%" fill="white"/>', '<text x="480" y="38" text-anchor="middle" font-family="sans-serif" font-size="20">REWIND Phase 09 — study success by matched condition</text>']
    for tick in range(0, 101, 20):
        y = top + chart_height * (1 - tick / 100)
        svg.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_width}" y2="{y:.1f}" stroke="#ddd"/>')
        svg.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{tick}%</text>')
    group_width = chart_width / max(len(conditions), 1)
    bar_width = min(23.0, group_width / 8)
    for condition_index, condition in enumerate(conditions):
        for policy_index, policy in enumerate(POLICIES):
            assigned = [row for row in rows if row["condition"] == condition and row["policy"] == policy]
            if not assigned:
                continue
            rate = sum(bool(row.get("study_success")) for row in assigned) / len(assigned)
            x = left + condition_index * group_width + group_width * 0.12 + policy_index * (bar_width + 5)
            h = chart_height * rate
            svg.append(f'<rect x="{x:.1f}" y="{top + chart_height - h:.1f}" width="{bar_width:.1f}" height="{h:.1f}" fill="{colors[policy]}"/>')
            svg.append(f'<text x="{x + bar_width / 2:.1f}" y="{top + chart_height + 18}" text-anchor="middle" font-family="sans-serif" font-size="11">{policy}</text>')
        svg.append(f'<text x="{left + group_width * (condition_index + 0.5):.1f}" y="{top + chart_height + 44}" text-anchor="middle" font-family="sans-serif" font-size="11">{html.escape(condition)}</text>')
    svg.append('</svg>')
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def _write_failure_gallery(path: Path, rows: Sequence[Mapping[str, Any]], traces: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    disturbed = [row for row in rows if row.get("condition") in DISTURBED_CONDITIONS and row.get("policy") == "A" and row.get("status") == "completed"]
    selected = next((row for row in disturbed if not row.get("study_success")), disturbed[0] if disturbed else None)
    if selected is None:
        path.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="700" height="100"><text x="20" y="50">No disturbed baseline trace was recorded.</text></svg>\n', encoding="utf-8")
        return {"available": False, "reason": "no completed disturbed baseline episode"}
    scenario_id = str(selected["scenario_id"])
    paired = {policy: list(traces.get(f"{scenario_id}|{policy}", [])) for policy in ("A", "B", "D")}
    base = paired["A"]
    if not base:
        raise BenchmarkError("Failure gallery selected an episode without a saved trace.")
    z_values = [float(row["cube_z_m"]) for values in paired.values() for row in values]
    low, high = min(z_values), max(z_values)
    if high - low < 1e-6:
        high = low + 1.0
    left, top, width, height = 80, 95, 760, 300
    colors = {"A": "#555555", "B": "#2c7fb8", "D": "#d7301f"}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="470" viewBox="0 0 900 470">', '<rect width="100%" height="100%" fill="white"/>']
    svg.append(f'<text x="450" y="35" text-anchor="middle" font-family="sans-serif" font-size="18">Observed cube height — {html.escape(str(selected["condition"]))}, seed {int(selected["seed"])}</text>')
    svg.append(f'<text x="{left}" y="65" font-family="sans-serif" font-size="12">A success: {bool(selected["study_success"])}; failure selected first when present</text>')
    for policy, values in paired.items():
        if len(values) < 2:
            continue
        points = []
        end_time = max(float(values[-1]["time_seconds"]), 1e-6)
        for row in values:
            x = left + width * float(row["time_seconds"]) / end_time
            y = top + height * (1 - (float(row["cube_z_m"]) - low) / (high - low))
            points.append(f"{x:.1f},{y:.1f}")
        svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[policy]}" stroke-width="2"/>')
        svg.append(f'<text x="{left + width - 25}" y="{top + 18 * (1 + (0 if policy == "A" else 1 if policy == "B" else 2))}" fill="{colors[policy]}" font-family="sans-serif" font-size="12">{policy}</text>')
    svg.append('</svg>')
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")
    return {
        "available": True,
        "selected_scenario_id": scenario_id,
        "selected_seed": int(selected["seed"]),
        "selected_baseline_study_success": bool(selected["study_success"]),
        "selection_rule": "first completed disturbed A failure; otherwise first completed disturbed A case",
        "paired_traces": [policy for policy, values in paired.items() if values],
    }


def _versions() -> dict[str, str]:
    names = ("gymnasium", "gymnasium-robotics", "mujoco", "numpy", "torch")
    return {name: importlib.metadata.version(name) for name in names}


def run_benchmark(
    *,
    project_root: Path,
    environment_config: Any,
    controller_config: ControllerConfig,
    output_directory: Path,
    profile: str,
    protocol_path: Path,
    confirm_frozen: bool = False,
    dynamics_checkpoint_path: Path | None = None,
    risk_checkpoint_path: Path | None = None,
    dataset_directory: Path | None = None,
) -> tuple[dict[str, Any], list[str]]:
    root = Path(project_root).resolve()
    lock_info = verify_frozen_inputs(root, protocol_path, allow_missing_research_assets=profile == "smoke")
    protocol = _read_toml(protocol_path)
    if protocol.get("protocol", {}).get("id") != lock_info["protocol_id"]:
        raise BenchmarkError("Frozen protocol TOML and checksum lock disagree.")
    if profile == "frozen-test" and any(value is not None for value in (dynamics_checkpoint_path, risk_checkpoint_path, dataset_directory)):
        raise BenchmarkError("Frozen test forbids checkpoint and dataset overrides.")
    if profile == "frozen-test" and not confirm_frozen:
        raise BenchmarkError("Frozen test requires explicit confirmation after protocol freeze.")
    if profile == "smoke" and confirm_frozen:
        raise BenchmarkError("Explicit frozen-test confirmation is invalid for the smoke profile.")
    versions = _versions()
    for name, expected in protocol.get("versions", {}).items():
        if versions.get(name) != expected:
            raise BenchmarkError(f"Frozen simulator dependency mismatch for {name}: expected {expected}, got {versions.get(name)}.")
    environment = protocol["environment"]
    if environment_config.id != environment["task_id"] or int(environment_config.max_episode_steps) != int(environment["max_episode_steps"]):
        raise BenchmarkError("Runtime environment identity/deadline differs from the frozen protocol.")
    pinned_environment = load_config(_root_path(root, environment["config"]))
    pinned_controller = load_controller_config(_root_path(root, environment["controller_config"]))
    if environment_config.to_dict() != pinned_environment.to_dict() or controller_config.to_dict() != pinned_controller.to_dict():
        raise BenchmarkError("Runtime environment/controller settings differ from the frozen config files.")
    if environment["controller_version"] != CONTROLLER_VERSION:
        raise BenchmarkError("Scripted controller implementation version differs from the frozen protocol.")
    dataset = Path(dataset_directory).resolve() if dataset_directory is not None else _root_path(root, protocol["models"]["dataset"])
    split = json.loads((dataset / "splits.json").read_text(encoding="utf-8"))
    if not verify_split_manifest(split) or split.get("checksum_sha256") != protocol["models"]["split_checksum_sha256"]:
        raise BenchmarkError("Dataset split manifest does not match the frozen model split.")
    dynamics_path = Path(dynamics_checkpoint_path).resolve() if dynamics_checkpoint_path else _root_path(root, protocol["models"]["dynamics_checkpoint"])
    risk_path = Path(risk_checkpoint_path).resolve() if risk_checkpoint_path else _root_path(root, protocol["models"]["risk_checkpoint"])
    if profile == "frozen-test":
        for checkpoint_path, key in ((dynamics_path, "dynamics_checkpoint_sha256"), (risk_path, "risk_checkpoint_sha256")):
            if not checkpoint_path.is_file() or _sha256(checkpoint_path) != protocol["models"][key]:
                raise BenchmarkError(f"Frozen model checkpoint missing or checksum mismatch: {checkpoint_path}.")
        if (
            _training_run_id(dynamics_path) != protocol["models"]["dynamics_training_run"]
            or _training_run_id(risk_path) != protocol["models"]["risk_training_run"]
        ):
            raise BenchmarkError("Frozen checkpoint paths do not match the protocol's recorded training run IDs.")
    predictor, dynamics_checkpoint = load_predictor(dynamics_path)
    risk_checkpoint, risk_networks = load_risk_predictor(risk_path)
    split_checksum = protocol["models"]["split_checksum_sha256"]
    if dynamics_checkpoint.get("frozen_split_checksum_sha256") != split_checksum or risk_checkpoint.get("frozen_split_checksum_sha256") != split_checksum:
        raise BenchmarkError("Checkpoint split IDs differ from the frozen Phase 09 split.")
    if predictor.model_type != protocol["models"]["dynamics_model"] or protocol["warning"]["model"] not in risk_networks:
        raise BenchmarkError("Loaded model architecture differs from the frozen protocol.")
    if not math.isclose(predictor.control_period_s, float(environment["expected_control_period_s"]), abs_tol=1e-9):
        raise BenchmarkError("Dynamics checkpoint control period differs from the frozen protocol.")
    planner_path = _root_path(root, protocol["planner"]["config"])
    with planner_path.open("rb") as file:
        planner_document = tomllib.load(file)
    planner_config = {**planner_document.get("planning", {}), **planner_document.get("cost", {})}
    planner_fields = (
        "short_horizon_steps", "selection_horizon_steps", "replan_interval_steps", "skill_commitment_steps",
        "maximum_interventions", "cooldown_steps", "maximum_input_z", "support_weight", "goal_weight",
        "effort_weight", "switching_weight", "uncertainty_weight",
    )
    settings = PlannerSettings(**{key: protocol["planner"][key] for key in planner_fields})
    if any(planner_config.get(key) != value for key, value in asdict(settings).items()):
        raise BenchmarkError("Planner configuration drifted from frozen Phase 09 settings.")
    scenarios = _load_scenarios(root, protocol, profile)
    output = Path(output_directory).resolve()
    output.mkdir(parents=True, exist_ok=True)
    warmup = _warmup_models(
        project_root=root,
        environment_config=environment_config,
        controller_config=controller_config,
        predictor=predictor,
        risk_checkpoint=risk_checkpoint,
        risk_networks=risk_networks,
        risk_model=str(protocol["warning"]["model"]),
        planner_settings=settings,
    )
    test_lock = _consume_frozen_test_lock(root, output, lock_info) if profile == "frozen-test" else None
    wall_started = time.perf_counter()
    cpu_started = time.process_time()
    rows: list[dict[str, Any]] = []
    trace_by_episode: dict[str, list[dict[str, Any]]] = {}
    for scenario_index, scenario in enumerate(scenarios, start=1):
        for policy in POLICIES:
            try:
                row, trace = _run_episode(
                    scenario=scenario, policy=policy, environment_config=environment_config,
                    controller_config=controller_config, protocol=protocol, predictor=predictor,
                    risk_checkpoint=risk_checkpoint, risk_networks=risk_networks, planner_settings=settings,
                )
                trace_by_episode[f"{scenario.scenario_id}|{policy}"] = trace
            except Exception as error:
                row = {
                    "scenario_id": scenario.scenario_id, "root_scene_id": scenario.root_scene_id,
                    "seed": scenario.seed, "cohort": scenario.cohort, "condition": scenario.condition,
                    "policy": policy, "study_success": None, "native_is_success": None, "verified_lift": None,
                    "steps": 0, "deadline_steps": int(environment_config.max_episode_steps),
                    "intervention_count": 0, "warning_active_state_count": 0, "planner_decision_count": 0,
                    "fallback_count": 0, "prediction_failures": 0, "technical_failure": True,
                    "technical_failure_reason": f"{type(error).__name__}: {error}", "censored": False,
                    "model_errors": {}, "risk_model_inference_ms": [], "planner_latency_ms": [],
                    "decision_latency_ms": [],
                    "status": "technical_failure",
                }
            rows.append(row)
        print(f"Benchmarked paired scenario {scenario_index}/{len(scenarios)}: {scenario.scenario_id}")

    summary = _summarize(rows, protocol)
    episode_path = output / "benchmark-episodes.csv"
    trace_path = output / "benchmark-traces.csv"
    _write_csv(episode_path, rows)
    recomputed = recompute_benchmark_summary(episode_path, protocol_path)
    if recomputed["analysis"] != summary or recomputed["assigned_rows"] != len(rows):
        raise BenchmarkError("Report headline values differ from an independent pass over benchmark-episodes.csv.")
    _write_csv(trace_path, [trace for traces in trace_by_episode.values() for trace in traces])
    _write_success_svg(output / "benchmark-success.svg", rows)
    gallery = _write_failure_gallery(output / "failure-gallery.svg", rows, trace_by_episode)
    replay_id = gallery.get("selected_scenario_id")
    replay = {
        "schema_id": "rewind-phase09-example-replay-v1",
        "evidence_class": "development_smoke" if profile == "smoke" else "frozen_test_pilot",
        "selected_by": gallery.get("selection_rule"),
        "scene_id": replay_id,
        "policy_traces": {policy: trace_by_episode.get(f"{replay_id}|{policy}", []) for policy in POLICIES},
        "units": {"position": "metres", "time": "seconds", "control_period_s": predictor.control_period_s},
    }
    replay_path = output / "example-replay.json"
    replay_path.write_text(json.dumps(replay, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    model_error_summary: dict[str, Any] = {}
    for condition in sorted({str(row["condition"]) for row in rows}):
        selected = [row for row in rows if row["condition"] == condition and row["status"] == "completed"]
        model_error_summary[condition] = {}
        for kind in ("all", "contact", "free_motion"):
            groups = [row.get("model_errors", {}).get(kind, {}) for row in selected]
            cube = [float(group["cube_position_error_cm_mean"]) for group in groups if group.get("cube_position_error_cm_mean") is not None]
            gripper = [float(group["gripper_position_error_cm_mean"]) for group in groups if group.get("gripper_position_error_cm_mean") is not None]
            model_error_summary[condition][kind] = {
                "episode_count_with_error": len(cube),
                "cube_position_error_cm_mean": None if not cube else float(np.mean(cube)),
                "gripper_position_error_cm_mean": None if not gripper else float(np.mean(gripper)),
                "aggregation": "mean of per-episode one-step error means",
            }
    goal_distribution: dict[str, Any] = {}
    for condition in sorted({str(row["condition"]) for row in rows}):
        by_root: dict[str, float] = {}
        for row in rows:
            if row["condition"] == condition and row.get("initial_goal_lift_m") is not None:
                by_root.setdefault(str(row["root_scene_id"]), float(row["initial_goal_lift_m"]))
        values = np.asarray(list(by_root.values()), dtype=np.float64)
        goal_distribution[condition] = {
            "root_count": len(values),
            "goal_lift_m_mean": None if not len(values) else float(values.mean()),
            "goal_lift_m_median": None if not len(values) else float(np.median(values)),
            "goal_lift_m_min": None if not len(values) else float(values.min()),
            "goal_lift_m_max": None if not len(values) else float(values.max()),
            "roots_with_at_least_0_10m_goal_lift": int(np.count_nonzero(values >= 0.10)),
            "root_ids_used_once_for_distribution": sorted(by_root),
        }
    all_planner = {policy: [float(value) for row in rows if row["policy"] == policy for value in row.get("planner_latency_ms", [])] for policy in POLICIES}
    all_risk = {policy: [float(value) for row in rows if row["policy"] == policy for value in row.get("risk_model_inference_ms", [])] for policy in POLICIES}
    all_decision = {policy: [float(value) for row in rows if row["policy"] == policy for value in row.get("decision_latency_ms", [])] for policy in POLICIES}
    report = {
        "schema_id": "rewind-phase09-benchmark-report-v1",
        "status": "PARTIAL" if profile == "frozen-test" else "SMOKE",
        "profile": profile,
        "protocol_id": protocol["protocol"]["id"],
        "protocol_frozen_date": protocol["protocol"]["frozen_date"],
        "validation_status": "official validation/calibration cohort uncollected; existing model/threshold choices are internal-train-root selected",
        "n_scenarios": len(scenarios),
        "n_assigned_policy_episodes": len(rows),
        "n_technical_failures": sum(bool(row["technical_failure"]) for row in rows),
        "n_censored": sum(bool(row.get("censored")) for row in rows),
        "control_period_s_measured": predictor.control_period_s,
        "simulator_versions": versions,
        "python_version": platform.python_version(),
        "environment_config": environment_config.to_dict(),
        "controller_config": controller_config.to_dict(),
        "dataset_split_checksum_sha256": split["checksum_sha256"],
        "dynamics_model": {
            "type": predictor.model_type,
            "training_run": _training_run_id(dynamics_path),
            "checkpoint_path": str(dynamics_path.relative_to(root)) if root in dynamics_path.parents else "smoke-override",
            "checkpoint_sha256": _sha256(dynamics_path),
        },
        "risk_model": {
            "type": protocol["warning"]["model"], "training_run": _training_run_id(risk_path),
            "checkpoint_path": str(risk_path.relative_to(root)) if root in risk_path.parents else "smoke-override",
            "checkpoint_sha256": _sha256(risk_path), "threshold": float(protocol["warning"]["threshold"]),
            "calibrated": bool(protocol["warning"]["calibrated"]),
        },
        "planner_settings": asdict(settings),
        "primary_outcome_definition": "intention-to-treat study_success over all assigned familiar and held-out disturbed pairs; technical failures are separate and count as no attained success; D minus B in percentage points",
        "analysis": summary,
        "dynamics_one_step_errors": model_error_summary,
        "initial_goal_distribution_by_condition": goal_distribution,
        "latency": {
            "control_period_ms": predictor.control_period_s * 1000.0,
            "planner_median_ms_by_policy": {policy: _percentile(all_planner[policy], 50) for policy in POLICIES},
            "planner_p95_ms_by_policy": {policy: _percentile(all_planner[policy], 95) for policy in POLICIES},
            "risk_inference_median_ms_by_policy": {policy: _percentile(all_risk[policy], 50) for policy in POLICIES},
            "risk_inference_p95_ms_by_policy": {policy: _percentile(all_risk[policy], 95) for policy in POLICIES},
            "action_decision_median_ms_by_policy": {policy: _percentile(all_decision[policy], 50) for policy in POLICIES},
            "action_decision_p95_ms_by_policy": {policy: _percentile(all_decision[policy], 95) for policy in POLICIES},
            "warmup": warmup,
            "interpretation": "planner and warning inference reported separately; exceeding the control period is not real-time capable",
        },
        "runtime": {
            "episode_wall_seconds": time.perf_counter() - wall_started,
            "episode_cpu_seconds": time.process_time() - cpu_started,
            "runtime_scope": "all assigned policy episodes plus report/artifact generation; excludes environment/model loading and development warm-up",
        },
        "bootstrap": {
            "unit": "root scene with matched policies and related condition siblings together",
            "seed": int(protocol["protocol"]["bootstrap_seed"]),
            "replicates": int(protocol["protocol"]["bootstrap_replicates"]),
            "training_seed_variation_measured": False,
        },
        "provenance": {
            **lock_info,
            "frozen_test_single_use_marker": test_lock,
            "dynamics_checkpoint_sha256": _sha256(dynamics_path),
            "risk_checkpoint_sha256": _sha256(risk_path),
            "dynamics_training_run": _training_run_id(dynamics_path),
            "risk_training_run": _training_run_id(risk_path),
            "dataset_split_checksum_sha256": split["checksum_sha256"],
            "raw_episode_rows": episode_path.name,
            "raw_step_traces": trace_path.name,
        },
        "failure_gallery": gallery,
        "assigned_scenarios": [
            {**asdict(scenario), "event": None if scenario.event is None else scenario.event.to_dict()}
            for scenario in scenarios
        ],
    }
    report_path = output / "benchmark-report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    artifacts = [
        str(path.relative_to(root)) if root in path.parents else str(path)
        for path in (report_path, episode_path, trace_path, output / "benchmark-success.svg", output / "failure-gallery.svg", replay_path)
    ]
    return report, artifacts