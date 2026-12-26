from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time
import tomllib
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np

from rewind.config import EnvironmentConfig
from rewind.control_config import ControllerConfig
from rewind.controller import ScriptedFetchController
from rewind.dynamics import DynamicsPredictor, load_predictor
from rewind.environment import assert_finite_observation, make_environment
from rewind.episode_store import read_jsonl, verify_split_manifest
from rewind.planner import (
    PlannerDecision,
    PlannerSettings,
    eligible_skills,
    fetch_state_from_features,
    planner_settings_document,
    rank_counterfactual_actions,
)
from rewind.planner_evaluator import evaluate_privileged_candidates
from rewind.recovery import ReactiveRecoveryPolicy, RecoverySkill, SkillName
from rewind.risk import (
    DEFAULT_RISK_CONFIG,
    evaluate_risk,
    load_risk_predictor,
    load_risk_settings,
    predict_risk_step,
)
from rewind.simulator import SimulatorAdapter, SimulatorSnapshot
from rewind.state import FetchState

DEFAULT_DATASET = Path("artifacts/datasets/phase04-pilot-final-20261226")
DEFAULT_PLANNER_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "planner.toml"


class PlanDemoError(RuntimeError):
    """Raised when the exploratory counterfactual demo cannot honor its data or state boundary."""


class _WarningAlarm:
    def __init__(self, threshold: float, dwell_steps: int, release_ratio: float, cooldown_steps: int) -> None:
        if not math.isfinite(threshold) or not 0 <= threshold <= 1.1:
            raise PlanDemoError("Risk validation did not yield a finite alarm threshold in [0, 1.1].")
        self.threshold = threshold
        self.release_threshold = threshold * release_ratio
        self.dwell_steps = dwell_steps
        self.cooldown_steps = cooldown_steps
        self.active = False
        self.high_steps = 0
        self.last_alert_step = -cooldown_steps

    def update(self, score: float, step: int) -> bool:
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise PlanDemoError("Risk model returned a non-finite forecast score.")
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


def load_planner_settings(path: Path = DEFAULT_PLANNER_CONFIG) -> tuple[PlannerSettings, dict[str, int]]:
    try:
        document = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        settings = PlannerSettings(**{**document["planning"], **document["cost"]})
        evaluation = {
            "privileged_commitment_steps": int(document["evaluation"]["privileged_commitment_steps"]),
            "latency_warmup_calls": int(document["evaluation"]["latency_warmup_calls"]),
            "latency_measurement_calls": int(document["evaluation"]["latency_measurement_calls"]),
        }
        if min(evaluation.values()) <= 0:
            raise ValueError("Evaluation counts and commitments must be positive.")
        return settings, evaluation
    except (OSError, KeyError, TypeError, ValueError, tomllib.TOMLDecodeError) as error:
        raise PlanDemoError(f"Invalid planner configuration at {path}: {error}") from error


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PlanDemoError(f"Cannot load JSON metadata {path}: {error}") from error
    if not isinstance(value, dict):
        raise PlanDemoError(f"Expected a JSON object at {path}.")
    return value


def _load_episode_arrays(directory: Path, entry: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    trajectory_id = str(entry.get("trajectory_id", ""))
    episode_directory = directory / "episodes" / trajectory_id
    try:
        record = _read_json(episode_directory / "record.json")
        arrays_path = episode_directory / "arrays.npz"
        with np.load(arrays_path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
    except (OSError, ValueError, KeyError) as error:
        raise PlanDemoError(f"Cannot load training episode {trajectory_id}: {error}") from error
    expected_hash = entry.get("arrays_sha256")
    actual_hash = hashlib.sha256(arrays_path.read_bytes()).hexdigest()
    if expected_hash != actual_hash:
        raise PlanDemoError(f"Episode array checksum mismatch for {trajectory_id}.")
    observations = np.asarray(arrays.get("observations"), dtype=np.float32)
    actions = np.asarray(arrays.get("requested_actions"), dtype=np.float32)
    if (
        observations.ndim != 2
        or observations.shape[1] != 31
        or actions.shape != (observations.shape[0] - 1, 4)
        or not np.isfinite(observations).all()
        or not np.isfinite(actions).all()
    ):
        raise PlanDemoError(f"Episode {trajectory_id} violates the public observation/action alignment.")
    return record, arrays


def _features_from_state(state: FetchState) -> np.ndarray:
    return np.concatenate(
        (
            state.gripper_position,
            state.object_position,
            state.object_relative_position,
            state.gripper_finger_positions,
            state.object_rotation,
            state.object_relative_velocity_m_s,
            state.object_angular_velocity_rad_s,
            state.gripper_velocity_m_s,
            state.gripper_finger_velocity_m_s,
            state.achieved_goal,
            state.desired_goal,
        )
    ).astype(np.float32)


def _controller_for_snapshot(
    controller_config: ControllerConfig,
    state: FetchState,
    action_low: np.ndarray,
    action_high: np.ndarray,
    goal_threshold_m: float,
    snapshot: SimulatorSnapshot,
) -> ScriptedFetchController:
    controller = ScriptedFetchController(
        controller_config,
        state,
        SimpleNamespace(low=action_low, high=action_high),
        goal_threshold_m,
    )
    saved = snapshot.metadata.get("controller_state")
    if not isinstance(saved, dict):
        raise PlanDemoError("Selected reusable snapshot does not contain baseline controller memory.")
    controller.load_state_dict(saved)
    return controller


def _select_validation_snapshot(
    *,
    dataset_directory: Path,
    store: Mapping[str, Any],
    frozen_split: Mapping[str, Any],
    dynamics_checkpoint: Mapping[str, Any],
    risk_checkpoint: Mapping[str, Any],
    controller_config: ControllerConfig,
) -> tuple[dict[str, Any], dict[str, np.ndarray], int, Path, SimulatorSnapshot, tuple[SkillName, ...], list[str]]:
    dynamics_partition = dynamics_checkpoint.get("internal_root_partition")
    risk_partition = risk_checkpoint.get("risk_root_partition")
    if not isinstance(dynamics_partition, dict) or not isinstance(risk_partition, dict):
        raise PlanDemoError("Both learned checkpoints must bind root-disjoint internal validation partitions.")
    if dynamics_checkpoint.get("frozen_split_checksum_sha256") != frozen_split.get("checksum_sha256"):
        raise PlanDemoError("Dynamics checkpoint does not match the requested frozen Phase 04 split.")
    if risk_checkpoint.get("frozen_split_checksum_sha256") != frozen_split.get("checksum_sha256"):
        raise PlanDemoError("Risk checkpoint does not match the requested frozen Phase 04 split.")
    for partition, expected_checksum, label in (
        (
            dynamics_partition,
            dynamics_checkpoint.get("internal_root_partition_checksum_sha256")
            or dynamics_partition.get("checksum_sha256"),
            "dynamics",
        ),
        (
            risk_partition,
            risk_checkpoint.get("risk_root_partition_checksum_sha256"),
            "risk",
        ),
    ):
        if label == "dynamics":
            unsigned = {
                key: partition.get(key)
                for key in (
                    "schema_id",
                    "selection_rule",
                    "validation_fraction",
                    "training_root_scene_ids",
                    "validation_root_scene_ids",
                )
            }
            claimed_checksum = partition.get("checksum_sha256")
        else:
            unsigned = dict(partition)
            claimed_checksum = unsigned.pop("checksum_sha256", None)
        digest = hashlib.sha256(
            json.dumps(unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        if claimed_checksum != expected_checksum or digest != claimed_checksum:
            raise PlanDemoError(f"{label.capitalize()} internal root partition checksum verification failed.")
    dynamics_validation = set(dynamics_partition.get("validation_root_scene_ids", ()))
    risk_validation = set(risk_partition.get("validation_root_scene_ids", ()))
    common_roots = sorted(dynamics_validation & risk_validation)
    if not common_roots:
        raise PlanDemoError(
            "Dynamics/risk internal validation roots do not overlap; retrain with a shared root holdout before planner evaluation."
        )
    dynamics_fit = set(dynamics_partition.get("training_root_scene_ids", ()))
    risk_fit = set(risk_checkpoint.get("training_root_scene_ids", ()))
    risk_calibration = set(risk_checkpoint.get("calibration_root_scene_ids", ()))
    if set(common_roots) & (dynamics_fit | risk_fit | risk_calibration):
        raise PlanDemoError("Selected internal validation roots overlap model fitting or calibration roots.")
    split_lookup = {row["root_scene_id"]: row["split"] for row in frozen_split["roots"]}
    if any(split_lookup.get(root) != "train" for root in common_roots):
        raise PlanDemoError("Internal planner holdout must be drawn only from Phase 04 assigned training roots.")

    entries = read_jsonl(dataset_directory / "manifest.jsonl")
    clean_entries = {
        str(row.get("root_scene_id")): row
        for row in entries
        if row.get("branch_role") == "clean" and row.get("split") == "train" and row.get("root_scene_id") in common_roots
    }
    snapshot_entries = read_jsonl(dataset_directory / "snapshot_index.jsonl")
    snapshot_by_root_phase = {
        (str(row.get("root_scene_id")), str(row.get("phase"))): row
        for row in snapshot_entries
        if row.get("split") == "train"
    }
    action_bounds = store["action_bounds"]
    action_low = np.asarray(action_bounds["low"], dtype=np.float64)
    action_high = np.asarray(action_bounds["high"], dtype=np.float64)
    goal_threshold_m = float(store["study_thresholds"]["goal_distance_threshold_m"])
    for root in common_roots:
        entry = clean_entries.get(root)
        if entry is None:
            continue
        record, arrays = _load_episode_arrays(dataset_directory, entry)
        if record.get("root_scene_id") != root or record.get("branch_role") != "clean":
            raise PlanDemoError("Selected episode metadata does not match its training root and clean policy.")
        for phase in ("after_lift_04", "after_lift_08"):
            snapshot_entry = snapshot_by_root_phase.get((root, phase))
            if snapshot_entry is None:
                continue
            snapshot_path = (dataset_directory / str(snapshot_entry["path"])).resolve()
            if dataset_directory.resolve() not in snapshot_path.parents:
                raise PlanDemoError("Snapshot index contains a path outside the selected dataset.")
            if hashlib.sha256(snapshot_path.read_bytes()).hexdigest() != snapshot_entry.get("sha256"):
                raise PlanDemoError("Reusable snapshot checksum does not match the frozen snapshot index.")
            snapshot = SimulatorSnapshot.load(snapshot_path)
            state_index = int(snapshot_entry["state_index"])
            if state_index >= len(arrays["observations"]) or state_index != int(snapshot.metadata["step_counter"]):
                raise PlanDemoError("Snapshot state index does not align with the public episode trajectory.")
            state = fetch_state_from_features(arrays["observations"][state_index])
            controller = _controller_for_snapshot(
                controller_config,
                state,
                action_low,
                action_high,
                goal_threshold_m,
                snapshot,
            )
            candidates = eligible_skills(
                state,
                controller,
                int(store["max_episode_steps"]) - state_index,
                interventions_allowed=True,
            )
            if len(candidates) > 1:
                return record, arrays, state_index, snapshot_path, snapshot, candidates, common_roots
    raise PlanDemoError("No common internal validation root has a post-lift snapshot with eligible recovery alternatives.")


def _forecast_score(
    checkpoint: Mapping[str, Any],
    networks: Mapping[str, Any],
    model_type: str,
    observations: np.ndarray,
    actions: np.ndarray,
) -> float:
    return predict_risk_step(
        checkpoint,
        networks,
        model_type,
        observations,
        actions,
        state_index=len(observations) - 1,
    )


def _decision_payload(decision: PlannerDecision) -> dict[str, Any]:
    return {
        "chosen_skill_by_cost": decision.chosen_skill,
        "fallback_used": decision.fallback_used,
        "fallback_reason": decision.fallback_reason,
        "ranking_horizon_steps": decision.ranking_horizon_steps,
        "short_horizon_winner": decision.short_horizon_winner,
        "candidates": [asdict(candidate) for candidate in decision.candidates],
    }


def _study_success(observations: list[np.ndarray], has_lifted: bool, hold_steps: int, threshold_m: float) -> bool:
    hold_count = 0
    for observation in reversed(observations):
        if float(np.linalg.norm(observation[3:6] - observation[28:31])) >= threshold_m:
            break
        hold_count += 1
    return bool(has_lifted and hold_count >= hold_steps)


def run_plan_demo(
    *,
    dataset_directory: Path,
    dynamics_checkpoint_path: Path,
    risk_checkpoint_path: Path,
    split: str,
    dynamics_model_type: str,
    risk_model_type: str,
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    output_directory: Path,
    planner_config_path: Path = DEFAULT_PLANNER_CONFIG,
    risk_config_path: Path = DEFAULT_RISK_CONFIG,
) -> tuple[dict[str, Any], list[str]]:
    if split != "validation":
        raise PlanDemoError("Phase 07 exposes only --split validation; test and reserved evaluation roots stay sealed.")
    dataset_directory = Path(dataset_directory).resolve()
    output_directory = Path(output_directory).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    settings, evaluation = load_planner_settings(planner_config_path)
    risk_settings = load_risk_settings(risk_config_path)
    predictor, dynamics_checkpoint = load_predictor(dynamics_checkpoint_path)
    risk_checkpoint, risk_networks = load_risk_predictor(risk_checkpoint_path)
    if predictor.model_type not in {"mlp", "gru"}:
        raise PlanDemoError("Counterfactual action selection requires one trained MLP or GRU dynamics model.")
    if dynamics_model_type != predictor.model_type:
        raise PlanDemoError("Requested dynamics model type differs from the selected checkpoint.")
    if risk_model_type not in risk_networks:
        raise PlanDemoError("Requested risk model is absent from the Phase 06 checkpoint.")
    store = _read_json(dataset_directory / "store.json")
    frozen_split = _read_json(dataset_directory / "splits.json")
    if not verify_split_manifest(frozen_split):
        raise PlanDemoError("Phase 04 frozen split manifest checksum verification failed.")
    if store.get("development_demo_scenes_included") is not False or store.get("official_evaluation_seed_ids_loaded") is not False:
        raise PlanDemoError("Planner refuses a data store containing development demo or official evaluation scenes.")
    if predictor.control_period_s != float(store["control_period_s"]):
        raise PlanDemoError("Dynamics checkpoint and data store use different control periods.")

    risk_report_directory = output_directory / "risk-validation"
    risk_report_directory.mkdir(parents=True, exist_ok=True)
    risk_report = evaluate_risk(
        dataset_directory=dataset_directory,
        checkpoint_path=risk_checkpoint_path,
        split="validation",
        output_directory=risk_report_directory,
        settings=risk_settings,
    )
    threshold_selection = risk_report["models"][risk_model_type]["threshold_selection"]
    warning_threshold = float(threshold_selection["selected_threshold"])
    (risk_report_directory / "risk-metrics.json").write_text(
        json.dumps(risk_report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    record, arrays, decision_state_index, snapshot_path, snapshot, candidates, common_roots = _select_validation_snapshot(
        dataset_directory=dataset_directory,
        store=store,
        frozen_split=frozen_split,
        dynamics_checkpoint=dynamics_checkpoint,
        risk_checkpoint=risk_checkpoint,
        controller_config=controller_config,
    )
    root_scene_id = str(record["root_scene_id"])
    if root_scene_id not in common_roots:
        raise PlanDemoError("Selected decision root is not in the intersection of learned model holdouts.")
    history_start = max(0, decision_state_index - predictor.history_length + 1)
    initial_history = np.asarray(arrays["observations"][history_start : decision_state_index + 1], dtype=np.float32)
    initial_past_actions = np.asarray(arrays["requested_actions"][history_start:decision_state_index], dtype=np.float32)
    action_bounds = store["action_bounds"]
    action_low = np.asarray(action_bounds["low"], dtype=np.float64)
    action_high = np.asarray(action_bounds["high"], dtype=np.float64)
    goal_threshold_m = float(store["study_thresholds"]["goal_distance_threshold_m"])
    initial_state = fetch_state_from_features(initial_history[-1])
    offline_controller = _controller_for_snapshot(
        controller_config,
        initial_state,
        action_low,
        action_high,
        goal_threshold_m,
        snapshot,
    )
    action_space = SimpleNamespace(low=action_low, high=action_high)

    def make_decision(
        obs_history: np.ndarray,
        action_history: np.ndarray,
        controller: ScriptedFetchController,
        state: FetchState,
        remaining_steps: int,
        interventions_allowed: bool,
        active_skill: RecoverySkill | None = None,
        previous_skill: SkillName = SkillName.CONTINUE,
        include_warning_score: bool = True,
    ) -> tuple[float | None, PlannerDecision]:
        score = (
            _forecast_score(risk_checkpoint, risk_networks, risk_model_type, obs_history, action_history)
            if include_warning_score
            else None
        )
        decision = rank_counterfactual_actions(
            initial_observations=obs_history[-predictor.history_length :],
            previous_requested_actions=action_history[-max(0, len(obs_history[-predictor.history_length :]) - 1) :],
            controller=controller,
            action_space=action_space,
            predictor=predictor,
            remaining_steps=remaining_steps,
            previous_skill=previous_skill,
            active_skill=active_skill,
            candidate_names=None,
            interventions_allowed=interventions_allowed,
            settings=settings,
        )
        return score, decision

    timing_samples = []
    for _ in range(evaluation["latency_warmup_calls"]):
        make_decision(
            initial_history,
            initial_past_actions,
            offline_controller,
            initial_state,
            int(store["max_episode_steps"]) - decision_state_index,
            True,
        )
    for _ in range(evaluation["latency_measurement_calls"]):
        started = time.perf_counter()
        make_decision(
            initial_history,
            initial_past_actions,
            offline_controller,
            initial_state,
            int(store["max_episode_steps"]) - decision_state_index,
            True,
        )
        timing_samples.append((time.perf_counter() - started) * 1000.0)
    first_score, first_decision = make_decision(
        initial_history,
        initial_past_actions,
        offline_controller,
        initial_state,
        int(store["max_episode_steps"]) - decision_state_index,
        True,
    )
    latency_median_ms = float(np.median(timing_samples))
    latency_p95_ms = float(np.percentile(timing_samples, 95))
    control_period_s = float(store["control_period_s"])

    # Apply the Phase 06 dwell/release/cooldown protocol to the baseline-only advisory score.
    alarm = _WarningAlarm(
        warning_threshold,
        risk_settings.minimum_dwell_steps,
        risk_settings.release_threshold_ratio,
        risk_settings.cooldown_steps,
    )
    alarm_active = False
    all_prefix = np.asarray(arrays["observations"][: decision_state_index + 1], dtype=np.float32)
    for state_index in range(decision_state_index + 1):
        prefix_actions = np.asarray(arrays["requested_actions"][:state_index], dtype=np.float32)
        prior_score = _forecast_score(
            risk_checkpoint,
            risk_networks,
            risk_model_type,
            all_prefix[: state_index + 1],
            prefix_actions,
        )
        alarm_active = alarm.update(prior_score, state_index)
    initial_alarm_active = alarm_active

    initial_executed_skill = (
        first_decision.chosen_skill
        if alarm_active and not first_decision.fallback_used
        else SkillName.CONTINUE.value
    )
    initial_candidate_names = [candidate.skill for candidate in first_decision.candidates]
    if not initial_candidate_names:
        initial_candidate_names = [name.value for name in candidates]
    privileged_outcomes = evaluate_privileged_candidates(
        environment_config=environment_config,
        controller_config=controller_config,
        snapshot_path=snapshot_path,
        prefix_observations=np.asarray(arrays["observations"][: decision_state_index + 1], dtype=np.float32),
        candidate_skills=initial_candidate_names,
        commitment_steps=evaluation["privileged_commitment_steps"],
    )
    outcomes_by_skill = {outcome.skill: outcome for outcome in privileged_outcomes}
    best_utility = max(int(outcome.study_success) for outcome in privileged_outcomes)
    chosen_outcome = outcomes_by_skill.get(initial_executed_skill)
    chosen_utility = (
        int(chosen_outcome.study_success)
        if chosen_outcome is not None and not first_decision.fallback_used
        else None
    )
    candidate_upper_reference = {
        "best_study_success": bool(best_utility),
        "best_skills": [outcome.skill for outcome in privileged_outcomes if int(outcome.study_success) == best_utility],
        "is_deployable_policy_performance": False,
        "interpretation": "candidate-set best from this one shared snapshot only; privileged and not a policy estimate",
    }

    environment = make_environment(environment_config)
    adapter = SimulatorAdapter(environment, environment_config)
    observations = [row.copy() for row in arrays["observations"][: decision_state_index + 1]]
    requested_history = [row.copy() for row in arrays["requested_actions"][:decision_state_index]]
    trace_rows = []
    decision_rows = []
    intervention_count = 0
    last_intervention_step = -settings.cooldown_steps
    active_skill: RecoverySkill | None = None
    reactive_policy: ReactiveRecoveryPolicy | None = None
    previous_skill = SkillName.CONTINUE
    active_commitment_until = decision_state_index
    next_replan_state = decision_state_index
    planning_alarm_latched = initial_alarm_active
    current_state = initial_state
    current_index = decision_state_index
    try:
        restored = adapter.restore(snapshot, method="action_prefix_replay")
        restored_state = FetchState.from_observation(restored, float(adapter.simulator.dt))
        if not np.allclose(_features_from_state(restored_state), observations[-1], atol=1e-8, rtol=0.0):
            raise PlanDemoError("Restored simulator state does not align with the selected public observation boundary.")
        actual_controller = _controller_for_snapshot(
            controller_config,
            restored_state,
            action_low,
            action_high,
            float(adapter.simulator.distance_threshold),
            snapshot,
        )
        if first_decision.fallback_used:
            reactive_policy = ReactiveRecoveryPolicy(
                actual_controller,
                environment.action_space,
                current_state.object_relative_position,
            )
            initial_executed_skill = "REACTIVE_FALLBACK"
        elif initial_alarm_active and initial_executed_skill != SkillName.CONTINUE.value:
            selected_name = SkillName(initial_executed_skill)
            active_skill = RecoverySkill(
                selected_name,
                actual_controller,
                environment.action_space,
                current_state.object_relative_position,
                current_state,
            )
            intervention_count = 1
            last_intervention_step = current_index
            previous_skill = selected_name
            active_commitment_until = current_index + settings.skill_commitment_steps
        decision_rows.append(
            {
                "decision_index": 0,
                "root_scene_id": root_scene_id,
                "state_index": current_index,
                "remaining_steps": environment_config.max_episode_steps - current_index,
                "baseline_warning_forecast_score": first_score,
                "warning_score_valid_for_baseline_continuation": True,
                "warning_threshold": warning_threshold,
                "warning_active": bool(initial_alarm_active),
                "chosen_skill_by_cost": first_decision.chosen_skill,
                "executed_skill": initial_executed_skill,
                "fallback_used": first_decision.fallback_used,
                "fallback_reason": first_decision.fallback_reason,
                "intervention_count": intervention_count,
                "cooldown_remaining_steps": max(
                    0,
                    settings.cooldown_steps - (current_index - last_intervention_step),
                ),
                "decision_latency_ms": latency_median_ms,
                "parent_trajectory_id": record.get("trajectory_id"),
                "privileged_candidate_outcomes": [
                    {
                        **outcome.to_dict(),
                        "branch_id": f"{root_scene_id}:{decision_state_index}:{outcome.skill}",
                        "parent_trajectory_id": record.get("trajectory_id"),
                        "parent_state_index": decision_state_index,
                    }
                    for outcome in privileged_outcomes
                ],
                "candidate_set_best_outcome": candidate_upper_reference,
                "single_decision_regret_study_success": (
                    None if chosen_utility is None else best_utility - chosen_utility
                ),
                **_decision_payload(first_decision),
            }
        )
        next_replan_state = current_index + settings.replan_interval_steps
        while current_index < environment_config.max_episode_steps:
            remaining_steps = environment_config.max_episode_steps - current_index
            current_observations = np.asarray(observations, dtype=np.float32)
            current_actions = np.asarray(requested_history, dtype=np.float32).reshape((-1, 4))
            baseline_warning_valid = intervention_count == 0 and reactive_policy is None and active_skill is None
            if current_index == decision_state_index:
                current_score = first_score
                alarm_active = initial_alarm_active
            elif baseline_warning_valid:
                current_score = _forecast_score(
                    risk_checkpoint,
                    risk_networks,
                    risk_model_type,
                    current_observations,
                    current_actions,
                )
                alarm_active = alarm.update(current_score, current_index)
                planning_alarm_latched = alarm_active
            else:
                current_score = None
                alarm_active = planning_alarm_latched
            critical_skill_stage = active_skill is not None and not active_skill.done and active_skill.stage in {"close", "lift"}
            skill_commitment_active = (
                active_skill is not None
                and not active_skill.done
                and current_index < active_commitment_until
            )
            if current_index >= next_replan_state and not critical_skill_stage and not skill_commitment_active:
                can_intervene = (
                    intervention_count < settings.maximum_interventions
                    and current_index - last_intervention_step >= settings.cooldown_steps
                )
                started = time.perf_counter()
                _, decision = make_decision(
                    current_observations[-predictor.history_length :],
                    current_actions[-max(0, len(current_observations[-predictor.history_length :]) - 1) :],
                    actual_controller,
                    current_state,
                    remaining_steps,
                    can_intervene,
                    active_skill,
                    previous_skill,
                    include_warning_score=False,
                )
                decision_latency_ms = (time.perf_counter() - started) * 1000.0
                proposed_skill = decision.chosen_skill
                executed_skill = (
                    proposed_skill
                    if alarm_active and not decision.fallback_used
                    else SkillName.CONTINUE.value
                )
                if decision.fallback_used:
                    if reactive_policy is None:
                        reactive_policy = ReactiveRecoveryPolicy(
                            actual_controller,
                            environment.action_space,
                            current_state.object_relative_position,
                        )
                    active_skill = None
                    executed_skill = "REACTIVE_FALLBACK"
                    active_commitment_until = current_index
                elif reactive_policy is not None and not alarm_active:
                    executed_skill = "REACTIVE_FALLBACK"
                elif not alarm_active:
                    active_skill = None
                    reactive_policy = None
                    active_commitment_until = current_index
                else:
                    reactive_policy = None
                    selected_name = SkillName(executed_skill)
                    if selected_name is SkillName.CONTINUE:
                        active_skill = None
                        active_commitment_until = current_index
                    elif active_skill is None or active_skill.done or active_skill.name is not selected_name:
                        active_skill = RecoverySkill(
                            selected_name,
                            actual_controller,
                            environment.action_space,
                            current_state.object_relative_position,
                            current_state,
                        )
                        intervention_count += 1
                        last_intervention_step = current_index
                        active_commitment_until = current_index + settings.skill_commitment_steps
                previous_skill = (
                    active_skill.name if active_skill is not None and not active_skill.done else SkillName.CONTINUE
                )
                decision_rows.append(
                    {
                        "decision_index": len(decision_rows),
                        "root_scene_id": root_scene_id,
                        "state_index": current_index,
                        "remaining_steps": remaining_steps,
                        "baseline_warning_forecast_score": current_score,
                        "warning_score_valid_for_baseline_continuation": baseline_warning_valid,
                        "warning_threshold": warning_threshold,
                        "warning_active": bool(alarm_active),
                        "chosen_skill_by_cost": proposed_skill,
                        "executed_skill": executed_skill,
                        "fallback_used": decision.fallback_used,
                        "fallback_reason": decision.fallback_reason,
                        "intervention_count": intervention_count,
                        "cooldown_remaining_steps": max(
                            0,
                            settings.cooldown_steps - (current_index - last_intervention_step),
                        ),
                        "decision_latency_ms": decision_latency_ms,
                        **_decision_payload(decision),
                    }
                )
                next_replan_state = current_index + settings.replan_interval_steps

            control_step = current_index + 1
            if reactive_policy is not None:
                action, executed_label, stage = reactive_policy.act(
                    current_state,
                    remaining_steps,
                    control_step,
                )
            elif active_skill is not None and not active_skill.done:
                action = active_skill.act(current_state, remaining_steps)
                executed_label, stage = active_skill.name.value, active_skill.stage
            else:
                action = actual_controller.act(current_state)
                executed_label, stage = SkillName.CONTINUE.value, actual_controller.stage.value
            observation, reward, terminated, truncated, info = environment.step(action)
            assert_finite_observation(observation)
            current_state = FetchState.from_observation(observation, float(adapter.simulator.dt))
            if reactive_policy is not None:
                reactive_policy.observe(current_state)
            else:
                actual_controller.observe(current_state)
                if active_skill is not None:
                    active_skill.observe(current_state)
            public_features = _features_from_state(current_state)
            observations.append(public_features)
            requested_history.append(np.asarray(action, dtype=np.float32).copy())
            trace_rows.append(
                {
                    "control_step": control_step,
                    "requested_action": np.asarray(action, dtype=np.float32).tolist(),
                    "executed_skill": executed_label,
                    "controller_stage": stage,
                    "reward": float(reward),
                    "native_is_success": bool(info.get("is_success", False)),
                }
            )
            current_index += 1
            if active_skill is not None and active_skill.done:
                active_skill = None
                previous_skill = SkillName.CONTINUE
                active_commitment_until = current_index
            if terminated or truncated:
                break
        policy_success = _study_success(
            observations,
            bool(actual_controller.has_lifted),
            controller_config.study_hold_steps,
            float(adapter.simulator.distance_threshold),
        )
        policy_final_goal_distance = float(
            np.linalg.norm(observations[-1][3:6] - observations[-1][28:31])
        )
    finally:
        adapter.close()

    outcome_by_chosen = outcomes_by_skill.get(initial_executed_skill)
    planner_report = {
        "schema_id": "rewind-counterfactual-plan-v1",
        "status": "PARTIAL",
        "split_requested": split,
        "actual_validation_source": "intersection of root-disjoint internal holdouts from Phase 04 assigned train roots",
        "root_scene_id": root_scene_id,
        "decision_state_index": decision_state_index,
        "controller_snapshot_phase": "after_lift_04" if "after_lift_04" in snapshot_path.name else "after_lift_08",
        "internal_validation_root_count": len(common_roots),
        "selected_internal_root_count": 1,
        "dynamics_model_type": predictor.model_type,
        "dynamics_checkpoint": str(Path(dynamics_checkpoint_path).resolve()),
        "risk_model_type": risk_model_type,
        "risk_checkpoint": str(Path(risk_checkpoint_path).resolve()),
        "risk_forecast_score": first_score,
        "risk_forecast_score_calibrated": bool(risk_checkpoint["calibration"][risk_model_type]["fitted"]),
        "risk_threshold_selection_status": threshold_selection["status"],
        "risk_alarm_threshold": warning_threshold,
        "risk_score_is_recovery_success_probability": False,
        "planner_settings": planner_settings_document(settings),
        "initial_decision": {
            **_decision_payload(first_decision),
            "warning_active": initial_alarm_active,
            "executed_skill_after_warning_gate": initial_executed_skill,
            "cost_ranking_selected_action_outcome": None if outcome_by_chosen is None else outcome_by_chosen.to_dict(),
        },
        "privileged_candidate_outcomes": [outcome.to_dict() for outcome in privileged_outcomes],
        "candidate_set_best_outcome": candidate_upper_reference,
        "single_decision_regret_study_success": None if chosen_utility is None else best_utility - chosen_utility,
        "receding_horizon_policy_outcome": {
            "study_success": policy_success,
            "final_goal_distance_m": policy_final_goal_distance,
            "steps_executed": len(trace_rows),
            "interventions_started": intervention_count,
        },
        "decision_count": len(decision_rows),
        "timing": {
            "warmup_calls": evaluation["latency_warmup_calls"],
            "measured_calls": len(timing_samples),
            "planning_median_ms": latency_median_ms,
            "planning_p95_ms": latency_p95_ms,
            "one_control_period_ms": control_period_s * 1000.0,
            "p95_within_one_control_period": latency_p95_ms < control_period_s * 1000.0,
            "execution_mode": "offline" if latency_p95_ms >= control_period_s * 1000.0 else "planning-only-under-period",
            "end_to_end_real_time_claim": False,
            "simulation_speed_is_not_real_time_evidence": True,
        },
        "leakage_boundary": {
            "future_real_observations_to_ranking": False,
            "future_recorded_commands_to_ranking": False,
            "simulator_calls_in_learned_ranking": False,
            "simulator_branch_outcomes_to_planner": False,
            "disturbance_schedule_to_ranking": False,
            "privileged_evaluator_used_after_decision": True,
        },
        "official_validation_roots_loaded": False,
        "official_test_roots_loaded": False,
        "reserved_evaluation_seeds_loaded": False,
        "limitations": [
            "Only one decision snapshot was privileged-evaluated; all evidence is exploratory on training-root internal holdouts.",
            "The official validation/calibration trajectories are absent from this store, so no held-out generalization claim is supported.",
            "The Phase 06 warning output is an advisory baseline-continuation forecast score; it is not a recovery alternative outcome probability.",
            "The cost uncertainty term is a training-scaler novelty proxy, not a calibrated predictive interval.",
            "The candidate-set best is a one-decision privileged upper reference and not deployable policy performance.",
        ],
    }
    decision_path = output_directory / "decision-ledger.jsonl"
    decision_path.write_text(
        "".join(json.dumps(row, allow_nan=False, sort_keys=True) + "\n" for row in decision_rows),
        encoding="utf-8",
    )
    trace_path = output_directory / "planner-branch.jsonl"
    trace_path.write_text(
        "".join(json.dumps(row, allow_nan=False, sort_keys=True) + "\n" for row in trace_rows),
        encoding="utf-8",
    )
    outcome_path = output_directory / "planner-metrics.json"
    outcome_path.write_text(json.dumps(planner_report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    artifacts = [
        str(decision_path),
        str(trace_path),
        str(outcome_path),
        str(risk_report_directory / "risk-metrics.json"),
        str(risk_report_directory / "risk-reliability.svg"),
        str(risk_report_directory / "risk-traces.csv"),
    ]
    return planner_report, artifacts