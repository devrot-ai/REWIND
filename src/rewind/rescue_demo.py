from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from rewind.config import EnvironmentConfig
from rewind.control_config import ControllerConfig
from rewind.controller import CONTROLLER_VERSION, ScriptedFetchController, Stage, is_study_success
from rewind.disturbance import DisturbanceEvent, DisturbanceExecutor
from rewind.environment import make_environment
from rewind.recovery import ReactiveRecoveryPolicy
from rewind.simulator import SimulatorAdapter, SimulatorSnapshot, compare_observations
from rewind.state import FetchState

DEVELOPMENT_SEEDS_PATH = Path(__file__).resolve().parents[2] / "configs" / "development_seeds.json"
DEFAULT_FORCE_LEVELS_N = (0.5, 2.0, 5.0, 10.0, 20.0)
MAX_FORCE_N = 25.0
TRANSPORT_DELAY_STEPS = 1
LATE_OPEN_DELAY_STEPS = 4


@dataclass(frozen=True)
class RescueDemoRun:
    summary: dict[str, Any]
    artifact_paths: tuple[Path, ...]


@dataclass
class _ReferenceRun:
    seed: int
    adapter: SimulatorAdapter
    snapshot: SimulatorSnapshot | None
    boundary_state: FetchState | None
    trace_rows: list[dict[str, Any]]
    event_step: int
    first_transport_step: int
    control_period_s: float
    summary: dict[str, Any]


@dataclass
class _BranchRun:
    rows: list[dict[str, Any]]
    triggers: list[dict[str, Any]]
    handoffs: list[dict[str, Any]]
    summary: dict[str, Any]
    body_id: int | None


def _read_development_seeds(seed: int, maximum_search_seeds: int) -> list[int]:
    document = json.loads(DEVELOPMENT_SEEDS_PATH.read_text(encoding="utf-8"))
    if seed != document.get("start_seed"):
        raise ValueError(
            f"--seed must identify the frozen development split start ({document.get('start_seed')}); "
            "reserved evaluation seeds are not accepted."
        )
    seed_ids = document.get("accepted_seed_ids")
    if not isinstance(seed_ids, list) or not seed_ids or any(
        isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in seed_ids
    ):
        raise ValueError("Pinned development seed file has an invalid accepted_seed_ids list.")
    if isinstance(maximum_search_seeds, bool) or not isinstance(maximum_search_seeds, int):
        raise ValueError("maximum_search_seeds must be an integer.")
    if maximum_search_seeds <= 0 or maximum_search_seeds > len(seed_ids):
        raise ValueError(f"maximum_search_seeds must be between 1 and {len(seed_ids)}.")
    return seed_ids[:maximum_search_seeds]


def _new_controller(
    environment: Any,
    observation: Mapping[str, Any],
    control_period_s: float,
    goal_threshold_m: float,
    controller_config: ControllerConfig,
    controller_state: Mapping[str, Any] | None = None,
) -> ScriptedFetchController:
    controller = ScriptedFetchController(
        controller_config,
        FetchState.from_observation(observation, control_period_s),
        environment.action_space,
        goal_threshold_m,
    )
    if controller_state is not None:
        controller.load_state_dict(dict(controller_state))
    return controller


def _clean_reference(
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    seed: int,
    fixed_event_step: int | None,
) -> _ReferenceRun:
    environment = make_environment(environment_config)
    adapter = SimulatorAdapter(environment, environment_config)
    try:
        observation, _ = environment.reset(seed=seed)
        control_period_s = float(environment.unwrapped.dt)
        goal_threshold_m = float(environment.unwrapped.distance_threshold)
        state = FetchState.from_observation(observation, control_period_s)
        controller = _new_controller(
            environment, observation, control_period_s, goal_threshold_m, controller_config
        )
        actions: list[np.ndarray] = []
        rows: list[dict[str, Any]] = []
        goal_flags: list[bool] = []
        first_transport_step = 0
        event_step = fixed_event_step
        snapshot: SimulatorSnapshot | None = None
        boundary_state: FetchState | None = None
        native_success_any = False
        for control_step in range(1, environment_config.max_episode_steps + 1):
            requested = controller.act(state)
            stage = controller.stage.value
            observation, _, terminated, truncated, info = environment.step(requested)
            state = FetchState.from_observation(observation, control_period_s)
            controller.observe(state)
            goal_distance = float(np.linalg.norm(state.object_position - state.desired_goal))
            goal_flags.append(goal_distance < goal_threshold_m)
            native_success_any = native_success_any or bool(info.get("is_success", False))
            actions.append(requested.copy())
            rows.append(
                _trace_row(
                    seed,
                    "clean_reference",
                    control_step,
                    state,
                    stage,
                    requested,
                    requested,
                    goal_distance,
                    goal_threshold_m,
                    controller.has_lifted,
                    bool(info.get("is_success", False)),
                    environment_config.max_episode_steps - control_step,
                    False,
                    None,
                    "CONTINUE",
                    controller.stage.value,
                )
            )
            if first_transport_step == 0 and controller.has_lifted and controller.stage is Stage.TRANSPORT:
                first_transport_step = control_step
                if event_step is None:
                    event_step = first_transport_step + TRANSPORT_DELAY_STEPS
            if event_step is not None and control_step == event_step - 1:
                snapshot = adapter.capture(
                    seed=seed,
                    last_observation=observation,
                    controller=controller,
                    action_prefix=actions,
                    disturbance_schedule=[],
                )
                boundary_state = state
            if terminated or truncated:
                break

        if not rows or len(rows) != environment_config.max_episode_steps:
            raise RuntimeError("Clean reference did not reach the configured episode horizon.")
        if event_step is None or first_transport_step == 0:
            raise RuntimeError("Clean reference did not reach a verified transport stage for event timing.")
        final_hold = _trailing_true(goal_flags)
        summary = {
            "seed": seed,
            "steps": len(rows),
            "first_transport_step": first_transport_step,
            "clean_study_success": is_study_success(
                controller.has_lifted, goal_flags, controller_config.study_hold_steps
            ),
            "clean_native_is_success_any": native_success_any,
            "clean_final_hold_steps": final_hold,
            "clean_final_goal_distance_m": rows[-1]["goal_distance_m"],
        }
        if snapshot is None or boundary_state is None:
            raise RuntimeError(f"Clean reference did not capture pre-event state s[{event_step - 1}].")
        return _ReferenceRun(
            seed,
            adapter,
            snapshot,
            boundary_state,
            rows,
            event_step,
            first_transport_step,
            control_period_s,
            summary,
        )
    except Exception:
        adapter.close()
        raise


def _snapshot_with_event(snapshot: SimulatorSnapshot, event: DisturbanceEvent | None) -> SimulatorSnapshot:
    metadata = dict(snapshot.metadata)
    metadata["disturbance_schedule"] = [] if event is None else [event.to_dict()]
    arrays = dict(snapshot.arrays)
    if event is not None and event.kind == "action_delay":
        prefix = snapshot.arrays["action_prefix"]
        queue = np.zeros((event.delay_steps, *prefix.shape[1:]), dtype=np.float32)
        history = prefix[-event.delay_steps :]
        if history.shape[0]:
            queue[-history.shape[0] :] = history
        arrays["pending_actions"] = queue
    return SimulatorSnapshot(metadata=metadata, arrays=arrays)


def _trace_row(
    seed: int,
    branch: str,
    control_step: int,
    state: FetchState,
    controller_stage: str,
    requested: np.ndarray,
    executed: np.ndarray,
    goal_distance_m: float,
    goal_threshold_m: float,
    has_lifted: bool,
    native_success: bool,
    remaining_steps: int,
    event_active: bool,
    force_newtons: tuple[float, float, float] | None,
    skill_name: str,
    skill_stage: str,
) -> dict[str, Any]:
    force = force_newtons or (0.0, 0.0, 0.0)
    return {
        "seed": seed,
        "branch": branch,
        "state_index": control_step - 1,
        "control_step": control_step,
        "remaining_steps_before_action": remaining_steps + 1,
        "controller_stage": controller_stage,
        "skill": skill_name,
        "skill_stage": skill_stage,
        "gripper_x_m": float(state.gripper_position[0]),
        "gripper_y_m": float(state.gripper_position[1]),
        "gripper_z_m": float(state.gripper_position[2]),
        "object_x_m": float(state.object_position[0]),
        "object_y_m": float(state.object_position[1]),
        "object_z_m": float(state.object_position[2]),
        "gripper_object_distance_m": float(np.linalg.norm(state.object_relative_position)),
        "goal_distance_m": goal_distance_m,
        "goal_in_threshold": goal_distance_m < goal_threshold_m,
        "has_lifted": has_lifted,
        "native_is_success": native_success,
        "event_active": event_active,
        "force_x_n": force[0],
        "force_y_n": force[1],
        "force_z_n": force[2],
        **{f"requested_action_{index}": float(requested[index]) for index in range(4)},
        **{f"executed_action_{index}": float(executed[index]) for index in range(4)},
    }


def _run_branch(
    source: SimulatorAdapter,
    snapshot: SimulatorSnapshot,
    event: DisturbanceEvent | None,
    controller_config: ControllerConfig,
    branch_name: str,
    use_recovery: bool,
) -> _BranchRun:
    branch, observation = source.fork(snapshot, restore_method="action_prefix_replay")
    try:
        environment = branch.environment
        control_period_s = float(environment.unwrapped.dt)
        goal_threshold_m = float(environment.unwrapped.distance_threshold)
        controller = _new_controller(
            environment,
            observation,
            control_period_s,
            goal_threshold_m,
            controller_config,
            snapshot.metadata.get("controller_state"),
        )
        event_schedule = [] if event is None else [event]
        executor = DisturbanceExecutor(
            branch.simulator,
            environment.action_space,
            event_schedule,
            pending_actions=snapshot.arrays["pending_actions"],
        )
        boundary_state = FetchState.from_observation(observation, control_period_s)
        policy = (
            ReactiveRecoveryPolicy(
                controller,
                environment.action_space,
                boundary_state.object_relative_position,
            )
            if use_recovery
            else None
        )
        step_counter = int(snapshot.metadata["step_counter"])
        maximum_steps = int(snapshot.metadata["maximum_episode_steps"])
        goal_thresholds: list[bool] = []
        rows: list[dict[str, Any]] = []
        native_success_any = False
        terminated = truncated = False
        final_state = boundary_state
        for control_step in range(step_counter + 1, maximum_steps + 1):
            remaining_steps = maximum_steps - control_step + 1
            if policy is None:
                requested = controller.act(final_state)
                skill_name, skill_stage = "CONTINUE", controller.stage.value
            else:
                requested, skill_name, skill_stage = policy.act(final_state, remaining_steps, control_step)
            action_stage = controller.stage.value
            transition, requested, executed = executor.step(environment, requested, control_step)
            observation, _, terminated, truncated, info = transition
            final_state = FetchState.from_observation(observation, control_period_s)
            controller.observe(final_state)
            if policy is not None:
                policy.observe(final_state)
            goal_distance = float(np.linalg.norm(final_state.object_position - final_state.desired_goal))
            goal_thresholds.append(goal_distance < goal_threshold_m)
            native_success = bool(info.get("is_success", False))
            native_success_any = native_success_any or native_success
            force = event.force_newtons if event is not None and event.kind == "lateral_force" and executor.active_at(control_step) else None
            trace_row = _trace_row(
                int(snapshot.metadata["seed"]),
                branch_name,
                control_step,
                final_state,
                action_stage,
                requested,
                executed,
                goal_distance,
                goal_threshold_m,
                controller.has_lifted,
                native_success,
                remaining_steps - 1,
                executor.active_at(control_step),
                force,
                skill_name,
                skill_stage,
            )
            trace_row["delay_queue_after_step"] = json.dumps(executor.pending_actions.tolist())
            rows.append(trace_row)
            if terminated or truncated:
                break
        if not terminated and not truncated:
            raise RuntimeError("Disturbance branch did not terminate at the configured episode horizon.")
        final_hold_steps = _trailing_true(goal_thresholds)
        study_success = is_study_success(
            controller.has_lifted, goal_thresholds, controller_config.study_hold_steps
        )
        summary = {
            "seed": int(snapshot.metadata["seed"]),
            "branch": branch_name,
            "study_success": study_success,
            "final_hold_outcome": "PASS" if study_success else "FAIL",
            "steps": len(rows),
            "remaining_horizon_steps": maximum_steps - (step_counter + len(rows)),
            "has_lifted": controller.has_lifted,
            "native_is_success_any": native_success_any,
            "final_goal_distance_m": float(np.linalg.norm(final_state.object_position - final_state.desired_goal)),
            "final_gripper_object_distance_m": float(np.linalg.norm(final_state.object_relative_position)),
            "final_hold_consecutive_steps": final_hold_steps,
            "controller_final_stage": controller.stage.value,
            "failure_stage": controller.failure_stage,
            "failure_reason": controller.failure_reason,
            "branch_start_index": step_counter,
            "branch_start_remaining_steps": maximum_steps - step_counter,
            "delay_queue_after_episode": executor.pending_actions.tolist(),
            "discarded_delayed_actions": executor.discarded_delayed_actions,
        }
        return _BranchRun(
            rows,
            [] if policy is None else policy.triggers,
            [] if policy is None else policy.handoffs,
            summary,
            executor.body_id,
        )
    finally:
        branch.close()


def _trailing_true(values: list[bool]) -> int:
    count = 0
    for value in reversed(values):
        if not value:
            break
        count += 1
    return count


def _compare_clean_suffix(clean_rows: list[dict[str, Any]], branch_rows: list[dict[str, Any]]) -> float:
    clean_by_step = {int(row["control_step"]): row for row in clean_rows}
    maximum_error = 0.0
    for row in branch_rows:
        reference = clean_by_step[int(row["control_step"])]
        for field in (
            "gripper_x_m",
            "gripper_y_m",
            "gripper_z_m",
            "object_x_m",
            "object_y_m",
            "object_z_m",
            *(f"requested_action_{index}" for index in range(4)),
            *(f"executed_action_{index}" for index in range(4)),
        ):
            maximum_error = max(maximum_error, abs(float(row[field]) - float(reference[field])))
    return maximum_error


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty CSV artifact: {path.name}.")
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=tuple(rows[0]), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _make_event(
    family: str,
    event_step: int,
    duration_steps: int,
    force_n: float,
    delay_steps: int,
) -> DisturbanceEvent | None:
    if family == "lateral_force":
        if force_n <= 0:
            return None
        return DisturbanceEvent("lateral_force", event_step, duration_steps, (force_n, 0.0, 0.0))
    if family == "gripper_open":
        return DisturbanceEvent("gripper_open", event_step, duration_steps)
    if family == "action_delay":
        if duration_steps <= delay_steps:
            raise ValueError("action-delay duration must exceed delay_steps so at least one requested action emerges.")
        return DisturbanceEvent("action_delay", event_step, duration_steps, delay_steps=delay_steps)
    raise ValueError(f"Unsupported disturbance family: {family!r}.")


def run_rescue_demo(
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    seed: int,
    run_directory: Path,
    family: str = "lateral_force",
    force_levels_n: tuple[float, ...] = DEFAULT_FORCE_LEVELS_N,
    duration_steps: int = 3,
    delay_steps: int = 2,
    maximum_search_seeds: int = 20,
) -> RescueDemoRun:
    if not run_directory.is_dir():
        raise ValueError(f"Run artifact directory does not exist: {run_directory}")
    if family not in {"lateral_force", "gripper_open", "action_delay"}:
        raise ValueError("family must be lateral_force, gripper_open, or action_delay.")
    if isinstance(duration_steps, bool) or not isinstance(duration_steps, int) or duration_steps <= 0:
        raise ValueError("duration_steps must be a positive control-step count.")
    if isinstance(delay_steps, bool) or not isinstance(delay_steps, int) or delay_steps <= 0:
        raise ValueError("delay_steps must be a positive control-step count.")
    if family == "action_delay" and duration_steps <= delay_steps:
        raise ValueError("action-delay duration must exceed delay_steps.")
    levels = tuple(float(level) for level in force_levels_n)
    if family == "lateral_force":
        if not levels or any(not np.isfinite(level) or level <= 0 or level > MAX_FORCE_N for level in levels):
            raise ValueError(f"Force levels must be finite values in (0, {MAX_FORCE_N}] newtons.")
        if len(set(levels)) != len(levels):
            raise ValueError("Force levels must not contain duplicates.")
        levels = tuple(sorted(levels))
    elif not levels:
        levels = DEFAULT_FORCE_LEVELS_N

    candidate_seeds = _read_development_seeds(seed, maximum_search_seeds)
    reference_event_step: int | None = None
    sweep_rows: list[dict[str, Any]] = []
    rescue_pair: tuple[_ReferenceRun, DisturbanceEvent, _BranchRun, _BranchRun] | None = None
    failed_pair: tuple[_ReferenceRun, DisturbanceEvent, _BranchRun, _BranchRun] | None = None
    fallback_pair: tuple[_ReferenceRun, DisturbanceEvent, _BranchRun, _BranchRun] | None = None
    no_event_control: dict[str, Any] | None = None
    verified_force_body_id: int | None = None
    attempted: list[int] = []
    skipped: list[dict[str, Any]] = []

    for candidate_seed in candidate_seeds:
        reference = _clean_reference(
            environment_config,
            controller_config,
            candidate_seed,
            reference_event_step,
        )
        if reference_event_step is None:
            reference_event_step = reference.event_step
        if (
            reference.snapshot is None
            or reference.boundary_state is None
            or reference.event_step != reference_event_step
            or not reference.boundary_state.object_position[2] > 0.46
        ):
            skipped.append({"seed": candidate_seed, "reason": "not lifted at the frozen event boundary"})
            reference.adapter.close()
            continue
        attempted.append(candidate_seed)

        if no_event_control is None:
            clean_snapshot = _snapshot_with_event(reference.snapshot, None)
            no_event_baseline = _run_branch(
                reference.adapter,
                clean_snapshot,
                None,
                controller_config,
                "no_event_baseline",
                False,
            )
            no_event_recovery = _run_branch(
                reference.adapter,
                clean_snapshot,
                None,
                controller_config,
                "no_event_recovery",
                True,
            )
            clean_suffix_error = _compare_clean_suffix(reference.trace_rows, no_event_recovery.rows)
            no_event_control = {
                "seed": candidate_seed,
                "baseline_success": no_event_baseline.summary["study_success"],
                "recovery_success": no_event_recovery.summary["study_success"],
                "maximum_state_action_difference_from_clean": clean_suffix_error,
                "no_interference": clean_suffix_error == 0.0,
            }
            if not no_event_control["no_interference"]:
                raise RuntimeError("No-event recovery branch changed the clean reference suffix.")
            sweep_rows.append(
                {
                    "seed": candidate_seed,
                    "family": "no_event",
                    "strength_or_parameter": 0.0,
                    "units": "none",
                    "event_start_step_1_based": reference_event_step,
                    "event_duration_control_steps": 0,
                    "baseline_success": no_event_baseline.summary["study_success"],
                    "recovery_success": no_event_recovery.summary["study_success"],
                    "baseline_final_goal_distance_m": no_event_baseline.summary["final_goal_distance_m"],
                    "recovery_final_goal_distance_m": no_event_recovery.summary["final_goal_distance_m"],
                    "baseline_final_gripper_object_distance_m": no_event_baseline.summary[
                        "final_gripper_object_distance_m"
                    ],
                    "recovery_final_gripper_object_distance_m": no_event_recovery.summary[
                        "final_gripper_object_distance_m"
                    ],
                    "trigger_count": len(no_event_recovery.triggers),
                    "selected_skills": ";".join(trigger["selected_skill"] for trigger in no_event_recovery.triggers),
                    "regime": "mild",
                }
            )

        late_open_step = reference.first_transport_step + LATE_OPEN_DELAY_STEPS
        if family == "lateral_force":
            scenarios = [
                ("lateral_force", level, duration_steps, reference_event_step)
                for level in levels
            ]
            scenarios.extend(
                ("gripper_open", float(duration_steps), duration_steps, event_step)
                for event_step in (reference_event_step, late_open_step)
            )
        elif family == "gripper_open":
            scenarios = [
                ("gripper_open", float(duration_steps), duration_steps, event_step)
                for event_step in (reference_event_step, late_open_step)
            ]
        else:
            scenarios = [("action_delay", float(delay_steps), duration_steps, reference_event_step)]
        candidate_rescue = None
        candidate_failure = None
        for scenario_family, level, scenario_duration, scenario_event_step in scenarios:
            event = _make_event(
                scenario_family,
                scenario_event_step,
                scenario_duration,
                level if scenario_family == "lateral_force" else 0.0,
                delay_steps,
            )
            if event is None:
                raise RuntimeError("Disturbance sweep unexpectedly generated an empty event.")
            event_snapshot = _snapshot_with_event(reference.snapshot, event)
            baseline = _run_branch(
                reference.adapter,
                event_snapshot,
                event,
                controller_config,
                "disturbed_baseline",
                False,
            )
            recovery = _run_branch(
                reference.adapter,
                event_snapshot,
                event,
                controller_config,
                "disturbed_recovery",
                True,
            )
            if scenario_family == "lateral_force":
                verified_force_body_id = baseline.body_id
            category = (
                "mild"
                if baseline.summary["study_success"] and recovery.summary["study_success"]
                else "recoverable"
                if not baseline.summary["study_success"] and recovery.summary["study_success"]
                else "unrecoverable"
                if not baseline.summary["study_success"] and not recovery.summary["study_success"]
                else "recovery_harm"
            )
            sweep_rows.append(
                {
                    "seed": candidate_seed,
                    "family": scenario_family,
                    "strength_or_parameter": level,
                    "units": "N" if scenario_family == "lateral_force" else "control_steps",
                    "event_start_step_1_based": scenario_event_step,
                    "event_duration_control_steps": scenario_duration,
                    "baseline_success": baseline.summary["study_success"],
                    "recovery_success": recovery.summary["study_success"],
                    "baseline_final_goal_distance_m": baseline.summary["final_goal_distance_m"],
                    "recovery_final_goal_distance_m": recovery.summary["final_goal_distance_m"],
                    "baseline_final_gripper_object_distance_m": baseline.summary["final_gripper_object_distance_m"],
                    "recovery_final_gripper_object_distance_m": recovery.summary["final_gripper_object_distance_m"],
                    "trigger_count": len(recovery.triggers),
                    "selected_skills": ";".join(trigger["selected_skill"] for trigger in recovery.triggers),
                    "regime": category,
                }
            )
            pair = (reference, event, baseline, recovery)
            if fallback_pair is None:
                fallback_pair = pair
            if candidate_rescue is None and not baseline.summary["study_success"] and recovery.summary["study_success"]:
                candidate_rescue = pair
            if candidate_failure is None and not recovery.summary["study_success"] and recovery.triggers:
                candidate_failure = pair
        if rescue_pair is None and candidate_rescue is not None:
            rescue_pair = candidate_rescue
        if candidate_failure is not None:
            failed_pair = candidate_failure
        reference.adapter.close()
        if (
            rescue_pair is not None
            and failed_pair is not None
            and len(attempted) >= min(3, maximum_search_seeds)
        ):
            break

    if not attempted:
        raise RuntimeError("No pinned development seed reached the frozen post-lift branch boundary.")
    chosen_pair = rescue_pair or failed_pair or fallback_pair
    if chosen_pair is None:
        raise RuntimeError("No paired development disturbance was executed.")
    chosen_reference, chosen_event, chosen_baseline, chosen_recovery = chosen_pair

    if rescue_pair is not None:
        selected_rescue = rescue_pair
        rescue_summary = {
            "found": True,
            "seed": selected_rescue[0].seed,
            "family": selected_rescue[1].kind,
            "strength_or_parameter": (
                selected_rescue[1].force_newtons[0]
                if selected_rescue[1].kind == "lateral_force"
                else selected_rescue[1].duration_steps
                if selected_rescue[1].kind == "gripper_open"
                else selected_rescue[1].delay_steps
            ),
            "event_start_step_1_based": selected_rescue[1].start_step,
            "baseline_success": selected_rescue[2].summary["study_success"],
            "recovery_success": selected_rescue[3].summary["study_success"],
        }
    else:
        rescue_summary = {"found": False, "searched_development_seeds": attempted}
    if failed_pair is not None:
        failed_summary = {
            "found": True,
            "seed": failed_pair[0].seed,
            "family": failed_pair[1].kind,
            "strength_or_parameter": (
                failed_pair[1].force_newtons[0]
                if failed_pair[1].kind == "lateral_force"
                else failed_pair[1].duration_steps
                if failed_pair[1].kind == "gripper_open"
                else failed_pair[1].delay_steps
            ),
            "event_start_step_1_based": failed_pair[1].start_step,
            "baseline_success": failed_pair[2].summary["study_success"],
            "recovery_success": failed_pair[3].summary["study_success"],
            "trigger_count": len(failed_pair[3].triggers),
        }
    else:
        failed_summary = {
            "found": False,
            "reason": "No triggered recovery attempt failed in the bounded development search.",
        }

    # The complete clean trace for the chosen seed was retained before its source was closed.
    branch_index = int(chosen_baseline.summary["branch_start_index"])
    selected_event_step = reference_event_step if chosen_event is None else chosen_event.start_step
    event_document = {
        "family": "no_event" if chosen_event is None else chosen_event.kind,
        "event": None if chosen_event is None else chosen_event.to_dict(),
        "event_start_step_1_based": selected_event_step,
        "branch_state_index_zero_based": branch_index,
        "branch_snapshot_step_counter": branch_index,
        "duration_control_steps": 0 if chosen_event is None else chosen_event.duration_steps,
        "control_period_seconds": chosen_reference.control_period_s,
        "control_frequency_hz": 1.0 / chosen_reference.control_period_s,
        "force_units": "newtons; applied as xfrc_applied to one verified body during all MuJoCo substeps in each active control step",
        "action_delay_units": "control steps; queue contains requested normalized actions and is saved in snapshot pending_actions",
        "force_body_name": None if chosen_event is None or chosen_event.kind != "lateral_force" else chosen_event.object_body_name,
        "force_body_id": chosen_baseline.body_id if chosen_event is not None and chosen_event.kind == "lateral_force" else None,
        "force_target_verified_in_sweep": {
            "body_name": "object0" if verified_force_body_id is not None else None,
            "body_id": verified_force_body_id,
        },
        "failed_event": None if failed_pair is None else failed_pair[1].to_dict(),
        "failed_event_start_step_1_based": None if failed_pair is None else failed_pair[1].start_step,
        "failed_branch_state_index_zero_based": (
            None if failed_pair is None else int(failed_pair[2].summary["branch_start_index"])
        ),
    }
    sweep_path = run_directory / "rescue-sweep.csv"
    _write_csv(sweep_path, sweep_rows)
    clean_path = run_directory / "clean-reference.csv"
    _write_csv(clean_path, chosen_reference.trace_rows)
    baseline_path = run_directory / "disturbed-baseline.csv"
    _write_csv(baseline_path, chosen_baseline.rows)
    recovery_path = run_directory / "disturbed-recovery.csv"
    _write_csv(recovery_path, chosen_recovery.rows)
    failed_baseline_path: Path | None = None
    failed_recovery_path: Path | None = None
    if failed_pair is not None:
        failed_baseline_path = run_directory / "failed-baseline.csv"
        _write_csv(failed_baseline_path, failed_pair[2].rows)
        failed_recovery_path = run_directory / "failed-rescue.csv"
        _write_csv(failed_recovery_path, failed_pair[3].rows)
    trigger_path = run_directory / "recovery-triggers.json"
    trigger_path.write_text(
        json.dumps(
            {
                "rescue_case": chosen_recovery.triggers,
                "rescue_handoffs": chosen_recovery.handoffs,
                "failed_case": [] if failed_pair is None else failed_pair[3].triggers,
                "failed_handoffs": [] if failed_pair is None else failed_pair[3].handoffs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    schedule_path = run_directory / "event-schedule.json"
    schedule_path.write_text(json.dumps(event_document, indent=2) + "\n", encoding="utf-8")
    selection_path = run_directory / "seed-selection.json"
    selection_path.write_text(
        json.dumps(
            {
                "development_seed_start": seed,
                "pinned_development_candidates": candidate_seeds,
                "attempted_seeds": attempted,
                "skipped": skipped,
                "evaluation_seeds_run": 0,
                "evaluation_seed_file_read": False,
                "reference_transport_step": chosen_reference.first_transport_step,
                "primary_fixed_event_step": reference_event_step,
                "late_open_fixed_event_step": chosen_reference.first_transport_step + LATE_OPEN_DELAY_STEPS,
                "selected_event_step": selected_event_step,
                "branch_state_index_zero_based": branch_index,
                "rescue_case": rescue_summary,
                "failed_rescue_case": failed_summary,
                "no_event_control": no_event_control,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    summary = {
        "phase_status": "PASS" if rescue_summary["found"] and failed_summary["found"] else "PARTIAL",
        "controller_version": CONTROLLER_VERSION,
        "family": family,
        "families_evaluated": sorted({row["family"] for row in sweep_rows}),
        "seed_start": seed,
        "candidate_development_seeds": candidate_seeds,
        "attempted_seeds": attempted,
        "evaluation_seeds_run": 0,
        "evaluation_seed_file_read": False,
        "event_start_step_1_based": selected_event_step,
        "branch_state_index_zero_based": branch_index,
        "branch_remaining_steps": environment_config.max_episode_steps - branch_index,
        "event_duration_control_steps": duration_steps,
        "force_strengths_newtons": list(levels) if family == "lateral_force" else [],
        "reserved_generalization": "the action_delay family is reserved for later generalization tests; it is implemented and snapshot-tested but not outcome-tuned by this default force/open sweep; 25 N is the current force safety bound",
        "rescue_case": rescue_summary,
        "failed_rescue_case": failed_summary,
        "no_event_control": no_event_control,
        "clean_reference": chosen_reference.summary,
        "disturbed_baseline": chosen_baseline.summary,
        "disturbed_recovery": chosen_recovery.summary,
        "failed_rescue": (
            None
            if failed_pair is None
            else {
                "event": failed_pair[1].to_dict(),
                "event_start_step_1_based": failed_pair[1].start_step,
                "branch_state_index_zero_based": failed_pair[2].summary["branch_start_index"],
                "baseline": failed_pair[2].summary,
                "recovery": failed_pair[3].summary,
                "triggers": failed_pair[3].triggers,
            }
        ),
        "event_schedule": event_document,
        "sweep_regime_counts": {
            regime: sum(1 for row in sweep_rows if row["regime"] == regime)
            for regime in ("mild", "recoverable", "unrecoverable", "recovery_harm")
        },
        "searched_strength_rows": len(sweep_rows),
    }
    artifacts = (
        sweep_path,
        clean_path,
        baseline_path,
        recovery_path,
        trigger_path,
        schedule_path,
        selection_path,
    )
    if failed_baseline_path is not None and failed_recovery_path is not None:
        artifacts += (failed_baseline_path, failed_recovery_path)
    return RescueDemoRun(summary, artifacts)