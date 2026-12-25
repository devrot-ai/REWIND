import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from rewind.config import EnvironmentConfig
from rewind.control_config import ControllerConfig
from rewind.controller import CONTROLLER_VERSION, ScriptedFetchController, is_study_success
from rewind.environment import make_environment
from rewind.state import FetchState


@dataclass(frozen=True)
class SeedRecord:
    seed: int
    goal_lift_m: float

    def to_dict(self) -> dict[str, int | float]:
        return {"seed": self.seed, "goal_lift_m": self.goal_lift_m}


@dataclass(frozen=True)
class SeedSelection:
    start_seed: int
    attempted: int
    accepted: tuple[SeedRecord, ...]
    rejected: tuple[SeedRecord, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "start_seed": self.start_seed,
            "attempted": self.attempted,
            "accepted": [record.to_dict() for record in self.accepted],
            "rejected": [record.to_dict() for record in self.rejected],
        }


@dataclass(frozen=True)
class BaselineRun:
    summary: dict[str, object]
    episode_rows: list[dict[str, object]]
    trace_rows: list[dict[str, object]]
    seed_selection: dict[str, object]
    artifact_paths: tuple[Path, ...]


def select_airborne_seeds(
    environment: gym.Env,
    start_seed: int,
    episodes: int,
    minimum_goal_lift_m: float,
    maximum_attempts: int,
    control_period_s: float,
) -> SeedSelection:
    if isinstance(start_seed, bool) or not isinstance(start_seed, int) or start_seed < 0:
        raise ValueError("Seed selection start must be a non-negative integer.")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes <= 0:
        raise ValueError("episodes must be a positive integer.")
    if maximum_attempts < episodes:
        raise ValueError("maximum_attempts must be at least episodes.")
    if start_seed + maximum_attempts > 2**32:
        raise ValueError("Seed selection range exceeds Gymnasium's supported seed range.")

    accepted: list[SeedRecord] = []
    rejected: list[SeedRecord] = []
    for candidate_offset in range(maximum_attempts):
        candidate_seed = start_seed + candidate_offset
        observation, _ = environment.reset(seed=candidate_seed)
        state = FetchState.from_observation(observation, control_period_s)
        goal_lift_m = float(state.desired_goal[2] - state.object_position[2])
        record = SeedRecord(seed=candidate_seed, goal_lift_m=round(goal_lift_m, 9))
        if goal_lift_m >= minimum_goal_lift_m:
            accepted.append(record)
            if len(accepted) == episodes:
                return SeedSelection(
                    start_seed=start_seed,
                    attempted=candidate_offset + 1,
                    accepted=tuple(accepted),
                    rejected=tuple(rejected),
                )
        else:
            rejected.append(record)

    raise RuntimeError(
        f"Only {len(accepted)} of {episodes} airborne-goal seeds were accepted in "
        f"{maximum_attempts} attempts starting at {start_seed}."
    )


def _verify_frozen_seed_list(
    filename: str,
    selection: SeedSelection,
    episodes: int,
    minimum_goal_lift_m: float,
) -> None:
    seed_list_path = Path(__file__).resolve().parents[2] / "configs" / filename
    if not seed_list_path.is_file():
        return
    document = json.loads(seed_list_path.read_text(encoding="utf-8"))
    if document.get("start_seed") != selection.start_seed:
        return
    if document.get("minimum_goal_lift_m") != minimum_goal_lift_m:
        raise RuntimeError(f"Frozen seed protocol in {seed_list_path} uses a different airborne threshold.")
    frozen_episodes = document.get("episodes")
    frozen_accepted = document.get("accepted_seed_ids")
    frozen_rejected = document.get("rejected_seed_ids")
    if (
        isinstance(frozen_episodes, bool)
        or not isinstance(frozen_episodes, int)
        or not isinstance(frozen_accepted, list)
        or not isinstance(frozen_rejected, list)
        or episodes > frozen_episodes
    ):
        raise RuntimeError(f"Frozen seed protocol in {seed_list_path} is malformed or too short.")
    actual_accepted = [record.seed for record in selection.accepted]
    if actual_accepted != frozen_accepted[:episodes]:
        raise RuntimeError(f"Selected development/evaluation seeds no longer match {seed_list_path}.")
    if episodes == frozen_episodes:
        actual_rejected = [record.seed for record in selection.rejected]
        if actual_rejected != frozen_rejected:
            raise RuntimeError(f"Rejected candidate seeds no longer match {seed_list_path}.")


def _trailing_true(values: list[bool]) -> int:
    count = 0
    for value in reversed(values):
        if not value:
            break
        count += 1
    return count


def _run_episode(
    environment: gym.Env,
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    seed_record: SeedRecord,
    episode_index: int,
    control_period_s: float,
    goal_threshold_m: float,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    observation, _ = environment.reset(seed=seed_record.seed)
    state = FetchState.from_observation(observation, control_period_s)
    controller = ScriptedFetchController(
        config=controller_config,
        initial_state=state,
        action_space=environment.action_space,
        goal_threshold_m=goal_threshold_m,
    )

    goal_in_threshold: list[bool] = []
    trace_rows: list[dict[str, object]] = []
    native_success_any = False
    native_success_final = False
    terminated = False
    truncated = False
    final_goal_distance_m = float(np.linalg.norm(state.object_position - state.desired_goal))

    for step_index in range(1, environment_config.max_episode_steps + 1):
        action = controller.act(state)
        if action.shape != environment.action_space.shape or not np.isfinite(action).all():
            raise RuntimeError("Scripted controller returned a malformed or non-finite action.")
        if np.any(action < environment.action_space.low) or np.any(action > environment.action_space.high):
            raise RuntimeError("Scripted controller action exceeded the environment's actual action bounds.")

        action_stage = controller.stage.value
        next_observation, _, terminated, truncated, info = environment.step(action)
        next_state = FetchState.from_observation(next_observation, control_period_s)
        controller.observe(next_state)

        final_goal_distance_m = float(np.linalg.norm(next_state.object_position - next_state.desired_goal))
        in_goal_threshold = final_goal_distance_m < goal_threshold_m
        goal_in_threshold.append(in_goal_threshold)
        native_success_final = bool(info.get("is_success", False))
        native_success_any = native_success_any or native_success_final
        trace_rows.append(
            {
                "episode_index": episode_index,
                "seed": seed_record.seed,
                "step": step_index,
                "stage": action_stage,
                "gripper_x_m": round(float(next_state.gripper_position[0]), 6),
                "gripper_y_m": round(float(next_state.gripper_position[1]), 6),
                "gripper_z_m": round(float(next_state.gripper_position[2]), 6),
                "object_x_m": round(float(next_state.object_position[0]), 6),
                "object_y_m": round(float(next_state.object_position[1]), 6),
                "object_z_m": round(float(next_state.object_position[2]), 6),
                "goal_distance_m": round(final_goal_distance_m, 6),
                "goal_in_threshold": in_goal_threshold,
                "has_lifted": controller.has_lifted,
                "native_is_success": native_success_final,
                "action_x": round(float(action[0]), 6),
                "action_y": round(float(action[1]), 6),
                "action_z": round(float(action[2]), 6),
                "action_gripper": round(float(action[3]), 6),
                "failure_stage": controller.failure_stage or "",
                "failure_reason": controller.failure_reason or "",
            }
        )
        state = next_state
        if terminated or truncated:
            break

    if not terminated and not truncated:
        raise RuntimeError("Fetch episode exceeded max_episode_steps without termination or truncation.")

    final_hold_steps = _trailing_true(goal_in_threshold)
    study_success = is_study_success(
        controller.has_lifted,
        goal_in_threshold,
        controller_config.study_hold_steps,
    )
    failure_stage = controller.failure_stage
    failure_reason = controller.failure_reason
    if not study_success and failure_reason is None:
        failure_stage = controller.stage.value
        failure_reason = "final_hold_condition_not_met: required consecutive in-threshold final steps were absent"

    episode_row: dict[str, object] = {
        "episode_index": episode_index,
        "seed": seed_record.seed,
        "goal_lift_m": seed_record.goal_lift_m,
        "steps": len(goal_in_threshold),
        "terminated": terminated,
        "truncated": truncated,
        "has_lifted": controller.has_lifted,
        "native_is_success_any": native_success_any,
        "native_is_success_final": native_success_final,
        "study_success": study_success,
        "final_hold_consecutive_steps": final_hold_steps,
        "final_goal_distance_m": round(final_goal_distance_m, 6),
        "final_stage": controller.stage.value,
        "failure_stage": failure_stage or "",
        "failure_reason": failure_reason or "",
        "controller_version": CONTROLLER_VERSION,
    }
    return episode_row, trace_rows


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def run_baseline(
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    episodes: int,
    seed: int,
    run_directory: Path,
) -> BaselineRun:
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes <= 0:
        raise ValueError("episodes must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if not run_directory.is_dir():
        raise ValueError(f"Run artifact directory does not exist: {run_directory}")

    environment = make_environment(environment_config)
    try:
        control_period_s = float(environment.unwrapped.dt)
        goal_threshold_m = float(environment.unwrapped.distance_threshold)
        development_seeds = select_airborne_seeds(
            environment,
            start_seed=seed,
            episodes=episodes,
            minimum_goal_lift_m=controller_config.minimum_airborne_goal_lift_m,
            maximum_attempts=controller_config.maximum_seed_attempts,
            control_period_s=control_period_s,
        )
        evaluation_seeds = select_airborne_seeds(
            environment,
            start_seed=controller_config.evaluation_seed_start,
            episodes=episodes,
            minimum_goal_lift_m=controller_config.minimum_airborne_goal_lift_m,
            maximum_attempts=controller_config.maximum_seed_attempts,
            control_period_s=control_period_s,
        )
        _verify_frozen_seed_list(
            "development_seeds.json",
            development_seeds,
            episodes,
            controller_config.minimum_airborne_goal_lift_m,
        )
        _verify_frozen_seed_list(
            "evaluation_seeds.json",
            evaluation_seeds,
            episodes,
            controller_config.minimum_airborne_goal_lift_m,
        )
        development_seed_ids = {record.seed for record in development_seeds.accepted}
        evaluation_seed_ids = {record.seed for record in evaluation_seeds.accepted}
        if development_seed_ids.intersection(evaluation_seed_ids):
            raise RuntimeError("Development and untouched evaluation seed lists overlap.")

        episode_rows: list[dict[str, object]] = []
        trace_rows: list[dict[str, object]] = []
        for episode_index, seed_record in enumerate(development_seeds.accepted, start=1):
            episode_row, episode_trace = _run_episode(
                environment=environment,
                environment_config=environment_config,
                controller_config=controller_config,
                seed_record=seed_record,
                episode_index=episode_index,
                control_period_s=control_period_s,
                goal_threshold_m=goal_threshold_m,
            )
            episode_rows.append(episode_row)
            trace_rows.extend(episode_trace)

        success_count = sum(bool(row["study_success"]) for row in episode_rows)
        summary: dict[str, object] = {
            "environment_id": environment_config.id,
            "subset": "custom airborne-goal subset; unmodified Fetch goal sampler",
            "minimum_goal_lift_m": controller_config.minimum_airborne_goal_lift_m,
            "goal_threshold_m": goal_threshold_m,
            "control_period_s": control_period_s,
            "study_rule": {
                "required_lift_m": controller_config.minimum_lift_m,
                "final_consecutive_in_threshold_steps": controller_config.study_hold_steps,
                "native_is_success_reported_separately": True,
            },
            "controller_version": CONTROLLER_VERSION,
            "controller_config": controller_config.to_dict(),
            "development_episodes": episodes,
            "development_study_successes": success_count,
            "development_study_success_rate": success_count / episodes,
            "development_seed_ids": sorted(development_seed_ids),
            "evaluation_seed_ids_not_run": sorted(evaluation_seed_ids),
            "evaluation_controller_runs": 0,
        }

        seed_selection = {
            "subset_name": "custom_airborne_goal_subset",
            "minimum_goal_lift_m": controller_config.minimum_airborne_goal_lift_m,
            "goal_sampler_modified": False,
            "development": development_seeds.to_dict(),
            "evaluation": {
                **evaluation_seeds.to_dict(),
                "controller_evaluated": False,
                "reserved_for_sealed_evaluation": True,
            },
        }
    finally:
        environment.close()

    episode_columns = (
        "episode_index",
        "seed",
        "goal_lift_m",
        "steps",
        "terminated",
        "truncated",
        "has_lifted",
        "native_is_success_any",
        "native_is_success_final",
        "study_success",
        "final_hold_consecutive_steps",
        "final_goal_distance_m",
        "final_stage",
        "failure_stage",
        "failure_reason",
        "controller_version",
    )
    trace_columns = (
        "episode_index",
        "seed",
        "step",
        "stage",
        "gripper_x_m",
        "gripper_y_m",
        "gripper_z_m",
        "object_x_m",
        "object_y_m",
        "object_z_m",
        "goal_distance_m",
        "goal_in_threshold",
        "has_lifted",
        "native_is_success",
        "action_x",
        "action_y",
        "action_z",
        "action_gripper",
        "failure_stage",
        "failure_reason",
    )
    episode_path = run_directory / "baseline-episodes.csv"
    trace_path = run_directory / "baseline-trace.csv"
    seed_path = run_directory / "seed-selection.json"
    _write_csv(episode_path, episode_columns, episode_rows)
    _write_csv(trace_path, trace_columns, trace_rows)
    seed_path.write_text(json.dumps(seed_selection, indent=2) + "\n", encoding="utf-8")

    return BaselineRun(
        summary=summary,
        episode_rows=episode_rows,
        trace_rows=trace_rows,
        seed_selection=seed_selection,
        artifact_paths=(episode_path, trace_path, seed_path),
    )


def stage_transition_trace(run: BaselineRun, episode_index: int) -> list[dict[str, Any]]:
    rows = [row for row in run.trace_rows if row["episode_index"] == episode_index]
    transition_rows: list[dict[str, Any]] = []
    previous_stage: object | None = None
    for row in rows:
        if row["stage"] != previous_stage:
            transition_rows.append(row)
            previous_stage = row["stage"]
    if rows:
        transition_rows.append(rows[-1])
    return transition_rows