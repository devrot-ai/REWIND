from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from rewind.config import EnvironmentConfig
from rewind.control_config import ControllerConfig
from rewind.controller import ScriptedFetchController
from rewind.environment import assert_finite_observation, make_environment
from rewind.recovery import RecoverySkill, SkillName
from rewind.simulator import SimulatorAdapter, SimulatorSnapshot
from rewind.state import FetchState


@dataclass(frozen=True)
class BranchOutcome:
    skill: str
    study_success: bool
    native_success_final: bool
    final_goal_distance_m: float
    has_lifted: bool
    commitment_steps: int
    steps_to_deadline: int
    restore_method: str

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _study_success(
    observations: Sequence[np.ndarray],
    has_lifted: bool,
    hold_steps: int,
    threshold_m: float,
) -> tuple[bool, int]:
    goal_distances = [
        float(np.linalg.norm(observation[3:6] - observation[28:31]))
        for observation in observations
    ]
    final_hold = 0
    for distance in reversed(goal_distances):
        if distance >= threshold_m:
            break
        final_hold += 1
    return bool(has_lifted and final_hold >= hold_steps), final_hold


def evaluate_privileged_candidates(
    *,
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    snapshot_path: Path,
    prefix_observations: np.ndarray,
    candidate_skills: Sequence[str],
    commitment_steps: int,
) -> list[BranchOutcome]:
    """Offline-only reference: restore a fresh simulator for every candidate, never called by ranking."""
    if commitment_steps <= 0:
        raise ValueError("Privileged branch commitment must be positive.")
    prefix = np.asarray(prefix_observations, dtype=np.float32)
    if prefix.ndim != 2 or prefix.shape[1] != 31 or not np.isfinite(prefix).all():
        raise ValueError("Privileged evaluator requires finite public prefix observations.")
    snapshot = SimulatorSnapshot.load(Path(snapshot_path))
    outcomes = []
    for skill_value in candidate_skills:
        skill_name = SkillName(skill_value)
        environment = make_environment(environment_config)
        adapter = SimulatorAdapter(environment, environment_config)
        observations = [row.copy() for row in prefix]
        try:
            restored = adapter.restore(snapshot, method="action_prefix_replay")
            initial_state = FetchState.from_observation(restored, float(adapter.simulator.dt))
            controller = ScriptedFetchController(
                controller_config,
                initial_state,
                environment.action_space,
                float(adapter.simulator.distance_threshold),
            )
            controller_state = snapshot.metadata.get("controller_state")
            if not isinstance(controller_state, dict):
                raise ValueError("Stored snapshot has no baseline controller memory for branch evaluation.")
            controller.load_state_dict(controller_state)
            skill = (
                None
                if skill_name is SkillName.CONTINUE
                else RecoverySkill(
                    skill_name,
                    controller,
                    environment.action_space,
                    initial_state.object_relative_position,
                    initial_state,
                )
            )
            native_success_final = False
            start_step = int(snapshot.metadata["step_counter"])
            maximum_steps = int(snapshot.metadata["maximum_episode_steps"])
            commitment_end = min(maximum_steps, start_step + commitment_steps)
            for step in range(start_step + 1, maximum_steps + 1):
                state = initial_state if step == start_step + 1 else current_state
                if step <= commitment_end and skill is not None and not skill.done:
                    action = skill.act(state, maximum_steps - step + 1)
                else:
                    action = controller.act(state)
                observation, _, terminated, truncated, info = environment.step(action)
                assert_finite_observation(observation)
                current_state = FetchState.from_observation(observation, float(adapter.simulator.dt))
                controller.observe(current_state)
                if skill is not None:
                    skill.observe(current_state)
                raw_observation = np.asarray(observation["observation"], dtype=np.float64)
                public_features = np.concatenate(
                    (
                        current_state.gripper_position,
                        current_state.object_position,
                        current_state.object_relative_position,
                        current_state.gripper_finger_positions,
                        current_state.object_rotation,
                        current_state.object_relative_velocity_m_s,
                        current_state.object_angular_velocity_rad_s,
                        current_state.gripper_velocity_m_s,
                        current_state.gripper_finger_velocity_m_s,
                        current_state.achieved_goal,
                        current_state.desired_goal,
                    )
                ).astype(np.float32)
                if not np.isfinite(raw_observation).all():
                    raise RuntimeError("Privileged branch produced a non-finite simulator observation.")
                observations.append(public_features)
                native_success_final = bool(info.get("is_success", False))
                if terminated or truncated:
                    break
            success, _ = _study_success(
                observations,
                bool(controller.has_lifted),
                controller_config.study_hold_steps,
                float(adapter.simulator.distance_threshold),
            )
            final_goal_distance = float(
                np.linalg.norm(observations[-1][3:6] - observations[-1][28:31])
            )
            outcomes.append(
                BranchOutcome(
                    skill=skill_name.value,
                    study_success=success,
                    native_success_final=native_success_final,
                    final_goal_distance_m=final_goal_distance,
                    has_lifted=bool(controller.has_lifted),
                    commitment_steps=commitment_end - start_step,
                    steps_to_deadline=len(observations) - len(prefix),
                    restore_method=adapter.last_restore_method or "action_prefix_replay",
                )
            )
        finally:
            adapter.close()
    return outcomes