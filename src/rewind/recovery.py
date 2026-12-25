from __future__ import annotations

from enum import Enum
from typing import Any

import numpy as np

from rewind.controller import ScriptedFetchController
from rewind.state import FetchState


class SkillName(str, Enum):
    CONTINUE = "CONTINUE"
    STABILIZE = "STABILIZE"
    LOWER_REGRASP = "LOWER_REGRASP"
    RETRY_FROM_ABOVE = "RETRY_FROM_ABOVE"


class RecoverySkill:
    """Observable-state-only, bounded recovery skill with a baseline handoff."""

    def __init__(
        self,
        name: SkillName,
        controller: ScriptedFetchController,
        action_space: Any,
        reference_relative_position: np.ndarray,
        initial_state: FetchState,
        timeout_steps: int | None = None,
    ) -> None:
        self.name = SkillName(name)
        self.controller = controller
        self.action_low = np.asarray(action_space.low, dtype=np.float64)
        self.action_high = np.asarray(action_space.high, dtype=np.float64)
        if self.action_low.shape != (4,) or self.action_high.shape != (4,):
            raise ValueError("Recovery skills require the four-component Fetch action space.")
        self.reference_relative_position = np.asarray(reference_relative_position, dtype=np.float64).copy()
        if self.reference_relative_position.shape != (3,) or not np.isfinite(self.reference_relative_position).all():
            raise ValueError("Recovery skill reference must be a finite three-vector.")
        defaults = {
            SkillName.CONTINUE: 100,
            SkillName.STABILIZE: 12,
            SkillName.LOWER_REGRASP: 36,
            SkillName.RETRY_FROM_ABOVE: 44,
        }
        self.timeout_steps = defaults[self.name] if timeout_steps is None else timeout_steps
        if isinstance(self.timeout_steps, bool) or not isinstance(self.timeout_steps, int) or self.timeout_steps <= 0:
            raise ValueError("Recovery skill timeout must be a positive control-step count.")
        self.elapsed_steps = 0
        object_velocity = initial_state.object_relative_velocity_m_s + initial_state.gripper_velocity_m_s
        retry_is_falling = self.name is SkillName.RETRY_FROM_ABOVE and object_velocity[2] < -0.15
        self.stage = (
            "continue"
            if self.name is SkillName.CONTINUE
            else "stabilize"
            if self.name is SkillName.STABILIZE
            else "settle"
            if retry_is_falling
            else "approach_above"
        )
        self.stage_steps = 0
        self.done = False
        self.outcome: str | None = None
        self.stable_steps = 0
        self.settle_steps = 0
        self.close_relative_position: np.ndarray | None = None
        self.lift_start_z: float | None = None
        self.lift_target: np.ndarray | None = None
        self._open_target = initial_state.gripper_position.copy()

    @staticmethod
    def eligible(
        name: SkillName,
        state: FetchState,
        controller: ScriptedFetchController,
        remaining_steps: int,
    ) -> bool:
        if remaining_steps <= 0:
            return False
        if name is SkillName.CONTINUE:
            return True
        if name is SkillName.STABILIZE:
            return controller.has_lifted and remaining_steps >= 8 and state.object_position[2] > 0.45
        if name is SkillName.LOWER_REGRASP:
            stable_relative_motion = float(np.linalg.norm(state.object_relative_velocity_m_s)) < 0.15
            near_gripper = float(np.linalg.norm(state.object_relative_position)) <= 0.12
            return (
                controller.has_lifted
                and remaining_steps >= 30
                and state.object_position[2] > 0.46
                and stable_relative_motion
                and near_gripper
            )
        if name is SkillName.RETRY_FROM_ABOVE:
            relative_motion = float(np.linalg.norm(state.object_relative_velocity_m_s))
            return remaining_steps >= 36 and (state.object_position[2] <= 0.46 or relative_motion >= 0.15)
        return False

    def observe(self, state: FetchState) -> None:
        if self.done:
            return
        if self.name is SkillName.STABILIZE:
            error = float(np.linalg.norm(state.object_relative_position - self.reference_relative_position))
            self.stable_steps = self.stable_steps + 1 if error <= 0.04 else 0
            if self.stable_steps >= 3:
                self.done = True
                self.outcome = "stabilized"
        elif self.stage == "settle":
            object_velocity = state.object_relative_velocity_m_s + state.gripper_velocity_m_s
            self.settle_steps = self.settle_steps + 1 if np.linalg.norm(object_velocity) <= 0.08 else 0
        elif self.stage == "lift" and self.close_relative_position is not None and self.lift_start_z is not None:
            lift_m = float(state.object_position[2] - self.lift_start_z)
            relative_drift_m = float(np.linalg.norm(state.object_relative_position - self.close_relative_position))
            if lift_m >= self.controller.config.minimum_lift_m and relative_drift_m <= self.controller.config.maximum_grasp_relative_drift_m:
                self.done = True
                self.outcome = "verified_regrasp"

    def act(self, state: FetchState, remaining_steps: int) -> np.ndarray:
        if remaining_steps <= 0:
            raise ValueError("Recovery skill cannot act after the episode horizon.")
        if self.done:
            return self.controller.act(state)
        if self.elapsed_steps >= self.timeout_steps or remaining_steps == 1 and self.name is not SkillName.CONTINUE:
            self.done = True
            self.outcome = "timeout"
            return self.controller.act(state)
        if self.name is SkillName.CONTINUE:
            self.elapsed_steps += 1
            return self.controller.act(state)

        self.elapsed_steps += 1
        if self.name is SkillName.STABILIZE:
            target = state.object_position - self.reference_relative_position
            action = self._motion_action(state, target, self.controller.config.close_action)
            self.stage_steps += 1
            return action

        return self._regrasp_action(state)

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": self.name.value,
            "timeout_steps": self.timeout_steps,
            "elapsed_steps": self.elapsed_steps,
            "stage": self.stage,
            "stage_steps": self.stage_steps,
            "done": self.done,
            "outcome": self.outcome,
            "reference_relative_position": self.reference_relative_position.tolist(),
            "close_relative_position": (
                None if self.close_relative_position is None else self.close_relative_position.tolist()
            ),
            "lift_start_z": self.lift_start_z,
            "lift_target": None if self.lift_target is None else self.lift_target.tolist(),
        }

    def _regrasp_action(self, state: FetchState) -> np.ndarray:
        config = self.controller.config
        clearance = 0.16 if self.name is SkillName.RETRY_FROM_ABOVE else 0.10
        stage_limit = {
            "settle": 10,
            "approach_above": 12,
            "open": 3,
            "descend": 12,
            "close": 4,
            "lift": 12,
        }[self.stage]
        if self.stage_steps >= stage_limit:
            self.done = True
            self.outcome = f"stage_timeout:{self.stage}"
            return self.controller.act(state)

        while True:
            if self.stage == "settle":
                if self.settle_steps >= 3 or self.stage_steps >= 8:
                    self._advance("approach_above")
                    continue
                action = self._motion_action(state, self._open_target, self.controller.config.open_action)
                break
            if self.stage == "approach_above":
                target = state.object_position + np.asarray([0.0, 0.0, clearance])
                if self.stage_steps >= 1 and np.linalg.norm(state.gripper_position - target) <= 0.03:
                    self._advance("open", state)
                    continue
                action = self._motion_action(state, target, self.controller.config.open_action)
                break
            if self.stage == "open":
                if self.stage_steps >= 2:
                    self._advance("descend")
                    continue
                action = self._motion_action(state, self._open_target, config.open_action)
                break
            if self.stage == "descend":
                target = state.object_position + np.asarray([0.0, 0.0, config.grasp_height_offset_m])
                if np.linalg.norm(state.gripper_position - target) <= 0.025:
                    self._advance("close", state)
                    continue
                action = self._motion_action(state, target, config.open_action)
                break
            if self.stage == "close":
                if self.stage_steps >= 3:
                    self.close_relative_position = state.object_relative_position.copy()
                    self.lift_start_z = float(state.object_position[2])
                    self.lift_target = state.object_position + np.asarray([0.0, 0.0, config.lift_command_m])
                    self._advance("lift", state)
                    continue
                action = self._motion_action(state, self._open_target, config.close_action)
                break
            target = self.lift_target
            if target is None:
                raise RuntimeError("Regrasp lift stage is missing its measured target.")
            action = self._motion_action(state, target, config.close_action)
            break
        self.stage_steps += 1
        return action

    def _advance(self, stage: str, state: FetchState | None = None) -> None:
        self.stage = stage
        self.stage_steps = 0
        if stage in ("open", "close") and state is not None:
            self._open_target = state.gripper_position.copy()

    def _motion_action(self, state: FetchState, target: np.ndarray, gripper_action: float) -> np.ndarray:
        scale = self.controller.config.cartesian_action_scale_m
        action = np.zeros(4, dtype=np.float64)
        action[:3] = self.controller.config.position_gain * (target - state.gripper_position) / scale
        action[3] = gripper_action
        return np.clip(action, self.action_low, self.action_high).astype(np.float32)


class ReactiveRecoveryPolicy:
    def __init__(
        self,
        controller: ScriptedFetchController,
        action_space: Any,
        reference_relative_position: np.ndarray,
        trigger_displacement_m: float = 0.025,
        trigger_sustain_steps: int = 3,
        cooldown_steps: int = 15,
    ) -> None:
        if not np.isfinite(trigger_displacement_m) or trigger_displacement_m <= 0:
            raise ValueError("trigger_displacement_m must be positive and finite.")
        if trigger_sustain_steps <= 0 or cooldown_steps < 0:
            raise ValueError("Trigger sustain must be positive and cooldown non-negative.")
        self.controller = controller
        self.action_space = action_space
        self.reference_relative_position = np.asarray(reference_relative_position, dtype=np.float64).copy()
        self.trigger_displacement_m = float(trigger_displacement_m)
        self.trigger_sustain_steps = int(trigger_sustain_steps)
        self.cooldown_steps = int(cooldown_steps)
        self.displacement_steps = 0
        self.last_trigger_step = -cooldown_steps
        self.active_skill: RecoverySkill | None = None
        self.triggers: list[dict[str, Any]] = []
        self.handoffs: list[dict[str, Any]] = []

    def act(self, state: FetchState, remaining_steps: int, control_step: int) -> tuple[np.ndarray, str, str]:
        if self.active_skill is not None and self.active_skill.done:
            self.handoffs.append(
                {
                    "step": control_step,
                    "from_skill": self.active_skill.name.value,
                    "outcome": self.active_skill.outcome,
                    "to": SkillName.CONTINUE.value,
                }
            )
            self.active_skill = None

        displacement = float(np.linalg.norm(state.object_relative_position - self.reference_relative_position))
        if self.active_skill is None:
            self.displacement_steps = (
                self.displacement_steps + 1 if displacement >= self.trigger_displacement_m else 0
            )
            cooldown_ready = control_step - self.last_trigger_step >= self.cooldown_steps
            if self.displacement_steps >= self.trigger_sustain_steps and cooldown_ready:
                skill_name = self._choose_skill(state, remaining_steps, displacement)
                self.last_trigger_step = control_step
                self.displacement_steps = 0
                self.triggers.append(
                    {
                        "step": control_step,
                        "relative_displacement_m": displacement,
                        "sustained_steps": self.trigger_sustain_steps,
                        "remaining_steps": remaining_steps,
                        "selected_skill": skill_name.value,
                    }
                )
                if skill_name is not SkillName.CONTINUE:
                    self.active_skill = RecoverySkill(
                        skill_name,
                        self.controller,
                        self.action_space,
                        self.reference_relative_position,
                        state,
                    )

        if self.active_skill is None:
            return self.controller.act(state), SkillName.CONTINUE.value, self.controller.stage.value
        active = self.active_skill
        action = active.act(state, remaining_steps)
        return action, active.name.value, active.stage

    def observe(self, state: FetchState) -> None:
        self.controller.observe(state)
        if self.active_skill is not None:
            self.active_skill.observe(state)

    def _choose_skill(self, state: FetchState, remaining_steps: int, displacement: float) -> SkillName:
        if displacement <= 0.06 and RecoverySkill.eligible(
            SkillName.STABILIZE, state, self.controller, remaining_steps
        ):
            return SkillName.STABILIZE
        if RecoverySkill.eligible(SkillName.LOWER_REGRASP, state, self.controller, remaining_steps):
            return SkillName.LOWER_REGRASP
        if RecoverySkill.eligible(SkillName.RETRY_FROM_ABOVE, state, self.controller, remaining_steps):
            return SkillName.RETRY_FROM_ABOVE
        return SkillName.CONTINUE