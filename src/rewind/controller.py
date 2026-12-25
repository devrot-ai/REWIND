from enum import Enum

import numpy as np

from rewind.control_config import ControllerConfig
from rewind.state import FetchState

CONTROLLER_VERSION = "phase01-scripted-v1.1"


class Stage(str, Enum):
    APPROACH_ABOVE_CUBE = "approach_above_cube"
    OPEN = "open"
    DESCEND = "descend"
    CLOSE = "close"
    SETTLE = "settle"
    LIFT = "lift"
    TRANSPORT = "transport"
    HOLD = "hold"
    FAILED = "failed"


class ScriptedFetchController:
    def __init__(
        self,
        config: ControllerConfig,
        initial_state: FetchState,
        action_space: object,
        goal_threshold_m: float,
    ) -> None:
        low = np.asarray(getattr(action_space, "low", None), dtype=np.float64)
        high = np.asarray(getattr(action_space, "high", None), dtype=np.float64)
        if low.shape != (4,) or high.shape != (4,) or not np.isfinite(low).all() or not np.isfinite(high).all():
            raise ValueError("Fetch controller requires a finite four-dimensional action space.")
        if np.any(low > high) or not np.isfinite(goal_threshold_m) or goal_threshold_m <= 0:
            raise ValueError("Fetch controller received invalid action bounds or goal threshold.")
        if not low[3] <= config.open_action <= high[3] or not low[3] <= config.close_action <= high[3]:
            raise ValueError("Configured gripper actions fall outside the environment's actual bounds.")

        self.config = config
        self.action_low = low
        self.action_high = high
        self.goal_threshold_m = float(goal_threshold_m)
        self.initial_object_position = initial_state.object_position.copy()
        self.stage = Stage.APPROACH_ABOVE_CUBE
        self.stage_steps = 0
        self.stage_target = self.initial_object_position + np.array([0.0, 0.0, config.approach_clearance_m])
        self.has_lifted = False
        self.failure_stage: str | None = None
        self.failure_reason: str | None = None
        self.grasp_relative_position: np.ndarray | None = None

    def observe(self, state: FetchState) -> None:
        if self.stage not in (Stage.LIFT, Stage.TRANSPORT, Stage.HOLD):
            return
        if self.grasp_relative_position is None:
            return
        object_lift_m = float(state.object_position[2] - self.initial_object_position[2])
        relative_drift_m = float(np.linalg.norm(state.object_relative_position - self.grasp_relative_position))
        if (
            object_lift_m >= self.config.minimum_lift_m
            and relative_drift_m <= self.config.maximum_grasp_relative_drift_m
        ):
            self.has_lifted = True

    def state_dict(self) -> dict[str, object]:
        return {
            "version": CONTROLLER_VERSION,
            "config": self.config.to_dict(),
            "goal_threshold_m": self.goal_threshold_m,
            "action_low": self.action_low.tolist(),
            "action_high": self.action_high.tolist(),
            "initial_object_position": self.initial_object_position.tolist(),
            "stage": self.stage.value,
            "stage_steps": self.stage_steps,
            "stage_target": self.stage_target.tolist(),
            "has_lifted": self.has_lifted,
            "failure_stage": self.failure_stage,
            "failure_reason": self.failure_reason,
            "grasp_relative_position": (
                None if self.grasp_relative_position is None else self.grasp_relative_position.tolist()
            ),
        }

    def load_state_dict(self, snapshot: dict[str, object]) -> None:
        expected_keys = {
            "version",
            "config",
            "goal_threshold_m",
            "action_low",
            "action_high",
            "initial_object_position",
            "stage",
            "stage_steps",
            "stage_target",
            "has_lifted",
            "failure_stage",
            "failure_reason",
            "grasp_relative_position",
        }
        if not isinstance(snapshot, dict) or set(snapshot) != expected_keys:
            raise ValueError("Controller snapshot has an unexpected layout.")
        if snapshot["version"] != CONTROLLER_VERSION or snapshot["config"] != self.config.to_dict():
            raise ValueError("Controller snapshot version or configuration is incompatible.")
        if snapshot["goal_threshold_m"] != self.goal_threshold_m:
            raise ValueError("Controller snapshot goal threshold is incompatible.")

        action_low = np.asarray(snapshot["action_low"], dtype=np.float64)
        action_high = np.asarray(snapshot["action_high"], dtype=np.float64)
        initial_position = np.asarray(snapshot["initial_object_position"], dtype=np.float64)
        stage_target = np.asarray(snapshot["stage_target"], dtype=np.float64)
        if (
            action_low.shape != self.action_low.shape
            or action_high.shape != self.action_high.shape
            or not np.array_equal(action_low, self.action_low)
            or not np.array_equal(action_high, self.action_high)
            or initial_position.shape != (3,)
            or stage_target.shape != (3,)
            or not np.isfinite(initial_position).all()
            or not np.isfinite(stage_target).all()
        ):
            raise ValueError("Controller snapshot contains incompatible or non-finite numeric state.")

        stage_steps = snapshot["stage_steps"]
        if isinstance(stage_steps, bool) or not isinstance(stage_steps, int) or stage_steps < 0:
            raise ValueError("Controller snapshot stage_steps must be a non-negative integer.")
        if not isinstance(snapshot["has_lifted"], bool):
            raise ValueError("Controller snapshot has_lifted must be a boolean.")
        try:
            stage = Stage(snapshot["stage"])
        except (TypeError, ValueError) as error:
            raise ValueError("Controller snapshot names an unknown stage.") from error

        grasp_position = snapshot["grasp_relative_position"]
        if grasp_position is not None:
            grasp_position = np.asarray(grasp_position, dtype=np.float64)
            if grasp_position.shape != (3,) or not np.isfinite(grasp_position).all():
                raise ValueError("Controller snapshot grasp reference must be a finite three-vector.")
            grasp_position = grasp_position.copy()

        for field in ("failure_stage", "failure_reason"):
            if snapshot[field] is not None and not isinstance(snapshot[field], str):
                raise ValueError(f"Controller snapshot {field} must be a string or null.")

        self.initial_object_position = initial_position.copy()
        self.stage = stage
        self.stage_steps = stage_steps
        self.stage_target = stage_target.copy()
        self.has_lifted = snapshot["has_lifted"]
        self.failure_stage = snapshot["failure_stage"]
        self.failure_reason = snapshot["failure_reason"]
        self.grasp_relative_position = grasp_position

    def act(self, state: FetchState) -> np.ndarray:
        self.observe(state)
        while self.stage is not Stage.FAILED:
            if self.stage is Stage.HOLD:
                if self.stage_steps >= self.config.stages[Stage.HOLD.value].timeout_steps:
                    self._fail(
                        Stage.HOLD.value,
                        f"stage_timeout: target hold exceeded {self.stage_steps} control steps",
                    )
                break
            if self._ready_to_advance(state):
                self._advance(state)
                continue
            rule = self.config.stages[self.stage.value]
            if self.stage_steps >= rule.timeout_steps:
                self._fail_for_timeout()
            break

        action = self._action_for_stage(state)
        if self.stage is not Stage.FAILED:
            self.stage_steps += 1
        return np.clip(action, self.action_low, self.action_high).astype(np.float32)

    def _ready_to_advance(self, state: FetchState) -> bool:
        rule = self.config.stages[self.stage.value]
        if self.stage_steps < rule.minimum_dwell_steps:
            return False
        if self.stage in (Stage.APPROACH_ABOVE_CUBE, Stage.DESCEND):
            return float(np.linalg.norm(state.gripper_position - self.stage_target)) <= rule.tolerance_m
        if self.stage in (Stage.OPEN, Stage.CLOSE, Stage.SETTLE):
            return float(np.linalg.norm(state.gripper_position - self.stage_target)) <= rule.tolerance_m
        if self.stage is Stage.LIFT:
            return self.has_lifted
        if self.stage is Stage.TRANSPORT:
            object_goal_distance = float(np.linalg.norm(state.object_position - state.desired_goal))
            gripper_error = float(np.linalg.norm(state.gripper_position - self.stage_target))
            return object_goal_distance <= self.goal_threshold_m and gripper_error <= rule.tolerance_m
        return False

    def _advance(self, state: FetchState) -> None:
        transitions = {
            Stage.APPROACH_ABOVE_CUBE: Stage.OPEN,
            Stage.OPEN: Stage.DESCEND,
            Stage.DESCEND: Stage.CLOSE,
            Stage.CLOSE: Stage.SETTLE,
            Stage.SETTLE: Stage.LIFT,
            Stage.LIFT: Stage.TRANSPORT,
            Stage.TRANSPORT: Stage.HOLD,
        }
        previous_stage = self.stage
        self.stage = transitions[previous_stage]
        self.stage_steps = 0
        if self.stage in (Stage.OPEN, Stage.CLOSE, Stage.SETTLE):
            self.stage_target = state.gripper_position.copy()
        elif self.stage is Stage.DESCEND:
            self.stage_target = self.initial_object_position + np.array(
                [0.0, 0.0, self.config.grasp_height_offset_m]
            )
        elif self.stage is Stage.LIFT:
            self.grasp_relative_position = state.object_relative_position.copy()
            self.stage_target = state.gripper_position + np.array([0.0, 0.0, self.config.lift_command_m])
        elif self.stage in (Stage.TRANSPORT, Stage.HOLD):
            if self.grasp_relative_position is None:
                self._fail("controller_invariant", "transport started without a measured grasp reference")
                return
            self.stage_target = state.desired_goal - self.grasp_relative_position

    def _fail_for_timeout(self) -> None:
        stage_name = self.stage.value
        if self.stage is Stage.LIFT:
            reason = "grasp_not_confirmed: object lift or stable relative motion was not observed before timeout"
        else:
            reason = f"stage_timeout: target condition was not met within {self.stage_steps} control steps"
        self._fail(stage_name, reason)

    def _fail(self, stage_name: str, reason: str) -> None:
        self.failure_stage = stage_name
        self.failure_reason = reason
        self.stage = Stage.FAILED

    def _action_for_stage(self, state: FetchState) -> np.ndarray:
        action = np.zeros(4, dtype=np.float64)
        if self.stage is Stage.FAILED:
            target = state.gripper_position
            gripper_action = self.config.close_action
        else:
            target = self.stage_target
            if self.stage in (Stage.APPROACH_ABOVE_CUBE, Stage.OPEN, Stage.DESCEND):
                gripper_action = self.config.open_action
            else:
                gripper_action = self.config.close_action
        action[:3] = (
            self.config.position_gain
            * (target - state.gripper_position)
            / self.config.cartesian_action_scale_m
        )
        action[3] = gripper_action
        return action


def is_study_success(has_lifted: bool, goal_in_threshold: list[bool], hold_steps: int) -> bool:
    if not has_lifted or hold_steps <= 0 or len(goal_in_threshold) < hold_steps:
        return False
    return all(goal_in_threshold[-hold_steps:])