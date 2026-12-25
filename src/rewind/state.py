from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

OBSERVATION_SIZE = 25


@dataclass(frozen=True)
class FetchState:
    gripper_position: np.ndarray
    object_position: np.ndarray
    object_relative_position: np.ndarray
    gripper_finger_positions: np.ndarray
    object_rotation: np.ndarray
    object_relative_velocity_m_s: np.ndarray
    object_angular_velocity_rad_s: np.ndarray
    gripper_velocity_m_s: np.ndarray
    gripper_finger_velocity_m_s: np.ndarray
    achieved_goal: np.ndarray
    desired_goal: np.ndarray

    @classmethod
    def from_observation(cls, observation: Mapping[str, Any], control_period_s: float) -> "FetchState":
        if not isinstance(observation, Mapping):
            raise RuntimeError("Fetch observation must be a mapping.")
        if not np.isfinite(control_period_s) or control_period_s <= 0:
            raise ValueError("control_period_s must be finite and greater than zero.")

        try:
            raw = np.asarray(observation["observation"], dtype=np.float64)
            achieved_goal = np.asarray(observation["achieved_goal"], dtype=np.float64)
            desired_goal = np.asarray(observation["desired_goal"], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError("Fetch observation is missing a numeric state or goal field.") from error

        if raw.shape != (OBSERVATION_SIZE,) or achieved_goal.shape != (3,) or desired_goal.shape != (3,):
            raise RuntimeError("FetchPickAndPlace-v4 observation has an unexpected layout or shape.")
        if not np.isfinite(raw).all() or not np.isfinite(achieved_goal).all() or not np.isfinite(desired_goal).all():
            raise RuntimeError("Fetch observation contains a non-finite state or goal value.")

        gripper_position = raw[0:3].copy()
        object_position = raw[3:6].copy()
        object_relative_position = raw[6:9].copy()
        if not np.allclose(object_position, achieved_goal, rtol=0.0, atol=1e-8):
            raise RuntimeError("Fetch object position does not match achieved_goal.")
        if not np.allclose(object_relative_position, object_position - gripper_position, rtol=0.0, atol=1e-8):
            raise RuntimeError("Fetch relative object position does not equal object position minus gripper position.")

        return cls(
            gripper_position=gripper_position,
            object_position=object_position,
            object_relative_position=object_relative_position,
            gripper_finger_positions=raw[9:11].copy(),
            object_rotation=raw[11:14].copy(),
            object_relative_velocity_m_s=raw[14:17].copy() / control_period_s,
            object_angular_velocity_rad_s=raw[17:20].copy() / control_period_s,
            gripper_velocity_m_s=raw[20:23].copy() / control_period_s,
            gripper_finger_velocity_m_s=raw[23:25].copy() / control_period_s,
            achieved_goal=achieved_goal.copy(),
            desired_goal=desired_goal.copy(),
        )