import numpy as np
import pytest

from rewind.state import FetchState


def make_observation() -> dict[str, np.ndarray]:
    raw = np.zeros(25, dtype=np.float64)
    raw[0:3] = [0.2, 0.3, 0.4]
    raw[3:6] = [0.25, 0.35, 0.45]
    raw[6:9] = raw[3:6] - raw[0:3]
    raw[14:17] = [0.04, -0.08, 0.12]
    raw[17:20] = [0.08, -0.04, 0.02]
    raw[20:23] = [0.02, 0.04, -0.06]
    raw[23:25] = [0.04, -0.08]
    return {
        "observation": raw,
        "achieved_goal": raw[3:6].copy(),
        "desired_goal": np.array([0.3, 0.4, 0.6], dtype=np.float64),
    }


def test_adapter_names_fields_and_converts_velocity_features_to_metres_per_second() -> None:
    observation = make_observation()

    state = FetchState.from_observation(observation, control_period_s=0.04)

    np.testing.assert_array_equal(state.object_position, state.achieved_goal)
    np.testing.assert_array_equal(
        state.object_relative_position,
        state.object_position - state.gripper_position,
    )
    np.testing.assert_allclose(state.object_relative_velocity_m_s, [1.0, -2.0, 3.0])
    np.testing.assert_allclose(state.object_angular_velocity_rad_s, [2.0, -1.0, 0.5])
    np.testing.assert_allclose(state.gripper_velocity_m_s, [0.5, 1.0, -1.5])
    np.testing.assert_allclose(state.gripper_finger_velocity_m_s, [1.0, -2.0])


def test_adapter_rejects_inconsistent_relative_position() -> None:
    observation = make_observation()
    observation["observation"][6] += 0.01

    with pytest.raises(RuntimeError, match="relative object position"):
        FetchState.from_observation(observation, control_period_s=0.04)