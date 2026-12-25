from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from rewind.control_config import StageRule, load_controller_config
from rewind.controller import ScriptedFetchController, Stage, is_study_success
from rewind.config import load_config
from rewind.environment import make_environment
from rewind.state import FetchState

CONTROLLER_CONFIG_PATH = Path(__file__).parents[1] / "configs" / "controller.toml"
ENVIRONMENT_CONFIG_PATH = Path(__file__).parents[1] / "configs" / "default.toml"


def make_state(
    gripper_position: tuple[float, float, float] = (1.3, 0.75, 0.55),
    object_position: tuple[float, float, float] = (1.2, 0.65, 0.42),
    desired_goal: tuple[float, float, float] = (1.35, 0.80, 0.65),
) -> FetchState:
    gripper = np.asarray(gripper_position, dtype=np.float64)
    obj = np.asarray(object_position, dtype=np.float64)
    return FetchState(
        gripper_position=gripper,
        object_position=obj,
        object_relative_position=obj - gripper,
        gripper_finger_positions=np.zeros(2, dtype=np.float64),
        object_rotation=np.zeros(3, dtype=np.float64),
        object_relative_velocity_m_s=np.zeros(3, dtype=np.float64),
        object_angular_velocity_rad_s=np.zeros(3, dtype=np.float64),
        gripper_velocity_m_s=np.zeros(3, dtype=np.float64),
        gripper_finger_velocity_m_s=np.zeros(2, dtype=np.float64),
        achieved_goal=obj.copy(),
        desired_goal=np.asarray(desired_goal, dtype=np.float64),
    )


def make_controller(config=None, state=None) -> ScriptedFetchController:
    return ScriptedFetchController(
        config=config or load_controller_config(CONTROLLER_CONFIG_PATH),
        initial_state=state or make_state(),
        action_space=gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32),
        goal_threshold_m=0.05,
    )


def test_controller_actions_are_clipped_to_actual_action_bounds() -> None:
    controller = make_controller(state=make_state(gripper_position=(0.0, 0.0, 0.0)))

    action = controller.act(make_state(gripper_position=(0.0, 0.0, 0.0)))

    assert action.shape == (4,)
    assert np.isfinite(action).all()
    assert np.all(action >= -1.0)
    assert np.all(action <= 1.0)
    assert action[3] == 1.0


def test_positive_gripper_action_opens_and_negative_action_closes_fetch_fingers() -> None:
    environment = make_environment(load_config(ENVIRONMENT_CONFIG_PATH))
    try:
        environment.reset(seed=42)
        open_action = np.zeros(4, dtype=np.float32)
        open_action[3] = 1.0
        open_observation, _, _, _, _ = environment.step(open_action)
        open_fingers = open_observation["observation"][9:11].copy()

        environment.reset(seed=42)
        close_action = np.zeros(4, dtype=np.float32)
        close_action[3] = -1.0
        close_observation, _, _, _, _ = environment.step(close_action)
        close_fingers = close_observation["observation"][9:11].copy()

        assert np.all(open_fingers > close_fingers)
    finally:
        environment.close()


def test_stalled_approach_times_out_with_stage_and_reason() -> None:
    config = load_controller_config(CONTROLLER_CONFIG_PATH)
    stages = dict(config.stages)
    stages[Stage.APPROACH_ABOVE_CUBE.value] = StageRule(
        timeout_steps=2,
        minimum_dwell_steps=1,
        tolerance_m=0.001,
    )
    controller = make_controller(replace(config, stages=stages))
    stalled_state = make_state(gripper_position=(0.0, 0.0, 0.0))

    controller.act(stalled_state)
    controller.act(stalled_state)
    controller.act(stalled_state)

    assert controller.stage is Stage.FAILED
    assert controller.failure_stage == Stage.APPROACH_ABOVE_CUBE.value
    assert controller.failure_reason is not None
    assert "stage_timeout" in controller.failure_reason


def test_object_height_change_during_approach_does_not_count_as_verified_lift() -> None:
    initial_state = make_state()
    controller = make_controller(state=initial_state)
    elevated_state = make_state(
        gripper_position=tuple(initial_state.gripper_position),
        object_position=(1.2, 0.65, 0.8),
    )

    controller.observe(elevated_state)

    assert controller.stage is Stage.APPROACH_ABOVE_CUBE
    assert controller.has_lifted is False


def test_transient_goal_hit_is_not_study_success_but_final_hold_is() -> None:
    transient = [True, True, True, True, False, True, True, True, True]

    assert is_study_success(True, transient, hold_steps=5) is False
    assert is_study_success(True, [False, True, True, True, True, True], hold_steps=5) is True
    assert is_study_success(False, [True] * 5, hold_steps=5) is False


def test_controller_memory_round_trip_preserves_next_action() -> None:
    state = make_state()
    original = make_controller(state=state)
    original.act(state)
    snapshot = original.state_dict()
    restored = make_controller(state=state)

    restored.load_state_dict(snapshot)

    assert restored.state_dict() == snapshot
    assert np.array_equal(restored.act(state), original.act(state))


def test_controller_rejects_incompatible_memory_version() -> None:
    controller = make_controller()
    snapshot = controller.state_dict()
    snapshot["version"] = "unknown-controller-version"

    with pytest.raises(ValueError, match="version or configuration"):
        controller.load_state_dict(snapshot)


def test_rejects_invalid_controller_config(tmp_path: Path) -> None:
    malformed = tmp_path / "controller.toml"
    malformed.write_text("[controller]\nposition_gain = NaN\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_controller_config(malformed)