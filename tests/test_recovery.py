from pathlib import Path

import gymnasium as gym
import numpy as np

from rewind.control_config import load_controller_config
from rewind.controller import ScriptedFetchController
from rewind.recovery import ReactiveRecoveryPolicy, RecoverySkill, SkillName
from rewind.state import FetchState

ROOT = Path(__file__).parents[1]
CONTROLLER_CONFIG = load_controller_config(ROOT / "configs" / "controller.toml")
ACTION_SPACE = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)


def make_state(
    gripper_position: tuple[float, float, float] = (1.3, 0.75, 0.8),
    object_position: tuple[float, float, float] = (1.2, 0.65, 0.8),
) -> FetchState:
    gripper = np.asarray(gripper_position, dtype=np.float64)
    obj = np.asarray(object_position, dtype=np.float64)
    return FetchState(
        gripper_position=gripper,
        object_position=obj,
        object_relative_position=obj - gripper,
        gripper_finger_positions=np.zeros(2),
        object_rotation=np.zeros(3),
        object_relative_velocity_m_s=np.zeros(3),
        object_angular_velocity_rad_s=np.zeros(3),
        gripper_velocity_m_s=np.zeros(3),
        gripper_finger_velocity_m_s=np.zeros(2),
        achieved_goal=obj.copy(),
        desired_goal=np.asarray([1.35, 0.80, 0.85]),
    )


def make_controller(state: FetchState) -> ScriptedFetchController:
    return ScriptedFetchController(CONTROLLER_CONFIG, state, ACTION_SPACE, 0.05)


def test_skills_have_observable_eligibility_and_emit_bounded_actions() -> None:
    high_state = make_state()
    controller = make_controller(high_state)
    controller.has_lifted = True

    assert RecoverySkill.eligible(SkillName.CONTINUE, high_state, controller, 1)
    assert RecoverySkill.eligible(SkillName.STABILIZE, high_state, controller, 8)
    near_stable_state = make_state(gripper_position=(1.22, 0.65, 0.81))
    assert RecoverySkill.eligible(SkillName.LOWER_REGRASP, near_stable_state, controller, 30)
    assert not RecoverySkill.eligible(SkillName.RETRY_FROM_ABOVE, high_state, controller, 50)

    low_state = make_state(object_position=(1.2, 0.65, 0.425))
    assert RecoverySkill.eligible(SkillName.RETRY_FROM_ABOVE, low_state, controller, 36)
    assert not RecoverySkill.eligible(SkillName.LOWER_REGRASP, low_state, controller, 36)

    for skill_name in SkillName:
        skill = RecoverySkill(skill_name, controller, ACTION_SPACE, high_state.object_relative_position, high_state)
        action = skill.act(high_state, remaining_steps=50)
        assert action.shape == (4,)
        assert np.isfinite(action).all()
        assert np.all(action >= ACTION_SPACE.low)
        assert np.all(action <= ACTION_SPACE.high)


def test_sustained_relative_displacement_triggers_skill_after_three_steps_and_hands_off() -> None:
    baseline_state = make_state()
    displaced_state = make_state(gripper_position=(1.33, 0.75, 0.8))
    controller = make_controller(baseline_state)
    controller.has_lifted = True
    policy = ReactiveRecoveryPolicy(
        controller,
        ACTION_SPACE,
        baseline_state.object_relative_position,
        trigger_displacement_m=0.025,
        trigger_sustain_steps=3,
        cooldown_steps=15,
    )

    first_action = policy.act(displaced_state, remaining_steps=80, control_step=20)
    second_action = policy.act(displaced_state, remaining_steps=79, control_step=21)
    third_action, skill_name, _ = policy.act(displaced_state, remaining_steps=78, control_step=22)

    assert np.all(first_action[0] >= ACTION_SPACE.low)
    assert np.all(second_action[0] <= ACTION_SPACE.high)
    assert len(policy.triggers) == 1
    assert policy.triggers[0]["step"] == 22
    assert skill_name == SkillName.STABILIZE.value
    assert np.all(third_action >= ACTION_SPACE.low)
    assert np.all(third_action <= ACTION_SPACE.high)

    for _ in range(3):
        policy.observe(displaced_state)
    policy.act(displaced_state, remaining_steps=75, control_step=26)
    assert policy.handoffs
    assert policy.handoffs[0]["from_skill"] == SkillName.STABILIZE.value
    assert policy.handoffs[0]["to"] == SkillName.CONTINUE.value
    for control_step in range(27, 37):
        policy.act(displaced_state, remaining_steps=76 - control_step, control_step=control_step)
    assert len(policy.triggers) == 1
    policy.act(displaced_state, remaining_steps=39, control_step=37)
    assert len(policy.triggers) == 2
    assert policy.triggers[1]["step"] == 37


def test_recovery_skill_times_out_without_exceeding_remaining_horizon() -> None:
    state = make_state()
    controller = make_controller(state)
    controller.has_lifted = True
    skill = RecoverySkill(
        SkillName.STABILIZE,
        controller,
        ACTION_SPACE,
        state.object_relative_position + np.asarray([0.1, 0.0, 0.0]),
        state,
        timeout_steps=1,
    )

    skill.act(state, remaining_steps=10)
    handoff_action = skill.act(state, remaining_steps=9)

    assert skill.done
    assert skill.outcome == "timeout"
    assert skill.elapsed_steps == 1
    assert np.all(handoff_action >= ACTION_SPACE.low)
    assert np.all(handoff_action <= ACTION_SPACE.high)


def test_skill_hands_off_to_baseline_on_last_available_step() -> None:
    state = make_state()
    controller = make_controller(state)
    controller.has_lifted = True
    skill = RecoverySkill(
        SkillName.LOWER_REGRASP,
        controller,
        ACTION_SPACE,
        state.object_relative_position,
        state,
    )

    action = skill.act(state, remaining_steps=1)

    assert skill.done and skill.outcome == "timeout"
    assert np.all(action >= ACTION_SPACE.low)
    assert np.all(action <= ACTION_SPACE.high)