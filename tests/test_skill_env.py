from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from rewind.control_config import load_controller_config
from rewind.recovery import SkillName
from rewind.skill_env import SkillSelectorEnv, SKILL_ACTIONS

ROOT = Path(__file__).parents[1]
CONTROLLER_CONFIG = load_controller_config(ROOT / "configs" / "controller.toml")


class StaticFetchEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, *, max_steps: int = 5, terminate_at: int | None = None, goal_at_object: bool = False) -> None:
        super().__init__()
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(
            {
                "observation": gym.spaces.Box(-np.inf, np.inf, shape=(25,), dtype=np.float32),
                "achieved_goal": gym.spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
                "desired_goal": gym.spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
            }
        )
        self.dt = 0.04
        self.distance_threshold = 0.05
        self.max_steps = max_steps
        self.terminate_at = terminate_at
        self.goal_at_object = goal_at_object
        self.steps = 0
        self.gripper = np.asarray([1.3, 0.75, 0.8], dtype=np.float32)
        self.obj = np.asarray([1.2, 0.65, 0.8], dtype=np.float32)

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return self._observation(), {}

    def step(self, action):
        assert self.action_space.contains(np.asarray(action, dtype=np.float32))
        self.steps += 1
        terminated = self.terminate_at == self.steps
        truncated = self.steps >= self.max_steps and not terminated
        return self._observation(), 0.0, terminated, truncated, {"is_success": False}

    def _observation(self):
        observation = np.zeros(25, dtype=np.float32)
        observation[0:3] = self.gripper
        observation[3:6] = self.obj
        observation[6:9] = self.obj - self.gripper
        observation[9:11] = 0.02
        observation[20:23] = 0.0
        observation[23:25] = 0.0
        goal = self.obj.copy() if self.goal_at_object else np.asarray([1.35, 0.8, 0.85], dtype=np.float32)
        return {"observation": observation, "achieved_goal": self.obj.copy(), "desired_goal": goal}


def make_env(*, max_steps: int = 5, terminate_at: int | None = None, goal_at_object: bool = False, max_interventions: int = 1):
    return SkillSelectorEnv(
        StaticFetchEnv(max_steps=max_steps, terminate_at=terminate_at, goal_at_object=goal_at_object),
        CONTROLLER_CONFIG,
        max_episode_steps=max_steps,
        maximum_interventions=max_interventions,
        intervention_cooldown_steps=0,
        intervention_cost=0.01,
    )


def test_observation_padding_masks_and_invalid_action_fall_back_to_continue() -> None:
    environment = make_env()
    try:
        observation, _ = environment.reset(seed=12)
        assert environment.observation_space.contains(observation)
        assert observation["history_valid_mask"].tolist() == [0, 0, 0, 0, 0, 0, 0, 1]
        assert observation["command_history_valid_mask"].sum() == 0
        assert observation["feasibility"].tolist() == [1, 0, 0, 0]

        observation, _, terminated, truncated, info = environment.step(
            SKILL_ACTIONS.index(SkillName.RETRY_FROM_ABOVE)
        )

        assert not terminated and not truncated
        assert info["invalid_action_mapped_to_continue"]
        assert info["selected_skill"] == SkillName.CONTINUE.value
        assert observation["history_valid_mask"].sum() == 2
        assert observation["command_history_valid_mask"].sum() == 1
    finally:
        environment.close()


def test_triggered_skill_is_committed_and_cannot_cycle_or_restart() -> None:
    environment = make_env(max_steps=8, max_interventions=1)
    try:
        observation, _ = environment.reset(seed=13)
        environment.controller.has_lifted = True
        environment.controller.grasp_relative_position = (
            environment.current_state.object_relative_position - np.asarray([0.03, 0.0, 0.0])
        )
        environment._trigger_streak = 3
        environment._trigger_ready = True
        observation = environment._build_observation()
        stabilize = SKILL_ACTIONS.index(SkillName.STABILIZE)
        assert observation["feasibility"][stabilize]

        observation, reward, terminated, truncated, first_info = environment.step(stabilize)
        assert first_info["skill_started"] == SkillName.STABILIZE.value
        assert reward == pytest.approx(-0.01)
        assert not terminated and not truncated
        assert observation["feasibility"].tolist() == [1, 0, 0, 0]

        observation, _, terminated, truncated, second_info = environment.step(stabilize)
        assert second_info["invalid_action_mapped_to_continue"]
        assert second_info["skill_started"] is None
        assert environment.episode_metrics["intervention_count"] == 1
        assert environment.episode_metrics["skill_switches"] == 0
        assert not terminated and not truncated

        for _ in range(6):
            observation, final_reward, terminated, truncated, final_info = environment.step(stabilize)
            assert observation["feasibility"][1:].sum() == 0
            if terminated or truncated:
                break
        assert not terminated and truncated
        assert final_info["time_limit_truncated"]
        assert final_info["terminal_task_reward"] == -1.0
        assert final_reward == pytest.approx(-1.0)
        assert environment.episode_metrics["environment_steps"] == 8
        assert environment.episode_metrics["intervention_count"] <= 1
    finally:
        environment.close()


def test_deadline_is_truncation_and_no_lift_cannot_claim_success() -> None:
    environment = make_env(max_steps=5, goal_at_object=True)
    try:
        observation, _ = environment.reset(seed=14)
        for step in range(5):
            observation, reward, terminated, truncated, info = environment.step(0)
            if step < 4:
                assert not terminated and not truncated
        assert not terminated and truncated
        assert info["time_limit_truncated"]
        assert info["terminal_task_reward"] == -1.0
        assert not info["study_success"]
        assert not info["verified_lift"]
        assert environment.episode_metrics["censored"] is False
        assert environment.episode_metrics["environment_steps"] == 5
    finally:
        environment.close()


def test_early_native_termination_is_not_reported_as_deadline_truncation() -> None:
    environment = make_env(max_steps=5, terminate_at=2)
    try:
        environment.reset(seed=15)
        _, _, terminated, truncated, _ = environment.step(0)
        assert not terminated and not truncated
        _, _, terminated, truncated, info = environment.step(0)
        assert terminated and not truncated
        assert not info["time_limit_truncated"]
        assert environment.episode_metrics["terminated"]
        assert not environment.episode_metrics["truncated"]
        assert environment.episode_metrics["censored"]
    finally:
        environment.close()