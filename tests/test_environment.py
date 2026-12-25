from pathlib import Path

import gymnasium as gym
import numpy as np

from rewind.config import load_config
from rewind.environment import (
    SMOKE_ACTION_COUNT,
    assert_finite_observation,
    make_environment,
    register_robotics_environments,
    run_smoke,
)

CONFIG_PATH = Path(__file__).parents[1] / "configs" / "default.toml"


def test_robotics_registration_and_episode_limit() -> None:
    config = load_config(CONFIG_PATH)
    register_robotics_environments()
    assert config.id in gym.registry

    environment = make_environment(config)
    try:
        assert environment.spec is not None
        assert environment.spec.max_episode_steps == 100
    finally:
        environment.close()


def test_smoke_takes_ten_finite_steps_with_actual_action_bounds() -> None:
    result = run_smoke(load_config(CONFIG_PATH), seed=42)

    assert result.actions_taken == SMOKE_ACTION_COUNT == 10
    assert result.environment_id == "FetchPickAndPlace-v4"
    assert result.observation_keys == ("achieved_goal", "desired_goal", "observation")
    assert result.action_shape == (4,)
    assert np.all(np.asarray(result.action_low) <= 0.0)
    assert np.all(np.asarray(result.action_high) >= 0.0)
    assert result.physics_timestep_seconds > 0.0
    assert result.physics_substeps > 0
    assert result.control_frequency_hz > 0.0


def test_finite_observation_check_rejects_nan() -> None:
    try:
        assert_finite_observation({"observation": np.array([np.nan])})
    except RuntimeError as error:
        assert "non-finite" in str(error)
    else:
        raise AssertionError("Non-finite observation was accepted.")