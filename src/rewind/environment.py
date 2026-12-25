from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np

from rewind.config import EnvironmentConfig

SMOKE_ACTION_COUNT = 10


@dataclass(frozen=True)
class SmokeResult:
    environment_id: str
    observation_keys: tuple[str, ...]
    action_shape: tuple[int, ...]
    action_low: tuple[float, ...]
    action_high: tuple[float, ...]
    actions_taken: int
    physics_timestep_seconds: float
    physics_substeps: int
    control_frequency_hz: float


def register_robotics_environments() -> None:
    """Explicitly register Gymnasium Robotics task IDs in this process."""
    try:
        import gymnasium_robotics
    except ImportError as error:
        raise RuntimeError("gymnasium-robotics is unavailable in this Python environment.") from error

    register_envs = getattr(gym, "register_envs", None)
    if register_envs is None:
        raise RuntimeError("Installed Gymnasium does not expose gym.register_envs().")
    register_envs(gymnasium_robotics)
    if "FetchPickAndPlace-v4" not in gym.registry:
        raise RuntimeError("Explicit Gymnasium Robotics registration did not register FetchPickAndPlace-v4.")


def make_environment(config: EnvironmentConfig, render_mode: str | None = None) -> gym.Env:
    register_robotics_environments()
    try:
        return gym.make(
            config.id,
            max_episode_steps=config.max_episode_steps,
            render_mode=render_mode,
        )
    except Exception as error:
        raise RuntimeError(f"Could not create configured environment {config.id}: {error}") from error


def assert_finite_observation(observation: Any) -> None:
    if not isinstance(observation, dict) or not observation:
        raise RuntimeError("Expected a non-empty dictionary observation from FetchPickAndPlace-v4.")
    for key, value in observation.items():
        array = np.asarray(value)
        if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
            raise RuntimeError(f"Observation field {key!r} contains non-numeric or non-finite values.")


def run_smoke(config: EnvironmentConfig, seed: int) -> SmokeResult:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    environment = make_environment(config)
    try:
        observation, _ = environment.reset(seed=seed)
        assert_finite_observation(observation)
        observation_keys = tuple(sorted(observation))

        action_space = environment.action_space
        if not isinstance(action_space, gym.spaces.Box):
            raise RuntimeError("Expected a continuous Box action space for FetchPickAndPlace-v4.")
        action_low = np.asarray(action_space.low, dtype=np.float64)
        action_high = np.asarray(action_space.high, dtype=np.float64)
        if (
            action_low.shape != action_high.shape
            or not np.isfinite(action_low).all()
            or not np.isfinite(action_high).all()
            or np.any(action_low > action_high)
        ):
            raise RuntimeError("The environment exposes invalid action bounds.")

        action = np.zeros(action_space.shape, dtype=action_space.dtype)
        if np.any(action < action_space.low) or np.any(action > action_space.high):
            raise RuntimeError("Zero action falls outside the environment's actual action bounds.")

        for action_index in range(SMOKE_ACTION_COUNT):
            observation, _, terminated, truncated, _ = environment.step(action)
            assert_finite_observation(observation)
            if terminated or truncated:
                raise RuntimeError(f"Environment ended before all {SMOKE_ACTION_COUNT} smoke actions were taken.")

        simulator = environment.unwrapped
        physics_timestep = float(simulator.model.opt.timestep)
        substeps_value = getattr(simulator, "frame_skip", None)
        if substeps_value is None:
            substeps_value = getattr(simulator, "n_substeps", None)
        if substeps_value is None:
            raise RuntimeError("Could not determine MuJoCo physics substeps from the environment.")
        substeps = int(substeps_value)
        if not np.isfinite(physics_timestep) or physics_timestep <= 0 or substeps <= 0:
            raise RuntimeError("The environment exposes invalid MuJoCo timing parameters.")

        return SmokeResult(
            environment_id=config.id,
            observation_keys=observation_keys,
            action_shape=tuple(int(size) for size in action_space.shape),
            action_low=tuple(float(value) for value in action_low.ravel()),
            action_high=tuple(float(value) for value in action_high.ravel()),
            actions_taken=SMOKE_ACTION_COUNT,
            physics_timestep_seconds=physics_timestep,
            physics_substeps=substeps,
            control_frequency_hz=1.0 / (physics_timestep * substeps),
        )
    finally:
        environment.close()


def render_rgb_diagnostic(config: EnvironmentConfig, seed: int) -> np.ndarray:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    environment = make_environment(config, render_mode="rgb_array")
    try:
        observation, _ = environment.reset(seed=seed)
        assert_finite_observation(observation)
        frame = np.asarray(environment.render())
        if frame.ndim != 3 or frame.shape[2] != 3 or not np.isfinite(frame).all():
            raise RuntimeError("RGB renderer did not return a finite HxWx3 frame.")
        if frame.dtype != np.uint8 or frame.min() < 0 or frame.max() > 255:
            raise RuntimeError("RGB renderer returned values outside the uint8 image range.")
        return frame
    finally:
        environment.close()