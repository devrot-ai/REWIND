from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from rewind.config import load_config
from rewind.environment import make_environment
from rewind.simulator import (
    SimulatorAdapter,
    SimulatorSnapshot,
    capture_physics_states,
    compare_observations,
)

ROOT = Path(__file__).parents[1]


def make_adapter() -> SimulatorAdapter:
    config = load_config(ROOT / "configs" / "default.toml")
    return SimulatorAdapter(make_environment(config), config)


def capture_after_steps(adapter: SimulatorAdapter, seed: int = 100) -> tuple[dict[str, np.ndarray], SimulatorSnapshot]:
    observation, _ = adapter.environment.reset(seed=seed)
    action = np.zeros(adapter.environment.action_space.shape, dtype=np.float32)
    action_prefix = []
    for _ in range(4):
        observation, _, terminated, truncated, _ = adapter.environment.step(action)
        assert not terminated
        assert not truncated
        action_prefix.append(action.copy())
    snapshot = adapter.capture(
        seed=seed,
        last_observation=observation,
        pending_actions=[action],
        action_prefix=action_prefix,
        disturbance_schedule=[],
    )
    return observation, snapshot


def test_snapshot_round_trip_replays_same_action_suffix_with_full_precision(tmp_path: Path) -> None:
    source = make_adapter()
    try:
        observation, snapshot = capture_after_steps(source)
        assert snapshot.arrays["integration_state"].dtype == np.float64
        assert snapshot.arrays["full_physics_state"].dtype == np.float64
        assert snapshot.metadata["step_counter"] == 4
        assert snapshot.metadata["remaining_horizon"] == 96
        assert snapshot.arrays["pending_actions"].shape == (1, 4)

        path = tmp_path / "snapshot.npz"
        snapshot.save(path)
        loaded = SimulatorSnapshot.load(path)
        assert loaded.digest() == snapshot.digest()

        branch, restored_observation = source.fork(loaded, restore_method="action_prefix_replay")
        try:
            assert compare_observations(restored_observation, observation)[0] is None
            assert branch.environment._elapsed_steps == 4
            action = np.asarray([0.1, -0.2, 0.05, 0.0], dtype=np.float32)
            for _ in range(8):
                original = source.environment.step(action)
                replayed = branch.environment.step(action)
                mismatch, error = compare_observations(replayed[0], original[0])
                assert mismatch is None, f"{mismatch}: max error {error:.3g}"
                assert abs(float(replayed[1]) - float(original[1])) <= 1e-8
                assert replayed[2:4] == original[2:4]
                assert bool(replayed[4].get("is_success")) == bool(original[4].get("is_success"))
                original_state = capture_physics_states(source)
                replay_state = capture_physics_states(branch)
                assert np.allclose(
                    replay_state["integration_state"], original_state["integration_state"], rtol=0.0, atol=1e-8
                )
                assert np.allclose(
                    replay_state["full_physics_state"], original_state["full_physics_state"], rtol=0.0, atol=1e-8
                )
        finally:
            branch.close()
    finally:
        source.close()


def test_fork_restores_mutable_model_parameters_before_next_step() -> None:
    source = make_adapter()
    try:
        observation, _ = source.environment.reset(seed=100)
        source.simulator.model.geom_friction[0, 0] *= 1.25
        action = np.zeros(source.environment.action_space.shape, dtype=np.float32)
        action_prefix = []
        for _ in range(4):
            observation, _, _, _, _ = source.environment.step(action)
            action_prefix.append(action.copy())
        snapshot = source.capture(seed=100, last_observation=observation, action_prefix=action_prefix)
        expected_friction = snapshot.arrays["model__geom_friction"].copy()

        branch, _ = source.fork(snapshot, restore_method="action_prefix_replay")
        try:
            assert np.array_equal(branch.simulator.model.geom_friction, expected_friction)
            original = source.environment.step(action)
            replayed = branch.environment.step(action)
            assert compare_observations(replayed[0], original[0])[0] is None
            assert abs(float(replayed[1]) - float(original[1])) <= 1e-8
            assert np.allclose(
                capture_physics_states(branch)["full_physics_state"],
                capture_physics_states(source)["full_physics_state"],
                rtol=0.0,
                atol=1e-8,
            )
        finally:
            branch.close()
    finally:
        source.close()


@pytest.mark.parametrize("metadata_key,value", [("model_fingerprint", "sha256:invalid"), ("versions", {})])
def test_restore_rejects_incompatible_fingerprint_or_versions(metadata_key: str, value: object) -> None:
    source = make_adapter()
    try:
        observation, snapshot = capture_after_steps(source)
        metadata = deepcopy(snapshot.metadata)
        metadata[metadata_key] = value
        incompatible = SimulatorSnapshot(metadata, snapshot.arrays)

        with pytest.raises(ValueError, match="incompatible|fingerprint"):
            source.fork(incompatible)
    finally:
        source.close()


def test_snapshot_loader_rejects_object_arrays_without_pickle(tmp_path: Path) -> None:
    path = tmp_path / "untrusted.npz"
    np.savez_compressed(path, metadata=np.asarray("{}"), payload=np.asarray([{"unsafe": True}], dtype=object))

    with pytest.raises(ValueError, match="Could not safely read simulator snapshot"):
        SimulatorSnapshot.load(path)


def test_branching_does_not_mutate_origin_or_sibling_branch() -> None:
    source = make_adapter()
    branch_a = None
    branch_b = None
    try:
        observation, snapshot = capture_after_steps(source)
        origin_digest = snapshot.digest()
        source_prefix = snapshot.arrays["action_prefix"]
        source_state = source.capture(
            seed=100, last_observation=observation, action_prefix=source_prefix
        ).digest()
        branch_a, _ = source.fork(snapshot, restore_method="action_prefix_replay")
        branch_b, _ = source.fork(snapshot, restore_method="action_prefix_replay")
        action_a = np.asarray([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
        action_b = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        branch_a.environment.step(action_a)
        branch_a_observation = branch_a.simulator._get_obs()
        branch_prefix = np.concatenate((source_prefix, action_a.reshape(1, -1)), axis=0)
        branch_a_digest = branch_a.capture(
            seed=100, last_observation=branch_a_observation, action_prefix=branch_prefix
        ).digest()
        for _ in range(5):
            branch_b.environment.step(action_b)
        branch_a_observation_after = branch_a.simulator._get_obs()
        branch_a_after = branch_a.capture(
            seed=100, last_observation=branch_a_observation_after, action_prefix=branch_prefix
        ).digest()

        assert branch_a_digest == branch_a_after
        assert snapshot.digest() == origin_digest
        assert source.capture(
            seed=100, last_observation=observation, action_prefix=source_prefix
        ).digest() == source_state
    finally:
        if branch_a is not None:
            branch_a.close()
        if branch_b is not None:
            branch_b.close()
        source.close()