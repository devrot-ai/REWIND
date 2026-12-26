from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from rewind.cli import build_parser
from rewind.dynamics import (
    ACTION_FEATURE_ORDER,
    FEATURE_ALLOWLIST,
    PHYSICAL_STATE_ORDER,
    DynamicsPredictor,
    DynamicsSettings,
    EpisodeData,
    _atomic_torch_save,
    _build_examples,
    _fit_training_scalers,
    _make_network,
    _stable_internal_partition,
    _training_batch_update,
    load_predictor,
    observation_from_physical_state,
    physical_state_from_observation,
)


def _observation() -> np.ndarray:
    value = np.zeros(31, dtype=np.float32)
    value[0:3] = [0.4, 0.1, 0.5]
    value[3:6] = [0.43, 0.1, 0.45]
    value[6:9] = value[3:6] - value[0:3]
    value[9:11] = [0.02, 0.02]
    value[11:14] = [0.0, 0.0, 0.2]
    value[14:17] = [0.1, 0.0, 0.0]
    value[17:20] = [0.0, 0.0, 0.1]
    value[20:23] = [0.0, 0.0, 0.02]
    value[23:25] = [0.0, 0.0]
    value[25:28] = value[3:6]
    value[28:31] = [0.5, 0.1, 0.7]
    return value


def _episode(root: str = "root-0002000", steps: int = 4) -> EpisodeData:
    observations = np.stack([_observation() for _ in range(steps + 1)])
    for index in range(steps + 1):
        observations[index, 0] += index * 0.01
        observations[index, 3] += index * 0.005
        observations[index, 6:9] = observations[index, 3:6] - observations[index, 0:3]
        observations[index, 25:28] = observations[index, 3:6]
        observations[index, 14] += index * 0.002
    actions = np.zeros((steps, 4), dtype=np.float32)
    actions[:, 0] = np.arange(steps, dtype=np.float32) / max(steps, 1)
    return EpisodeData(
        {
            "root_scene_id": root,
            "trajectory_id": f"{root}--clean--clean",
            "episode_outcome": {"valid": True, "status": "complete", "study_success": True},
        },
        observations,
        actions,
    )


def test_physical_state_mapping_and_reconstructed_relative_position_are_consistent() -> None:
    observation = _observation()
    physical = physical_state_from_observation(observation)
    assert len(PHYSICAL_STATE_ORDER) == physical.shape[0] == 22
    np.testing.assert_allclose(physical[11:14], observation[14:17] + observation[20:23])

    projected = observation_from_physical_state(physical, observation)
    np.testing.assert_allclose(projected[6:9], projected[3:6] - projected[0:3], atol=1e-7)
    np.testing.assert_array_equal(projected[25:28], projected[3:6])
    np.testing.assert_array_equal(projected[28:31], observation[28:31])


def test_root_holdout_is_stable_disjoint_and_root_grouped() -> None:
    roots = [f"root-{index:07d}" for index in range(30)]
    first = _stable_internal_partition(roots, 0.2)
    second = _stable_internal_partition(list(reversed(roots)), 0.2)
    assert first == second
    training_roots, validation_roots, _ = first
    assert len(validation_roots) == 6
    assert len(training_roots) == 24
    assert set(training_roots).isdisjoint(validation_roots)
    assert set(training_roots) | set(validation_roots) == set(roots)


def test_architecture_and_training_values_are_configurable() -> None:
    settings = DynamicsSettings(
        mlp_hidden_sizes=(96, 48),
        gru_hidden_size=32,
        history_length=4,
        learning_rate=0.0005,
        batch_size=32,
    )
    assert settings.mlp_hidden_sizes == (96, 48)
    assert settings.gru_hidden_size == 32
    assert settings.history_length == 4
    assert settings.learning_rate == 0.0005
    assert settings.batch_size == 32


def test_configured_gru_rollout_uses_shorter_history() -> None:
    torch = pytest.importorskip("torch")
    settings = DynamicsSettings(mlp_hidden_sizes=(96, 48), gru_hidden_size=32, history_length=4)
    network = _make_network("gru", settings)
    scaler = {
        "observation_mean": [0.0] * 31,
        "observation_scale": [1.0] * 31,
        "normalized_delta_mean": [0.0] * 22,
        "normalized_delta_scale": [1.0] * 22,
    }
    predictor = DynamicsPredictor("gru", scaler=scaler, network=network, history_length=4)
    initial = np.stack([_observation(), _observation()])
    previous_actions = np.zeros((1, 4), dtype=np.float32)
    proposed_actions = np.zeros((2, 4), dtype=np.float32)
    rollout = predictor.rollout(initial, previous_actions, proposed_actions)
    assert rollout.shape == (3, 31)
    assert np.isfinite(rollout).all()


def test_simple_baselines_and_recursive_rollout_are_public_observation_only() -> None:
    state = _observation()
    actions = np.zeros((3, 4), dtype=np.float32)
    empty_history = np.empty((0, 4), dtype=np.float32)
    persist = DynamicsPredictor("persistence")
    constant_velocity = DynamicsPredictor("constant_velocity", control_period_s=0.04)

    persisted = persist.rollout(state[None, :], empty_history, actions)
    constant = constant_velocity.rollout(state[None, :], empty_history, actions)
    np.testing.assert_allclose(persisted[:, 3:6], np.repeat(state[None, 3:6], 4, axis=0))
    assert constant[1, 3] > state[3]
    assert not np.allclose(constant[1], state)
    assert "future_observations" not in inspect.signature(persist.rollout).parameters


def test_training_examples_mask_episode_start_and_exclude_future_commands() -> None:
    episode = _episode(steps=5)
    scaler = _fit_training_scalers([episode])
    sequences, targets, _ = _build_examples([episode], scaler, history_length=8)
    assert sequences.shape == (5, 8, 36)
    assert targets.shape == (5, 22)
    assert sequences[0, :-1, 35].sum() == 0
    assert sequences[0, -1, 35] == 1
    np.testing.assert_array_equal(sequences[2, -1, 31:35], episode.requested_actions[2])

    changed = _episode(steps=5)
    changed.requested_actions[3:] = 1.0
    changed.observations[4:, 0] += 5.0
    changed.observations[4:, 6:9] = changed.observations[4:, 3:6] - changed.observations[4:, 0:3]
    changed.observations[4:, 25:28] = changed.observations[4:, 3:6]
    changed_sequences, changed_targets, _ = _build_examples([changed], scaler, history_length=8)
    np.testing.assert_array_equal(changed_sequences[2], sequences[2])
    np.testing.assert_array_equal(changed_targets[2], targets[2])


def test_tiny_mlp_batch_overfits_with_finite_clipped_gradients() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(2026)
    settings = DynamicsSettings()
    network = _make_network("mlp", settings)
    clean_episode = _episode(steps=4)
    scaler = _fit_training_scalers([clean_episode])
    sequences, targets_array, _ = _build_examples([clean_episode], scaler, history_length=8)
    inputs = torch.from_numpy(sequences[:, -1, :35])
    targets = torch.from_numpy(targets_array)
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.01)
    loss_function = torch.nn.MSELoss()
    with torch.no_grad():
        initial_loss = float(loss_function(network(inputs), targets).item())
    for _ in range(100):
        _, norm = _training_batch_update(network, optimizer, loss_function, inputs, targets, 1.0)
        assert np.isfinite(norm)
    with torch.no_grad():
        final_loss = float(loss_function(network(inputs), targets).item())
    assert final_loss < initial_loss * 0.2


def test_save_load_reproduces_learned_prediction(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from rewind.dynamics import DYNAMICS_SCHEMA_ID

    settings = DynamicsSettings()
    torch.manual_seed(14)
    network = _make_network("mlp", settings)
    scaler = {
        "observation_mean": [0.0] * 31,
        "observation_scale": [1.0] * 31,
        "normalized_delta_mean": [0.0] * 22,
        "normalized_delta_scale": [1.0] * 22,
    }
    payload = {
        "schema_id": DYNAMICS_SCHEMA_ID,
        "model_type": "mlp",
        "state_dict": network.state_dict(),
        "feature_order": list(FEATURE_ALLOWLIST),
        "physical_state_order": list(PHYSICAL_STATE_ORDER),
        "action_feature_order": list(ACTION_FEATURE_ORDER),
        "scaler": scaler,
        "frozen_split_checksum_sha256": "frozen-split-checksum",
        "internal_root_partition": {
            "training_root_scene_ids": ["root-train"],
            "validation_root_scene_ids": ["root-validation"],
            "checksum_sha256": "holdout-checksum",
        },
        "history_length": 8,
        "model_settings": settings.to_dict(),
        "control_period_s": 0.04,
        "action_low": [-1.0] * 4,
        "action_high": [1.0] * 4,
        "future_applied_actions_used": False,
        "disturbance_metadata_used_as_input": False,
    }
    checkpoint_path = tmp_path / "model.pt"
    _atomic_torch_save(checkpoint_path, payload)
    restored, loaded = load_predictor(checkpoint_path)
    original = DynamicsPredictor("mlp", scaler=scaler, network=network)
    observation = _observation()
    action = np.asarray([0.1, -0.2, 0.0, 0.5], dtype=np.float32)
    before = original.predict_step(observation[None, :], np.empty((0, 4), dtype=np.float32), action)
    after = restored.predict_step(observation[None, :], np.empty((0, 4), dtype=np.float32), action)
    np.testing.assert_array_equal(before, after)
    assert loaded["frozen_split_checksum_sha256"] == "frozen-split-checksum"


def test_phase05_cli_commands_are_exposed() -> None:
    train = build_parser().parse_args(["train-dynamics", "--model", "gru", "--profile", "smoke"])
    evaluation = build_parser().parse_args(["eval-dynamics", "--split", "validation"])
    assert train.command == "train-dynamics"
    assert train.model == "gru"
    assert train.profile == "smoke"
    assert evaluation.command == "eval-dynamics"
    assert evaluation.split == "validation"