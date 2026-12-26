from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import html
import json
import math
import os
from pathlib import Path
import random
import time
import tomllib
from typing import Any, Mapping, Sequence

import numpy as np

from rewind.episode_store import (
    FEATURE_ALLOWLIST,
    FEATURE_SCHEMA_ID,
    STORE_SCHEMA_ID,
    derive_model_inputs,
    read_jsonl,
    verify_split_manifest,
)

DYNAMICS_SCHEMA_ID = "rewind-dynamics-v1"
ACTION_FEATURE_ORDER = ("requested_x", "requested_y", "requested_z", "requested_gripper")
PHYSICAL_STATE_ORDER = (
    "gripper_position_x_m",
    "gripper_position_y_m",
    "gripper_position_z_m",
    "cube_position_x_m",
    "cube_position_y_m",
    "cube_position_z_m",
    "finger_position_left_m",
    "finger_position_right_m",
    "cube_rotation_euler_x_rad",
    "cube_rotation_euler_y_rad",
    "cube_rotation_euler_z_rad",
    "cube_linear_velocity_x_m_s",
    "cube_linear_velocity_y_m_s",
    "cube_linear_velocity_z_m_s",
    "cube_angular_velocity_x_rad_s",
    "cube_angular_velocity_y_rad_s",
    "cube_angular_velocity_z_rad_s",
    "gripper_linear_velocity_x_m_s",
    "gripper_linear_velocity_y_m_s",
    "gripper_linear_velocity_z_m_s",
    "finger_velocity_left_m_s",
    "finger_velocity_right_m_s",
)
ROTATION_STATE_SLICE = slice(8, 11)
PUBLIC_OBSERVATION_WIDTH = 31
PHYSICAL_STATE_WIDTH = len(PHYSICAL_STATE_ORDER)
MODEL_INPUT_WIDTH = PUBLIC_OBSERVATION_WIDTH + len(ACTION_FEATURE_ORDER)
GRU_INPUT_WIDTH = MODEL_INPUT_WIDTH + 1
DEFAULT_DATASET = Path("artifacts/datasets/phase04-pilot-final-20261226")
DEFAULT_DYNAMICS_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "dynamics.toml"


class DynamicsError(ValueError):
    """Raised when dynamics data, configuration, or checkpoints violate the model contract."""


@dataclass(frozen=True)
class DynamicsSettings:
    mlp_hidden_sizes: tuple[int, int] = (128, 128)
    gru_hidden_size: int = 64
    history_length: int = 8
    learning_rate: float = 0.001
    batch_size: int = 64
    gradient_clip_norm: float = 1.0
    early_stopping_patience: int = 8
    smoke_epochs: int = 3
    research_epochs: int = 100
    smoke_max_examples_per_epoch: int = 4096
    seed: int = 20261226
    internal_validation_fraction: float = 0.2
    horizons: tuple[int, ...] = (1, 5, 10, 20)
    max_windows: int = 64
    near_contact_threshold_m: float = 0.06

    def __post_init__(self) -> None:
        if len(self.mlp_hidden_sizes) != 2 or any(width <= 0 for width in self.mlp_hidden_sizes):
            raise ValueError("mlp_hidden_sizes must contain two positive widths.")
        if self.gru_hidden_size <= 0 or self.history_length <= 0:
            raise ValueError("GRU hidden size and history length must be positive.")
        if (
            not math.isfinite(self.learning_rate)
            or not math.isfinite(self.gradient_clip_norm)
            or self.learning_rate <= 0
            or self.batch_size <= 0
            or self.gradient_clip_norm <= 0
        ):
            raise ValueError("Learning rate, batch size, and gradient clip norm must be positive.")
        if self.early_stopping_patience <= 0 or self.smoke_epochs <= 0 or self.research_epochs <= 0:
            raise ValueError("Epoch and patience settings must be positive.")
        if self.smoke_max_examples_per_epoch <= 0 or self.max_windows <= 0:
            raise ValueError("Training example and evaluation window limits must be positive.")
        if not 0 < self.internal_validation_fraction < 1:
            raise ValueError("internal_validation_fraction must be between zero and one.")
        if self.horizons != (1, 5, 10, 20):
            raise ValueError("The frozen evaluation horizons are 1, 5, 10, and 20 steps.")
        if not math.isfinite(self.near_contact_threshold_m) or self.near_contact_threshold_m <= 0:
            raise ValueError("near_contact_threshold_m must be positive and finite.")

    def to_dict(self) -> dict[str, Any]:
        result = dict(self.__dict__)
        result["mlp_hidden_sizes"] = list(self.mlp_hidden_sizes)
        result["horizons"] = list(self.horizons)
        return result


@dataclass(frozen=True)
class EpisodeData:
    record: dict[str, Any]
    observations: np.ndarray
    requested_actions: np.ndarray


@dataclass(frozen=True)
class RolloutWindow:
    root_scene_id: str
    trajectory_id: str
    start_state_index: int
    initial_observations: np.ndarray
    previous_requested_actions: np.ndarray
    proposed_actions: np.ndarray
    future_observations_for_scoring_only: np.ndarray
    near_contact_proxy: bool
    episode_failure: bool


def load_dynamics_settings(path: Path = DEFAULT_DYNAMICS_CONFIG) -> DynamicsSettings:
    try:
        with Path(path).open("rb") as file:
            document = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise DynamicsError(f"Cannot load dynamics configuration {path}: {error}") from error
    try:
        model = document["model"]
        training = document["training"]
        evaluation = document["evaluation"]
        hidden = tuple(int(value) for value in model["mlp_hidden_sizes"])
        horizons = tuple(int(value) for value in evaluation["horizons"])
        if len(hidden) != 2:
            raise ValueError("mlp_hidden_sizes must have two values.")
        return DynamicsSettings(
            mlp_hidden_sizes=(hidden[0], hidden[1]),
            gru_hidden_size=int(model["gru_hidden_size"]),
            history_length=int(model["history_length"]),
            learning_rate=float(training["learning_rate"]),
            batch_size=int(training["batch_size"]),
            gradient_clip_norm=float(training["gradient_clip_norm"]),
            early_stopping_patience=int(training["early_stopping_patience"]),
            smoke_epochs=int(training["smoke_epochs"]),
            research_epochs=int(training["research_epochs"]),
            smoke_max_examples_per_epoch=int(training["smoke_max_examples_per_epoch"]),
            seed=int(training["seed"]),
            internal_validation_fraction=float(training["internal_validation_fraction"]),
            horizons=(horizons[0], horizons[1], horizons[2], horizons[3]),
            max_windows=int(evaluation["max_windows"]),
            near_contact_threshold_m=float(evaluation["near_contact_threshold_m"]),
        )
    except (KeyError, TypeError, ValueError, IndexError) as error:
        raise DynamicsError(f"Invalid dynamics configuration: {error}") from error


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            'Dynamics training requires the optional CPU PyTorch extra. Install with '
            'python -m pip install --index-url https://download.pytorch.org/whl/cpu '
            '--extra-index-url https://pypi.org/simple "torch>=2.2,<3".'
        ) from error
    return torch


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _stable_internal_partition(
    training_root_ids: Sequence[str], validation_fraction: float
) -> tuple[list[str], list[str], str]:
    roots = sorted(set(training_root_ids))
    if len(roots) < 3:
        raise DynamicsError("At least three collected training roots are required for a root-disjoint holdout.")
    validation_count = max(1, math.ceil(len(roots) * validation_fraction))
    validation_roots = sorted(
        roots,
        key=lambda root_id: hashlib.sha256(f"rewind-phase05-train-holdout-v1:{root_id}".encode("utf-8")).hexdigest(),
    )[:validation_count]
    validation_set = set(validation_roots)
    training_roots = [root_id for root_id in roots if root_id not in validation_set]
    partition = {
        "schema_id": "rewind-phase05-training-root-holdout-v1",
        "selection_rule": "SHA-256 rank within frozen train roots; first ceil(fraction * roots) reserved for validation",
        "validation_fraction": validation_fraction,
        "training_root_scene_ids": training_roots,
        "validation_root_scene_ids": validation_roots,
    }
    if not training_roots or not validation_roots:
        raise DynamicsError("Root-level internal holdout produced an empty training or validation group.")
    return training_roots, validation_roots, _canonical_sha256(partition)


def _load_training_episodes(dataset_directory: Path) -> tuple[dict[str, Any], dict[str, Any], list[EpisodeData]]:
    directory = Path(dataset_directory).resolve()
    try:
        store = json.loads((directory / "store.json").read_text(encoding="utf-8"))
        split_manifest = json.loads((directory / "splits.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DynamicsError(f"Cannot load the episode store at {directory}: {error}") from error
    if store.get("schema_id") != STORE_SCHEMA_ID or store.get("feature_schema_id") != FEATURE_SCHEMA_ID:
        raise DynamicsError("Dynamics training requires the versioned Fetch episode-store feature schema.")
    if not verify_split_manifest(split_manifest):
        raise DynamicsError("Frozen root split manifest checksum verification failed.")
    split_lookup = {row["root_scene_id"]: row["split"] for row in split_manifest["roots"]}
    episodes: list[EpisodeData] = []
    for entry in read_jsonl(directory / "manifest.jsonl"):
        root_id = entry.get("root_scene_id")
        if entry.get("split") != "train":
            continue
        if split_lookup.get(root_id) != "train":
            raise DynamicsError(f"Training trajectory {entry.get('trajectory_id')} has a non-training root.")
        outcome = entry.get("episode_outcome") or {}
        if outcome.get("valid") is not True or outcome.get("status") != "complete":
            continue
        arrays_path = directory / str(entry.get("arrays_path", ""))
        try:
            with np.load(arrays_path, allow_pickle=False) as archive:
                observations = np.asarray(archive["observations"], dtype=np.float32)
                requested_actions = np.asarray(archive["requested_actions"], dtype=np.float32)
        except (OSError, KeyError, ValueError) as error:
            raise DynamicsError(f"Cannot read public transition arrays for {entry.get('trajectory_id')}: {error}") from error
        if (
            observations.ndim != 2
            or observations.shape[1] != PUBLIC_OBSERVATION_WIDTH
            or requested_actions.shape != (observations.shape[0] - 1, 4)
            or observations.shape[0] < 2
            or not np.isfinite(observations).all()
            or not np.isfinite(requested_actions).all()
        ):
            raise DynamicsError(f"Invalid observation/action alignment in trajectory {entry.get('trajectory_id')}.")
        # The model accepts only the positive public-observation allowlist and requested commands.
        public = derive_model_inputs(observations).copy()
        if not np.allclose(public[:, 6:9], public[:, 3:6] - public[:, 0:3], atol=2e-5, rtol=0):
            raise DynamicsError(f"Relative-position features are inconsistent in {entry.get('trajectory_id')}.")
        if not np.allclose(public[:, 25:28], public[:, 3:6], atol=2e-5, rtol=0):
            raise DynamicsError(f"Achieved-goal features are inconsistent in {entry.get('trajectory_id')}.")
        episodes.append(EpisodeData(entry, public, requested_actions))
    if not episodes:
        raise DynamicsError("The store has no complete training-split episodes.")
    return store, split_manifest, episodes


def physical_state_from_observation(observation: np.ndarray) -> np.ndarray:
    """Map public FetchState features to named independent physical state values."""
    values = np.asarray(observation, dtype=np.float32)
    if values.shape[-1] != PUBLIC_OBSERVATION_WIDTH or not np.isfinite(values).all():
        raise DynamicsError("Physical state conversion requires finite 31-feature public observations.")
    cube_velocity = values[..., 14:17] + values[..., 20:23]
    return np.concatenate(
        (
            values[..., 0:3],
            values[..., 3:6],
            values[..., 9:11],
            values[..., 11:14],
            cube_velocity,
            values[..., 17:20],
            values[..., 20:23],
            values[..., 23:25],
        ),
        axis=-1,
    ).astype(np.float32, copy=False)


def _wrap_angles(values: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(values), np.cos(values)).astype(np.float32)


def physical_state_delta(current: np.ndarray, following: np.ndarray) -> np.ndarray:
    current_state = physical_state_from_observation(current)
    next_state = physical_state_from_observation(following)
    delta = next_state - current_state
    delta[..., ROTATION_STATE_SLICE] = _wrap_angles(delta[..., ROTATION_STATE_SLICE])
    return delta.astype(np.float32)


def observation_from_physical_state(state: np.ndarray, template: np.ndarray) -> np.ndarray:
    physical = np.asarray(state, dtype=np.float32)
    previous = np.asarray(template, dtype=np.float32)
    if physical.shape != (PHYSICAL_STATE_WIDTH,) or previous.shape != (PUBLIC_OBSERVATION_WIDTH,):
        raise DynamicsError("Predicted state and template have incompatible public feature widths.")
    result = previous.copy()
    gripper_position = physical[0:3]
    cube_position = physical[3:6]
    gripper_velocity = physical[17:20]
    cube_velocity = physical[11:14]
    result[0:3] = gripper_position
    result[3:6] = cube_position
    result[6:9] = cube_position - gripper_position
    result[9:11] = physical[6:8]
    result[11:14] = _wrap_angles(physical[8:11])
    result[14:17] = cube_velocity - gripper_velocity
    result[17:20] = physical[14:17]
    result[20:23] = gripper_velocity
    result[23:25] = physical[20:22]
    result[25:28] = cube_position
    if not np.isfinite(result).all():
        raise DynamicsError("Predicted public observation contains non-finite values.")
    return result


def _fit_training_scalers(episodes: Sequence[EpisodeData]) -> dict[str, Any]:
    observation_rows = []
    delta_rows = []
    for episode in episodes:
        observation_rows.append(derive_model_inputs(episode.observations[:-1]).astype(np.float64))
        delta_rows.append(physical_state_delta(episode.observations[:-1], episode.observations[1:]).astype(np.float64))
    inputs = np.concatenate(observation_rows, axis=0)
    deltas = np.concatenate(delta_rows, axis=0)
    input_mean = inputs.mean(axis=0)
    input_scale = inputs.std(axis=0)
    delta_mean = deltas.mean(axis=0)
    delta_scale = deltas.std(axis=0)
    input_scale[input_scale <= 1e-12] = 1.0
    delta_scale[delta_scale <= 1e-12] = 1.0
    return {
        "schema_id": "rewind-dynamics-training-scaler-v1",
        "fit_root_group": "internal_training_roots_only",
        "observation_feature_order": list(FEATURE_ALLOWLIST),
        "physical_state_order": list(PHYSICAL_STATE_ORDER),
        "observation_mean": input_mean.tolist(),
        "observation_scale": input_scale.tolist(),
        "normalized_delta_mean": delta_mean.tolist(),
        "normalized_delta_scale": delta_scale.tolist(),
        "training_observation_count": int(inputs.shape[0]),
        "training_transition_count": int(deltas.shape[0]),
        "training_root_scene_ids": sorted({str(item.record["root_scene_id"]) for item in episodes}),
        "training_trajectory_ids": sorted({str(item.record["trajectory_id"]) for item in episodes}),
    }


def _build_examples(
    episodes: Sequence[EpisodeData],
    scaler: Mapping[str, Any],
    history_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sample_count = sum(len(item.requested_actions) for item in episodes)
    sequences = np.zeros((sample_count, history_length, GRU_INPUT_WIDTH), dtype=np.float32)
    targets = np.empty((sample_count, PHYSICAL_STATE_WIDTH), dtype=np.float32)
    cursor = 0
    input_mean = np.asarray(scaler["observation_mean"], dtype=np.float32)
    input_scale = np.asarray(scaler["observation_scale"], dtype=np.float32)
    delta_mean = np.asarray(scaler["normalized_delta_mean"], dtype=np.float32)
    delta_scale = np.asarray(scaler["normalized_delta_scale"], dtype=np.float32)
    for episode in episodes:
        normalized_observations = (episode.observations - input_mean) / input_scale
        deltas = physical_state_delta(episode.observations[:-1], episode.observations[1:])
        normalized_deltas = (deltas - delta_mean) / delta_scale
        for transition_index, action in enumerate(episode.requested_actions):
            first = max(0, transition_index - history_length + 1)
            valid_count = transition_index - first + 1
            destination = history_length - valid_count
            row = sequences[cursor]
            row[destination:, :PUBLIC_OBSERVATION_WIDTH] = normalized_observations[first : transition_index + 1]
            row[destination:, PUBLIC_OBSERVATION_WIDTH:MODEL_INPUT_WIDTH] = episode.requested_actions[
                first : transition_index + 1
            ]
            row[destination:, MODEL_INPUT_WIDTH] = 1.0
            targets[cursor] = normalized_deltas[transition_index]
            cursor += 1
    if cursor != sample_count or not np.isfinite(sequences).all() or not np.isfinite(targets).all():
        raise DynamicsError("Training examples are incomplete or contain non-finite values.")
    return sequences, targets, sequences[:, -1, :MODEL_INPUT_WIDTH].copy()


def _make_network(model_type: str, settings: DynamicsSettings) -> Any:
    torch = _require_torch()
    nn = torch.nn
    if model_type == "mlp":
        class ResidualMLP(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.Sequential(
                    nn.Linear(MODEL_INPUT_WIDTH, settings.mlp_hidden_sizes[0]),
                    nn.ReLU(),
                    nn.Linear(settings.mlp_hidden_sizes[0], settings.mlp_hidden_sizes[1]),
                    nn.ReLU(),
                    nn.Linear(settings.mlp_hidden_sizes[1], PHYSICAL_STATE_WIDTH),
                )

            def forward(self, inputs: Any) -> Any:
                return self.layers(inputs)

        return ResidualMLP()
    if model_type == "gru":
        class HistoryGRU(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.recurrent = nn.GRU(MODEL_INPUT_WIDTH, settings.gru_hidden_size, batch_first=True)
                self.output = nn.Linear(settings.gru_hidden_size, PHYSICAL_STATE_WIDTH)

            def forward(self, inputs: Any) -> Any:
                sequence = inputs[..., :MODEL_INPUT_WIDTH]
                valid_mask = inputs[..., MODEL_INPUT_WIDTH] > 0.5
                batch_size = sequence.shape[0]
                hidden = torch.zeros(1, batch_size, settings.gru_hidden_size, dtype=sequence.dtype, device=sequence.device)
                for step in range(sequence.shape[1]):
                    _, proposed_hidden = self.recurrent(sequence[:, step : step + 1, :], hidden)
                    active = valid_mask[:, step].view(1, batch_size, 1)
                    hidden = torch.where(active, proposed_hidden, hidden)
                return self.output(hidden[-1])

        return HistoryGRU()
    raise DynamicsError("model_type must be 'mlp' or 'gru'.")


class DynamicsPredictor:
    """Observation-only predictor; rollouts feed each prediction into the next step."""

    def __init__(
        self,
        model_type: str,
        *,
        scaler: Mapping[str, Any] | None = None,
        network: Any | None = None,
        control_period_s: float = 0.04,
        action_low: Sequence[float] = (-1.0, -1.0, -1.0, -1.0),
        action_high: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
        history_length: int = 8,
    ) -> None:
        if model_type not in {"mlp", "gru", "persistence", "constant_velocity"}:
            raise DynamicsError(f"Unsupported dynamics predictor: {model_type}.")
        self.model_type = model_type
        self.scaler = dict(scaler or {})
        self.network = network
        self.control_period_s = float(control_period_s)
        self.action_low = np.asarray(action_low, dtype=np.float32)
        self.action_high = np.asarray(action_high, dtype=np.float32)
        self.history_length = int(history_length)
        if (
            not math.isfinite(self.control_period_s)
            or self.control_period_s <= 0
            or self.action_low.shape != (4,)
            or self.action_high.shape != (4,)
            or np.any(self.action_low > self.action_high)
            or self.history_length <= 0
        ):
            raise DynamicsError("Predictor runtime values do not match the Phase 05 contract.")
        if model_type in {"mlp", "gru"} and (self.network is None or not self.scaler):
            raise DynamicsError("Learned predictors require model weights and their training-only scaler.")

    def _validate_inputs(
        self,
        history_observations: np.ndarray,
        history_actions: np.ndarray,
        proposed_action: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        observations = np.asarray(history_observations, dtype=np.float32)
        actions = np.asarray(history_actions, dtype=np.float32)
        command = np.asarray(proposed_action, dtype=np.float32)
        if (
            observations.ndim != 2
            or not 1 <= observations.shape[0] <= self.history_length
            or observations.shape[1] != 31
        ):
            raise DynamicsError(
                f"Initial history must contain one to {self.history_length} public 31-feature observations."
            )
        if actions.shape != (observations.shape[0] - 1, 4) or command.shape != (4,):
            raise DynamicsError("Past commands must align to all but the last history state and proposed action is width four.")
        if not np.isfinite(observations).all() or not np.isfinite(actions).all() or not np.isfinite(command).all():
            raise DynamicsError("Predictor inputs must be finite.")
        if not np.allclose(observations[:, 6:9], observations[:, 3:6] - observations[:, 0:3], atol=2e-5, rtol=0):
            raise DynamicsError("Input object-relative position must equal cube position minus gripper position.")
        if not np.allclose(observations[:, 25:28], observations[:, 3:6], atol=2e-5, rtol=0):
            raise DynamicsError("Input achieved_goal must equal the observed cube position.")
        return observations, actions, command

    def predict_step(
        self,
        history_observations: np.ndarray,
        history_actions: np.ndarray,
        proposed_action: np.ndarray,
    ) -> np.ndarray:
        observations, past_actions, command = self._validate_inputs(
            history_observations, history_actions, proposed_action
        )
        if np.any(command < self.action_low - 1e-6) or np.any(command > self.action_high + 1e-6):
            raise DynamicsError("Proposed command is outside the store's recorded action bounds.")
        current = observations[-1]
        current_state = physical_state_from_observation(current)
        if self.model_type == "persistence":
            next_state = current_state.copy()
        elif self.model_type == "constant_velocity":
            next_state = current_state.copy()
            next_state[0:3] += current_state[17:20] * self.control_period_s
            next_state[3:6] += current_state[11:14] * self.control_period_s
            next_state[6:8] += current_state[20:22] * self.control_period_s
            next_state[8:11] = _wrap_angles(
                current_state[8:11] + current_state[14:17] * self.control_period_s
            )
        else:
            torch = _require_torch()
            input_mean = np.asarray(self.scaler["observation_mean"], dtype=np.float32)
            input_scale = np.asarray(self.scaler["observation_scale"], dtype=np.float32)
            if self.model_type == "mlp":
                normalized = (current - input_mean) / input_scale
                row = np.concatenate((normalized, command), axis=0)
                model_input = torch.from_numpy(row[None, :].astype(np.float32))
            else:
                sequence = np.zeros((1, self.history_length, GRU_INPUT_WIDTH), dtype=np.float32)
                valid_count = observations.shape[0]
                destination = self.history_length - valid_count
                normalized_history = (observations - input_mean) / input_scale
                aligned_commands = np.concatenate((past_actions, command[None, :]), axis=0)
                sequence[0, destination:, :PUBLIC_OBSERVATION_WIDTH] = normalized_history
                sequence[0, destination:, PUBLIC_OBSERVATION_WIDTH:MODEL_INPUT_WIDTH] = aligned_commands
                sequence[0, destination:, MODEL_INPUT_WIDTH] = 1.0
                model_input = torch.from_numpy(sequence)
            self.network.eval()
            with torch.no_grad():
                normalized_delta = self.network(model_input).cpu().numpy()[0]
            delta_mean = np.asarray(self.scaler["normalized_delta_mean"], dtype=np.float32)
            delta_scale = np.asarray(self.scaler["normalized_delta_scale"], dtype=np.float32)
            next_state = current_state + normalized_delta * delta_scale + delta_mean
            next_state[ROTATION_STATE_SLICE] = _wrap_angles(next_state[ROTATION_STATE_SLICE])
        return observation_from_physical_state(next_state.astype(np.float32), current)

    def rollout(
        self,
        initial_observations: np.ndarray,
        previous_requested_actions: np.ndarray,
        proposed_actions: np.ndarray,
    ) -> np.ndarray:
        observations = np.asarray(initial_observations, dtype=np.float32)
        past_actions = np.asarray(previous_requested_actions, dtype=np.float32)
        actions = np.asarray(proposed_actions, dtype=np.float32)
        if observations.ndim != 2 or observations.shape[0] < 1 or observations.shape[1] != 31:
            raise DynamicsError("Rollout requires real initial public observations with shape [history, 31].")
        if actions.ndim != 2 or actions.shape[1] != 4 or actions.shape[0] < 1:
            raise DynamicsError("Rollout requires a non-empty proposed action sequence with shape [steps, 4].")
        if past_actions.shape != (observations.shape[0] - 1, 4):
            raise DynamicsError("Initial command history must contain one fewer command than observations.")
        if not np.isfinite(observations).all() or not np.isfinite(past_actions).all() or not np.isfinite(actions).all():
            raise DynamicsError("Rollout inputs must be finite.")
        history = [row.copy() for row in observations[-self.history_length :]]
        prior_commands = [row.copy() for row in past_actions[-max(0, len(history) - 1) :]]
        predictions = [history[-1].copy()]
        for action in actions:
            next_observation = self.predict_step(
                np.asarray(history, dtype=np.float32),
                np.asarray(prior_commands, dtype=np.float32).reshape((-1, 4)),
                action,
            )
            predictions.append(next_observation)
            history.append(next_observation)
            prior_commands.append(action.copy())
            if len(history) > self.history_length:
                history.pop(0)
                prior_commands.pop(0)
        return np.asarray(predictions, dtype=np.float32)


def _torch_sequence_examples(sequences: np.ndarray, targets: np.ndarray, model_type: str) -> tuple[np.ndarray, ...]:
    if model_type == "gru":
        return sequences, targets
    if model_type == "mlp":
        return sequences[:, -1, :MODEL_INPUT_WIDTH].copy(), targets
    raise DynamicsError("model_type must be 'mlp' or 'gru'.")


def _make_rollout_windows(
    episodes: Sequence[EpisodeData],
    root_ids: Sequence[str],
    *,
    horizon: int,
    max_windows: int,
    near_contact_threshold_m: float = 0.06,
) -> tuple[list[RolloutWindow], list[RolloutWindow]]:
    wanted_roots = set(root_ids)
    candidates_by_root: dict[str, list[RolloutWindow]] = defaultdict(list)
    for episode in episodes:
        record = episode.record
        root_id = str(record["root_scene_id"])
        if root_id not in wanted_roots or len(episode.requested_actions) < horizon:
            continue
        last_start = len(episode.requested_actions) - horizon
        starts = sorted(set((0, last_start // 2, last_start)))
        outcome = record.get("episode_outcome") or {}
        failed = outcome.get("study_success") is False
        for start in starts:
            initial_start = max(0, start - 7)
            initial = episode.observations[initial_start : start + 1].copy()
            previous = episode.requested_actions[initial_start:start].copy()
            commands = episode.requested_actions[start : start + horizon].copy()
            truth = episode.observations[start + 1 : start + horizon + 1].copy()
            relative_distance = float(np.linalg.norm(episode.observations[start, 6:9]))
            candidates_by_root[root_id].append(
                RolloutWindow(
                    root_scene_id=root_id,
                    trajectory_id=str(record["trajectory_id"]),
                    start_state_index=start,
                    initial_observations=initial,
                    previous_requested_actions=previous,
                    proposed_actions=commands,
                    future_observations_for_scoring_only=truth,
                    near_contact_proxy=relative_distance <= near_contact_threshold_m,
                    episode_failure=failed,
                )
            )
    for root_windows in candidates_by_root.values():
        root_windows.sort(key=lambda item: (item.trajectory_id, item.start_state_index))
    all_windows = [window for root in sorted(candidates_by_root) for window in candidates_by_root[root]]
    selected: list[RolloutWindow] = []
    offsets = {root: 0 for root in candidates_by_root}
    ordered_roots = sorted(candidates_by_root)
    while len(selected) < max_windows:
        progressed = False
        for root in ordered_roots:
            offset = offsets[root]
            candidates = candidates_by_root[root]
            if offset < len(candidates):
                selected.append(candidates[offset])
                offsets[root] += 1
                progressed = True
                if len(selected) >= max_windows:
                    break
        if not progressed:
            break
    if not selected:
        raise DynamicsError("No complete root-disjoint validation rollout windows have the requested horizon.")
    return selected, all_windows


def _rollout_position_error(predicted: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    cube_error_m = float(np.linalg.norm(predicted[3:6] - truth[3:6]))
    gripper_error_m = float(np.linalg.norm(predicted[0:3] - truth[0:3]))
    relative_error_m = float(np.linalg.norm(predicted[6:9] - truth[6:9]))
    return {
        "cube_position_error_cm": cube_error_m * 100.0,
        "gripper_position_error_cm": gripper_error_m * 100.0,
        "relative_position_drift_cm": relative_error_m * 100.0,
        "combined_position_error_m": (cube_error_m + gripper_error_m) / 2.0,
    }


def _mean_error_rows(rows: Sequence[Mapping[str, float]]) -> dict[str, float | int | None]:
    if not rows:
        return {
            "window_count": 0,
            "cube_position_error_cm": None,
            "gripper_position_error_cm": None,
            "relative_position_drift_cm": None,
        }
    return {
        "window_count": len(rows),
        "cube_position_error_cm": float(np.mean([row["cube_position_error_cm"] for row in rows])),
        "gripper_position_error_cm": float(np.mean([row["gripper_position_error_cm"] for row in rows])),
        "relative_position_drift_cm": float(np.mean([row["relative_position_drift_cm"] for row in rows])),
    }


def _validation_rollout_error(predictor: DynamicsPredictor, windows: Sequence[RolloutWindow], horizon: int) -> float:
    errors = []
    for window in windows:
        prediction = predictor.rollout(
            window.initial_observations,
            window.previous_requested_actions,
            window.proposed_actions[:horizon],
        )
        for step in range(1, horizon + 1):
            row = _rollout_position_error(prediction[step], window.future_observations_for_scoring_only[step - 1])
            errors.append(float(row["combined_position_error_m"]))
    if not errors:
        raise DynamicsError("Validation rollout produced no position errors.")
    return float(np.mean(errors))


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    torch = _require_torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(dict(payload), temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _training_batch_update(
    network: Any,
    optimizer: Any,
    loss_function: Any,
    batch_inputs: Any,
    batch_targets: Any,
    gradient_clip_norm: float,
) -> tuple[float, float]:
    torch = _require_torch()
    optimizer.zero_grad(set_to_none=True)
    predictions = network(batch_inputs)
    loss = loss_function(predictions, batch_targets)
    if not torch.isfinite(loss):
        raise DynamicsError("Training loss became non-finite.")
    loss.backward()
    for parameter in network.parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise DynamicsError("Training produced non-finite gradients.")
    gradient_norm = torch.nn.utils.clip_grad_norm_(network.parameters(), gradient_clip_norm)
    if not torch.isfinite(gradient_norm):
        raise DynamicsError("Gradient clipping received a non-finite gradient norm.")
    optimizer.step()
    return float(loss.detach().item()), float(gradient_norm.detach().item())


def train_dynamics(
    *,
    dataset_directory: Path,
    model_type: str,
    profile: str,
    checkpoint_path: Path,
    settings: DynamicsSettings,
    seed: int | None = None,
) -> dict[str, Any]:
    if model_type not in {"mlp", "gru"}:
        raise DynamicsError("Trainable models are 'mlp' and 'gru'.")
    if profile not in {"smoke", "research"}:
        raise DynamicsError("Training profile must be 'smoke' or 'research'.")
    torch = _require_torch()
    resolved_seed = settings.seed if seed is None else int(seed)
    if resolved_seed < 0:
        raise DynamicsError("Training seed must be non-negative.")
    random.seed(resolved_seed)
    np.random.seed(resolved_seed)
    torch.manual_seed(resolved_seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    store, split_manifest, episodes = _load_training_episodes(dataset_directory)
    roots = sorted({str(episode.record["root_scene_id"]) for episode in episodes})
    train_roots, validation_roots, partition_checksum = _stable_internal_partition(
        roots, settings.internal_validation_fraction
    )
    train_root_set = set(train_roots)
    validation_root_set = set(validation_roots)
    if train_root_set & validation_root_set:
        raise DynamicsError("Internal training and validation roots overlap.")
    training_episodes = [item for item in episodes if str(item.record["root_scene_id"]) in train_root_set]
    validation_episodes = [item for item in episodes if str(item.record["root_scene_id"]) in validation_root_set]
    scaler = _fit_training_scalers(training_episodes)
    sequences, targets, _ = _build_examples(training_episodes, scaler, settings.history_length)
    model_inputs, targets = _torch_sequence_examples(sequences, targets, model_type)
    validation_windows, all_validation_windows = _make_rollout_windows(
        validation_episodes,
        validation_roots,
        horizon=max(settings.horizons),
        max_windows=settings.max_windows,
        near_contact_threshold_m=settings.near_contact_threshold_m,
    )
    if len(model_inputs) == 0:
        raise DynamicsError("No supervised training transitions are available.")

    network = _make_network(model_type, settings)
    optimizer = torch.optim.AdamW(network.parameters(), lr=settings.learning_rate)
    loss_function = torch.nn.MSELoss()
    input_tensor = torch.from_numpy(model_inputs.astype(np.float32, copy=False))
    target_tensor = torch.from_numpy(targets.astype(np.float32, copy=False))
    rng = np.random.default_rng(resolved_seed)
    max_epochs = settings.smoke_epochs if profile == "smoke" else settings.research_epochs
    sample_limit = settings.smoke_max_examples_per_epoch if profile == "smoke" else len(model_inputs)
    best_error = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    best_state: dict[str, Any] | None = None
    epoch_rows: list[dict[str, float]] = []
    patience = min(settings.early_stopping_patience, max_epochs)
    for epoch in range(1, max_epochs + 1):
        network.train()
        permutation = rng.permutation(len(model_inputs))[: min(sample_limit, len(model_inputs))]
        batch_losses = []
        for start in range(0, len(permutation), settings.batch_size):
            indexes = permutation[start : start + settings.batch_size]
            batch_inputs = input_tensor[indexes]
            batch_targets = target_tensor[indexes]
            batch_loss, _ = _training_batch_update(
                network,
                optimizer,
                loss_function,
                batch_inputs,
                batch_targets,
                settings.gradient_clip_norm,
            )
            batch_losses.append(batch_loss)

        predictor = DynamicsPredictor(
            model_type,
            scaler=scaler,
            network=network,
            control_period_s=float(store["control_period_s"]),
            action_low=store["action_bounds"]["low"],
            action_high=store["action_bounds"]["high"],
            history_length=settings.history_length,
        )
        validation_error = _validation_rollout_error(predictor, validation_windows, horizon=5)
        train_loss = float(np.mean(batch_losses))
        epoch_rows.append({"epoch": epoch, "training_normalized_mse": train_loss, "validation_5_step_position_error_m": validation_error})
        if validation_error < best_error:
            best_error = validation_error
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {name: value.detach().cpu().clone() for name, value in network.state_dict().items()}
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None:
        raise DynamicsError("Training did not produce a finite best checkpoint.")
    network.load_state_dict(best_state)
    network.eval()
    train_ids = sorted({str(item.record["trajectory_id"]) for item in training_episodes})
    validation_ids = sorted({str(item.record["trajectory_id"]) for item in validation_episodes})
    partition = {
        "schema_id": "rewind-phase05-training-root-holdout-v1",
        "selection_rule": "SHA-256 rank within frozen train roots; first ceil(fraction * roots) reserved for validation",
        "validation_fraction": settings.internal_validation_fraction,
        "training_root_scene_ids": train_roots,
        "validation_root_scene_ids": validation_roots,
        "training_trajectory_ids": train_ids,
        "validation_trajectory_ids": validation_ids,
        "checksum_sha256": partition_checksum,
        "source_frozen_split": "train",
        "official_validation_roots_loaded": False,
        "official_test_roots_loaded": False,
    }
    checkpoint_payload = {
        "schema_id": DYNAMICS_SCHEMA_ID,
        "model_type": model_type,
        "state_dict": network.state_dict(),
        "feature_order": list(FEATURE_ALLOWLIST),
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "physical_state_order": list(PHYSICAL_STATE_ORDER),
        "action_feature_order": list(ACTION_FEATURE_ORDER),
        "scaler": scaler,
        "frozen_split_checksum_sha256": split_manifest["checksum_sha256"],
        "internal_root_partition": partition,
        "seed": resolved_seed,
        "best_epoch": best_epoch,
        "best_validation_5_step_position_error_m": best_error,
        "history_length": settings.history_length,
        "model_settings": settings.to_dict(),
        "control_period_s": float(store["control_period_s"]),
        "action_low": list(store["action_bounds"]["low"]),
        "action_high": list(store["action_bounds"]["high"]),
        "profile": profile,
        "torch_version": str(torch.__version__),
        "device": "cpu",
        "recorded_action_conditioning": True,
        "disturbance_metadata_used_as_input": False,
        "future_applied_actions_used": False,
    }
    checkpoint = Path(checkpoint_path).resolve()
    _atomic_torch_save(checkpoint, checkpoint_payload)
    summary = {
        "schema_id": DYNAMICS_SCHEMA_ID,
        "model_type": model_type,
        "profile": profile,
        "seed": resolved_seed,
        "device": "cpu",
        "training_root_count": len(train_roots),
        "internal_validation_root_count": len(validation_roots),
        "training_trajectory_count": len(training_episodes),
        "internal_validation_trajectory_count": len(validation_episodes),
        "training_transition_count": int(len(model_inputs)),
        "training_example_count_per_epoch": min(sample_limit, len(model_inputs)),
        "epochs_run": len(epoch_rows),
        "best_epoch": best_epoch,
        "best_validation_5_step_position_error_m": best_error,
        "epoch_history": epoch_rows,
        "frozen_split_checksum_sha256": split_manifest["checksum_sha256"],
        "internal_root_partition_checksum_sha256": partition_checksum,
        "scaler_fit_root_count": len(scaler["training_root_scene_ids"]),
        "scaler_fit_transition_count": scaler["training_transition_count"],
        "checkpoint_path": str(checkpoint),
        "evaluation_windows": len(validation_windows),
        "validation_source": "root-disjoint holdout from frozen train roots; frozen validation cohort is uncollected",
        "official_validation_roots_loaded": False,
        "official_test_roots_loaded": False,
        "recorded_action_conditioning": True,
        "future_action_disclosure": "Evaluation supplies the recorded future requested command sequence; it does not supply future observations or applied actions.",
        "future_applied_actions_used": False,
        "disturbance_metadata_used_as_input": False,
    }
    return summary


def load_predictor(checkpoint_path: Path) -> tuple[DynamicsPredictor, dict[str, Any]]:
    torch = _require_torch()
    try:
        checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise DynamicsError(f"Cannot safely load dynamics checkpoint: {error}") from error
    if checkpoint.get("schema_id") != DYNAMICS_SCHEMA_ID:
        raise DynamicsError("Checkpoint schema is not rewind-dynamics-v1.")
    if checkpoint.get("feature_order") != list(FEATURE_ALLOWLIST) or checkpoint.get("physical_state_order") != list(PHYSICAL_STATE_ORDER):
        raise DynamicsError("Checkpoint feature/state order differs from the frozen observation contract.")
    if checkpoint.get("future_applied_actions_used") is not False or checkpoint.get("disturbance_metadata_used_as_input") is not False:
        raise DynamicsError("Checkpoint claims forbidden simulator/intervention inputs.")
    settings = DynamicsSettings(**{
        **checkpoint["model_settings"],
        "mlp_hidden_sizes": tuple(checkpoint["model_settings"]["mlp_hidden_sizes"]),
        "horizons": tuple(checkpoint["model_settings"]["horizons"]),
    })
    network = _make_network(str(checkpoint["model_type"]), settings)
    network.load_state_dict(checkpoint["state_dict"])
    network.eval()
    predictor = DynamicsPredictor(
        str(checkpoint["model_type"]),
        scaler=checkpoint["scaler"],
        network=network,
        control_period_s=float(checkpoint["control_period_s"]),
        action_low=checkpoint["action_low"],
        action_high=checkpoint["action_high"],
        history_length=int(checkpoint["history_length"]),
    )
    return predictor, checkpoint


def find_latest_checkpoint(model_type: str, project_root: Path) -> Path:
    candidates = list((Path(project_root) / "artifacts" / "runs").glob(f"*/dynamics-{model_type}.pt"))
    if not candidates:
        raise FileNotFoundError(f"No {model_type} checkpoint found; run train-dynamics first or pass --checkpoint.")
    return max(candidates, key=lambda path: path.parent.name)


def _metrics_svg(path: Path, title: str, truth: np.ndarray, rollouts: Mapping[str, np.ndarray]) -> None:
    width, height = 760, 420
    margin_left, margin_right, margin_top, margin_bottom = 75, 35, 55, 60
    actual = truth[:, 5]
    series = {"observed failure trace": actual}
    for name, rollout in rollouts.items():
        series[name] = rollout[1:, 5]
    all_values = np.concatenate(tuple(series.values()))
    low = float(np.min(all_values))
    high = float(np.max(all_values))
    padding = max((high - low) * 0.08, 0.01)
    low -= padding
    high += padding
    chart_width = width - margin_left - margin_right
    chart_height = height - margin_top - margin_bottom

    def point(index: int, value: float) -> tuple[float, float]:
        x = margin_left + chart_width * index / max(len(actual) - 1, 1)
        y = margin_top + chart_height * (high - value) / max(high - low, 1e-9)
        return x, y

    colors = {
        "observed failure trace": "#111827",
        "persistence": "#ef4444",
        "constant_velocity": "#f59e0b",
        "learned": "#2563eb",
    }
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-family="sans-serif" font-size="16">{html.escape(title)}</text>',
        f'<line x1="{margin_left}" y1="{margin_top + chart_height}" x2="{width - margin_right}" y2="{margin_top + chart_height}" stroke="#111827"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + chart_height}" stroke="#111827"/>',
        f'<text x="{width / 2}" y="{height - 12}" text-anchor="middle" font-family="sans-serif" font-size="12">future control step</text>',
        f'<text x="18" y="{height / 2}" transform="rotate(-90 18 {height / 2})" text-anchor="middle" font-family="sans-serif" font-size="12">cube z (m)</text>',
    ]
    for tick in range(5):
        value = low + (high - low) * tick / 4
        y = margin_top + chart_height * (4 - tick) / 4
        elements.append(f'<line x1="{margin_left}" y1="{y:.2f}" x2="{width - margin_right}" y2="{y:.2f}" stroke="#e5e7eb"/>')
        elements.append(f'<text x="{margin_left - 8}" y="{y + 4:.2f}" text-anchor="end" font-family="sans-serif" font-size="10">{value:.3f}</text>')
    for name, values in series.items():
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in (point(i, float(value)) for i, value in enumerate(values)))
        elements.append(f'<polyline points="{coords}" fill="none" stroke="{colors[name]}" stroke-width="2"/>')
    legend_x = margin_left
    legend_y = height - 34
    for index, name in enumerate(series):
        x = legend_x + index * 160
        elements.append(f'<line x1="{x}" y1="{legend_y}" x2="{x + 20}" y2="{legend_y}" stroke="{colors[name]}" stroke-width="3"/>')
        elements.append(f'<text x="{x + 26}" y="{legend_y + 4}" font-family="sans-serif" font-size="10">{html.escape(name)}</text>')
    elements.append("</svg>")
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def evaluate_dynamics(
    *,
    dataset_directory: Path,
    checkpoint_path: Path,
    split: str,
    output_directory: Path,
    settings: DynamicsSettings,
) -> dict[str, Any]:
    if split != "validation":
        raise DynamicsError("Only --split validation is available; final test roots remain sealed.")
    learned, checkpoint = load_predictor(checkpoint_path)
    store, split_manifest, episodes = _load_training_episodes(dataset_directory)
    if checkpoint.get("frozen_split_checksum_sha256") != split_manifest["checksum_sha256"]:
        raise DynamicsError("Checkpoint frozen split checksum does not match the requested dataset.")
    partition = checkpoint["internal_root_partition"]
    validation_roots = list(partition["validation_root_scene_ids"])
    partition_contract = {
        "schema_id": partition.get("schema_id"),
        "selection_rule": partition.get("selection_rule"),
        "validation_fraction": partition.get("validation_fraction"),
        "training_root_scene_ids": partition.get("training_root_scene_ids"),
        "validation_root_scene_ids": validation_roots,
    }
    if _canonical_sha256(partition_contract) != partition.get("checksum_sha256"):
        raise DynamicsError("Checkpoint internal root-partition checksum verification failed.")
    train_roots_in_store = {str(item.record["root_scene_id"]) for item in episodes}
    if not set(validation_roots).issubset(train_roots_in_store):
        raise DynamicsError("Internal validation roots are not present in the training-only episode store.")
    if not set(validation_roots).isdisjoint(partition["training_root_scene_ids"]):
        raise DynamicsError("Checkpoint has overlapping model-training and validation roots.")
    if learned.scaler.get("training_root_scene_ids") != sorted(partition["training_root_scene_ids"]):
        raise DynamicsError("Checkpoint scaler was not fitted on exactly the internal training roots.")
    windows, all_windows = _make_rollout_windows(
        episodes,
        validation_roots,
        horizon=max(settings.horizons),
        max_windows=settings.max_windows,
        near_contact_threshold_m=settings.near_contact_threshold_m,
    )
    predictors = {
        "persistence": DynamicsPredictor(
            "persistence",
            control_period_s=float(store["control_period_s"]),
            action_low=store["action_bounds"]["low"],
            action_high=store["action_bounds"]["high"],
        ),
        "constant_velocity": DynamicsPredictor(
            "constant_velocity",
            control_period_s=float(store["control_period_s"]),
            action_low=store["action_bounds"]["low"],
            action_high=store["action_bounds"]["high"],
        ),
        "learned": learned,
    }
    metric_rows: dict[str, dict[str, dict[str, list[dict[str, float]]]]] = {
        name: {
            str(horizon): {"all": [], "near_contact_proxy": [], "free_motion": []}
            for horizon in settings.horizons
        }
        for name in predictors
    }
    elapsed_by_model: dict[str, list[float]] = {name: [] for name in predictors}
    cached_rollouts: dict[tuple[str, str, int], np.ndarray] = {}
    for window_index, window in enumerate(windows):
        for name, predictor in predictors.items():
            started = time.perf_counter()
            rollout = predictor.rollout(
                window.initial_observations,
                window.previous_requested_actions,
                window.proposed_actions,
            )
            elapsed_by_model[name].append(time.perf_counter() - started)
            cached_rollouts[(name, window.trajectory_id, window.start_state_index)] = rollout
            for horizon in settings.horizons:
                row = _rollout_position_error(
                    rollout[horizon], window.future_observations_for_scoring_only[horizon - 1]
                )
                bucket = "near_contact_proxy" if window.near_contact_proxy else "free_motion"
                metric_rows[name][str(horizon)]["all"].append(row)
                metric_rows[name][str(horizon)][bucket].append(row)

    results: dict[str, Any] = {}
    for name in predictors:
        results[name] = {
            "mean_20_step_rollout_runtime_ms": float(np.mean(elapsed_by_model[name]) * 1000.0),
            "mean_runtime_per_predicted_step_ms": float(
                np.mean(elapsed_by_model[name]) * 1000.0 / max(settings.horizons)
            ),
            "by_horizon": {
                horizon: {
                    bucket: _mean_error_rows(rows)
                    for bucket, rows in groups.items()
                }
                for horizon, groups in metric_rows[name].items()
            },
        }

    failure_windows = [window for window in all_windows if window.episode_failure]
    failure_window = failure_windows[0] if failure_windows else windows[0]
    plot_rollouts = {}
    for name, predictor in predictors.items():
        cache_key = (name, failure_window.trajectory_id, failure_window.start_state_index)
        rollout = cached_rollouts.get(cache_key)
        if rollout is None:
            rollout = predictor.rollout(
                failure_window.initial_observations,
                failure_window.previous_requested_actions,
                failure_window.proposed_actions,
            )
        plot_rollouts[name] = rollout
    plot_path = Path(output_directory) / "failure-rollout.svg"
    if failure_window.episode_failure:
        title = f"Failed episode cube height: {failure_window.trajectory_id}"
    else:
        title = f"Cube-height rollout sample (no failure in holdout): {failure_window.trajectory_id}"
    _metrics_svg(plot_path, title, failure_window.future_observations_for_scoring_only, plot_rollouts)
    metrics_path = Path(output_directory) / "dynamics-metrics.json"
    result = {
        "schema_id": DYNAMICS_SCHEMA_ID,
        "requested_split": split,
        "actual_validation_source": "root-disjoint internal holdout from frozen train roots",
        "training_root_scene_ids": partition["training_root_scene_ids"],
        "validation_root_scene_ids": validation_roots,
        "root_overlap_count": len(set(partition["training_root_scene_ids"]) & set(validation_roots)),
        "window_count": len(windows),
        "validation_failure_window_count": sum(window.episode_failure for window in windows),
        "failure_plot_trajectory_id": failure_window.trajectory_id,
        "failure_plot_is_failed_episode": bool(failure_window.episode_failure),
        "horizons_steps": list(settings.horizons),
        "contact_proxy": {
            "threshold_m": settings.near_contact_threshold_m,
            "definition": "Initial public cube-to-gripper distance <= threshold; a proximity proxy, not a simulator contact flag.",
        },
        "models": results,
        "recorded_action_conditioning": True,
        "future_action_disclosure": "Each rollout receives the recorded requested commands for its full scored horizon. This is recorded-action prediction, not closed-loop policy decision quality.",
        "future_observations_passed_to_rollout": False,
        "future_applied_actions_used": False,
        "disturbance_metadata_used_as_input": False,
        "official_validation_roots_loaded": False,
        "official_test_roots_loaded": False,
        "frozen_split_checksum_sha256": split_manifest["checksum_sha256"],
        "internal_root_partition_checksum_sha256": partition["checksum_sha256"],
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "failure_plot_path": str(plot_path.resolve()),
    }
    metrics_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result