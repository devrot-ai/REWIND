from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
import tomllib
from typing import Any, Mapping, Sequence

import numpy as np

from rewind.dynamics import _require_torch
from rewind.episode_store import (
    FEATURE_ALLOWLIST,
    FEATURE_SCHEMA_ID,
    FEATURE_WIDTHS,
    STORE_SCHEMA_ID,
    derive_model_inputs,
    read_jsonl,
    verify_split_manifest,
)

RISK_SCHEMA_ID = "rewind-risk-v1"
RISK_INPUT_ORDER = [
    *[
        f"{name}[{component}]"
        for name in FEATURE_ALLOWLIST
        for component in range(FEATURE_WIDTHS[name])
    ],
    "previous_requested_action_x",
    "previous_requested_action_y",
    "previous_requested_action_z",
    "previous_requested_action_gripper",
    "history_valid",
]
RISK_HISTORY_WIDTH = len(RISK_INPUT_ORDER)
DEFAULT_DATASET = Path("artifacts/datasets/phase04-pilot-final-20261226")
DEFAULT_RISK_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "risk.toml"
RISK_MODELS = ("logistic", "gru")


class RiskError(ValueError):
    """Raised when risk training or evaluation violates the Phase 06 contract."""


@dataclass(frozen=True)
class RiskSettings:
    history_length: int = 8
    gru_hidden_size: int = 64
    learning_rate: float = 0.001
    batch_size: int = 64
    gradient_clip_norm: float = 1.0
    smoke_epochs: int = 3
    research_epochs: int = 50
    smoke_max_examples_per_epoch: int = 4096
    seed: int = 20261226
    training_fraction: float = 0.6
    calibration_fraction: float = 0.2
    horizon_steps: int = 10
    minimum_dwell_steps: int = 2
    release_threshold_ratio: float = 0.5
    cooldown_steps: int = 10
    false_alarms_per_100_clean_episodes: float = 5.0
    minimum_useful_event_recall: float = 0.0

    def __post_init__(self) -> None:
        if self.history_length <= 0 or self.gru_hidden_size <= 0:
            raise ValueError("Risk history length and GRU width must be positive.")
        if self.learning_rate <= 0 or self.batch_size <= 0 or self.gradient_clip_norm <= 0:
            raise ValueError("Risk learning rate, batch size, and gradient clip must be positive.")
        if self.smoke_epochs <= 0 or self.research_epochs <= 0 or self.smoke_max_examples_per_epoch <= 0:
            raise ValueError("Risk epoch and sample-limit settings must be positive.")
        if not 0 < self.training_fraction < 1 or not 0 < self.calibration_fraction < 1:
            raise ValueError("Risk training and calibration fractions must be between zero and one.")
        if self.training_fraction + self.calibration_fraction >= 1:
            raise ValueError("Risk training and calibration fractions must leave validation roots.")
        if self.horizon_steps != 10:
            raise ValueError("Phase 06 freezes the risk forecast horizon at ten control steps.")
        if self.minimum_dwell_steps <= 0 or self.cooldown_steps < 0:
            raise ValueError("Alarm dwell must be positive and cooldown cannot be negative.")
        if not 0 < self.release_threshold_ratio < 1:
            raise ValueError("The alarm release threshold ratio must be between zero and one.")
        if self.false_alarms_per_100_clean_episodes < 0:
            raise ValueError("The false-alarm budget cannot be negative.")
        if not 0 <= self.minimum_useful_event_recall <= 1:
            raise ValueError("Minimum useful event recall must be between zero and one.")


@dataclass(frozen=True)
class RiskEpisode:
    record: dict[str, Any]
    observations: np.ndarray
    requested_actions: np.ndarray
    forecast_rows: tuple[dict[str, Any], ...]
    onset_state_indices: tuple[int, ...]


@dataclass(frozen=True)
class RiskSample:
    root_scene_id: str
    trajectory_id: str
    state_index: int
    target: bool
    onset_state_index: int | None
    event_kind: str
    branch_role: str


@dataclass(frozen=True)
class RiskData:
    directory: Path
    store: dict[str, Any]
    split_manifest: dict[str, Any]
    episodes: dict[str, RiskEpisode]
    samples: tuple[RiskSample, ...]


def load_risk_settings(path: Path = DEFAULT_RISK_CONFIG) -> RiskSettings:
    try:
        with Path(path).open("rb") as file:
            document = tomllib.load(file)
        model = document["model"]
        training = document["training"]
        alarm = document["alarm"]
        evaluation = document["evaluation"]
        return RiskSettings(
            history_length=int(model["history_length"]),
            gru_hidden_size=int(model["gru_hidden_size"]),
            learning_rate=float(training["learning_rate"]),
            batch_size=int(training["batch_size"]),
            gradient_clip_norm=float(training["gradient_clip_norm"]),
            smoke_epochs=int(training["smoke_epochs"]),
            research_epochs=int(training["research_epochs"]),
            smoke_max_examples_per_epoch=int(training["smoke_max_examples_per_epoch"]),
            seed=int(training["seed"]),
            training_fraction=float(training["training_fraction"]),
            calibration_fraction=float(training["calibration_fraction"]),
            horizon_steps=int(evaluation["horizon_steps"]),
            minimum_dwell_steps=int(alarm["minimum_dwell_steps"]),
            release_threshold_ratio=float(alarm["release_threshold_ratio"]),
            cooldown_steps=int(alarm["cooldown_steps"]),
            false_alarms_per_100_clean_episodes=float(alarm["false_alarms_per_100_clean_episodes"]),
            minimum_useful_event_recall=float(alarm["minimum_useful_event_recall"]),
        )
    except (OSError, KeyError, TypeError, ValueError, tomllib.TOMLDecodeError) as error:
        raise RiskError(f"Invalid risk configuration at {path}: {error}") from error


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def partition_training_roots(
    root_scene_ids: Sequence[str], settings: RiskSettings
) -> dict[str, Any]:
    roots = sorted(set(str(root) for root in root_scene_ids))
    if len(roots) < 5:
        raise RiskError("At least five collected training roots are required for root-disjoint fitting, calibration, and validation.")
    ranked = sorted(
        roots,
        key=lambda root: hashlib.sha256(f"rewind-phase06-risk-v1:{root}".encode("utf-8")).hexdigest(),
    )
    training_count = max(1, int(math.floor(len(roots) * settings.training_fraction)))
    calibration_count = max(1, int(math.ceil(len(roots) * settings.calibration_fraction)))
    if training_count + calibration_count >= len(roots):
        raise RiskError("Risk root partition leaves no validation roots.")
    partition = {
        "schema_id": "rewind-phase06-risk-train-root-partition-v1",
        "selection_rule": "SHA-256 rank within collected Phase 04 training roots; fixed fractions are frozen in risk.toml",
        "training_fraction": settings.training_fraction,
        "calibration_fraction": settings.calibration_fraction,
        "validation_fraction": 1.0 - settings.training_fraction - settings.calibration_fraction,
        "training_root_scene_ids": sorted(ranked[:training_count]),
        "calibration_root_scene_ids": sorted(ranked[training_count : training_count + calibration_count]),
        "validation_root_scene_ids": sorted(ranked[training_count + calibration_count :]),
        "source_split": "Phase 04 training roots only; assigned validation/test cohorts are not loaded",
    }
    groups = [set(partition[key]) for key in ("training_root_scene_ids", "calibration_root_scene_ids", "validation_root_scene_ids")]
    if any(groups[left] & groups[right] for left in range(3) for right in range(left + 1, 3)):
        raise RiskError("Internal risk root partitions overlap.")
    if set.union(*groups) != set(roots):
        raise RiskError("Internal risk root partition lost or introduced roots.")
    partition["checksum_sha256"] = _canonical_sha256(partition)
    return partition


def _verify_risk_partition(partition: Mapping[str, Any]) -> bool:
    claimed = partition.get("checksum_sha256")
    if not isinstance(claimed, str):
        return False
    unsigned = dict(partition)
    unsigned.pop("checksum_sha256", None)
    return _canonical_sha256(unsigned) == claimed


def load_risk_data(dataset_directory: Path) -> RiskData:
    directory = Path(dataset_directory).resolve()
    try:
        store = json.loads((directory / "store.json").read_text(encoding="utf-8"))
        split_manifest = json.loads((directory / "splits.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RiskError(f"Cannot load Phase 04 episode store at {directory}: {error}") from error
    if store.get("schema_id") != STORE_SCHEMA_ID or store.get("feature_schema_id") != FEATURE_SCHEMA_ID:
        raise RiskError("Risk training requires the versioned Phase 04 Fetch episode store.")
    if not verify_split_manifest(split_manifest):
        raise RiskError("Frozen Phase 04 root split checksum verification failed.")
    if store.get("development_demo_scenes_included") is not False or store.get("official_evaluation_seed_ids_loaded") is not False:
        raise RiskError("Risk training rejects demo or official-evaluation data stores.")
    split_lookup = {row["root_scene_id"]: row["split"] for row in split_manifest["roots"]}
    labels = read_jsonl(directory / "labels.jsonl")
    forecast_by_trajectory: dict[str, list[dict[str, Any]]] = {}
    onset_by_trajectory: dict[str, list[int]] = {}
    for row in labels:
        if row.get("label_kind") == "loss_of_grasp_forecast":
            forecast_by_trajectory.setdefault(str(row.get("trajectory_id")), []).append(row)
        elif row.get("label_kind") == "loss_of_grasp_onset":
            onset_by_trajectory.setdefault(str(row.get("trajectory_id")), []).append(int(row["onset_state_index"]))

    episodes: dict[str, RiskEpisode] = {}
    samples: list[RiskSample] = []
    for entry in read_jsonl(directory / "manifest.jsonl"):
        trajectory_id = str(entry.get("trajectory_id"))
        root_id = str(entry.get("root_scene_id"))
        if entry.get("split") != "train":
            continue
        if split_lookup.get(root_id) != "train":
            raise RiskError(f"Training trajectory {trajectory_id} has a root outside the frozen train split.")
        outcome = entry.get("episode_outcome") or {}
        if outcome.get("valid") is not True or outcome.get("status") != "complete":
            continue
        arrays_path = (directory / str(entry.get("arrays_path", ""))).resolve()
        if directory not in arrays_path.parents:
            raise RiskError(f"Unsafe array path in trajectory {trajectory_id}.")
        try:
            with np.load(arrays_path, allow_pickle=False) as archive:
                observations = np.asarray(archive["observations"], dtype=np.float32)
                actions = np.asarray(archive["requested_actions"], dtype=np.float32)
        except (OSError, KeyError, ValueError) as error:
            raise RiskError(f"Cannot load public observations/actions for {trajectory_id}: {error}") from error
        if (
            observations.ndim != 2
            or observations.shape[1] != 31
            or actions.shape != (observations.shape[0] - 1, 4)
            or observations.shape[0] < 2
            or not np.isfinite(observations).all()
            or not np.isfinite(actions).all()
        ):
            raise RiskError(f"Invalid public observation/requested-action alignment in {trajectory_id}.")
        event = entry.get("event")
        event_kind = "none" if event is None else str(event.get("kind", "unknown"))
        forecast_rows = tuple(
            row
            for row in forecast_by_trajectory.get(trajectory_id, ())
            if row.get("split") == "train"
            and row.get("root_scene_id") == root_id
            and row.get("policy") == "baseline_continuation"
            and row.get("branch_role") in {"clean", "disturbed_baseline"}
        )
        episode = RiskEpisode(
            record=entry,
            observations=observations,
            requested_actions=actions,
            forecast_rows=forecast_rows,
            onset_state_indices=tuple(sorted(set(onset_by_trajectory.get(trajectory_id, ())))),
        )
        episodes[trajectory_id] = episode
        for row in forecast_rows:
            state_index = row.get("state_index")
            target = row.get("target")
            if isinstance(state_index, bool) or not isinstance(state_index, int) or type(target) is not bool:
                raise RiskError(f"Malformed loss forecast label in {trajectory_id}.")
            if state_index < 0 or state_index + 10 > len(actions):
                raise RiskError(f"Forecast label in {trajectory_id} is not right-aligned for a full ten-step horizon.")
            onset = row.get("positive_onset_state_index") if target else None
            if target and (not isinstance(onset, int) or onset <= state_index or onset > state_index + 10):
                raise RiskError(f"Positive forecast in {trajectory_id} has an invalid future onset.")
            samples.append(
                RiskSample(
                    root_scene_id=root_id,
                    trajectory_id=trajectory_id,
                    state_index=state_index,
                    target=target,
                    onset_state_index=onset,
                    event_kind=event_kind,
                    branch_role=str(entry.get("branch_role", "")),
                )
            )
    if not episodes or not samples:
        raise RiskError("The Phase 04 training store contains no complete eligible loss-forecast samples.")
    sample_ids = {(sample.trajectory_id, sample.state_index) for sample in samples}
    if len(sample_ids) != len(samples):
        raise RiskError("Duplicate eligible risk samples were found for a trajectory state.")
    return RiskData(directory, store, split_manifest, episodes, tuple(samples))


def build_stream_features(
    observations: np.ndarray,
    previous_requested_actions: np.ndarray,
    state_index: int,
    history_length: int,
    observation_mean: Sequence[float],
    observation_scale: Sequence[float],
) -> np.ndarray:
    """Build an online history ending at s[t], using observations through t and requests only through t-1."""
    all_observations = np.asarray(observations)
    all_actions = np.asarray(previous_requested_actions)
    if all_observations.ndim != 2 or all_observations.shape[1] != 31:
        raise RiskError("Streaming input requires [T+1, 31] public observations.")
    if all_actions.ndim != 2 or all_actions.shape[1] != 4:
        raise RiskError("Streaming action history requires [T, 4] requested actions.")
    if isinstance(state_index, bool) or not isinstance(state_index, int) or not 0 <= state_index < len(all_observations):
        raise RiskError("Streaming state_index is outside the observation history.")
    if len(all_actions) < state_index:
        raise RiskError("Streaming predictor must receive all commands preceding the current state.")
    if history_length <= 0:
        raise RiskError("Streaming history length must be positive.")
    mean = np.asarray(observation_mean, dtype=np.float32)
    scale = np.asarray(observation_scale, dtype=np.float32)
    if mean.shape != (31,) or scale.shape != (31,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise RiskError("Risk observation scaler has an invalid shape or value.")

    start_index = max(0, state_index - history_length + 1)
    public_prefix = derive_model_inputs(all_observations[: state_index + 1]).astype(np.float32, copy=False)
    action_prefix = all_actions[:state_index]
    if not np.isfinite(public_prefix).all() or not np.isfinite(action_prefix).all():
        raise RiskError("Risk predictor inputs contain non-finite public observations or past commands.")
    result = np.zeros((history_length, RISK_HISTORY_WIDTH), dtype=np.float32)
    valid_count = state_index - start_index + 1
    destination = history_length - valid_count
    for offset, observation_index in enumerate(range(start_index, state_index + 1)):
        row_index = destination + offset
        result[row_index, :31] = (public_prefix[observation_index] - mean) / scale
        if observation_index > 0:
            result[row_index, 31:35] = action_prefix[observation_index - 1]
        result[row_index, 35] = 1.0
    if not np.isfinite(result).all():
        raise RiskError("Streaming feature construction produced non-finite values.")
    return result


def _fit_observation_scaler(
    data: RiskData,
    training_samples: Sequence[RiskSample],
    history_length: int,
) -> dict[str, Any]:
    rows = []
    for sample in training_samples:
        episode = data.episodes[sample.trajectory_id]
        first = max(0, sample.state_index - history_length + 1)
        rows.append(derive_model_inputs(episode.observations[first : sample.state_index + 1]).astype(np.float64))
    if not rows:
        raise RiskError("Cannot fit the risk scaler without eligible training histories.")
    values = np.concatenate(rows, axis=0)
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale <= 1e-12] = 1.0
    roots = sorted({sample.root_scene_id for sample in training_samples})
    if any(sample.root_scene_id not in roots for sample in training_samples):
        raise RiskError("Risk scaler attempted to include non-training roots.")
    return {
        "schema_id": "rewind-risk-training-scaler-v1",
        "fit_root_scene_ids": roots,
        "fit_sample_count": len(training_samples),
        "observation_feature_order": list(FEATURE_ALLOWLIST),
        "observation_mean": mean.tolist(),
        "observation_scale": scale.tolist(),
        "actions_scaled": False,
        "action_feature_order": RISK_INPUT_ORDER[31:35],
    }


def _materialize(samples: Sequence[RiskSample], data: RiskData, scaler: Mapping[str, Any], history_length: int) -> tuple[np.ndarray, np.ndarray]:
    features = np.empty((len(samples), history_length, RISK_HISTORY_WIDTH), dtype=np.float32)
    labels = np.empty(len(samples), dtype=np.float32)
    for index, sample in enumerate(samples):
        episode = data.episodes[sample.trajectory_id]
        features[index] = build_stream_features(
            episode.observations,
            episode.requested_actions,
            sample.state_index,
            history_length,
            scaler["observation_mean"],
            scaler["observation_scale"],
        )
        labels[index] = float(sample.target)
    if not np.isfinite(features).all() or not np.isfinite(labels).all():
        raise RiskError("Materialized risk features or labels contain non-finite values.")
    return features, labels


def _require_binary_classes(labels: np.ndarray, label: str) -> tuple[int, int]:
    values = np.asarray(labels, dtype=np.float32).reshape(-1)
    positive = int(np.count_nonzero(values == 1.0))
    negative = int(np.count_nonzero(values == 0.0))
    if positive == 0 or negative == 0:
        raise RiskError(f"{label} requires both binary classes; found {negative} negative and {positive} positive samples.")
    return negative, positive


def _make_risk_network(model_type: str, settings: RiskSettings) -> Any:
    torch = _require_torch()
    nn = torch.nn
    if model_type == "logistic":
        class LogisticRisk(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = nn.Linear(settings.history_length * RISK_HISTORY_WIDTH, 1)

            def forward(self, inputs: Any) -> Any:
                return self.linear(inputs.reshape(inputs.shape[0], -1)).squeeze(-1)

        return LogisticRisk()
    if model_type == "gru":
        class GRURisk(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gru = nn.GRU(RISK_HISTORY_WIDTH, settings.gru_hidden_size, batch_first=True)
                self.output = nn.Linear(settings.gru_hidden_size, 1)

            def forward(self, inputs: Any) -> Any:
                _, hidden = self.gru(inputs)
                return self.output(hidden[-1]).squeeze(-1)

        return GRURisk()
    raise RiskError("Risk model must be logistic or gru.")


def _train_network(
    model_type: str,
    features: np.ndarray,
    labels: np.ndarray,
    settings: RiskSettings,
    profile: str,
    seed: int,
) -> tuple[Any, dict[str, Any]]:
    torch = _require_torch()
    negative_count, positive_count = _require_binary_classes(labels, f"{model_type} training split")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    np.random.seed(seed)
    random.seed(seed)
    network = _make_risk_network(model_type, settings).cpu()
    optimizer = torch.optim.AdamW(network.parameters(), lr=settings.learning_rate)
    positive_weight = float(negative_count / positive_count)
    loss_function = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, dtype=torch.float32))
    tensor_x = torch.from_numpy(np.asarray(features, dtype=np.float32))
    tensor_y = torch.from_numpy(np.asarray(labels, dtype=np.float32))
    sample_limit = min(len(tensor_y), settings.smoke_max_examples_per_epoch) if profile == "smoke" else len(tensor_y)
    epochs = settings.smoke_epochs if profile == "smoke" else settings.research_epochs
    if profile not in {"smoke", "research"}:
        raise RiskError("Risk training profile must be smoke or research.")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    epoch_rows = []
    started = time.perf_counter()
    for epoch in range(epochs):
        network.train()
        order = torch.randperm(len(tensor_y), generator=generator)[:sample_limit]
        total_loss = 0.0
        seen = 0
        for start in range(0, len(order), settings.batch_size):
            batch = order[start : start + settings.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = network(tensor_x[batch])
            loss = loss_function(logits, tensor_y[batch])
            if not torch.isfinite(loss):
                raise RiskError(f"{model_type} training produced a non-finite binary cross-entropy loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), settings.gradient_clip_norm, error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
            seen += len(batch)
        epoch_rows.append({"epoch": epoch + 1, "training_bce": total_loss / max(seen, 1), "examples": seen})
    network.eval()
    return network, {
        "model_type": model_type,
        "positive_weight": positive_weight,
        "training_negative_count": negative_count,
        "training_positive_count": positive_count,
        "epochs_run": epochs,
        "epoch_history": epoch_rows,
        "training_seconds": time.perf_counter() - started,
        "device": "cpu",
    }


def _predict_logits(network: Any, model_type: str, features: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    torch = _require_torch()
    network.eval()
    outputs = []
    values = torch.from_numpy(np.asarray(features, dtype=np.float32))
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            outputs.append(network(values[start : start + batch_size]).cpu().numpy())
    result = np.concatenate(outputs).astype(np.float64) if outputs else np.zeros(0, dtype=np.float64)
    if not np.isfinite(result).all():
        raise RiskError(f"{model_type} produced non-finite logits.")
    return result


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    clipped = np.clip(values, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    targets = np.asarray(labels, dtype=np.float64).reshape(-1)
    if values.shape != targets.shape or not np.isfinite(values).all() or not np.isfinite(targets).all():
        raise RiskError("Temperature calibration logits/labels are malformed.")
    if not len(targets):
        return {"temperature": 1.0, "fitted": False, "reason": "empty calibration subset", "sample_count": 0}
    if len(np.unique(targets)) < 2:
        return {"temperature": 1.0, "fitted": False, "reason": "calibration subset has one class", "sample_count": len(targets)}
    temperatures = np.exp(np.linspace(math.log(0.1), math.log(10.0), 121))
    losses = []
    for temperature in temperatures:
        scaled = values / temperature
        losses.append(float(np.mean(np.logaddexp(0.0, scaled) - targets * scaled)))
    best = int(np.argmin(losses))
    boundary = best in {0, len(temperatures) - 1}
    before = float(np.mean(np.logaddexp(0.0, values) - targets * values))
    if boundary:
        return {
            "temperature": 1.0,
            "fitted": False,
            "reason": "temperature optimum reached a search boundary; calibration is not identifiable, so raw logits are retained",
            "search_bounds": [float(temperatures[0]), float(temperatures[-1])],
            "at_search_boundary": True,
            "boundary_side": "lower" if best == 0 else "upper",
            "sample_count": len(targets),
            "calibration_bce_before": before,
            "calibration_bce_after": before,
        }
    return {
        "temperature": float(temperatures[best]),
        "fitted": True,
        "reason": "minimum calibration binary cross-entropy on disjoint calibration roots",
        "search_bounds": [float(temperatures[0]), float(temperatures[-1])],
        "at_search_boundary": False,
        "boundary_side": None,
        "sample_count": len(targets),
        "calibration_bce_before": before,
        "calibration_bce_after": losses[best],
    }


def average_precision(labels: Sequence[bool], probabilities: Sequence[float]) -> float | None:
    target = np.asarray(labels, dtype=np.bool_)
    score = np.asarray(probabilities, dtype=np.float64)
    if target.shape != score.shape or not np.isfinite(score).all():
        raise RiskError("PR-AUC inputs are malformed or non-finite.")
    positives = int(target.sum())
    if positives == 0:
        return None
    order = np.argsort(-score, kind="stable")
    ranked_scores = score[order]
    ranked_targets = target[order].astype(np.float64)
    cumulative_true = np.cumsum(ranked_targets)
    group_ends = np.r_[np.flatnonzero(np.diff(ranked_scores) != 0), len(ranked_scores) - 1]
    true_at_threshold = cumulative_true[group_ends]
    total_at_threshold = group_ends + 1
    precision = true_at_threshold / total_at_threshold
    recall_increment = np.diff(np.r_[0.0, true_at_threshold]) / positives
    return float(np.clip(np.sum(precision * recall_increment), 0.0, 1.0))


def reliability_bins(labels: Sequence[bool], probabilities: Sequence[float], bin_count: int = 10) -> list[dict[str, Any]]:
    target = np.asarray(labels, dtype=np.float64)
    score = np.asarray(probabilities, dtype=np.float64)
    if target.shape != score.shape or bin_count <= 0:
        raise RiskError("Reliability plot inputs are malformed.")
    bins = []
    for index in range(bin_count):
        low = index / bin_count
        high = (index + 1) / bin_count
        selected = (score >= low) & ((score < high) if index + 1 < bin_count else (score <= high))
        if selected.any():
            bins.append(
                {
                    "bin_low": low,
                    "bin_high": high,
                    "mean_probability": float(score[selected].mean()),
                    "observed_frequency": float(target[selected].mean()),
                    "sample_count": int(selected.sum()),
                }
            )
    return bins


def relative_motion_score(observations: np.ndarray, state_index: int, horizon_steps: int, control_period_s: float, drop_threshold_m: float = 0.05) -> float:
    if isinstance(state_index, bool) or not isinstance(state_index, int) or state_index < 0:
        raise RiskError("Relative-motion score state index must be non-negative.")
    public = derive_model_inputs(np.asarray(observations)[: state_index + 1])
    if state_index < 0 or state_index >= len(public):
        raise RiskError("Relative-motion score state index is outside the available observation prefix.")
    velocity_drop = max(0.0, -float(public[state_index, 16]) * horizon_steps * control_period_s)
    previous_index = max(0, state_index - 2)
    measured_drop = max(0.0, float(public[previous_index, 8] - public[state_index, 8]))
    return float(np.clip(max(velocity_drop, measured_drop) / drop_threshold_m, 0.0, 1.0))


def _group_probabilities(samples: Sequence[RiskSample], probabilities: Sequence[float]) -> dict[str, list[tuple[int, float]]]:
    groups: dict[str, list[tuple[int, float]]] = {}
    for sample, probability in zip(samples, probabilities, strict=True):
        groups.setdefault(sample.trajectory_id, []).append((sample.state_index, float(probability)))
    for rows in groups.values():
        rows.sort(key=lambda item: item[0])
    return groups


def generate_alerts(
    state_scores: Sequence[tuple[int, float]],
    threshold: float,
    minimum_dwell_steps: int,
    release_threshold: float,
    cooldown_steps: int,
) -> list[int]:
    if not math.isfinite(threshold) or not 0 <= threshold <= 1.1:
        raise RiskError("Alarm threshold must be finite and in [0, 1.1].")
    if not math.isfinite(release_threshold) or release_threshold < 0 or release_threshold > threshold:
        raise RiskError("Alarm release threshold must be finite and no greater than the alert threshold.")
    alerts: list[int] = []
    above_count = 0
    active = False
    cooldown_until = -1
    previous_step: int | None = None
    for state_index, score in state_scores:
        if previous_step is not None and state_index != previous_step + 1:
            above_count = 0
            active = False
        previous_step = state_index
        if active:
            if score < release_threshold:
                active = False
            continue
        if state_index < cooldown_until:
            above_count = 0
            continue
        if score >= threshold:
            above_count += 1
        else:
            above_count = 0
        if above_count >= minimum_dwell_steps:
            alerts.append(state_index)
            active = True
            cooldown_until = state_index + cooldown_steps
            above_count = 0
    return alerts


def _alert_map(
    samples: Sequence[RiskSample],
    probabilities: Sequence[float],
    threshold: float,
    settings: RiskSettings,
) -> dict[str, list[int]]:
    release = threshold * settings.release_threshold_ratio
    return {
        trajectory_id: generate_alerts(
            scores,
            threshold,
            settings.minimum_dwell_steps,
            release,
            settings.cooldown_steps,
        )
        for trajectory_id, scores in _group_probabilities(samples, probabilities).items()
    }


def _event_matches(
    alerts_by_trajectory: Mapping[str, Sequence[int]],
    event_episodes: Sequence[RiskEpisode],
    eligible_onsets: Mapping[str, set[int]],
    horizon_steps: int,
    control_period_s: float,
) -> dict[str, Any]:
    total_events = detected = unmatched_alerts = clean_false_alerts = unforecastable_onsets = 0
    warnings_seconds: list[float] = []
    event_rows: list[dict[str, Any]] = []
    sudden_total = sudden_detected = 0
    sudden_warnings_seconds: list[float] = []
    for episode in event_episodes:
        trajectory_id = str(episode.record["trajectory_id"])
        event_kind = "none" if episode.record.get("event") is None else str(episode.record["event"].get("kind", "unknown"))
        alerts = sorted(int(value) for value in alerts_by_trajectory.get(trajectory_id, ()))
        eligible = eligible_onsets.get(trajectory_id, set())
        all_onsets = set(episode.onset_state_indices)
        onsets = sorted(all_onsets & eligible)
        unforecastable_onsets += len(all_onsets - eligible)
        unused = set(alerts)
        for onset in onsets:
            candidates = [alert for alert in unused if 0 < onset - alert <= horizon_steps]
            alert = max(candidates) if candidates else None
            if alert is not None:
                unused.remove(alert)
                detected += 1
                warning_s = (onset - alert) * control_period_s
                warnings_seconds.append(warning_s)
                if event_kind != "none":
                    sudden_detected += 1
                    sudden_warnings_seconds.append(warning_s)
            total_events += 1
            if event_kind != "none":
                sudden_total += 1
            event_rows.append(
                {
                    "trajectory_id": trajectory_id,
                    "root_scene_id": episode.record["root_scene_id"],
                    "event_kind": event_kind,
                    "onset_state_index": onset,
                    "matched_alert_state_index": alert,
                    "warning_time_seconds": None if alert is None else (onset - alert) * control_period_s,
                }
            )
        unmatched_alerts += len(unused)
        if episode.record.get("branch_role") == "clean" and event_kind == "none":
            clean_false_alerts += len(unused)
    clean_episodes = sum(
        episode.record.get("branch_role") == "clean" and episode.record.get("event") is None
        for episode in event_episodes
    )
    return {
        "event_count": total_events,
        "detected_events": detected,
        "event_recall": None if total_events == 0 else detected / total_events,
        "missed_events": total_events - detected,
        "onsets_without_eligible_pre_onset_window": unforecastable_onsets,
        "median_warning_time_seconds": None if not warnings_seconds else float(np.median(warnings_seconds)),
        "median_warning_time_steps": None
        if not warnings_seconds
        else float(np.median(warnings_seconds) / control_period_s),
        "unmatched_alerts": unmatched_alerts,
        "clean_episode_count": clean_episodes,
        "unmatched_clean_false_alerts": clean_false_alerts,
        "false_alarms_per_clean_episode": None
        if clean_episodes == 0
        else clean_false_alerts / clean_episodes,
        "false_alarms_per_100_clean_episodes": None
        if clean_episodes == 0
        else 100.0 * clean_false_alerts / clean_episodes,
        "event_matches": event_rows,
        "sudden_disturbance": {
            "event_count": sudden_total,
            "detected_events": sudden_detected,
            "event_recall": None if sudden_total == 0 else sudden_detected / sudden_total,
            "missed_events": sudden_total - sudden_detected,
            "median_warning_time_seconds": None
            if not sudden_warnings_seconds
            else float(np.median(sudden_warnings_seconds)),
            "note": "Disturbance kind/timing is used only to stratify labels after prediction; the surprise schedule is never an input.",
        },
    }


def _score_events(
    samples: Sequence[RiskSample],
    episodes: Mapping[str, RiskEpisode],
    probabilities: Sequence[float],
    threshold: float,
    settings: RiskSettings,
    control_period_s: float,
) -> dict[str, Any]:
    alerts = _alert_map(samples, probabilities, threshold, settings)
    eligible_onsets: dict[str, set[int]] = {}
    for sample in samples:
        if sample.target and sample.onset_state_index is not None:
            eligible_onsets.setdefault(sample.trajectory_id, set()).add(sample.onset_state_index)
    matches = _event_matches(
        alerts,
        list(episodes.values()),
        eligible_onsets,
        settings.horizon_steps,
        control_period_s,
    )
    labels = [sample.target for sample in samples]
    values = np.asarray(probabilities, dtype=np.float64)
    brier = float(np.mean((values - np.asarray(labels, dtype=np.float64)) ** 2)) if labels else None
    return {
        "sample_count": len(samples),
        "positive_count": int(sum(labels)),
        "negative_count": len(labels) - int(sum(labels)),
        "prevalence": None if not labels else float(np.mean(labels)),
        "precision_recall_auc_average_precision": average_precision(labels, values),
        "brier_score": brier,
        "reliability_bins": reliability_bins(labels, values),
        "alarm_threshold": float(threshold),
        "release_threshold": float(threshold * settings.release_threshold_ratio),
        "minimum_dwell_steps": settings.minimum_dwell_steps,
        "cooldown_steps": settings.cooldown_steps,
        **matches,
        "alerts_by_trajectory": alerts,
    }


def _select_operating_threshold(
    samples: Sequence[RiskSample],
    episodes: Mapping[str, RiskEpisode],
    probabilities: Sequence[float],
    settings: RiskSettings,
    control_period_s: float,
) -> dict[str, Any]:
    values = np.asarray(probabilities, dtype=np.float64)
    unique = np.unique(values)
    no_alert_threshold = min(1.1, float(np.nextafter(float(unique.max()) if len(unique) else 1.0, math.inf)))
    candidates = sorted(set([0.0, *unique.tolist(), no_alert_threshold]))
    feasible = []
    for threshold in candidates:
        metrics = _score_events(samples, episodes, values, threshold, settings, control_period_s)
        false_alarms = metrics["false_alarms_per_100_clean_episodes"]
        recall = metrics["event_recall"]
        within_budget = false_alarms is not None and false_alarms <= settings.false_alarms_per_100_clean_episodes
        useful = recall is not None and recall > settings.minimum_useful_event_recall
        if within_budget and useful:
            feasible.append((float(recall), -float(false_alarms), float(threshold), metrics))
    if feasible:
        best_recall, negative_false_alarms, selected_threshold, _ = max(
            feasible, key=lambda row: (row[0], row[1], row[2])
        )
        status = "threshold_meets_false_alarm_budget_with_useful_recall"
        best_feasible = {
            "event_recall": best_recall,
            "false_alarms_per_100_clean_episodes": -negative_false_alarms,
        }
    else:
        selected_threshold = no_alert_threshold
        status = "no_useful_threshold_meets_false_alarm_budget; retain reactive recovery baseline"
        best_feasible = None
    return {
        "selected_threshold": selected_threshold,
        "release_threshold": selected_threshold * settings.release_threshold_ratio,
        "false_alarm_budget_per_100_clean_episodes": settings.false_alarms_per_100_clean_episodes,
        "minimum_useful_event_recall_exclusive": settings.minimum_useful_event_recall,
        "status": status,
        "candidate_threshold_count": len(candidates),
        "feasible_threshold_count": len(feasible),
        "best_feasible_performance": best_feasible,
    }


def _write_reliability_svg(path: Path, results: Mapping[str, Mapping[str, Any]]) -> None:
    width, height = 760, 500
    left, top, chart = 80, 55, 350
    colors = {"prevalence_only": "#6b7280", "relative_motion": "#f59e0b", "logistic": "#2563eb", "gru": "#dc2626"}
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="380" y="28" text-anchor="middle" font-family="sans-serif" font-size="17">Phase 06 risk reliability — internal root-disjoint validation</text>',
        f'<line x1="{left}" y1="{top + chart}" x2="{left + chart}" y2="{top + chart}" stroke="#111827"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart}" stroke="#111827"/>',
        f'<line x1="{left}" y1="{top + chart}" x2="{left + chart}" y2="{top}" stroke="#9ca3af" stroke-dasharray="5,5"/>',
        f'<text x="{left + chart / 2}" y="{top + chart + 42}" text-anchor="middle" font-family="sans-serif" font-size="12">mean predicted probability</text>',
        f'<text x="18" y="{top + chart / 2}" transform="rotate(-90 18 {top + chart / 2})" text-anchor="middle" font-family="sans-serif" font-size="12">observed positive frequency</text>',
    ]
    for tick in range(6):
        value = tick / 5
        x = left + chart * value
        y = top + chart * (1.0 - value)
        elements.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + chart}" stroke="#e5e7eb"/>')
        elements.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left + chart}" y2="{y:.2f}" stroke="#e5e7eb"/>')
        elements.append(f'<text x="{x:.2f}" y="{top + chart + 18}" text-anchor="middle" font-family="sans-serif" font-size="10">{value:.1f}</text>')
        elements.append(f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" font-family="sans-serif" font-size="10">{value:.1f}</text>')
    legend_y = top + chart + 75
    for index, (name, result) in enumerate(results.items()):
        color = colors.get(name, "#111827")
        points = []
        for row in result.get("reliability_bins", []):
            x = left + chart * float(row["mean_probability"])
            y = top + chart * (1.0 - float(row["observed_frequency"]))
            points.append(f"{x:.2f},{y:.2f}")
        if points:
            elements.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>')
            elements.extend(
                f'<circle cx="{point.split(",")[0]}" cy="{point.split(",")[1]}" r="4" fill="{color}"/>'
                for point in points
            )
        elements.append(f'<line x1="{left + index * 160}" y1="{legend_y}" x2="{left + 20 + index * 160}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        elements.append(f'<text x="{left + 25 + index * 160}" y="{legend_y + 4}" font-family="sans-serif" font-size="11">{name}</text>')
    elements.append("</svg>")
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def _atomic_torch_save(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    try:
        _require_torch().save(dict(value), temporary_name)
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def train_risk(
    dataset_directory: Path,
    profile: str,
    checkpoint_path: Path,
    settings: RiskSettings,
    seed: int | None = None,
) -> dict[str, Any]:
    data = load_risk_data(dataset_directory)
    root_ids = sorted({str(episode.record["root_scene_id"]) for episode in data.episodes.values()})
    partition = partition_training_roots(root_ids, settings)
    training_roots = set(partition["training_root_scene_ids"])
    calibration_roots = set(partition["calibration_root_scene_ids"])
    validation_roots = set(partition["validation_root_scene_ids"])
    training_samples = [sample for sample in data.samples if sample.root_scene_id in training_roots]
    calibration_samples = [sample for sample in data.samples if sample.root_scene_id in calibration_roots]
    validation_samples = [sample for sample in data.samples if sample.root_scene_id in validation_roots]
    train_classes = _require_binary_classes(np.asarray([sample.target for sample in training_samples]), "Risk training split")
    resolved_seed = settings.seed if seed is None else seed
    if resolved_seed < 0:
        raise RiskError("Risk seed must be non-negative.")
    scaler = _fit_observation_scaler(data, training_samples, settings.history_length)
    training_x, training_y = _materialize(training_samples, data, scaler, settings.history_length)
    calibration_x, calibration_y = _materialize(calibration_samples, data, scaler, settings.history_length)
    validation_x, validation_y = _materialize(validation_samples, data, scaler, settings.history_length)
    control_period_s = float(data.store["control_period_s"])
    if not math.isfinite(control_period_s) or control_period_s <= 0:
        raise RiskError("Phase 04 store does not record a valid measured control period.")
    models: dict[str, Any] = {}
    model_summaries: dict[str, Any] = {}
    temperatures: dict[str, Any] = {}
    for index, model_type in enumerate(RISK_MODELS):
        network, summary = _train_network(
            model_type,
            training_x,
            training_y,
            settings,
            profile,
            int(resolved_seed + index),
        )
        calibration_logits = _predict_logits(network, model_type, calibration_x)
        calibration = fit_temperature(calibration_logits, calibration_y)
        models[model_type] = network
        model_summaries[model_type] = summary
        temperatures[model_type] = calibration
    prevalence = float(training_y.mean())
    # Validate that the validation subset has current data, but do not use it to update weights or scalers.
    validation_classes = {"negative": int(np.count_nonzero(validation_y == 0)), "positive": int(np.count_nonzero(validation_y == 1))}
    torch = _require_torch()
    payload = {
        "schema_id": RISK_SCHEMA_ID,
        "feature_order": list(FEATURE_ALLOWLIST),
        "input_order": RISK_INPUT_ORDER,
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "model_types": list(RISK_MODELS),
        "state_dicts": {name: model.state_dict() for name, model in models.items()},
        "model_settings": {
            "history_length": settings.history_length,
            "gru_hidden_size": settings.gru_hidden_size,
        },
        "risk_settings": asdict(settings),
        "scaler": scaler,
        "calibration": temperatures,
        "training_prevalence": prevalence,
        "training_class_counts": {"negative": train_classes[0], "positive": train_classes[1]},
        "training_root_scene_ids": sorted(training_roots),
        "calibration_root_scene_ids": sorted(calibration_roots),
        "validation_root_scene_ids": sorted(validation_roots),
        "risk_root_partition": partition,
        "risk_root_partition_checksum_sha256": partition["checksum_sha256"],
        "frozen_split_checksum_sha256": data.split_manifest["checksum_sha256"],
        "control_period_s": control_period_s,
        "forecast_horizon_steps": settings.horizon_steps,
        "forecast_horizon_seconds": settings.horizon_steps * control_period_s,
        "seed": int(resolved_seed),
        "profile": profile,
        "normalization_fit_roots": scaler["fit_root_scene_ids"],
        "class_weight_fit_roots": sorted(training_roots),
        "future_observations_used_as_inputs": False,
        "current_or_future_requested_action_used_as_input": False,
        "applied_actions_used_as_inputs": False,
        "event_or_disturbance_metadata_used_as_input": False,
        "labels_or_episode_outcome_used_as_input": False,
        "controller_information_used_as_input": False,
        "official_validation_roots_loaded": False,
        "official_test_roots_loaded": False,
        "cpu_torch_version": str(torch.__version__),
    }
    _atomic_torch_save(Path(checkpoint_path).resolve(), payload)
    return {
        "schema_id": RISK_SCHEMA_ID,
        "profile": profile,
        "device": "cpu",
        "training_root_count": len(training_roots),
        "calibration_root_count": len(calibration_roots),
        "internal_validation_root_count": len(validation_roots),
        "training_sample_count": len(training_samples),
        "training_class_counts": payload["training_class_counts"],
        "calibration_sample_count": len(calibration_samples),
        "calibration_class_counts": {"negative": int(np.count_nonzero(calibration_y == 0)), "positive": int(np.count_nonzero(calibration_y == 1))},
        "validation_sample_count": len(validation_samples),
        "validation_class_counts": validation_classes,
        "model_summaries": model_summaries,
        "temperature_calibration": temperatures,
        "training_prevalence": prevalence,
        "forecast_horizon_steps": settings.horizon_steps,
        "control_period_s": control_period_s,
        "forecast_horizon_seconds": settings.horizon_steps * control_period_s,
        "frozen_split_checksum_sha256": data.split_manifest["checksum_sha256"],
        "internal_root_partition_checksum_sha256": partition["checksum_sha256"],
        "internal_partition": partition,
        "validation_source": "root-disjoint internal calibration/validation subsets of collected Phase 04 train roots; official validation/test cohorts remain untouched",
        "official_validation_roots_loaded": False,
        "official_test_roots_loaded": False,
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "future_inputs_used": False,
    }


def load_risk_predictor(checkpoint_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    torch = _require_torch()
    try:
        checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise RiskError(f"Cannot safely load risk checkpoint: {error}") from error
    if checkpoint.get("schema_id") != RISK_SCHEMA_ID or checkpoint.get("feature_schema_id") != FEATURE_SCHEMA_ID:
        raise RiskError("Risk checkpoint schema/feature contract is unsupported.")
    if checkpoint.get("feature_order") != list(FEATURE_ALLOWLIST) or checkpoint.get("input_order") != RISK_INPUT_ORDER:
        raise RiskError("Risk checkpoint feature order differs from the public observation contract.")
    for key in (
        "future_observations_used_as_inputs",
        "current_or_future_requested_action_used_as_input",
        "applied_actions_used_as_inputs",
        "event_or_disturbance_metadata_used_as_input",
        "labels_or_episode_outcome_used_as_input",
        "controller_information_used_as_input",
        "official_test_roots_loaded",
    ):
        if checkpoint.get(key) is not False:
            raise RiskError(f"Risk checkpoint violates the input/evaluation boundary: {key}.")
    partition = checkpoint.get("risk_root_partition")
    if (
        not isinstance(partition, dict)
        or partition.get("checksum_sha256") != checkpoint.get("risk_root_partition_checksum_sha256")
        or not _verify_risk_partition(partition)
    ):
        raise RiskError("Risk checkpoint internal root partition checksum is absent or inconsistent.")
    settings = RiskSettings(
        history_length=int(checkpoint["model_settings"]["history_length"]),
        gru_hidden_size=int(checkpoint["model_settings"]["gru_hidden_size"]),
    )
    networks = {}
    for model_type in RISK_MODELS:
        network = _make_risk_network(model_type, settings).cpu()
        network.load_state_dict(checkpoint["state_dicts"][model_type])
        network.eval()
        networks[model_type] = network
    return checkpoint, networks


def predict_risk_step(
    checkpoint: Mapping[str, Any],
    networks: Mapping[str, Any],
    model_type: str,
    observations: np.ndarray,
    previous_requested_actions: np.ndarray,
    state_index: int | None = None,
) -> float:
    if model_type not in RISK_MODELS or model_type not in networks:
        raise RiskError("A loaded logistic or GRU risk model is required.")
    current_index = len(observations) - 1 if state_index is None else state_index
    feature = build_stream_features(
        observations,
        previous_requested_actions,
        current_index,
        int(checkpoint["model_settings"]["history_length"]),
        checkpoint["scaler"]["observation_mean"],
        checkpoint["scaler"]["observation_scale"],
    )
    logits = _predict_logits(networks[model_type], model_type, feature[np.newaxis, ...])
    temperature = float(checkpoint["calibration"][model_type]["temperature"])
    return float(_sigmoid(logits / temperature)[0])


def _write_trace_csv(
    path: Path,
    selected_ids: Sequence[str],
    data: RiskData,
    samples: Sequence[RiskSample],
    probabilities: Mapping[str, Sequence[float]],
    metrics: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    by_trajectory: dict[str, list[tuple[int, RiskSample, int]]] = {}
    for index, sample in enumerate(samples):
        by_trajectory.setdefault(sample.trajectory_id, []).append((index, sample, index))
    selected = list(selected_ids)[:2]
    header = ["trajectory_id", "root_scene_id", "branch_role", "event_kind", "state_index", "time_seconds", "target", "onset_state_index"]
    header.extend(f"{name}_probability" for name in probabilities)
    header.extend(f"{name}_alert" for name in probabilities)
    rows_out = [",".join(header)]
    trace_descriptions = []
    episode_map = data.episodes
    for trajectory_id in selected:
        episode = episode_map[trajectory_id]
        event = episode.record.get("event")
        event_kind = "none" if event is None else str(event.get("kind", "unknown"))
        positions = by_trajectory.get(trajectory_id, [])
        alert_maps = {
            model: metrics[model].get("alerts_by_trajectory", {}).get(trajectory_id, []) for model in probabilities
        }
        alerts = {model: set(values) for model, values in alert_maps.items()}
        sample_indexes = {sample.state_index: (global_index, sample) for global_index, sample, _ in positions}
        for state_index in sorted(sample_indexes):
            global_index, sample = sample_indexes[state_index]
            fields = [
                trajectory_id,
                sample.root_scene_id,
                sample.branch_role,
                event_kind,
                str(state_index),
                f"{state_index * float(data.store['control_period_s']):.6f}",
                str(int(sample.target)),
                "" if sample.onset_state_index is None else str(sample.onset_state_index),
            ]
            fields.extend(f"{float(probabilities[name][global_index]):.8f}" for name in probabilities)
            fields.extend(str(int(state_index in alerts[name])) for name in probabilities)
            rows_out.append(",".join(fields))
        trace_descriptions.append({"trajectory_id": trajectory_id, "root_scene_id": episode.record["root_scene_id"], "branch_role": episode.record["branch_role"], "event_kind": event_kind})
    path.write_text("\n".join(rows_out) + "\n", encoding="utf-8")
    return {"trace_count": len(trace_descriptions), "traces": trace_descriptions}


def _trace_selection(
    data: RiskData,
    samples: Sequence[RiskSample],
    model_metrics: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    sample_trajectories = {sample.trajectory_id for sample in samples}
    missed = set()
    false_alarm = set()
    for name in ("gru", "logistic", "relative_motion", "prevalence_only"):
        details = model_metrics[name]
        for event in details.get("event_matches", []):
            if event["matched_alert_state_index"] is None:
                missed.add(event["trajectory_id"])
        for trajectory_id, alerts in details.get("alerts_by_trajectory", {}).items():
            episode = data.episodes[trajectory_id]
            if episode.record.get("branch_role") == "clean" and episode.record.get("event") is None and alerts:
                false_alarm.add(trajectory_id)
    choices = sorted(missed) + sorted(false_alarm - missed)
    if len(choices) < 2:
        choices.extend(sorted(sample_trajectories - set(choices)))
    return choices[:2]


def evaluate_risk(
    dataset_directory: Path,
    checkpoint_path: Path,
    split: str,
    output_directory: Path,
    settings: RiskSettings,
) -> dict[str, Any]:
    if split != "validation":
        raise RiskError("Phase 06 exposes only the frozen validation split; test evaluation is intentionally unavailable.")
    checkpoint, networks = load_risk_predictor(checkpoint_path)
    data = load_risk_data(dataset_directory)
    if data.split_manifest["checksum_sha256"] != checkpoint["frozen_split_checksum_sha256"]:
        raise RiskError("Risk checkpoint and evaluation store use different frozen root split manifests.")
    if asdict(settings) != checkpoint.get("risk_settings"):
        raise RiskError("Risk evaluation/alarm settings differ from the frozen checkpoint protocol.")
    partition = checkpoint["risk_root_partition"]
    validation_roots = set(partition["validation_root_scene_ids"])
    calibration_roots = set(partition["calibration_root_scene_ids"])
    training_roots = set(partition["training_root_scene_ids"])
    if validation_roots & calibration_roots or validation_roots & training_roots or calibration_roots & training_roots:
        raise RiskError("Risk fit/calibration/validation root groups are not disjoint.")
    if not validation_roots or not calibration_roots:
        raise RiskError("Risk checkpoint has an empty calibration or validation root group.")
    calibration_samples = [sample for sample in data.samples if sample.root_scene_id in calibration_roots]
    validation_samples = [sample for sample in data.samples if sample.root_scene_id in validation_roots]
    if not validation_samples:
        raise RiskError("The root-disjoint internal validation group has no eligible forecast windows.")
    if any(sample.root_scene_id not in validation_roots for sample in validation_samples):
        raise RiskError("Validation sample leakage crossed root partition boundaries.")
    control_period_s = float(checkpoint["control_period_s"])
    if not math.isclose(control_period_s, float(data.store["control_period_s"]), rel_tol=0.0, abs_tol=1e-12):
        raise RiskError("Risk checkpoint and dataset control periods differ.")
    scaler = checkpoint["scaler"]
    history_length = int(checkpoint["model_settings"]["history_length"])
    calibration_x, calibration_y = _materialize(calibration_samples, data, scaler, history_length)
    validation_x, validation_y = _materialize(validation_samples, data, scaler, history_length)
    temperatures = {}
    for model_type, network in networks.items():
        calibration_logits = _predict_logits(network, model_type, calibration_x)
        calibrated = fit_temperature(calibration_logits, calibration_y)
        expected = float(checkpoint["calibration"][model_type]["temperature"])
        if not math.isclose(float(calibrated["temperature"]), expected, rel_tol=0.0, abs_tol=1e-12) or calibrated["fitted"] != checkpoint["calibration"][model_type]["fitted"]:
            raise RiskError("Calibration cohort labels changed since the checkpoint was frozen.")
        temperatures[model_type] = expected
    raw_probabilities: dict[str, np.ndarray] = {}
    for model_type, network in networks.items():
        logits = _predict_logits(network, model_type, validation_x)
        raw_probabilities[model_type] = _sigmoid(logits / temperatures[model_type])
    train_prevalence = float(checkpoint["training_prevalence"])
    raw_probabilities["prevalence_only"] = np.full(len(validation_samples), train_prevalence, dtype=np.float64)
    raw_probabilities["relative_motion"] = np.asarray(
        [
            relative_motion_score(
                data.episodes[sample.trajectory_id].observations,
                sample.state_index,
                settings.horizon_steps,
                control_period_s,
            )
            for sample in validation_samples
        ],
        dtype=np.float64,
    )
    validation_episodes = {
        trajectory_id: episode
        for trajectory_id, episode in data.episodes.items()
        if str(episode.record.get("root_scene_id")) in validation_roots
        and episode.record.get("branch_role") in {"clean", "disturbed_baseline"}
    }
    model_metrics: dict[str, dict[str, Any]] = {}
    operating_points: dict[str, Any] = {}
    for model_type, probabilities in raw_probabilities.items():
        operating = _select_operating_threshold(
            validation_samples,
            validation_episodes,
            probabilities,
            settings,
            control_period_s,
        )
        operating_points[model_type] = operating
        model_metrics[model_type] = _score_events(
            validation_samples,
            validation_episodes,
            probabilities,
            float(operating["selected_threshold"]),
            settings,
            control_period_s,
        )
        model_metrics[model_type]["threshold_selection"] = operating
    # Add descriptive event-kind stratification after scoring. It never affects model inputs or thresholds.
    sudden_trajectories = {
        sample.trajectory_id
        for sample in validation_samples
        if sample.event_kind != "none"
    }
    sudden_sample_indexes = [index for index, sample in enumerate(validation_samples) if sample.trajectory_id in sudden_trajectories]
    sudden_samples = [validation_samples[index] for index in sudden_sample_indexes]
    sudden_episodes = {key: value for key, value in validation_episodes.items() if key in sudden_trajectories}
    for name, probabilities in raw_probabilities.items():
        if sudden_samples:
            model_metrics[name]["sudden_disturbance_forecast_metrics"] = _score_events(
                sudden_samples,
                sudden_episodes,
                probabilities[sudden_sample_indexes],
                float(operating_points[name]["selected_threshold"]),
                settings,
                control_period_s,
            )
        else:
            model_metrics[name]["sudden_disturbance_forecast_metrics"] = {
                "sample_count": 0,
                "event_count": 0,
                "event_recall": None,
                "note": "No sudden-disturbance forecast trajectories occur in this validation partition.",
            }
        model_metrics[name]["surprise_timing_disclosure"] = (
            "Scheduled disturbance timing is hidden from the predictor. Phase 04 censors windows whose next ten actions include an active event;"
            " therefore the reported disturbance-stratified forecast starts from eligible post-effect observations and makes no pre-effect surprise prediction claim."
        )
    trace_ids = _trace_selection(data, validation_samples, model_metrics)
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    traces = _write_trace_csv(output / "risk-traces.csv", trace_ids, data, validation_samples, raw_probabilities, model_metrics)
    _write_reliability_svg(output / "risk-reliability.svg", model_metrics)
    labels = [sample.target for sample in validation_samples]
    report_models = {
        name: {key: value for key, value in metrics.items() if key != "alerts_by_trajectory"}
        for name, metrics in model_metrics.items()
    }
    learned_operating_point_passed = any(
        operating_points[name]["status"].startswith("threshold_meets") for name in ("logistic", "gru")
    )
    result = {
        "schema_id": RISK_SCHEMA_ID,
        "status": "PARTIAL",
        "internal_operating_point_gate": "PASS" if learned_operating_point_passed else "PARTIAL",
        "phase_scope_note": "Results use only a six-root internal holdout of the Phase 04 training cohort; official validation, calibration, test, and reserved evaluation roots remain untouched.",
        "split_requested": split,
        "validation_source": "root-disjoint internal calibration/validation subsets of Phase 04 train roots",
        "validation_root_count": len(validation_roots),
        "calibration_root_count": len(calibration_roots),
        "training_root_count": len(training_roots),
        "validation_sample_count": len(validation_samples),
        "validation_class_counts": {"negative": int(np.count_nonzero(validation_y == 0)), "positive": int(np.count_nonzero(validation_y == 1))},
        "calibration_sample_count": len(calibration_samples),
        "calibration_class_counts": {"negative": int(np.count_nonzero(calibration_y == 0)), "positive": int(np.count_nonzero(calibration_y == 1))},
        "calibration_temperature": temperatures,
        "calibration_temperature_details": checkpoint["calibration"],
        "horizon_steps": settings.horizon_steps,
        "control_period_s": control_period_s,
        "horizon_seconds": settings.horizon_steps * control_period_s,
        "false_alarm_budget_per_100_clean_episodes": settings.false_alarms_per_100_clean_episodes,
        "operating_points_frozen_from_validation": operating_points,
        "models": report_models,
        "trace_artifact": "risk-traces.csv",
        "trace_selection": traces,
        "reliability_plot": "risk-reliability.svg",
        "frozen_split_checksum_sha256": data.split_manifest["checksum_sha256"],
        "internal_root_partition_checksum_sha256": checkpoint["risk_root_partition_checksum_sha256"],
        "official_validation_roots_loaded": False,
        "official_test_roots_loaded": False,
        "reserved_evaluation_seeds_loaded": False,
        "prevalence_only_baseline": "training positive prevalence, computed on training roots only",
        "default_planner_changed": False,
        "reactive_recovery_remains_default": True,
        "post_drop_detections_counted_as_advance_warning": False,
    }
    return result


def find_latest_risk_checkpoint(project_root: Path) -> Path:
    candidates = list((Path(project_root) / "artifacts" / "runs").glob("*/risk-model.pt"))
    if not candidates:
        raise FileNotFoundError("No risk checkpoint found; run train-risk first or pass --checkpoint.")
    return max(candidates, key=lambda path: path.parent.name)