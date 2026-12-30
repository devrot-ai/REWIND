"""Three-seed dynamics/risk training on the frozen Phase 04 root assignments."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import tomllib
import uuid
from typing import Any, Mapping, Sequence

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

from rewind.dynamics import (
    ACTION_FEATURE_ORDER,
    DYNAMICS_SCHEMA_ID,
    FEATURE_ALLOWLIST,
    PHYSICAL_STATE_ORDER,
    DynamicsPredictor,
    EpisodeData,
    _build_examples,
    _fit_training_scalers,
    _make_network,
    _make_rollout_windows,
    _mean_error_rows,
    _require_torch,
    _rollout_position_error,
    _torch_sequence_examples,
    _training_batch_update,
    _validation_rollout_error,
    load_dynamics_settings,
    load_predictor,
)
from rewind.episode_store import (
    FEATURE_SCHEMA_ID,
    STORE_SCHEMA_ID,
    _sha256_file,
    canonical_json,
    derive_model_inputs,
    read_jsonl,
    verify_split_manifest,
)
from rewind.risk import (
    FEATURE_ALLOWLIST as RISK_FEATURE_ALLOWLIST,
    RISK_HISTORY_WIDTH,
    RISK_INPUT_ORDER,
    RiskData,
    RiskEpisode,
    RiskSample,
    _fit_observation_scaler,
    _make_risk_network,
    _materialize,
    _predict_logits,
    _score_events,
    _select_operating_threshold,
    _sigmoid,
    _train_network,
    average_precision,
    fit_temperature,
    load_risk_settings,
    relative_motion_score,
)
from rewind.study.assigned_collection import (
    MANIFEST_NAME as ASSIGNED_MANIFEST_NAME,
    _assigned_root_groups,
    _read_json,
    _verify_seal,
    audit_assigned_collection,
)


SCHEMA_ID = "rewind-model-replicates-report-v1"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET = Path("artifacts/datasets/phase04-pilot-final-20261226")
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "model-replicates-v1.toml"


class ModelReplicatesError(RuntimeError):
    """Raised when split provenance or training/evaluation boundaries are invalid."""


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _write_json_atomic(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _load_config(path: Path) -> dict[str, Any]:
    try:
        with Path(path).open("rb") as file:
            config = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ModelReplicatesError(f"Cannot load model-replicates config: {error}") from error
    study = config.get("study", {})
    seeds = study.get("training_seeds")
    if (
        study.get("schema_id") != "rewind-model-replicates-v1"
        or not isinstance(seeds, list)
        or len(seeds) < 3
        or len(seeds) != len(set(seeds))
        or any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds)
    ):
        raise ModelReplicatesError("Config must define at least three distinct non-negative integer training seeds.")
    for section in ("dynamics", "risk"):
        if int(config.get(section, {}).get("maximum_epochs", 0)) <= 0:
            raise ModelReplicatesError(f"Config {section}.maximum_epochs must be positive.")
    if int(study.get("max_examples_per_epoch", 0)) <= 0 or int(study.get("max_rollout_windows_per_split", 0)) <= 0:
        raise ModelReplicatesError("Example and rollout-window limits must be positive.")
    if int(study.get("selection_horizon_steps", 0)) not in {1, 5, 10, 20}:
        raise ModelReplicatesError("Dynamics selection horizon must be one of the frozen horizons.")
    return config


def _resolve_root_groups(
    split_manifest: Mapping[str, Any],
    assigned_manifest: Mapping[str, Any],
    entries: Sequence[Mapping[str, Any]],
) -> dict[str, list[str]]:
    if not verify_split_manifest(split_manifest):
        raise ModelReplicatesError("Frozen Phase 04 split checksum/schema is invalid.")
    if not _verify_seal(assigned_manifest) or assigned_manifest.get("collection_status") != "COMPLETE":
        raise ModelReplicatesError("Assigned validation/calibration manifest is invalid or incomplete.")
    if assigned_manifest.get("final_test_roots_opened") is not False or assigned_manifest.get("test_root_resets") != 0:
        raise ModelReplicatesError("Refusing a dataset whose assignment manifest reports opening final test roots.")

    assigned_groups = _assigned_root_groups(split_manifest)
    expected_validation = {str(row["root_scene_id"]) for row in assigned_groups["validation"]}
    expected_calibration = {str(row["root_scene_id"]) for row in assigned_groups["calibration"]}
    selected = assigned_manifest.get("selected_root_ids")
    if not isinstance(selected, dict):
        raise ModelReplicatesError("Assigned manifest lacks selected root groups.")
    validation = set(str(value) for value in selected.get("validation", []))
    calibration = set(str(value) for value in selected.get("calibration", []))
    if not validation or not calibration or not validation.issubset(expected_validation) or not calibration.issubset(expected_calibration):
        raise ModelReplicatesError("Selected validation/calibration roots escaped their frozen assignment.")
    if validation & calibration:
        raise ModelReplicatesError("Selected validation and calibration roots overlap.")

    split_rows = split_manifest.get("roots", [])
    split_by_root = {str(row["root_scene_id"]): str(row["split"]) for row in split_rows}
    test_roots = {root_id for root_id, split_name in split_by_root.items() if split_name == "test"}
    test_roots.update(str(row["root_scene_id"]) for row in split_manifest.get("heldout_disturbance_roots", []))
    if validation & test_roots or calibration & test_roots:
        raise ModelReplicatesError("A selected validation/calibration root is also assigned to test.")

    collected_train = {
        str(row.get("root_scene_id"))
        for row in entries
        if row.get("split") == "train" and split_by_root.get(str(row.get("root_scene_id"))) == "train"
    }
    if not collected_train:
        raise ModelReplicatesError("No collected training roots are available.")
    groups = {
        "training": sorted(collected_train),
        "calibration": sorted(calibration),
        "validation": sorted(validation),
    }
    for group, root_ids in groups.items():
        for root_id in root_ids:
            expected_split = "train" if group == "training" else "validation"
            if split_by_root.get(root_id) != expected_split:
                raise ModelReplicatesError(f"Root {root_id} escaped the {group} assignment.")
    if any(set(groups[left]) & set(groups[right]) for left, right in (("training", "calibration"), ("training", "validation"), ("calibration", "validation"))):
        raise ModelReplicatesError("Training, calibration, and validation roots must be pairwise disjoint.")
    if any(row.get("split") == "test" or str(row.get("root_scene_id")) in test_roots for row in entries):
        raise ModelReplicatesError("Test-split episode metadata exists; refusing before opening trajectory payloads.")
    return groups


def _load_partitioned_data(dataset: Path, project_root: Path) -> tuple[dict[str, Any], dict[str, list[str]], list[EpisodeData], RiskData]:
    audit = audit_assigned_collection(dataset, project_root=project_root)
    if audit.get("status") != "PASS_COLLECTION_AUDIT" or not all(audit.get("checks", {}).values()):
        raise ModelReplicatesError("Assigned episode store audit did not pass.")
    store = _read_json(dataset / "store.json")
    split_manifest = _read_json(dataset / "splits.json")
    assigned = _read_json(dataset / ASSIGNED_MANIFEST_NAME)
    if store.get("schema_id") != STORE_SCHEMA_ID:
        raise ModelReplicatesError("Unexpected episode-store schema.")
    entries = read_jsonl(dataset / "manifest.jsonl")
    groups = _resolve_root_groups(split_manifest, assigned, entries)
    group_by_root = {root_id: group for group, root_ids in groups.items() for root_id in root_ids}

    episodes: list[EpisodeData] = []
    risk_episodes: dict[str, RiskEpisode] = {}
    episode_by_id: dict[str, EpisodeData] = {}
    seen_ids: set[str] = set()
    for entry in entries:
        trajectory_id = str(entry.get("trajectory_id", ""))
        root_id = str(entry.get("root_scene_id", ""))
        if not trajectory_id or trajectory_id in seen_ids:
            raise ModelReplicatesError("Trajectory IDs are missing or duplicated.")
        seen_ids.add(trajectory_id)
        group = group_by_root.get(root_id)
        if group is None:
            raise ModelReplicatesError(f"Trajectory root {root_id!r} is outside collected train/calibration/validation groups.")
        expected_split = "train" if group == "training" else "validation"
        if entry.get("split") != expected_split:
            raise ModelReplicatesError(f"Trajectory {trajectory_id} has a split inconsistent with its root assignment.")
        outcome = entry.get("episode_outcome") or {}
        if outcome.get("valid") is not True or outcome.get("status") != "complete":
            continue
        arrays_path = (dataset / str(entry.get("arrays_path", ""))).resolve()
        if dataset not in arrays_path.parents or not arrays_path.is_file():
            raise ModelReplicatesError(f"Invalid trajectory payload path for {trajectory_id}.")
        if _sha256_file(arrays_path) != entry.get("arrays_sha256"):
            raise ModelReplicatesError(f"Trajectory payload checksum mismatch for {trajectory_id}.")
        try:
            with np.load(arrays_path, allow_pickle=False) as archive:
                observations = np.asarray(archive["observations"], dtype=np.float32)
                requested = np.asarray(archive["requested_actions"], dtype=np.float32)
        except (OSError, KeyError, ValueError) as error:
            raise ModelReplicatesError(f"Cannot read public transition arrays for {trajectory_id}: {error}") from error
        if observations.ndim != 2 or observations.shape[1] != 31 or requested.shape != (len(observations) - 1, 4):
            raise ModelReplicatesError(f"Invalid T+1/T transition alignment for {trajectory_id}.")
        if len(observations) < 2 or not np.isfinite(observations).all() or not np.isfinite(requested).all():
            raise ModelReplicatesError(f"Non-finite or empty public trajectory for {trajectory_id}.")
        public = derive_model_inputs(observations).astype(np.float32, copy=False)
        if not np.allclose(public[:, 6:9], public[:, 3:6] - public[:, 0:3], atol=2e-5, rtol=0.0):
            raise ModelReplicatesError(f"Derived relative-position feature mismatch in {trajectory_id}.")
        if not np.allclose(public[:, 25:28], public[:, 3:6], atol=2e-5, rtol=0.0):
            raise ModelReplicatesError(f"Derived achieved-goal feature mismatch in {trajectory_id}.")
        record = dict(entry)
        episode = EpisodeData(record, public.copy(), requested.copy())
        episodes.append(episode)
        episode_by_id[trajectory_id] = episode

    labels = read_jsonl(dataset / "labels.jsonl")
    forecast_by_trajectory: dict[str, list[dict[str, Any]]] = defaultdict(list)
    onset_by_trajectory: dict[str, list[int]] = defaultdict(list)
    samples: list[RiskSample] = []
    for row in labels:
        trajectory_id = str(row.get("trajectory_id", ""))
        root_id = str(row.get("root_scene_id", ""))
        group = group_by_root.get(root_id)
        if group is None:
            continue
        if row.get("split") != ("train" if group == "training" else "validation"):
            raise ModelReplicatesError("Label row split does not match the root assignment.")
        if row.get("label_kind") == "loss_of_grasp_onset":
            onset_by_trajectory[trajectory_id].append(int(row["onset_state_index"]))
        elif row.get("label_kind") == "loss_of_grasp_forecast":
            forecast_by_trajectory[trajectory_id].append(dict(row))
            entry = episode_by_id.get(trajectory_id)
            if entry is None:
                continue
            if entry.record.get("branch_role") not in {"clean", "disturbed_baseline"}:
                continue
            samples.append(
                RiskSample(
                    root_scene_id=root_id,
                    trajectory_id=trajectory_id,
                    state_index=int(row["state_index"]),
                    target=row.get("target") is True,
                    onset_state_index=None if row.get("positive_onset_state_index") is None else int(row["positive_onset_state_index"]),
                    event_kind=str(row.get("event_kind", "none")),
                    branch_role=str(row.get("branch_role", entry.record.get("branch_role", ""))),
                )
            )

    risk_episode_map: dict[str, RiskEpisode] = {}
    for episode in episodes:
        if episode.record.get("branch_role") not in {"clean", "disturbed_baseline"}:
            continue
        trajectory_id = str(episode.record["trajectory_id"])
        risk_episode_map[trajectory_id] = RiskEpisode(
            record=episode.record,
            observations=episode.observations,
            requested_actions=episode.requested_actions,
            forecast_rows=tuple(forecast_by_trajectory.get(trajectory_id, ())),
            onset_state_indices=tuple(sorted(onset_by_trajectory.get(trajectory_id, ()))),
        )
    samples.sort(key=lambda item: (item.trajectory_id, item.state_index))
    if len({(sample.trajectory_id, sample.state_index) for sample in samples}) != len(samples):
        raise ModelReplicatesError("Duplicate risk forecast sample state encountered.")
    risk_data = RiskData(dataset, store, split_manifest, risk_episode_map, tuple(samples))
    return {"store": store, "split": split_manifest, "assigned": assigned, "audit": audit}, groups, episodes, risk_data


def _episodes_for_group(episodes: Sequence[EpisodeData], roots: Sequence[str], *, clean_only: bool = False) -> list[EpisodeData]:
    wanted = set(roots)
    return [
        episode for episode in episodes
        if str(episode.record["root_scene_id"]) in wanted
        and (not clean_only or episode.record.get("branch_role") == "clean")
    ]


def _training_batch_inputs(input_tensor: Any, indexes: np.ndarray, model_type: str) -> Any:
    batch = input_tensor[indexes]
    expected_rank = 2 if model_type == "mlp" else 3 if model_type == "gru" else None
    if expected_rank is None or batch.ndim != expected_rank:
        raise ModelReplicatesError(f"{model_type} training batch has an invalid tensor rank.")
    return batch


def _risk_samples_for_group(samples: Sequence[RiskSample], roots: Sequence[str]) -> list[RiskSample]:
    wanted = set(roots)
    return [sample for sample in samples if sample.root_scene_id in wanted]


def _risk_episodes_for_group(data: RiskData, roots: Sequence[str]) -> dict[str, RiskEpisode]:
    wanted = set(roots)
    return {
        trajectory_id: episode for trajectory_id, episode in data.episodes.items()
        if str(episode.record["root_scene_id"]) in wanted
    }


def _summary(values: Sequence[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return {"count": 0, "mean": None, "sample_sd": None}
    return {
        "count": int(len(array)),
        "mean": float(np.mean(array)),
        "sample_sd": 0.0 if len(array) == 1 else float(np.std(array, ddof=1)),
    }


def _evaluate_dynamics(predictor: DynamicsPredictor, windows: Sequence[Any], horizons: Sequence[int]) -> dict[str, Any]:
    by_root: dict[str, dict[int, list[dict[str, float]]]] = defaultdict(lambda: defaultdict(list))
    by_contact: dict[str, dict[int, list[dict[str, float]]]] = defaultdict(lambda: defaultdict(list))
    max_horizon = max(int(value) for value in horizons)
    for window in windows:
        rollout = predictor.rollout(
            window.initial_observations,
            window.previous_requested_actions,
            window.proposed_actions[:max_horizon],
        )
        if not np.isfinite(rollout).all():
            raise ModelReplicatesError("Dynamics evaluation produced non-finite rollout states.")
        for horizon in horizons:
            error = _rollout_position_error(rollout[int(horizon)], window.future_observations_for_scoring_only[int(horizon) - 1])
            by_root[window.root_scene_id][int(horizon)].append(error)
            by_contact["near_contact_proxy" if window.near_contact_proxy else "free_motion"][int(horizon)].append(error)

    result: dict[str, Any] = {"root_count": len(by_root), "window_count": len(windows), "by_horizon": {}}
    for horizon in horizons:
        root_rows: dict[str, dict[str, float]] = {}
        for root_id, root_horizons in by_root.items():
            rows = root_horizons[int(horizon)]
            root_rows[root_id] = {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}
        metrics = {}
        for name in ("cube_position_error_cm", "gripper_position_error_cm", "relative_position_drift_cm", "combined_position_error_m"):
            summary = _summary([row[name] for row in root_rows.values()])
            metrics[name] = {**summary, "unit": "m" if name.endswith("_m") else "cm"}
        metrics["by_contact_phase_proxy"] = {}
        for phase in ("near_contact_proxy", "free_motion"):
            rows = by_contact.get(phase, {}).get(int(horizon), [])
            metrics["by_contact_phase_proxy"][phase] = _mean_error_rows(rows)
        metrics["root_metrics"] = root_rows
        result["by_horizon"][str(horizon)] = metrics
    return result


def _risk_metric_summary(metrics: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    fields = (
        "precision_recall_auc_average_precision",
        "brier_score",
        "event_recall",
        "median_warning_time_seconds",
        "false_alarms_per_100_clean_episodes",
        "missed_events",
        "unmatched_alerts",
    )
    result = {}
    for field in fields:
        values = [float(row[field]) for row in metrics if row.get(field) is not None]
        result[field] = _summary(values)
    return result


def _root_balanced_risk_metrics(
    samples: Sequence[RiskSample],
    data: RiskData,
    probabilities: np.ndarray,
    threshold: float,
    settings: Any,
) -> dict[str, Any]:
    per_root: dict[str, dict[str, Any]] = {}
    probability_by_sample = {
        (sample.trajectory_id, sample.state_index): float(probabilities[index])
        for index, sample in enumerate(samples)
    }
    for root_id in sorted({sample.root_scene_id for sample in samples}):
        root_samples = [sample for sample in samples if sample.root_scene_id == root_id]
        root_probabilities = np.asarray(
            [probability_by_sample[(sample.trajectory_id, sample.state_index)] for sample in root_samples],
            dtype=np.float64,
        )
        root_episodes = _risk_episodes_for_group(data, [root_id])
        score = _score_events(
            root_samples,
            root_episodes,
            root_probabilities,
            threshold,
            settings,
            float(data.store["control_period_s"]),
        )
        per_root[root_id] = {
            name: score.get(name)
            for name in (
                "precision_recall_auc_average_precision",
                "brier_score",
                "event_recall",
                "median_warning_time_seconds",
                "false_alarms_per_100_clean_episodes",
                "missed_events",
                "unmatched_alerts",
            )
        }
    summaries = {}
    for name in (
        "precision_recall_auc_average_precision",
        "brier_score",
        "event_recall",
        "median_warning_time_seconds",
        "false_alarms_per_100_clean_episodes",
        "missed_events",
        "unmatched_alerts",
    ):
        values = [float(row[name]) for row in per_root.values() if row.get(name) is not None]
        summaries[name] = _summary(values)
    return {"root_count": len(per_root), "mean_and_sample_sd_across_roots": summaries}


def _select_dynamics_replicate(results: Sequence[Mapping[str, Any]], horizon: int) -> Mapping[str, Any]:
    if not results:
        raise ModelReplicatesError("No dynamics replicate is available for calibration selection.")
    key = str(int(horizon))
    return min(
        results,
        key=lambda row: (
            float(row["calibration_metrics"]["by_horizon"][key]["combined_position_error_m"]["mean"]),
            str(row["model_type"]),
            int(row["seed"]),
        ),
    )


def _select_risk_replicate(results: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    if not results:
        raise ModelReplicatesError("No risk replicate is available for calibration selection.")
    return max(
        results,
        key=lambda row: (
            -1.0 if row.get("calibration_average_precision") is None else float(row["calibration_average_precision"]),
            -float(row["calibration_brier_score"]),
            str(row["model_type"]),
            -int(row["seed"]),
        ),
    )


def _risk_probabilities(network: Any, model_type: str, features: np.ndarray, temperature: float) -> np.ndarray:
    return _sigmoid(_predict_logits(network, model_type, features) / float(temperature))


def _save_dynamics_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    torch = _require_torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(dict(payload), temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _train_dynamics_replicate(
    *,
    model_type: str,
    seed: int,
    settings: Any,
    train_episodes: Sequence[EpisodeData],
    calibration_windows: Sequence[Any],
    store: Mapping[str, Any],
    split_checksum: str,
    output: Path,
    max_epochs: int,
    patience: int,
    max_examples_per_epoch: int,
) -> tuple[DynamicsPredictor, dict[str, Any]]:
    torch = _require_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    scaler = _fit_training_scalers(train_episodes)
    scaler["fit_root_group"] = "phase04_frozen_train_roots_only"
    train_roots = sorted({str(item.record["root_scene_id"]) for item in train_episodes})
    if set(scaler["training_root_scene_ids"]) != set(train_roots):
        raise ModelReplicatesError("Dynamics scaler root provenance differs from the training trajectories.")
    sequences, targets, _ = _build_examples(train_episodes, scaler, settings.history_length)
    model_inputs, targets = _torch_sequence_examples(sequences, targets, model_type)
    if not len(model_inputs):
        raise ModelReplicatesError("Dynamics training found no transitions.")
    network = _make_network(model_type, settings).cpu()
    optimizer = torch.optim.AdamW(network.parameters(), lr=settings.learning_rate)
    loss_function = torch.nn.MSELoss()
    input_tensor = torch.from_numpy(np.asarray(model_inputs, dtype=np.float32))
    target_tensor = torch.from_numpy(np.asarray(targets, dtype=np.float32))
    rng = np.random.default_rng(seed)
    best_error = float("inf")
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    stale_epochs = 0
    history = []
    example_limit = min(len(input_tensor), max_examples_per_epoch)
    for epoch in range(1, max_epochs + 1):
        network.train()
        indexes = rng.permutation(len(input_tensor))[:example_limit]
        losses = []
        for start in range(0, len(indexes), settings.batch_size):
            batch = indexes[start : start + settings.batch_size]
            batch_input = _training_batch_inputs(input_tensor, batch, model_type)
            loss, _gradient_norm = _training_batch_update(
                network, optimizer, loss_function, batch_input, target_tensor[batch], settings.gradient_clip_norm
            )
            losses.append(loss)
        predictor = DynamicsPredictor(
            model_type,
            scaler=scaler,
            network=network,
            control_period_s=float(store["control_period_s"]),
            action_low=store["action_bounds"]["low"],
            action_high=store["action_bounds"]["high"],
            history_length=settings.history_length,
        )
        network.eval()
        calibration_error = _validation_rollout_error(predictor, calibration_windows, 5)
        history.append({"epoch": epoch, "training_normalized_mse": float(np.mean(losses)), "calibration_5_step_position_error_m": calibration_error})
        if calibration_error < best_error:
            best_error = calibration_error
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    if best_state is None:
        raise ModelReplicatesError(f"{model_type} seed {seed} did not produce a best checkpoint.")
    network.load_state_dict(best_state)
    network.eval()
    predictor = DynamicsPredictor(
        model_type,
        scaler=scaler,
        network=network,
        control_period_s=float(store["control_period_s"]),
        action_low=store["action_bounds"]["low"],
        action_high=store["action_bounds"]["high"],
        history_length=settings.history_length,
    )
    partition = {
        "schema_id": "rewind-model-replicate-root-partition-v1",
        "training_root_scene_ids": train_roots,
        "calibration_root_scene_ids": sorted({window.root_scene_id for window in calibration_windows}),
        "selection_metric": "root-balanced five-step mean gripper/cube position error",
        "official_test_roots_loaded": False,
        "checksum_sha256": _sha256_json({"training": train_roots, "calibration": sorted({window.root_scene_id for window in calibration_windows})}),
    }
    checkpoint = {
        "schema_id": DYNAMICS_SCHEMA_ID,
        "model_type": model_type,
        "state_dict": network.state_dict(),
        "feature_order": list(FEATURE_ALLOWLIST),
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "physical_state_order": list(PHYSICAL_STATE_ORDER),
        "action_feature_order": list(ACTION_FEATURE_ORDER),
        "scaler": scaler,
        "frozen_split_checksum_sha256": split_checksum,
        "internal_root_partition": partition,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_calibration_5_step_position_error_m": best_error,
        "history_length": settings.history_length,
        "model_settings": settings.to_dict(),
        "control_period_s": float(store["control_period_s"]),
        "action_low": list(store["action_bounds"]["low"]),
        "action_high": list(store["action_bounds"]["high"]),
        "profile": "phase04_train_roots_three_seed_replicates",
        "torch_version": str(torch.__version__),
        "device": "cpu",
        "recorded_action_conditioning": True,
        "disturbance_metadata_used_as_input": False,
        "future_applied_actions_used": False,
        "official_validation_roots_used_for_training_or_selection": False,
        "official_test_roots_loaded": False,
    }
    checkpoint_path = output / f"dynamics-{model_type}-seed-{seed}.pt"
    _save_dynamics_checkpoint(checkpoint_path, checkpoint)
    reloaded, loaded_checkpoint = load_predictor(checkpoint_path)
    probe = calibration_windows[0]
    expected = predictor.rollout(probe.initial_observations, probe.previous_requested_actions, probe.proposed_actions[:1])
    actual = reloaded.rollout(probe.initial_observations, probe.previous_requested_actions, probe.proposed_actions[:1])
    if not np.array_equal(expected, actual):
        raise ModelReplicatesError("Dynamics checkpoint reload changed the one-step prediction.")
    return reloaded, {
        "model_type": model_type,
        "seed": seed,
        "checkpoint_path": checkpoint_path.name,
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_calibration_5_step_position_error_m": best_error,
        "training_example_count": int(len(model_inputs)),
        "examples_per_epoch": example_limit,
        "training_roots": train_roots,
        "calibration_root_scene_ids": partition["calibration_root_scene_ids"],
        "scaler_training_roots": scaler["training_root_scene_ids"],
        "epoch_history": history,
        "reload_prediction_identical": True,
        "loaded_checkpoint_split_sha256": loaded_checkpoint["frozen_split_checksum_sha256"],
    }


def _train_risk_replicate(
    *,
    model_type: str,
    seed: int,
    settings: Any,
    train_samples: Sequence[RiskSample],
    calibration_samples: Sequence[RiskSample],
    train_data: RiskData,
    calibration_data: RiskData,
    output: Path,
    epochs: int,
) -> tuple[Any, dict[str, Any], np.ndarray, dict[str, Any]]:
    torch = _require_torch()
    settings = settings.__class__(**{**settings.__dict__, "research_epochs": epochs, "smoke_epochs": epochs})
    scaler = _fit_observation_scaler(train_data, train_samples, settings.history_length)
    training_roots = sorted({sample.root_scene_id for sample in train_samples})
    if set(scaler["fit_root_scene_ids"]) != set(training_roots):
        raise ModelReplicatesError("Risk scaler contains roots outside the training samples.")
    features, labels = _materialize(train_samples, train_data, scaler, settings.history_length)
    network, training_summary = _train_network(model_type, features, labels, settings, "research", seed)
    calibration_x, calibration_y = _materialize(calibration_samples, calibration_data, scaler, settings.history_length)
    logits = _predict_logits(network, model_type, calibration_x)
    temperature = fit_temperature(logits, calibration_y)
    probabilities = _sigmoid(logits / float(temperature["temperature"]))
    calibration_roots = sorted({sample.root_scene_id for sample in calibration_samples})
    calibration_episodes = _risk_episodes_for_group(calibration_data, calibration_roots)
    operating = _select_operating_threshold(
        calibration_samples,
        calibration_episodes,
        probabilities,
        settings,
        float(calibration_data.store["control_period_s"]),
    )
    checkpoint = {
        "schema_id": "rewind-risk-model-replicate-v1",
        "model_type": model_type,
        "state_dict": network.state_dict(),
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_order": list(RISK_FEATURE_ALLOWLIST),
        "input_order": list(RISK_INPUT_ORDER),
        "risk_history_width": RISK_HISTORY_WIDTH,
        "risk_settings": dict(settings.__dict__),
        "scaler": scaler,
        "temperature_calibration": temperature,
        "operating_point": operating,
        "training_seed": seed,
        "training_root_scene_ids": training_roots,
        "calibration_root_scene_ids": calibration_roots,
        "frozen_split_checksum_sha256": train_data.split_manifest["checksum_sha256"],
        "false_alarms_per_100_clean_episodes": settings.false_alarms_per_100_clean_episodes,
        "input_boundary": "public observations through current s[t] plus requested commands through a[t-1] only",
        "future_actions_or_observations_used_as_inputs": False,
        "disturbance_metadata_used_as_input": False,
        "controller_information_used_as_input": False,
        "simulator_state_used_as_input": False,
        "official_test_roots_loaded": False,
        "device": "cpu",
        "torch_version": str(torch.__version__),
    }
    checkpoint_path = output / f"risk-{model_type}-seed-{seed}.pt"
    _save_dynamics_checkpoint(checkpoint_path, checkpoint)
    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    reloaded = _make_risk_network(model_type, settings).cpu()
    reloaded.load_state_dict(loaded["state_dict"])
    reloaded.eval()
    check_logits = _predict_logits(reloaded, model_type, calibration_x[: min(16, len(calibration_x))])
    if not np.array_equal(check_logits, logits[: len(check_logits)]):
        raise ModelReplicatesError("Risk checkpoint reload changed calibration logits.")
    return reloaded, scaler, probabilities, {
        "model_type": model_type,
        "seed": seed,
        "checkpoint_path": checkpoint_path.name,
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "training": training_summary,
        "training_roots": training_roots,
        "calibration_roots": calibration_roots,
        "scaler_training_roots": scaler["fit_root_scene_ids"],
        "temperature_calibration": temperature,
        "operating_point": operating,
        "calibration_average_precision": average_precision(calibration_y.astype(bool), probabilities),
        "calibration_brier_score": float(np.mean((probabilities - calibration_y) ** 2)),
        "reload_logits_identical": True,
    }


def _risk_outputs_for_replicate(
    network: Any,
    model_type: str,
    scaler: Mapping[str, Any],
    temperature: float,
    threshold: float,
    samples: Sequence[RiskSample],
    data: RiskData,
    settings: Any,
) -> dict[str, Any]:
    features, labels = _materialize(samples, data, scaler, settings.history_length)
    probabilities = _risk_probabilities(network, model_type, features, temperature)
    roots = sorted({sample.root_scene_id for sample in samples})
    episodes = _risk_episodes_for_group(data, roots)
    score = _score_events(samples, episodes, probabilities, threshold, settings, float(data.store["control_period_s"]))
    score.pop("alerts_by_trajectory", None)
    score["model_type"] = model_type
    score["forecast_seconds"] = int(settings.horizon_steps) * float(data.store["control_period_s"])
    score["root_count"] = len(roots)
    score["episode_count"] = len(episodes)
    score["positive_count"] = int(np.count_nonzero(labels == 1))
    score["negative_count"] = int(np.count_nonzero(labels == 0))
    score["root_balanced_metrics"] = _root_balanced_risk_metrics(
        samples, data, probabilities, threshold, settings
    )
    return score


def run_model_replicates(
    *,
    dataset_directory: Path = DEFAULT_DATASET,
    output_directory: Path,
    config_path: Path = DEFAULT_CONFIG,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    root = Path(project_root).resolve()
    dataset = Path(dataset_directory)
    if not dataset.is_absolute():
        dataset = root / dataset
    dataset = dataset.resolve()
    if root not in dataset.parents or not dataset.is_dir():
        raise ModelReplicatesError("Dataset must be an existing path beneath the repository root.")
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = root / config_file
    config_file = config_file.resolve()
    config = _load_config(config_file)
    output = Path(output_directory)
    if not output.is_absolute():
        output = root / output
    output = output.resolve()
    if root not in output.parents or output.exists():
        raise ModelReplicatesError("Output must be a new directory inside the repository; refusing overwrite/outside paths.")
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    provenance, groups, episodes, risk_data = _load_partitioned_data(dataset, root)
    train_roots = groups["training"]
    calibration_roots = groups["calibration"]
    validation_roots = groups["validation"]
    seed_values = [int(value) for value in config["study"]["training_seeds"]]
    if len(train_roots) < 3 or not calibration_roots or not validation_roots:
        raise ModelReplicatesError("At least three train roots and nonempty calibration/validation root groups are required.")

    from dataclasses import replace

    dynamics_settings = replace(
        load_dynamics_settings(root / "configs" / "dynamics.toml"),
        research_epochs=int(config["dynamics"]["maximum_epochs"]),
        early_stopping_patience=int(config["dynamics"]["early_stopping_patience"]),
        max_windows=int(config["study"]["max_rollout_windows_per_split"]),
    )
    risk_settings = replace(
        load_risk_settings(root / "configs" / "risk.toml"),
        research_epochs=int(config["risk"]["maximum_epochs"]),
        false_alarms_per_100_clean_episodes=float(config["risk"]["false_alarms_per_100_clean_episodes"]),
    )
    dynamics_training = _episodes_for_group(episodes, train_roots)
    calibration_clean = _episodes_for_group(episodes, calibration_roots, clean_only=True)
    validation_clean = _episodes_for_group(episodes, validation_roots, clean_only=True)
    if {str(row.record["root_scene_id"]) for row in calibration_clean} != set(calibration_roots):
        raise ModelReplicatesError("Each calibration root must have a clean episode for dynamics model selection.")
    if {str(row.record["root_scene_id"]) for row in validation_clean} != set(validation_roots):
        raise ModelReplicatesError("Each validation root must have a clean episode for final dynamics reporting.")
    horizons = tuple(int(value) for value in dynamics_settings.horizons)
    calibration_windows, _ = _make_rollout_windows(
        calibration_clean, calibration_roots, horizon=max(horizons),
        max_windows=int(config["study"]["max_rollout_windows_per_split"]),
        near_contact_threshold_m=dynamics_settings.near_contact_threshold_m,
    )
    validation_windows, _ = _make_rollout_windows(
        validation_clean, validation_roots, horizon=max(horizons),
        max_windows=int(config["study"]["max_rollout_windows_per_split"]),
        near_contact_threshold_m=dynamics_settings.near_contact_threshold_m,
    )

    dynamics_results = []
    dynamics_predictors: dict[tuple[str, int], DynamicsPredictor] = {}
    for model_type in ("mlp", "gru"):
        for seed in seed_values:
            predictor, training = _train_dynamics_replicate(
                model_type=model_type,
                seed=seed,
                settings=dynamics_settings,
                train_episodes=dynamics_training,
                calibration_windows=calibration_windows,
                store=provenance["store"],
                split_checksum=str(provenance["split"]["checksum_sha256"]),
                output=output,
                max_epochs=int(config["dynamics"]["maximum_epochs"]),
                patience=int(config["dynamics"]["early_stopping_patience"]),
                max_examples_per_epoch=int(config["study"]["max_examples_per_epoch"]),
            )
            calibration_metrics = _evaluate_dynamics(predictor, calibration_windows, horizons)
            validation_metrics = _evaluate_dynamics(predictor, validation_windows, horizons)
            training["calibration_metrics"] = calibration_metrics
            training["validation_metrics"] = validation_metrics
            dynamics_results.append(training)
            dynamics_predictors[(model_type, seed)] = predictor

    selection_horizon = str(int(config["study"]["selection_horizon_steps"]))
    dynamics_selected = _select_dynamics_replicate(dynamics_results, int(selection_horizon))
    baseline_metrics = {}
    for model_type in ("persistence", "constant_velocity"):
        predictor = DynamicsPredictor(
            model_type,
            control_period_s=float(provenance["store"]["control_period_s"]),
            action_low=provenance["store"]["action_bounds"]["low"],
            action_high=provenance["store"]["action_bounds"]["high"],
            history_length=dynamics_settings.history_length,
        )
        baseline_metrics[model_type] = {
            "calibration": _evaluate_dynamics(predictor, calibration_windows, horizons),
            "validation": _evaluate_dynamics(predictor, validation_windows, horizons),
        }

    train_samples = _risk_samples_for_group(risk_data.samples, train_roots)
    calibration_samples = _risk_samples_for_group(risk_data.samples, calibration_roots)
    validation_samples = _risk_samples_for_group(risk_data.samples, validation_roots)
    if not train_samples or not calibration_samples or not validation_samples:
        raise ModelReplicatesError("Risk model fitting and reporting requires eligible train, calibration, and validation windows.")
    if {sample.root_scene_id for sample in train_samples} - set(train_roots):
        raise ModelReplicatesError("Risk training labels escaped train roots.")
    if set(np.asarray([sample.target for sample in train_samples], dtype=np.int8).tolist()) != {0, 1}:
        raise ModelReplicatesError("Training roots do not contain both forecast classes.")
    train_risk_data = RiskData(dataset, risk_data.store, risk_data.split_manifest, _risk_episodes_for_group(risk_data, train_roots), tuple(train_samples))
    calibration_risk_data = RiskData(dataset, risk_data.store, risk_data.split_manifest, _risk_episodes_for_group(risk_data, calibration_roots), tuple(calibration_samples))
    validation_risk_data = RiskData(dataset, risk_data.store, risk_data.split_manifest, _risk_episodes_for_group(risk_data, validation_roots), tuple(validation_samples))

    risk_results = []
    risk_candidates: dict[tuple[str, int], tuple[Any, dict[str, Any], dict[str, Any]]] = {}
    for model_type in ("logistic", "gru"):
        for seed in seed_values:
            network, scaler, _cal_probabilities, training = _train_risk_replicate(
                model_type=model_type,
                seed=seed,
                settings=risk_settings,
                train_samples=train_samples,
                calibration_samples=calibration_samples,
                train_data=train_risk_data,
                calibration_data=calibration_risk_data,
                output=output,
                epochs=int(config["risk"]["maximum_epochs"]),
            )
            threshold = float(training["operating_point"]["selected_threshold"])
            temperature = float(training["temperature_calibration"]["temperature"])
            validation_metrics = _risk_outputs_for_replicate(
                network, model_type, scaler, temperature, threshold,
                validation_samples, validation_risk_data, risk_settings,
            )
            training["validation_metrics"] = validation_metrics
            training["validation_temperature_applied"] = temperature
            risk_results.append(training)
            risk_candidates[(model_type, seed)] = (network, scaler, training)

    risk_selected = _select_risk_replicate(risk_results)
    # Baseline scores and thresholds are also fixed using calibration roots only.
    train_prevalence = float(np.mean([sample.target for sample in train_samples]))
    baseline_scores: dict[str, tuple[np.ndarray, str]] = {
        "prevalence_only": (np.full(len(calibration_samples), train_prevalence, dtype=np.float64), "probability"),
        "relative_motion": (
            np.asarray([
                relative_motion_score(
                    calibration_risk_data.episodes[sample.trajectory_id].observations,
                    sample.state_index,
                    risk_settings.horizon_steps,
                    float(calibration_risk_data.store["control_period_s"]),
                )
                for sample in calibration_samples
            ], dtype=np.float64),
            "normalized_score_not_probability",
        ),
    }
    risk_baselines = {}
    calibration_risk_episodes = _risk_episodes_for_group(calibration_risk_data, calibration_roots)
    validation_risk_episodes = _risk_episodes_for_group(validation_risk_data, validation_roots)
    for name, (calibration_scores, score_kind) in baseline_scores.items():
        operating = _select_operating_threshold(
            calibration_samples, calibration_risk_episodes, calibration_scores,
            risk_settings, float(provenance["store"]["control_period_s"]),
        )
        validation_scores = (
            np.full(len(validation_samples), train_prevalence, dtype=np.float64)
            if name == "prevalence_only"
            else np.asarray([
                relative_motion_score(
                    validation_risk_data.episodes[sample.trajectory_id].observations,
                    sample.state_index,
                    risk_settings.horizon_steps,
                    float(validation_risk_data.store["control_period_s"]),
                )
                for sample in validation_samples
            ], dtype=np.float64)
        )
        validation_score = _score_events(
            validation_samples, validation_risk_episodes, validation_scores,
            float(operating["selected_threshold"]), risk_settings,
            float(provenance["store"]["control_period_s"]),
        )
        validation_score.pop("alerts_by_trajectory", None)
        validation_score.update({
            "score_kind": score_kind,
            "model_type": name,
            "root_count": len(validation_roots),
            "episode_count": len(validation_risk_episodes),
            "forecast_seconds": risk_settings.horizon_steps * float(provenance["store"]["control_period_s"]),
            "operating_point_selected_on": "calibration_roots_only",
            "operating_point": operating,
            "root_balanced_metrics": _root_balanced_risk_metrics(
                validation_samples,
                validation_risk_data,
                validation_scores,
                float(operating["selected_threshold"]),
                risk_settings,
            ),
        })
        risk_baselines[name] = validation_score

    risk_summary: dict[str, Any] = {}
    for model_type in ("logistic", "gru"):
        rows = [row for row in risk_results if row["model_type"] == model_type]
        risk_summary[model_type] = {
            "replicate_count": len(rows),
            "validation_mean_and_spread_across_seeds": _risk_metric_summary([row["validation_metrics"] for row in rows]),
            "validation_root_balanced_mean_and_spread_across_seeds": {
                metric: _summary([
                    float(row["validation_metrics"]["root_balanced_metrics"]["mean_and_sample_sd_across_roots"][metric]["mean"])
                    for row in rows
                    if row["validation_metrics"]["root_balanced_metrics"]["mean_and_sample_sd_across_roots"][metric]["mean"] is not None
                ])
                for metric in _risk_metric_summary([rows[0]["validation_metrics"]])
            },
            "replicates": rows,
        }

    dynamics_summary: dict[str, Any] = {}
    for model_type in ("mlp", "gru"):
        rows = [row for row in dynamics_results if row["model_type"] == model_type]
        by_horizon: dict[str, Any] = {}
        for horizon in horizons:
            horizon_key = str(horizon)
            fields = ("cube_position_error_cm", "gripper_position_error_cm", "relative_position_drift_cm")
            by_horizon[horizon_key] = {
                field: _summary([
                    float(row["validation_metrics"]["by_horizon"][horizon_key][field]["mean"])
                    for row in rows
                ])
                for field in fields
            }
        dynamics_summary[model_type] = {"replicate_count": len(rows), "validation_mean_and_spread_across_seeds": by_horizon}

    _require_torch().set_num_threads(1)
    report = {
        "schema_id": SCHEMA_ID,
        "status": "PARTIAL_MULTI_SEED_DEVELOPMENT",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset.relative_to(root)),
        "dataset_store_schema_id": provenance["store"].get("schema_id"),
        "frozen_split_checksum_sha256": provenance["split"]["checksum_sha256"],
        "assigned_collection_checksum_sha256": provenance["assigned"]["checksum_sha256"],
        "root_counts": {group: len(values) for group, values in groups.items()},
        "root_ids": groups,
        "trajectory_counts_by_group": {
            group: sum(str(episode.record["root_scene_id"]) in set(root_ids) for episode in episodes)
            for group, root_ids in groups.items()
        },
        "risk_forecast_counts_by_group": {
            group: {
                "positive": sum(sample.target for sample in risk_data.samples if sample.root_scene_id in set(root_ids)),
                "negative": sum(not sample.target for sample in risk_data.samples if sample.root_scene_id in set(root_ids)),
                "event_roots": len({sample.root_scene_id for sample in risk_data.samples if sample.root_scene_id in set(root_ids) and sample.target}),
            }
            for group, root_ids in groups.items()
        },
        "training_seeds": seed_values,
        "training_profile": {
            "device": "cpu",
            "torch_threads": 1,
            "dynamics_maximum_epochs": int(config["dynamics"]["maximum_epochs"]),
            "dynamics_patience": int(config["dynamics"]["early_stopping_patience"]),
            "risk_epochs": int(config["risk"]["maximum_epochs"]),
            "max_examples_per_epoch": int(config["study"]["max_examples_per_epoch"]),
            "models": ["dynamics-mlp", "dynamics-gru", "risk-logistic", "risk-gru"],
        },
        "dynamics": {
            "selected_on_calibration": {
                "model_type": dynamics_selected["model_type"],
                "seed": dynamics_selected["seed"],
                "selection_horizon_steps": int(selection_horizon),
                "selection_metric": "root-balanced mean cube/gripper position error on clean calibration rollouts",
                "calibration_combined_position_error_m": dynamics_selected["calibration_metrics"]["by_horizon"][selection_horizon]["combined_position_error_m"],
                "validation_not_used_for_selection": True,
            },
            "seed_results": dynamics_results,
            "validation_mean_and_spread_across_seeds": dynamics_summary,
            "baselines": baseline_metrics,
            "baseline_comparison_scope": "persistence and constant velocity use the same validation windows, requested action prefixes, horizons, and root-balanced aggregation",
            "future_requested_action_disclosure": "Recorded-action prediction evaluation supplies the recorded future requested command sequence; future observations and applied actions are never rollout inputs.",
        },
        "risk": {
            "selected_on_calibration": {
                "model_type": risk_selected["model_type"],
                "seed": risk_selected["seed"],
                "selection_metric": "calibration average precision, then lower calibration Brier score",
                "calibration_average_precision": risk_selected["calibration_average_precision"],
                "calibration_brier_score": risk_selected["calibration_brier_score"],
                "threshold": risk_selected["operating_point"],
                "validation_not_used_for_selection_or_threshold": True,
            },
            "seed_results": risk_results,
            "validation_mean_and_spread_across_seeds": risk_summary,
            "baselines_on_validation": risk_baselines,
            "baseline_thresholds_fit_on_calibration_only": True,
            "false_alarm_budget_per_100_clean_episodes": risk_settings.false_alarms_per_100_clean_episodes,
            "prediction_target": "new loss-of-grasp onset in the next 10 control steps under uninterrupted baseline continuation",
            "horizon_seconds": risk_settings.horizon_steps * float(provenance["store"]["control_period_s"]),
            "validation_thresholds_unchanged_from_calibration": True,
        },
        "leakage_and_sealing": {
            "scalers_fit_on_train_roots_only": True,
            "training_root_overlap_with_calibration": 0,
            "training_root_overlap_with_validation": 0,
            "calibration_root_overlap_with_validation": 0,
            "test_rows_present": False,
            "test_roots_opened_or_simulated": False,
            "future_observations_used_as_risk_inputs": False,
            "future_actions_used_as_risk_inputs": False,
            "disturbance_metadata_used_as_model_input": False,
        },
        "elapsed_wall_seconds": time.perf_counter() - started,
        "artifacts": {
            "dynamics_checkpoints": [row["checkpoint_path"] for row in dynamics_results],
            "risk_checkpoints": [row["checkpoint_path"] for row in risk_results],
        },
    }
    report_path = output / "model-replicates-report.json"
    _write_json_atomic(report_path, report)
    manifest = {
        "schema_id": "rewind-model-replicates-run-manifest-v1",
        "status": report["status"],
        "created_at_utc": report["created_at_utc"],
        "dataset": str(dataset.relative_to(root)),
        "config_path": str(config_file.relative_to(root)),
        "config_sha256": _sha256_file(config_file),
        "split_sha256": provenance["split"]["checksum_sha256"],
        "assigned_collection_sha256": provenance["assigned"]["checksum_sha256"],
        "report_path": report_path.name,
        "report_sha256": _sha256_file(report_path),
        "checkpoint_count": len(dynamics_results) + len(risk_results),
        "test_roots_opened": False,
        "elapsed_wall_seconds": report["elapsed_wall_seconds"],
    }
    _write_json_atomic(output / "run-manifest.json", manifest)
    return output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train 3+ seeded CPU dynamics/risk models on train roots; calibrate and report by root split.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        output = run_model_replicates(
            dataset_directory=args.dataset,
            output_directory=args.output,
            config_path=args.config,
            project_root=PROJECT_ROOT,
        )
        report = _read_json(output / "model-replicates-report.json")
        print(json.dumps({
            "status": report["status"],
            "output": str(output),
            "root_counts": report["root_counts"],
            "training_seeds": report["training_seeds"],
            "selected_dynamics": report["dynamics"]["selected_on_calibration"],
            "selected_risk": report["risk"]["selected_on_calibration"],
            "elapsed_wall_seconds": report["elapsed_wall_seconds"],
        }, indent=2, sort_keys=True))
        return 0
    except (ModelReplicatesError, ValueError, OSError, RuntimeError) as error:
        print(f"model-replicates failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())