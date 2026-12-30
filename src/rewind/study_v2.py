"""Reproducible, root-disjoint development research pipeline (schema v2)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
import platform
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

from rewind.config import load_config
from rewind.control_config import load_controller_config
from rewind.dynamics import (
    ACTION_FEATURE_ORDER,
    FEATURE_ALLOWLIST,
    MODEL_INPUT_WIDTH,
    PHYSICAL_STATE_ORDER,
    DynamicsError,
    DynamicsPredictor,
    DynamicsSettings,
    EpisodeData,
    _build_examples,
    _fit_training_scalers,
    _make_network,
    _make_rollout_windows,
    _metrics_svg,
    _require_torch as _require_torch_dynamics,
    _rollout_position_error,
    _torch_sequence_examples,
    _training_batch_update,
    _validation_rollout_error,
    _mean_error_rows,
    load_dynamics_settings,
)
from rewind.episode_store import (
    FEATURE_SCHEMA_ID,
    FEATURE_ALLOWLIST as STORE_FEATURE_ALLOWLIST,
    SPLIT_SCHEMA_ID,
    STORE_SCHEMA_ID,
    EpisodeStore,
    EpisodeStoreError,
    LossLabelConfig,
    _sha256_file,
    derive_loss_of_grasp_labels,
    derive_model_inputs,
    feature_vector,
    read_jsonl,
    validate_episode_arrays,
    verify_split_manifest,
)
from rewind.environment import assert_finite_observation, make_environment
from rewind.experience_collection import (
    _collect_root_variants,
    _pair_completed_branches,
    _runtime_contract,
    _run_branch_episode,
    _stored_snapshots,
    load_loss_label_config,
)
from rewind.disturbance import DisturbanceEvent
from rewind.risk import (
    FEATURE_ALLOWLIST as RISK_FEATURE_ALLOWLIST,
    RISK_INPUT_ORDER,
    RISK_MODELS,
    RiskData,
    RiskEpisode,
    RiskError,
    RiskSample,
    RiskSettings,
    _fit_observation_scaler,
    _materialize,
    _predict_logits,
    _score_events,
    _select_operating_threshold,
    _sigmoid,
    _train_network,
    average_precision,
    build_stream_features,
    fit_temperature,
    load_risk_settings,
    predict_risk_step,
    relative_motion_score,
)
from rewind.state import FetchState


SCHEMA_ID = "rewind-study-v2"
MANIFEST_SCHEMA_ID = "rewind-study-v2-manifest-v1"
PIPELINE_SCHEMA_ID = "rewind-study-v2-pipeline-report-v1"
DEFAULT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = DEFAULT_ROOT / "configs" / "study-v2.toml"
SEED_LEDGER_PATH = DEFAULT_ROOT / "configs" / "study-v2-seeds.json"
HISTORICAL_V1_DATASET = DEFAULT_ROOT / "artifacts" / "datasets" / "phase04-pilot-final-20261226"
PHASE11_REPORT = DEFAULT_ROOT / "artifacts" / "runs" / "20261226T132626-300be0891f04491591434dc49dae12b2" / "phase11-report.json"
LOCKED_SOURCE_FILES = (
    "src/rewind/episode_store.py",
    "src/rewind/experience_collection.py",
    "src/rewind/dynamics.py",
    "src/rewind/risk.py",
    "src/rewind/controller.py",
    "src/rewind/state.py",
)


class StudyV2Error(RuntimeError):
    """Raised when v2 provenance, split, data, or model boundaries are violated."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _seal(document: Mapping[str, Any], key: str = "checksum_sha256") -> dict[str, Any]:
    result = dict(document)
    result.pop(key, None)
    result[key] = _sha256_bytes(_canonical(result))
    return result


def verify_seal(document: Mapping[str, Any], key: str = "checksum_sha256") -> bool:
    claimed = document.get(key)
    if not isinstance(claimed, str):
        return False
    unsigned = dict(document)
    unsigned.pop(key, None)
    return _sha256_bytes(_canonical(unsigned)) == claimed


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise StudyV2Error(f"Cannot load {path}: {error}") from error
    if not isinstance(value, dict):
        raise StudyV2Error(f"Expected a JSON object in {path}.")
    return value


def _stable_bucket(root_scene_id: str, salt: str) -> int:
    digest = hashlib.sha256(f"{salt}:{root_scene_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % 100


def _root_assignment(root_scene_id: str, salt: str) -> str:
    bucket = _stable_bucket(root_scene_id, salt)
    return "train" if bucket < 70 else "validation" if bucket < 85 else "test"


def _make_root_split_manifest(config: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    study = config["study"]
    start = int(study["root_seed_start"])
    pool_size = int(study["root_pool_size"])
    salt = str(study["split_salt"])
    candidates = []
    for seed in range(start, start + pool_size):
        root_id = f"root-{seed:07d}"
        candidates.append({
            "root_scene_id": root_id,
            "seed": seed,
            "split": _root_assignment(root_id, salt),
            "cohort": "study_v2_candidate",
        })
    validation_roots = [row for row in candidates if row["split"] == "validation"]
    calibration_fraction = float(study["calibration_fraction_of_validation"])
    calibration_count = max(1, math.ceil(len(validation_roots) * calibration_fraction))
    ranked_validation = sorted(
        validation_roots,
        key=lambda row: hashlib.sha256(f"{salt}:calibration:{row['root_scene_id']}".encode("utf-8")).hexdigest(),
    )
    calibration_ids = {row["root_scene_id"] for row in ranked_validation[:calibration_count]}
    remaining_validation = [row for row in validation_roots if row["root_scene_id"] not in calibration_ids]
    selection_fraction = float(study["validation_selection_fraction"])
    selection_ids = {
        row["root_scene_id"] for row in sorted(
            remaining_validation,
            key=lambda row: hashlib.sha256(f"{salt}:model-selection:{row['root_scene_id']}".encode("utf-8")).hexdigest(),
        )[:max(1, math.ceil(len(remaining_validation) * selection_fraction))]
    }
    threshold_ids = {row["root_scene_id"] for row in remaining_validation} - selection_ids
    if not selection_ids or not threshold_ids:
        raise StudyV2Error("The stable validation subdivision needs model-selection and threshold roots.")
    group_ids = {
        "training": sorted(row["root_scene_id"] for row in candidates if row["split"] == "train"),
        "validation_model_selection": sorted(selection_ids),
        "validation_threshold": sorted(threshold_ids),
        "calibration": sorted(calibration_ids),
        "final_test": sorted(row["root_scene_id"] for row in candidates if row["split"] == "test"),
    }
    final_start = int(study["fresh_final_seed_start"])
    final_count = int(study["fresh_final_root_count"])
    if pool_size <= 0 or final_count <= 0 or max(start, final_start) < min(start + pool_size, final_start + final_count):
        raise StudyV2Error("Development and reserved final seed namespaces must be nonempty and disjoint.")
    fresh_final = [
        {
            "root_scene_id": f"root-{seed:07d}",
            "seed": seed,
            "split": "test",
            "cohort": "study_v2_fresh_heldout_disturbance_reserved",
        }
        for seed in range(final_start, final_start + final_count)
    ]
    ids_by_group = [set(values) for values in group_ids.values()]
    if any(ids_by_group[left] & ids_by_group[right] for left in range(len(ids_by_group)) for right in range(left + 1, len(ids_by_group))):
        raise StudyV2Error("Stable v2 root groups overlap.")
    split_document = {
        "schema_id": SPLIT_SCHEMA_ID,
        "study_schema_id": "rewind-study-v2-root-splits-v1",
        "split_salt": salt,
        "split_policy": {"train_percent": 70, "validation_percent": 15, "test_percent": 15},
        "roots": candidates,
        "heldout_disturbance_roots": fresh_final,
        "calibration_root_ids": sorted(calibration_ids),
        "heldout_disturbance_root_ids": [row["root_scene_id"] for row in fresh_final],
        "evaluation_seed_ids_loaded": False,
        "development_demo_roots_included": False,
    }
    split_document = _seal(split_document)
    return split_document, {
        "root_groups": group_ids,
        "fresh_final_root_ids": [row["root_scene_id"] for row in fresh_final],
        "candidate_seed_range": [start, start + pool_size],
    }


def _historical_ledger(root: Path, seed_ledger: Mapping[str, Any]) -> dict[str, Any]:
    historical = dict(seed_ledger["historical"])
    source_hashes = {
        "configs/development_seeds.json": _sha256_file(root / "configs" / "development_seeds.json"),
        "configs/evaluation_seeds.json": _sha256_file(root / "configs" / "evaluation_seeds.json"),
        "configs/study-v2-seeds.json": _sha256_file(root / "configs" / "study-v2-seeds.json"),
    }
    historical["phase01_development_seed_ids"] = json.loads(
        (root / "configs" / "development_seeds.json").read_text(encoding="utf-8")
    )["accepted_seed_ids"]
    historical["phase01_evaluation_seed_ids"] = json.loads(
        (root / "configs" / "evaluation_seeds.json").read_text(encoding="utf-8")
    )["accepted_seed_ids"]
    old_splits_path = root / "artifacts" / "datasets" / "phase04-pilot-final-20261226" / "splits.json"
    if old_splits_path.is_file():
        source_hashes["local_phase04_splits.json"] = _sha256_file(old_splits_path)
        historical["local_phase04_split_manifest_available"] = True
    else:
        historical["local_phase04_split_manifest_available"] = False
    phase11_path = root / "artifacts" / "runs" / "20261226T132626-300be0891f04491591434dc49dae12b2" / "phase11-report.json"
    if phase11_path.is_file():
        phase11 = _read_json(phase11_path)
        root_ids: set[str] = set()

        def find_root_ids(value: Any) -> None:
            if isinstance(value, Mapping):
                for child in value.values():
                    find_root_ids(child)
            elif isinstance(value, list):
                for child in value:
                    find_root_ids(child)
            elif isinstance(value, str) and value.startswith("root-") and value[5:].isdigit():
                root_ids.add(value)

        find_root_ids(phase11)
        historical["phase11_manifest_root_ids"] = sorted(root_ids)
        source_hashes["local_phase11_report.json"] = _sha256_file(phase11_path)
    else:
        historical["phase11_manifest_root_ids"] = ["root-0003073", "root-0003193"]
        historical["phase11_manifest_roots_source"] = "checked-in finish history fallback; local report absent"
    return {
        "historical": historical,
        "source_sha256": source_hashes,
        "limitations": list(seed_ledger.get("verification_limitations", [])),
    }


def _load_config(root: Path) -> tuple[dict[str, Any], dict[str, Any], str]:
    try:
        config_bytes = (root / "configs" / "study-v2.toml").read_bytes()
        config = tomllib.loads(config_bytes.decode("utf-8"))
        seed_doc = _read_json(root / "configs" / "study-v2-seeds.json")
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise StudyV2Error(f"Cannot load the study-v2 configuration: {error}") from error
    if config.get("study", {}).get("schema_id") != SCHEMA_ID or seed_doc.get("schema_id") != "rewind-study-v2-seed-ledger-v1":
        raise StudyV2Error("Study-v2 configuration or immutable seed-ledger schema is unsupported.")
    digest = _sha256_bytes(_canonical({"toml_sha256": _sha256_bytes(config_bytes), "seed_ledger": seed_doc}))
    return config, seed_doc, digest


def _source_provenance(root: Path) -> dict[str, str]:
    paths = (*LOCKED_SOURCE_FILES,
        "src/rewind/study_v2.py",
        "configs/study-v2.toml",
        "configs/study-v2-seeds.json",
        "configs/dynamics.toml",
        "configs/risk.toml",
        "configs/default.toml",
        "configs/controller.toml",
        "pyproject.toml",
        "requirements-lock-win-py311-release.txt",
        "constraints-study-v2-win-py311.txt",
        "configs/failure_labels.toml",
    )
    return {path: _sha256_file(root / path) for path in paths}


def _manifest_root_group(manifest: Mapping[str, Any], root_id: str) -> str | None:
    for group, roots in manifest["root_groups"].items():
        if root_id in roots:
            return group
    return None


def _new_study_manifest(
    root: Path,
    config: Mapping[str, Any],
    seed_ledger: Mapping[str, Any],
    config_sha256: str,
    source_hashes: Mapping[str, str],
    split_manifest: Mapping[str, Any],
    split_info: Mapping[str, Any],
    run_id: str,
) -> dict[str, Any]:
    final_ids = set(split_info["fresh_final_root_ids"]) | set(split_info["root_groups"]["final_test"])
    historical = _historical_ledger(root, seed_ledger)
    old_ranges = [
        historical["historical"]["phase01_development_attempt_range"],
        historical["historical"]["phase01_evaluation_attempt_range"],
        historical["historical"]["phase04_phase05_phase06_phase07_phase08_phase09_phase11_root_pool"],
        historical["historical"]["phase04_heldout_disturbance_root_range"],
    ]
    start, stop = split_info["candidate_seed_range"]
    final_start, final_stop = int(config["study"]["fresh_final_seed_start"]), int(config["study"]["fresh_final_seed_start"]) + int(config["study"]["fresh_final_root_count"])
    for low, high in old_ranges:
        if max(start, int(low)) < min(stop, int(high)) or max(final_start, int(low)) < min(final_stop, int(high)):
            raise StudyV2Error("Study-v2 seed ranges overlap a recorded historical experiment range.")
    return _seal({
        "schema_id": MANIFEST_SCHEMA_ID,
        "study_schema_id": SCHEMA_ID,
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "profile": None,
        "config_sha256": config_sha256,
        "source_sha256": dict(source_hashes),
        "root_split_manifest_sha256": split_manifest["checksum_sha256"],
        "split_manifest": dict(split_manifest),
        "root_groups": dict(split_info["root_groups"]),
        "candidate_seed_range": list(split_info["candidate_seed_range"]),
        "seed_ledger": historical,
        "selected_root_ids": {name: [] for name in ("training", "validation_model_selection", "validation_threshold", "calibration")},
        "screening": [],
        "block_cursor_by_group": {name: 0 for name in ("training", "validation_model_selection", "validation_threshold", "calibration")},
        "root_collection_status": {},
        "collection_block_summaries": [],
        "fresh_final_root_ids": sorted(final_ids),
        "fresh_final_roots_opened": False,
        "evaluation_seed_ids_loaded": False,
        "deadline_steps": int(config["study"]["episode_deadline_steps"]),
        "final_hold_steps": int(config["study"]["final_hold_steps"]),
    })


def _save_study_manifest(dataset: Path, manifest: dict[str, Any]) -> None:
    sealed = _seal(manifest)
    manifest.clear()
    manifest.update(sealed)
    _atomic_json(dataset / "study-manifest.json", manifest)


def _candidate_groups(split_manifest: Mapping[str, Any], root_groups: Mapping[str, Sequence[str]]) -> dict[str, list[dict[str, Any]]]:
    by_id = {row["root_scene_id"]: dict(row) for row in split_manifest["roots"]}
    expected_outer_split = {
        "training": "train",
        "validation_model_selection": "validation",
        "validation_threshold": "validation",
        "calibration": "validation",
        "final_test": "test",
    }
    if set(root_groups) != set(expected_outer_split):
        raise StudyV2Error("The study-v2 root group set is incomplete or unsupported.")
    for group, root_ids in root_groups.items():
        if any(root_id not in by_id or by_id[root_id]["split"] != expected_outer_split[group] for root_id in root_ids):
            raise StudyV2Error(f"Root group {group!r} contains a missing or wrong outer-split root.")
    return {name: [by_id[root_id] for root_id in roots] for name, roots in root_groups.items() if name != "final_test"}


def _assert_frozen_assignments(
    manifest: Mapping[str, Any],
    split_manifest: Mapping[str, Any],
    split_info: Mapping[str, Any],
) -> None:
    if (
        manifest.get("root_split_manifest_sha256") != split_manifest.get("checksum_sha256")
        or manifest.get("split_manifest") != split_manifest
        or manifest.get("root_groups") != split_info.get("root_groups")
        or set(manifest.get("fresh_final_root_ids", ()))
        != set(split_info["fresh_final_root_ids"]) | set(split_info["root_groups"]["final_test"])
    ):
        raise StudyV2Error("Study-v2 manifest does not match the freshly recomputed frozen root assignments.")


def _eligible_root(environment: Any, seed: int, control_period_s: float, minimum_lift_m: float) -> tuple[bool, float]:
    observation, _ = environment.reset(seed=int(seed))
    assert_finite_observation(observation)
    state = FetchState.from_observation(observation, control_period_s)
    lift = float(state.desired_goal[2] - state.object_position[2])
    return lift >= minimum_lift_m, lift


def _forecast_counts(dataset: Path, manifest: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    groups = manifest["root_groups"]
    root_group = {root_id: group for group, roots in groups.items() for root_id in roots}
    allowed_trajectories = {
        row["trajectory_id"]
        for row in read_jsonl(dataset / "manifest.jsonl")
        if row.get("branch_role") in {"clean", "disturbed_baseline"}
    }
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"negative": 0, "positive": 0, "events": 0, "roots_with_events": 0})
    event_roots: dict[str, set[str]] = defaultdict(set)
    for row in read_jsonl(dataset / "labels.jsonl"):
        if row.get("label_kind") != "loss_of_grasp_forecast" or row.get("trajectory_id") not in allowed_trajectories:
            continue
        group = root_group.get(row.get("root_scene_id"))
        if group is None or group == "final_test":
            continue
        target = "positive" if row.get("target") is True else "negative"
        counts[group][target] += 1
    for row in read_jsonl(dataset / "labels.jsonl"):
        if row.get("label_kind") != "loss_of_grasp_onset" or row.get("trajectory_id") not in allowed_trajectories:
            continue
        group = root_group.get(row.get("root_scene_id"))
        if group is None or group == "final_test":
            continue
        counts[group]["events"] += 1
        event_roots[group].add(row["root_scene_id"])
    for group in counts:
        counts[group]["roots_with_events"] = len(event_roots[group])
    return {group: dict(values) for group, values in counts.items()}


def _coverage_satisfied(
    group: str,
    counts: Mapping[str, Mapping[str, int]],
    profile: Mapping[str, Any],
) -> bool:
    values = counts.get(group, {})
    return (
        int(values.get("positive", 0)) >= int(profile["minimum_positive_windows"])
        and int(values.get("negative", 0)) >= int(profile["minimum_negative_windows"])
        and int(values.get("roots_with_events", 0)) >= int(profile["minimum_event_roots"])
    )


def _validate_forecast_window(label: Mapping[str, Any], entry: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> None:
    state_index = int(label["state_index"])
    target = label.get("target") is True
    onset = label.get("positive_onset_state_index")
    horizon = int(label.get("forecast_horizon_steps", 0))
    transition_count = int(entry["transition_count"])
    if horizon != 10 or state_index < 0 or state_index >= transition_count - horizon + 1:
        raise StudyV2Error("Forecast time alignment violates the 10-step eligible horizon.")
    if target != (onset is not None and state_index < int(onset) <= state_index + horizon):
        raise StudyV2Error("Forecast target does not align to its onset step and 10-step horizon.")
    if onset is not None and state_index >= int(onset):
        raise StudyV2Error("Post-onset state was incorrectly retained as a future-baseline forecast window.")
    if not bool(arrays["verified_lift"][state_index]):
        raise StudyV2Error("A loss forecast was labeled before verified lift.")
    if np.any(arrays["event_active"][state_index : state_index + horizon]):
        raise StudyV2Error("An active disturbance window was labeled as uninterrupted baseline continuation.")
    if not (entry.get("episode_outcome") or {}).get("valid"):
        raise StudyV2Error("An incomplete/technical episode contributes a forecast label.")


def _record_force_pair(
    store: EpisodeStore,
    environment_config: Any,
    root: Mapping[str, Any],
    runtime: Mapping[str, Any],
    controller_config: Any,
    run_id: str,
    event_config: Mapping[str, Any],
    label_config: LossLabelConfig,
) -> int:
    root_id = str(root["root_scene_id"])
    clean_id = f"{root_id}--clean--clean"
    if clean_id not in store.entries:
        return 0
    clean_record, clean_arrays = store.load_episode(clean_id)
    snapshots = _stored_snapshots(store, root_id)
    phase = "after_lift_04_force20"
    snapshot_info = snapshots.get("after_lift_04")
    attempt_id = f"{root_id}--{phase}--lateral-force"
    if snapshot_info is None:
        seen_attempts = {row.get("attempt_id") for row in read_jsonl(store.directory / "attempts.jsonl")}
        for role in ("disturbed_baseline", "disturbed_recovery"):
            row_attempt_id = f"{attempt_id}--{role}"
            if row_attempt_id not in seen_attempts:
                store.append_attempt({"attempt_id": row_attempt_id, "root_scene_id": root_id, "split": root["split"], "branch_role": role, "status": "not_eligible", "reason": "clean_episode_never_reached_verified_lift_plus_four"})
        return 0
    state_index, snapshot = snapshot_info
    event = DisturbanceEvent(
        kind="lateral_force",
        start_step=state_index + 1,
        duration_steps=int(event_config["force_duration_steps"]),
        force_newtons=(float(event_config["max_force_newtons"]), 0.0, 0.0),
    )
    pair_id = f"{root_id}--{phase}--lateral-force"
    failures = 0
    for role in ("disturbed_baseline", "disturbed_recovery"):
        trajectory_id = f"{root_id}--{role}--{phase}"
        row_attempt_id = f"{pair_id}--{role}"
        if trajectory_id in store.entries:
            record, arrays = store.load_episode(trajectory_id)
            event_record = record.get("event") or event.to_dict()
            expected_labels = derive_loss_of_grasp_labels(
                trajectory_id=trajectory_id,
                root_scene_id=root_id,
                split=str(root["split"]),
                branch_role=role,
                event_kind=str(event_record.get("kind", event.kind)),
                arrays=arrays,
                config=label_config,
                episode_failure_stage=(record.get("episode_outcome") or {}).get("failure_stage"),
                branch_step=record.get("branch_step", state_index),
            )
            store.write_labels(expected_labels)
            if not any(row.get("attempt_id") == row_attempt_id and row.get("status") == "completed" for row in read_jsonl(store.directory / "attempts.jsonl")):
                store.append_attempt({
                    "attempt_id": row_attempt_id,
                    "root_scene_id": root_id,
                    "split": root["split"],
                    "branch_role": role,
                    "status": "completed",
                    "trajectory_id": trajectory_id,
                    "recovered_committed_write": True,
                })
            continue
        store.append_attempt({"attempt_id": row_attempt_id, "root_scene_id": root_id, "split": root["split"], "branch_role": role, "status": "started", "event": event.to_dict()})
        try:
            record, arrays, triggers, handoffs = _run_branch_episode(
                environment_config,
                controller_config,
                root,
                runtime,
                clean_record,
                clean_arrays,
                snapshot,
                phase,
                role,
                event,
                run_id,
            )
            record["pair_id"] = pair_id
            record["event"] = {**event.to_dict(), "event_start_step_1_based": event.start_step, "units": "control steps; 20 N lateral force on object0"}
            if role == "disturbed_recovery":
                record["recovery_triggers"] = triggers
                record["recovery_handoffs"] = handoffs
            store.write_episode(record, arrays)
            labels = derive_loss_of_grasp_labels(
                trajectory_id=trajectory_id,
                root_scene_id=root_id,
                split=str(root["split"]),
                branch_role=role,
                event_kind=event.kind,
                arrays=arrays,
                config=label_config,
                episode_failure_stage=(record.get("episode_outcome") or {}).get("failure_stage"),
                branch_step=state_index,
            )
            store.write_labels(labels)
            store.append_attempt({"attempt_id": row_attempt_id, "root_scene_id": root_id, "split": root["split"], "branch_role": role, "status": "completed", "trajectory_id": trajectory_id})
        except Exception as error:
            failures += 1
            failure = {"attempt_id": row_attempt_id, "root_scene_id": root_id, "split": root["split"], "branch_role": role, "event": event.to_dict(), "error_type": type(error).__name__, "error": str(error)}
            store.append_attempt({**failure, "status": "technical_failure"})
            store.append_technical_failure(failure)
    _pair_completed_branches(store)
    return failures


def _reconcile_root_labels(store: EpisodeStore, root_scene_id: str, label_config: LossLabelConfig) -> None:
    for trajectory_id, entry in tuple(store.entries.items()):
        if entry.get("root_scene_id") != root_scene_id:
            continue
        record, arrays = store.load_episode(trajectory_id)
        event = record.get("event") or {}
        labels = derive_loss_of_grasp_labels(
            trajectory_id=trajectory_id,
            root_scene_id=root_scene_id,
            split=str(record["split"]),
            branch_role=str(record["branch_role"]),
            event_kind=str(event.get("kind", "none")),
            arrays=arrays,
            config=label_config,
            episode_failure_stage=(record.get("episode_outcome") or {}).get("failure_stage"),
            branch_step=record.get("branch_step"),
        )
        store.write_labels(labels)


def _initialize_dataset(
    root: Path,
    dataset: Path,
    profile_name: str,
    config: Mapping[str, Any],
    runtime: Mapping[str, Any],
    label_config: LossLabelConfig,
    seed_ledger: Mapping[str, Any],
    config_sha256: str,
    run_id: str,
    resume: bool,
) -> tuple[EpisodeStore, dict[str, Any], dict[str, Any]]:
    split_manifest, split_info = _make_root_split_manifest(config)
    source_hashes = _source_provenance(root)
    metadata = {
        "schema_id": STORE_SCHEMA_ID,
        "study_schema_id": SCHEMA_ID,
        "store_id": dataset.name,
        "profile": profile_name,
        "task_id": "FetchPickAndPlace-v4",
        "environment_id": "FetchPickAndPlace-v4",
        "max_episode_steps": int(config["study"]["episode_deadline_steps"]),
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_allowlist": list(STORE_FEATURE_ALLOWLIST),
        "action_schema_id": "fetch-action4-v1",
        "action_bounds": runtime["action_bounds"],
        "control_period_s": runtime["control_period_s"],
        "goal_threshold_m": runtime["goal_threshold_m"],
        "cpu_first": True,
        "workers": 1,
        "study_config_sha256": config_sha256,
        "source_sha256": source_hashes,
        "development_demo_scenes_included": False,
        "official_evaluation_seed_ids_loaded": False,
        "snapshots_separate_from_learner_arrays": True,
        "deadline_steps": int(config["study"]["episode_deadline_steps"]),
        "final_hold_steps": int(config["study"]["final_hold_steps"]),
        "loss_label_config": label_config.to_dict(),
        "environment_config": {"id": "FetchPickAndPlace-v4", "max_episode_steps": int(config["study"]["episode_deadline_steps"])},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    study_path = dataset / "study-manifest.json"
    if dataset.exists():
        if not resume:
            raise FileExistsError(f"Dataset exists; pass --resume to validate and continue it: {dataset}")
        manifest = _read_json(study_path)
        if not verify_seal(manifest) or manifest.get("config_sha256") != config_sha256 or manifest.get("source_sha256") != source_hashes:
            raise StudyV2Error("Resume refused: study manifest, code provenance, or configuration checksum differs.")
        if manifest.get("profile") != profile_name or manifest.get("root_split_manifest_sha256") != split_manifest["checksum_sha256"]:
            raise StudyV2Error("Resume refused: profile or frozen root assignment differs.")
        _assert_frozen_assignments(manifest, split_manifest, split_info)
        previous_store = _read_json(dataset / "store.json")
        metadata["created_at_utc"] = previous_store.get("created_at_utc")
        store = EpisodeStore(dataset, metadata, split_manifest, resume=True)
    else:
        store = EpisodeStore(dataset, metadata, split_manifest, resume=False)
        manifest = _new_study_manifest(root, config, seed_ledger, config_sha256, source_hashes, split_manifest, split_info, run_id)
        manifest["profile"] = profile_name
        manifest = _seal(manifest)
        _atomic_json(study_path, manifest)
    _assert_frozen_assignments(manifest, split_manifest, split_info)
    if manifest.get("root_split_manifest_sha256") != split_manifest.get("checksum_sha256") or not verify_split_manifest(split_manifest):
        raise StudyV2Error("Study-v2 root split manifest failed checksum validation.")
    return store, manifest, split_info


def collect_study_dataset(
    *,
    project_root: Path = DEFAULT_ROOT,
    dataset_directory: Path,
    profile_name: str,
    resume: bool = False,
    run_id: str | None = None,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    if profile_name not in {"smoke", "research"}:
        raise StudyV2Error("Study-v2 profile must be smoke or research.")
    run_id = run_id or (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex)
    config, seed_ledger, config_sha256 = _load_config(root)
    profile = config["profiles"][profile_name]
    dataset = Path(dataset_directory)
    if not dataset.is_absolute():
        dataset = root / dataset
    dataset = dataset.resolve()
    if root not in dataset.parents:
        raise StudyV2Error("Study-v2 dataset must remain beneath the repository root.")
    environment_config = load_config(root / "configs" / "default.toml")
    controller_config = load_controller_config(root / "configs" / "controller.toml")
    label_config = load_loss_label_config(root / "configs" / "failure_labels.toml")
    runtime = _runtime_contract(environment_config)
    store, manifest, split_info = _initialize_dataset(
        root, dataset, profile_name, config, runtime, label_config, seed_ledger, config_sha256, run_id, resume
    )
    if (
        environment_config.max_episode_steps != int(config["study"]["episode_deadline_steps"])
        or controller_config.study_hold_steps != int(config["study"]["final_hold_steps"])
        or not math.isclose(controller_config.minimum_airborne_goal_lift_m, float(config["study"]["airborne_goal_lift_m"]))
    ):
        raise StudyV2Error("The v2 profile requires the frozen 100-step deadline, five-step hold, and 0.10 m pre-action eligibility rule.")
    if not math.isclose(runtime["control_period_s"], 0.04, rel_tol=0.0, abs_tol=1e-12):
        raise StudyV2Error("Study-v2 collection requires the measured 25 Hz Fetch control period.")
    if "action_bounds" not in store.metadata:
        # Metadata is enriched before immutable store creation in the normal path.
        raise StudyV2Error("Episode store metadata is missing runtime action bounds.")
    groups = _candidate_groups(manifest["split_manifest"], manifest["root_groups"])
    env = make_environment(environment_config)
    started = time.perf_counter()
    cpu_started = time.process_time()
    technical_failures = 0
    try:
        for group in ("training", "validation_model_selection", "validation_threshold", "calibration"):
            candidates = groups[group]
            cursor = int(manifest["block_cursor_by_group"].get(group, 0))
            maximum_blocks = int(profile["maximum_blocks"])
            block_size = int(profile["candidate_block_size"])
            while cursor < maximum_blocks:
                current_counts = _forecast_counts(dataset, manifest)
                selected = set(manifest["selected_root_ids"].get(group, []))
                if selected and _coverage_satisfied(group, current_counts, profile):
                    break
                block = candidates[cursor * block_size : (cursor + 1) * block_size]
                if not block:
                    break
                screened = {item["root_scene_id"]: item for item in manifest["screening"]}
                accepted_in_block = []
                for candidate in block:
                    root_id = candidate["root_scene_id"]
                    if root_id in screened:
                        if screened[root_id].get("status") == "eligible":
                            accepted_in_block.append({**candidate, "study_group": group, "initial_goal_lift_m": screened[root_id]["initial_goal_lift_m"]})
                        continue
                    try:
                        eligible, lift = _eligible_root(env, int(candidate["seed"]), runtime["control_period_s"], float(config["study"]["airborne_goal_lift_m"]))
                        screening_row = {
                            "root_scene_id": root_id,
                            "seed": int(candidate["seed"]),
                            "outer_split": candidate["split"],
                            "study_group": group,
                            "status": "eligible" if eligible else "rejected",
                            "initial_goal_lift_m": lift,
                            "selection_rule": "same public pre-action airborne-goal filter for clean/open/force families",
                            "reason": None if eligible else "goal_below_airborne_threshold",
                        }
                        manifest["screening"].append(screening_row)
                        if eligible:
                            accepted_in_block.append({**candidate, "study_group": group, "initial_goal_lift_m": lift})
                    except Exception as error:
                        manifest["screening"].append({
                            "root_scene_id": root_id,
                            "seed": int(candidate["seed"]),
                            "outer_split": candidate["split"],
                            "study_group": group,
                            "status": "technical_failure",
                            "error_type": type(error).__name__,
                            "error": str(error),
                        })
                    _save_study_manifest(dataset, manifest)
                for root_row in accepted_in_block:
                    selected_ids = manifest["selected_root_ids"].setdefault(group, [])
                    if root_row["root_scene_id"] not in selected_ids:
                        selected_ids.append(root_row["root_scene_id"])
                        selected_ids.sort()
                    root_key = root_row["root_scene_id"]
                    if manifest["root_collection_status"].get(root_key) == "complete":
                        continue
                    attempted_cases = {
                        row.get("attempt_id")
                        for row in read_jsonl(dataset / "attempts.jsonl")
                        if row.get("status") == "completed"
                    }
                    _, failures = _collect_root_variants(
                        store,
                        environment_config,
                        controller_config,
                        runtime,
                        root_row,
                        run_id,
                        attempted_cases,
                        label_config,
                    )
                    failures += _record_force_pair(
                        store,
                        environment_config,
                        root_row,
                        runtime,
                        controller_config,
                        run_id,
                        config["study"],
                        label_config,
                    )
                    _reconcile_root_labels(store, root_key, label_config)
                    technical_failures += failures
                    manifest["root_collection_status"][root_key] = "complete" if failures == 0 else "technical_failure"
                    _pair_completed_branches(store)
                    _save_study_manifest(dataset, manifest)
                cursor += 1
                manifest["block_cursor_by_group"][group] = cursor
                block_counts = _forecast_counts(dataset, manifest)
                values = block_counts.get(group, {"positive": 0, "negative": 0, "events": 0, "roots_with_events": 0})
                class_total = int(values.get("positive", 0)) + int(values.get("negative", 0))
                manifest["collection_block_summaries"].append({
                    "group": group,
                    "block_index_zero_based": cursor - 1,
                    "candidate_seed_count": len(block),
                    "accepted_roots_total": len(manifest["selected_root_ids"].get(group, [])),
                    "positive_windows": int(values.get("positive", 0)),
                    "negative_windows": int(values.get("negative", 0)),
                    "event_count": int(values.get("events", 0)),
                    "event_root_count": int(values.get("roots_with_events", 0)),
                    "positive_prevalence": None if not class_total else int(values.get("positive", 0)) / class_total,
                    "dataset_bytes_after_block": sum(path.stat().st_size for path in dataset.rglob("*") if path.is_file()),
                    "elapsed_cpu_seconds": float(time.process_time() - cpu_started),
                    "expansion_rule": "fixed next block in this assigned root group; no individual outcome-based root selection",
                })
                _save_study_manifest(dataset, manifest)
                # The whole predetermined block is collected before checking its outcome labels.
                if _coverage_satisfied(group, _forecast_counts(dataset, manifest), profile):
                    break
        manifest["collection_runtime_cpu_seconds"] = float(time.process_time() - cpu_started)
        manifest["collection_wall_seconds"] = time.perf_counter() - started
        manifest["technical_failure_count"] = sum(row.get("status") == "technical_failure" for row in read_jsonl(dataset / "technical_failures.jsonl"))
        manifest["coverage_counts"] = _forecast_counts(dataset, manifest)
        manifest["coverage_gate"] = {
            group: {
                "minimums_met": _coverage_satisfied(group, manifest["coverage_counts"], profile),
                "declared_minimum_positive_windows": int(profile["minimum_positive_windows"]),
                "declared_minimum_negative_windows": int(profile["minimum_negative_windows"]),
                "declared_minimum_event_roots": int(profile["minimum_event_roots"]),
                "local_block_cap": int(profile["maximum_blocks"]),
            }
            for group in ("training", "validation_model_selection", "validation_threshold", "calibration")
        }
        manifest["final_test_roots_opened"] = False
        manifest["final_roots_opened"] = False
        _save_study_manifest(dataset, manifest)
    finally:
        env.close()
    if technical_failures:
        print(f"Study-v2 collection recorded {technical_failures} technical branch failures; these are not task negatives.", file=sys.stderr)
    return {
        "dataset": str(dataset),
        "study_manifest": str(dataset / "study-manifest.json"),
        "root_counts": {group: len(manifest["selected_root_ids"].get(group, [])) for group in manifest["selected_root_ids"]},
        "coverage_counts": manifest["coverage_counts"],
        "coverage_gate": manifest["coverage_gate"],
        "technical_failures": int(manifest.get("technical_failure_count", 0)),
        "collection_wall_seconds": float(manifest.get("collection_wall_seconds", 0.0)),
        "collection_cpu_seconds": float(manifest.get("collection_runtime_cpu_seconds", 0.0)),
        "dataset_bytes": sum(path.stat().st_size for path in dataset.rglob("*") if path.is_file()),
        "collection_block_summaries": manifest.get("collection_block_summaries", []),
        "final_roots_opened": False,
    }


def audit_study_dataset(dataset_directory: Path) -> dict[str, Any]:
    dataset = Path(dataset_directory).resolve()
    manifest = _read_json(dataset / "study-manifest.json")
    split_manifest = _read_json(dataset / "splits.json")
    if manifest.get("schema_id") != MANIFEST_SCHEMA_ID or not verify_seal(manifest):
        raise StudyV2Error("Study-v2 manifest schema/checksum verification failed.")
    if manifest.get("source_sha256") != _source_provenance(DEFAULT_ROOT):
        raise StudyV2Error("Study-v2 dataset source provenance is stale or comes from a different checkout.")
    config, _, current_config_sha256 = _load_config(DEFAULT_ROOT)
    expected_split_manifest, expected_split_info = _make_root_split_manifest(config)
    if current_config_sha256 != manifest.get("config_sha256"):
        raise StudyV2Error("Study-v2 data was created under a different frozen configuration/seed ledger.")
    _assert_frozen_assignments(manifest, expected_split_manifest, expected_split_info)
    if not verify_split_manifest(split_manifest) or split_manifest.get("checksum_sha256") != manifest.get("root_split_manifest_sha256"):
        raise StudyV2Error("Episode-store root assignment checksum does not match the v2 manifest.")
    if split_manifest != expected_split_manifest:
        raise StudyV2Error("Study-v2 root split manifest does not match the stable SHA-256 assignment.")
    if manifest.get("fresh_final_roots_opened") is not False or manifest.get("final_test_roots_opened") is not False:
        raise StudyV2Error("Study-v2 final roots must remain unopened.")
    entries = read_jsonl(dataset / "manifest.jsonl")
    labels = read_jsonl(dataset / "labels.jsonl")
    pairs = read_jsonl(dataset / "pairs.jsonl")
    store = _read_json(dataset / "store.json")
    if (
        store.get("study_schema_id") != SCHEMA_ID
        or store.get("study_config_sha256") != manifest.get("config_sha256")
        or store.get("feature_schema_id") != FEATURE_SCHEMA_ID
        or store.get("feature_allowlist") != list(STORE_FEATURE_ALLOWLIST)
        or store.get("source_sha256") != manifest.get("source_sha256")
        or store.get("loss_label_config") != load_loss_label_config(DEFAULT_ROOT / "configs" / "failure_labels.toml").to_dict()
    ):
        raise StudyV2Error("Episode store was created under a different study-v2 provenance/configuration.")
    if (
        int(manifest.get("deadline_steps", -1)) != 100
        or int(manifest.get("final_hold_steps", -1)) != 5
        or int(store.get("max_episode_steps", -1)) != 100
        or not math.isclose(float(store.get("control_period_s", -1)), 0.04, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise StudyV2Error("Study-v2 data changed the 100-action deadline, 5-step hold, or measured 25 Hz clock.")
    root_assignment = {row["root_scene_id"]: row["split"] for row in (*split_manifest["roots"], *split_manifest["heldout_disturbance_roots"])}
    groups = manifest["root_groups"]
    group_owner: dict[str, str] = {}
    for group, root_ids in groups.items():
        for root_id in root_ids:
            if root_id in group_owner:
                raise StudyV2Error(f"Root {root_id} overlaps v2 groups {group_owner[root_id]} and {group}.")
            group_owner[root_id] = group
    expected_outer_split = {
        "training": "train",
        "validation_model_selection": "validation",
        "validation_threshold": "validation",
        "calibration": "validation",
    }
    for group, roots in manifest["selected_root_ids"].items():
        if group not in expected_outer_split or not set(roots).issubset(set(groups[group])):
            raise StudyV2Error(f"Selected study-v2 roots do not belong to their declared group {group!r}.")
        if any(root_assignment.get(root_id) != expected_outer_split[group] for root_id in roots):
            raise StudyV2Error(f"Selected study-v2 group {group!r} crosses its outer train/validation split.")
    final_ids = set(manifest["fresh_final_root_ids"])
    if final_ids.intersection(row.get("root_scene_id") for row in entries):
        raise StudyV2Error("A reserved final root has an episode record; refusing to call the data sealed.")
    if any(row.get("split") == "test" for row in entries):
        raise StudyV2Error("Study-v2 contains a test-split episode; final roots must not be opened in Finish 01.")
    seen_ids = set()
    array_checks = 0
    group_episode_counts: Counter[str] = Counter()
    arrays_by_id: dict[str, dict[str, np.ndarray]] = {}
    entry_by_id = {row["trajectory_id"]: row for row in entries}
    if len(entry_by_id) != len(entries):
        raise StudyV2Error("Episode manifest contains duplicate trajectory IDs.")
    for label in labels:
        entry = entry_by_id.get(label.get("trajectory_id"))
        if (
            not entry
            or label.get("root_scene_id") != entry.get("root_scene_id")
            or label.get("split") != entry.get("split")
            or label.get("branch_role") != entry.get("branch_role")
        ):
            raise StudyV2Error("Label root/split provenance differs from its episode record.")
    label_ids = [row.get("label_id") for row in labels]
    if any(not isinstance(value, str) or not value for value in label_ids) or len(label_ids) != len(set(label_ids)):
        raise StudyV2Error("Study-v2 label table contains missing or duplicate deterministic label IDs.")
    for entry in entries:
        trajectory_id = str(entry["trajectory_id"])
        root_id = str(entry["root_scene_id"])
        group = group_owner.get(root_id)
        if group is None or root_assignment.get(root_id) != entry.get("split"):
            raise StudyV2Error(f"Episode {trajectory_id} has a missing or inconsistent root split.")
        if root_id not in manifest["selected_root_ids"].get(group, []):
            raise StudyV2Error(f"Episode {trajectory_id} is not in the selected, screened root cohort.")
        if int(entry.get("transition_count", 0)) > 100:
            raise StudyV2Error(f"Episode {trajectory_id} exceeded the frozen 100-action deadline.")
        if root_id in final_ids or root_assignment[root_id] == "test":
            raise StudyV2Error(f"Test/final episode {trajectory_id} was opened.")
        if entry.get("parent_id"):
            parent = entry_by_id.get(entry["parent_id"])
            if not parent or parent.get("root_scene_id") != root_id or parent.get("split") != entry.get("split"):
                raise StudyV2Error(f"Branch {trajectory_id} is not rooted in its same-scene clean parent.")
        relative = (dataset / str(entry.get("arrays_path", ""))).resolve()
        if dataset not in relative.parents or not relative.is_file():
            raise StudyV2Error(f"Episode {trajectory_id} has an unsafe/missing array path.")
        if _sha256_file(relative) != entry.get("arrays_sha256"):
            raise StudyV2Error(f"Episode array checksum mismatch for {trajectory_id}.")
        try:
            with np.load(relative, allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
        except (OSError, ValueError) as error:
            raise StudyV2Error(f"Cannot read arrays for {trajectory_id}: {error}") from error
        validate_episode_arrays(arrays, np.asarray(store["action_bounds"]["low"]), np.asarray(store["action_bounds"]["high"]))
        if arrays["observations"].shape[0] != arrays["requested_actions"].shape[0] + 1:
            raise StudyV2Error(f"First/last state alignment failed in {trajectory_id}.")
        if not np.isfinite(derive_model_inputs(arrays["observations"])).all():
            raise StudyV2Error(f"Allowlisted observations contain nonfinite values in {trajectory_id}.")
        arrays_by_id[trajectory_id] = arrays
        group_episode_counts[group] += 1
        array_checks += 1
    forecasts = [row for row in labels if row.get("label_kind") == "loss_of_grasp_forecast"]
    onset_rows = [row for row in labels if row.get("label_kind") == "loss_of_grasp_onset"]
    allowed = {row["trajectory_id"] for row in entries if row.get("branch_role") in {"clean", "disturbed_baseline"}}
    forecast_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"negative": 0, "positive": 0, "events": 0, "roots_with_events": 0})
    for row in forecasts:
        entry = entry_by_id.get(row.get("trajectory_id"))
        if not entry or row["trajectory_id"] not in allowed or entry.get("branch_role") not in {"clean", "disturbed_baseline"}:
            raise StudyV2Error("Forecast label is attached to a non-baseline/intervention trajectory.")
        if row.get("policy") != "baseline_continuation":
            raise StudyV2Error("Forecast label does not represent continued baseline control.")
        _validate_forecast_window(row, entry, arrays_by_id[row["trajectory_id"]])
        group = group_owner[entry["root_scene_id"]]
        target = row.get("target") is True
        if group != "final_test":
            forecast_counts[group]["positive" if target else "negative"] += 1
    event_roots: dict[str, set[str]] = defaultdict(set)
    for row in onset_rows:
        entry = entry_by_id.get(row.get("trajectory_id"))
        if not entry or row["trajectory_id"] not in allowed:
            continue
        group = group_owner[entry["root_scene_id"]]
        forecast_counts[group]["events"] += 1
        event_roots[group].add(entry["root_scene_id"])
    for group in forecast_counts:
        forecast_counts[group]["roots_with_events"] = len(event_roots[group])
    forecast_by_event_policy: dict[str, dict[str, int]] = defaultdict(lambda: {"negative": 0, "positive": 0})
    for row in forecasts:
        entry = entry_by_id.get(row.get("trajectory_id"))
        if not entry:
            raise StudyV2Error("Forecast label references a missing trajectory.")
        event = entry.get("event")
        event_kind = "none" if event is None else str(event.get("kind", "unknown"))
        key = f"{event_kind}|{entry.get('policy')}|{entry.get('branch_role')}"
        forecast_by_event_policy[key]["positive" if row.get("target") is True else "negative"] += 1
    episodes_by_event_policy: dict[str, int] = Counter()
    for entry in entries:
        event = entry.get("event")
        event_kind = "none" if event is None else str(event.get("kind", "unknown"))
        episodes_by_event_policy[f"{event_kind}|{entry.get('policy')}|{entry.get('branch_role')}"] += 1
    losses_by_event_policy: dict[str, int] = Counter()
    for row in onset_rows:
        entry = entry_by_id.get(row.get("trajectory_id"))
        if not entry:
            raise StudyV2Error("Loss-onset label references a missing trajectory.")
        event = entry.get("event")
        event_kind = "none" if event is None else str(event.get("kind", "unknown"))
        losses_by_event_policy[f"{event_kind}|{entry.get('policy')}|{entry.get('branch_role')}"] += 1
    for pair in pairs:
        baseline = entry_by_id.get(pair.get("baseline_trajectory_id"))
        recovery = entry_by_id.get(pair.get("recovery_trajectory_id"))
        if not baseline or not recovery or baseline["root_scene_id"] != recovery["root_scene_id"] or baseline.get("split") != recovery.get("split"):
            raise StudyV2Error("Paired variants crossed root or split boundaries.")
    calibration = set(groups["calibration"])
    val_selection = set(groups["validation_model_selection"])
    val_threshold = set(groups["validation_threshold"])
    if calibration & (val_selection | val_threshold) or val_selection & val_threshold:
        raise StudyV2Error("Calibration, model-selection, and threshold roots overlap.")
    actual_counts = {group: dict(values) for group, values in forecast_counts.items()}
    coverage = manifest.get("coverage_gate", {})
    coverage_met = bool(coverage) and all(bool(row.get("minimums_met")) for row in coverage.values())
    screening_ids = {row.get("root_scene_id") for row in manifest.get("screening", [])}
    attempted_root_ids = {row.get("root_scene_id") for row in read_jsonl(dataset / "attempts.jsonl")}
    snapshot_root_ids = {row.get("root_scene_id") for row in read_jsonl(dataset / "snapshot_index.jsonl")}
    if final_ids.intersection(screening_ids | attempted_root_ids | snapshot_root_ids):
        raise StudyV2Error("A reserved final root appears in screening, attempts, or snapshots.")
    return {
        "schema_id": "rewind-study-v2-audit-v1",
        "status": "PASS" if coverage_met and not read_jsonl(dataset / "technical_failures.jsonl") else "PARTIAL",
        "dataset": str(dataset),
        "manifest_sha256": manifest["checksum_sha256"],
        "root_split_checksum_sha256": split_manifest["checksum_sha256"],
        "assigned_root_counts": {group: len(values) for group, values in groups.items()},
        "selected_root_counts": {group: len(values) for group, values in manifest["selected_root_ids"].items()},
        "episode_counts": dict(group_episode_counts),
        "forecast_counts_by_group": actual_counts,
        "forecast_counts_by_event_policy": {key: dict(value) for key, value in forecast_by_event_policy.items()},
        "episode_counts_by_event_policy": dict(episodes_by_event_policy),
        "loss_events_by_event_policy": dict(losses_by_event_policy),
        "coverage_gate": coverage,
        "loss_event_count": len(onset_rows),
        "technical_failure_count": len(read_jsonl(dataset / "technical_failures.jsonl")),
        "reserved_final_root_count": len(final_ids),
        "final_roots_opened": False,
        "final_roots_absent_from_collection_artifacts": True,
        "zero_group_overlap": True,
        "all_payload_checksums_valid": array_checks == len(entries),
        "all_arrays_finite_and_aligned": True,
        "learner_feature_allowlist": list(STORE_FEATURE_ALLOWLIST),
        "no_intervention_or_postloss_forecast_labels": True,
        "paired_root_integrity": True,
        "selected_roots_by_group": {key: list(value) for key, value in manifest["selected_root_ids"].items()},
    }


def _load_study_data(dataset: Path) -> tuple[dict[str, Any], dict[str, Any], list[EpisodeData], dict[str, np.ndarray], RiskData]:
    audit = audit_study_dataset(dataset)
    manifest = _read_json(dataset / "study-manifest.json")
    split_manifest = _read_json(dataset / "splits.json")
    store = _read_json(dataset / "store.json")
    entries = read_jsonl(dataset / "manifest.jsonl")
    label_rows = read_jsonl(dataset / "labels.jsonl")
    forecast_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    onset_rows: dict[str, list[int]] = defaultdict(list)
    for row in label_rows:
        trajectory_id = str(row.get("trajectory_id"))
        if row.get("label_kind") == "loss_of_grasp_forecast":
            forecast_rows[trajectory_id].append(row)
        elif row.get("label_kind") == "loss_of_grasp_onset":
            onset_rows[trajectory_id].append(int(row["onset_state_index"]))
    dynamics_episodes: list[EpisodeData] = []
    risk_episodes: dict[str, RiskEpisode] = {}
    stage_arrays: dict[str, np.ndarray] = {}
    for entry in entries:
        trajectory_id = str(entry["trajectory_id"])
        arrays_path = (dataset / str(entry["arrays_path"])).resolve()
        with np.load(arrays_path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        public = derive_model_inputs(arrays["observations"]).copy()
        requested = np.asarray(arrays["requested_actions"], dtype=np.float32).copy()
        record = dict(entry)
        dynamics_episodes.append(EpisodeData(record, public, requested))
        stage_arrays[trajectory_id] = np.asarray(arrays["controller_stages"]).astype(str)
        risk_episodes[trajectory_id] = RiskEpisode(
            record=record,
            observations=public,
            requested_actions=requested,
            forecast_rows=tuple(forecast_rows.get(trajectory_id, ())),
            onset_state_indices=tuple(sorted(onset_rows.get(trajectory_id, ()))),
        )
    samples = []
    for trajectory_id, rows in forecast_rows.items():
        episode = risk_episodes.get(trajectory_id)
        if episode is None or episode.record.get("branch_role") not in {"clean", "disturbed_baseline"}:
            raise StudyV2Error("V2 risk adapter encountered a label outside baseline-continuation episodes.")
        for row in rows:
            samples.append(RiskSample(
                root_scene_id=str(row["root_scene_id"]),
                trajectory_id=trajectory_id,
                state_index=int(row["state_index"]),
                target=bool(row["target"]),
                onset_state_index=None if row.get("positive_onset_state_index") is None else int(row["positive_onset_state_index"]),
                event_kind=str(row.get("event_kind", "none")),
                branch_role=str(row["branch_role"]),
            ))
    samples.sort(key=lambda item: (item.trajectory_id, item.state_index))
    risk_data = RiskData(dataset, store, split_manifest, risk_episodes, tuple(samples))
    if not audit["all_payload_checksums_valid"] or not audit["all_arrays_finite_and_aligned"]:
        raise StudyV2Error("V2 data adapter refused an audit-failing episode store.")
    return manifest, store, dynamics_episodes, stage_arrays, risk_data


def _selected_roots(manifest: Mapping[str, Any], name: str) -> list[str]:
    roots = list(manifest.get("selected_root_ids", {}).get(name, ()))
    if not roots or len(roots) != len(set(roots)):
        raise StudyV2Error(f"Study-v2 selected root group {name!r} is empty or contains duplicates.")
    return sorted(str(root) for root in roots)


def _require_disjoint_groups(groups: Mapping[str, Sequence[str]]) -> None:
    names = list(groups)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            overlap = set(groups[left]) & set(groups[right])
            if overlap:
                raise StudyV2Error(f"Root leakage between {left} and {right}: {sorted(overlap)[:3]}.")


def _settings_for_profile(root: Path, profile_name: str, profile: Mapping[str, Any], seed: int) -> tuple[DynamicsSettings, RiskSettings]:
    dynamics = load_dynamics_settings(root / "configs" / "dynamics.toml")
    dynamics = replace(
        dynamics,
        seed=seed,
        smoke_epochs=int(profile["maximum_epochs"]),
        research_epochs=int(profile["maximum_epochs"]),
        smoke_max_examples_per_epoch=2048 if profile_name == "smoke" else 8192,
        max_windows=int(profile["max_rollout_windows"]),
    )
    risk = load_risk_settings(root / "configs" / "risk.toml")
    risk = replace(
        risk,
        seed=seed,
        smoke_epochs=int(profile["maximum_epochs"]),
        research_epochs=int(profile["maximum_epochs"]),
        smoke_max_examples_per_epoch=2048 if profile_name == "smoke" else 8192,
        minimum_useful_event_recall=float(_load_config(root)[0]["risk"]["minimum_useful_event_recall"]),
    )
    return dynamics, risk


def _set_cpu_determinism(seed: int) -> Any:
    try:
        import torch
    except ImportError as error:
        raise StudyV2Error("Study-v2 requires the CPU PyTorch extra from requirements-lock-win-py311-release.txt.") from error
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # A caller may already have initialized the inter-op pool; enforce worker count below regardless.
        if torch.get_num_interop_threads() != 1:
            raise StudyV2Error("Cannot enforce one PyTorch inter-op worker for this study-v2 process.")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    return torch


def _runtime_versions() -> dict[str, Any]:
    versions = {}
    for distribution in ("gymnasium", "gymnasium-robotics", "mujoco", "numpy", "torch", "pytest"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "worker_limits": {
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        },
        "torch_device": "cpu",
    }


def _atomic_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    torch = _set_cpu_determinism(int(payload.get("seed", 0)))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(dict(payload), temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _train_dynamics_v2(
    dataset: Path,
    output: Path,
    profile_name: str,
    profile: Mapping[str, Any],
    settings: DynamicsSettings,
    manifest: Mapping[str, Any],
    store: Mapping[str, Any],
    episodes: Sequence[EpisodeData],
    stage_arrays: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    train_roots = _selected_roots(manifest, "training")
    validation_roots = _selected_roots(manifest, "validation_model_selection")
    split_groups = {"training": train_roots, "validation_model_selection": validation_roots}
    _require_disjoint_groups(split_groups)
    train_set, validation_set = set(train_roots), set(validation_roots)
    training = [item for item in episodes if str(item.record["root_scene_id"]) in train_set and item.record.get("episode_outcome", {}).get("valid") is True]
    validation = [item for item in episodes if str(item.record["root_scene_id"]) in validation_set and item.record.get("episode_outcome", {}).get("valid") is True]
    if not training or not validation:
        raise StudyV2Error("Study-v2 dynamics requires complete train and validation trajectories.")
    training_roots_actual = sorted({str(item.record["root_scene_id"]) for item in training})
    if set(training_roots_actual) != train_set:
        raise StudyV2Error("At least one selected training root has no complete clean trajectory.")
    scaler = _fit_training_scalers(training)
    scaler["fit_root_group"] = "study_v2_training_roots_only"
    if set(scaler["training_root_scene_ids"]) != train_set:
        raise StudyV2Error("Dynamics scaler root provenance does not equal the v2 training roots.")
    sequences, targets, _ = _build_examples(training, scaler, settings.history_length)
    model_inputs, targets = _torch_sequence_examples(sequences, targets, "gru")
    windows, all_windows = _make_rollout_windows(
        validation,
        validation_roots,
        horizon=max(settings.horizons),
        max_windows=int(profile["max_rollout_windows"]),
        near_contact_threshold_m=settings.near_contact_threshold_m,
    )
    if not len(model_inputs):
        raise StudyV2Error("Study-v2 dynamics found no supervised transitions.")
    torch = _set_cpu_determinism(settings.seed)
    tensor_inputs = torch.from_numpy(np.asarray(model_inputs, dtype=np.float32))
    tensor_targets = torch.from_numpy(np.asarray(targets, dtype=np.float32))
    max_epochs = int(profile["maximum_epochs"])
    sample_limit = min(len(tensor_inputs), settings.smoke_max_examples_per_epoch) if profile_name == "smoke" else len(tensor_inputs)
    trained: dict[str, dict[str, Any]] = {}
    epoch_summaries: dict[str, list[dict[str, float]]] = {}
    for model_offset, model_type in enumerate(("mlp", "gru")):
        torch.manual_seed(settings.seed + model_offset)
        network = _make_network(model_type, settings).cpu()
        optimizer = torch.optim.AdamW(network.parameters(), lr=settings.learning_rate)
        loss_function = torch.nn.MSELoss()
        rng = np.random.default_rng(settings.seed + model_offset)
        best_state = None
        best_error = float("inf")
        best_epoch = 0
        patience = min(settings.early_stopping_patience, max_epochs)
        stale = 0
        history = []
        for epoch in range(1, max_epochs + 1):
            network.train()
            order = rng.permutation(len(tensor_inputs))[:sample_limit]
            losses = []
            for start in range(0, len(order), settings.batch_size):
                indexes = order[start : start + settings.batch_size]
                batch_inputs = tensor_inputs[indexes]
                batch_targets = tensor_targets[indexes]
                if model_type == "mlp":
                    batch_inputs = batch_inputs[:, -1, :MODEL_INPUT_WIDTH]
                loss, _ = _training_batch_update(
                    network,
                    optimizer,
                    loss_function,
                    batch_inputs,
                    batch_targets,
                    settings.gradient_clip_norm,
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
            validation_error = _validation_rollout_error(predictor, windows, min(5, max(settings.horizons)))
            history.append({"epoch": epoch, "training_mse": float(np.mean(losses)), "validation_rollout_error_m": validation_error})
            if validation_error < best_error:
                best_error = validation_error
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
        if best_state is None:
            raise StudyV2Error(f"{model_type} failed to produce a finite best checkpoint.")
        network.load_state_dict(best_state)
        network.eval()
        checkpoint = {
            "schema_id": "rewind-study-dynamics-v2",
            "model_type": model_type,
            "feature_schema_id": FEATURE_SCHEMA_ID,
            "feature_order": list(FEATURE_ALLOWLIST),
            "physical_state_order": list(PHYSICAL_STATE_ORDER),
            "action_feature_order": list(ACTION_FEATURE_ORDER),
            "input_schema": "allowlisted public state through s[t] plus requested commands through proposed a[t]; recorded-action evaluation supplies future requested commands explicitly",
            "state_dict": network.state_dict(),
            "scaler": scaler,
            "model_settings": settings.to_dict(),
            "seed": settings.seed + model_offset,
            "best_epoch": best_epoch,
            "best_validation_five_step_error_m": best_error,
            "training_root_scene_ids": train_roots,
            "validation_model_selection_root_scene_ids": validation_roots,
            "root_split_checksum_sha256": manifest["root_split_manifest_sha256"],
            "study_manifest_checksum_sha256": manifest["checksum_sha256"],
            "study_config_sha256": manifest["config_sha256"],
            "action_bounds": store["action_bounds"],
            "control_period_s": store["control_period_s"],
            "training_split_only": True,
            "validation_used_for_early_stopping_and_model_selection": True,
            "calibration_or_test_roots_used_for_fit": False,
            "future_applied_actions_used": False,
            "disturbance_metadata_used_as_input": False,
            "simulator_state_used_as_input": False,
            "device": "cpu",
            "torch_version": str(torch.__version__),
        }
        checkpoint_path = output / f"dynamics-{model_type}-v2.pt"
        _atomic_checkpoint(checkpoint_path, checkpoint)
        trained[model_type] = {"network": network, "checkpoint": checkpoint, "path": checkpoint_path}
        epoch_summaries[model_type] = history

    predictors = {
        "persistence": DynamicsPredictor("persistence", control_period_s=float(store["control_period_s"]), action_low=store["action_bounds"]["low"], action_high=store["action_bounds"]["high"]),
        "constant_velocity": DynamicsPredictor("constant_velocity", control_period_s=float(store["control_period_s"]), action_low=store["action_bounds"]["low"], action_high=store["action_bounds"]["high"]),
    }
    for model_type, item in trained.items():
        predictors[model_type] = DynamicsPredictor(
            model_type,
            scaler=item["checkpoint"]["scaler"],
            network=item["network"],
            control_period_s=float(store["control_period_s"]),
            action_low=store["action_bounds"]["low"],
            action_high=store["action_bounds"]["high"],
            history_length=settings.history_length,
        )
    scored: dict[str, dict[str, dict[str, list[dict[str, float]]]]] = {
        name: {str(horizon): defaultdict(list) for horizon in settings.horizons}
        for name in predictors
    }
    for window in windows:
        stages = stage_arrays[window.trajectory_id]
        stage = str(stages[window.start_state_index]) if window.start_state_index < len(stages) else "unknown"
        contact_phase = "interaction" if stage in {"descend", "close", "settle"} else "lift_or_transport" if stage in {"lift", "transport"} else "other"
        buckets = ["all", contact_phase, "near_contact_proxy" if window.near_contact_proxy else "free_motion"]
        for name, predictor in predictors.items():
            rollout = predictor.rollout(window.initial_observations, window.previous_requested_actions, window.proposed_actions)
            for horizon in settings.horizons:
                row = _rollout_position_error(rollout[horizon], window.future_observations_for_scoring_only[horizon - 1])
                for bucket in buckets:
                    scored[name][str(horizon)][bucket].append(row)
    results = {
        name: {
            "by_horizon": {
                horizon: {bucket: _mean_error_rows(rows) for bucket, rows in bucket_rows.items()}
                for horizon, bucket_rows in horizons.items()
            }
        }
        for name, horizons in scored.items()
    }
    model_selection = {
        model_type: {
            "checkpoint": str(item["path"].relative_to(DEFAULT_ROOT)),
            "checkpoint_sha256": _sha256_file(item["path"]),
            "best_epoch": int(item["checkpoint"]["best_epoch"]),
            "best_validation_five_step_error_m": float(item["checkpoint"]["best_validation_five_step_error_m"]),
            "validation_rollout_error_cm_by_horizon": results[model_type]["by_horizon"],
        }
        for model_type, item in trained.items()
    }
    selected_model = min(
        trained,
        key=lambda name: (float(trained[name]["checkpoint"]["best_validation_five_step_error_m"]), name),
    )
    # Verify a safe save/load round trip on the same recorded validation prefix.
    check_window = windows[0]
    check_action = check_window.proposed_actions[0]
    reloaded = load_study_dynamics_checkpoint(trained[selected_model]["path"], manifest)
    before = predictors[selected_model].predict_step(check_window.initial_observations, check_window.previous_requested_actions, check_action)
    after = reloaded.predict_step(check_window.initial_observations, check_window.previous_requested_actions, check_action)
    if not np.array_equal(before, after):
        raise StudyV2Error("Reloaded study-v2 dynamics checkpoint does not reproduce its prediction bit-for-bit.")
    report = {
        "schema_id": "rewind-study-v2-dynamics-report-v1",
        "selected_model": selected_model,
        "selection_rule": "lowest root-balanced validation mean position error through five predicted steps; validation roots were also used for early stopping",
        "training_root_count": len(train_roots),
        "validation_model_selection_root_count": len(validation_roots),
        "training_transition_count": int(len(model_inputs)),
        "scaler_fit_root_scene_ids": scaler["training_root_scene_ids"],
        "validation_window_count": len(windows),
        "all_validation_window_count": len(all_windows),
        "recorded_future_requested_actions_supplied_for_open_loop_scoring": True,
        "future_observations_supplied_to_rollout": False,
        "simulator_used_by_predictive_rollout": False,
        "position_errors": results,
        "models": model_selection,
        "checkpoint_reload_prediction_identical": True,
        "contact_phase_disclosure": "Controller-stage labels are used only for offline stratification; contact phase is a public-state proxy, not MuJoCo contact truth or a model input.",
    }
    _atomic_json(output / "dynamics-validation.json", report)
    return report


def load_study_dynamics_checkpoint(path: Path, manifest: Mapping[str, Any]) -> DynamicsPredictor:
    torch = _require_torch_dynamics()
    try:
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise StudyV2Error(f"Cannot safely load v2 dynamics checkpoint {path}: {error}") from error
    if checkpoint.get("schema_id") != "rewind-study-dynamics-v2" or checkpoint.get("feature_schema_id") != FEATURE_SCHEMA_ID:
        raise StudyV2Error("Dynamics checkpoint schema is not the study-v2 model contract.")
    if checkpoint.get("feature_order") != list(FEATURE_ALLOWLIST) or checkpoint.get("physical_state_order") != list(PHYSICAL_STATE_ORDER):
        raise StudyV2Error("Dynamics checkpoint has an incompatible input/target feature order.")
    if checkpoint.get("study_manifest_checksum_sha256") != manifest.get("checksum_sha256") or checkpoint.get("root_split_checksum_sha256") != manifest.get("root_split_manifest_sha256") or checkpoint.get("study_config_sha256") != manifest.get("config_sha256"):
        raise StudyV2Error("Dynamics checkpoint is stale or paired with another root split.")
    if checkpoint.get("model_type") not in {"mlp", "gru"} or checkpoint.get("training_split_only") is not True or checkpoint.get("future_applied_actions_used") is not False or checkpoint.get("disturbance_metadata_used_as_input") is not False or checkpoint.get("simulator_state_used_as_input") is not False:
        raise StudyV2Error("Dynamics checkpoint violates the v2 learner-input contract.")
    expected_roots = set(_selected_roots(manifest, "training"))
    if set(checkpoint.get("training_root_scene_ids", ())) != expected_roots:
        raise StudyV2Error("Dynamics checkpoint was not fit on exactly this v2 training root cohort.")
    settings_dict = dict(checkpoint["model_settings"])
    settings_dict["mlp_hidden_sizes"] = tuple(settings_dict["mlp_hidden_sizes"])
    settings_dict["horizons"] = tuple(settings_dict["horizons"])
    settings = DynamicsSettings(**settings_dict)
    network = _make_network(str(checkpoint["model_type"]), settings).cpu()
    network.load_state_dict(checkpoint["state_dict"])
    network.eval()
    return DynamicsPredictor(
        str(checkpoint["model_type"]),
        scaler=checkpoint["scaler"],
        network=network,
        control_period_s=float(checkpoint["control_period_s"]),
        action_low=checkpoint["action_bounds"]["low"],
        action_high=checkpoint["action_bounds"]["high"],
        history_length=int(settings.history_length),
    )


def _samples_for_roots(samples: Sequence[RiskSample], root_ids: Sequence[str]) -> list[RiskSample]:
    selected = set(root_ids)
    return [sample for sample in samples if sample.root_scene_id in selected]


def _risk_episodes_for_roots(data: RiskData, root_ids: Sequence[str]) -> dict[str, RiskEpisode]:
    selected = set(root_ids)
    return {
        trajectory_id: episode
        for trajectory_id, episode in data.episodes.items()
        if episode.record.get("root_scene_id") in selected
        and episode.record.get("branch_role") in {"clean", "disturbed_baseline"}
    }


def _risk_probability_rows(network: Any, model_type: str, features: np.ndarray, temperature: float) -> np.ndarray:
    return _sigmoid(_predict_logits(network, model_type, features) / float(temperature))


def _risk_metrics_subset(
    model_name: str,
    probabilities: np.ndarray,
    samples: Sequence[RiskSample],
    episodes: Mapping[str, RiskEpisode],
    threshold: float,
    settings: RiskSettings,
    control_period_s: float,
) -> dict[str, Any]:
    return _score_events(samples, episodes, probabilities, threshold, settings, control_period_s)


def _train_risk_v2(
    dataset: Path,
    output: Path,
    profile_name: str,
    profile: Mapping[str, Any],
    settings: RiskSettings,
    manifest: Mapping[str, Any],
    data: RiskData,
) -> dict[str, Any]:
    train_roots = _selected_roots(manifest, "training")
    selection_roots = _selected_roots(manifest, "validation_model_selection")
    threshold_roots = _selected_roots(manifest, "validation_threshold")
    calibration_roots = _selected_roots(manifest, "calibration")
    _require_disjoint_groups({
        "training": train_roots,
        "validation_model_selection": selection_roots,
        "validation_threshold": threshold_roots,
        "calibration": calibration_roots,
    })
    train_samples = _samples_for_roots(data.samples, train_roots)
    select_samples = _samples_for_roots(data.samples, selection_roots)
    threshold_samples = _samples_for_roots(data.samples, threshold_roots)
    calibration_samples = _samples_for_roots(data.samples, calibration_roots)
    if not train_samples or not select_samples or not threshold_samples:
        raise StudyV2Error("Study-v2 risk fitting needs train, model-selection and threshold eligible histories.")
    train_labels = np.asarray([sample.target for sample in train_samples], dtype=np.float32)
    if len(np.unique(train_labels)) != 2:
        raise StudyV2Error(f"Study-v2 risk train roots lack both classes: {int(train_labels.sum())} positive / {len(train_labels) - int(train_labels.sum())} negative.")
    scaler = _fit_observation_scaler(data, train_samples, settings.history_length)
    if set(scaler["fit_root_scene_ids"]) - set(train_roots):
        raise StudyV2Error("Risk scaler contains a non-training root.")
    train_x, train_y = _materialize(train_samples, data, scaler, settings.history_length)
    select_x, select_y = _materialize(select_samples, data, scaler, settings.history_length)
    calibration_x, calibration_y = _materialize(calibration_samples, data, scaler, settings.history_length)
    threshold_x, threshold_y = _materialize(threshold_samples, data, scaler, settings.history_length)
    torch = _set_cpu_determinism(settings.seed)
    networks: dict[str, Any] = {}
    training_summaries = {}
    calibration = {}
    for offset, model_type in enumerate(RISK_MODELS):
        network, summary = _train_network(model_type, train_x, train_y, settings, profile_name, settings.seed + offset)
        networks[model_type] = network
        training_summaries[model_type] = summary
        calibration_logits = _predict_logits(network, model_type, calibration_x)
        calibration[model_type] = fit_temperature(calibration_logits, calibration_y)
    select_metrics = {}
    select_probabilities = {}
    for model_type, network in networks.items():
        probabilities = _risk_probability_rows(network, model_type, select_x, calibration[model_type]["temperature"])
        select_probabilities[model_type] = probabilities
        labels = select_y.astype(np.bool_)
        select_metrics[model_type] = {
            "average_precision": average_precision(labels, probabilities),
            "brier_score": float(np.mean((probabilities - select_y) ** 2)),
            "sample_count": int(len(select_y)),
            "positive_count": int(np.count_nonzero(select_y == 1)),
            "negative_count": int(np.count_nonzero(select_y == 0)),
        }
    selected_model = max(
        RISK_MODELS,
        key=lambda name: (
            -1.0 if select_metrics[name]["average_precision"] is None else float(select_metrics[name]["average_precision"]),
            -float(select_metrics[name]["brier_score"]),
            name,
        ),
    )
    threshold_probabilities: dict[str, np.ndarray] = {}
    for model_type, network in networks.items():
        threshold_probabilities[model_type] = _risk_probability_rows(
            network, model_type, threshold_x, calibration[model_type]["temperature"]
        )
    train_prevalence = float(np.mean(train_y))
    threshold_probabilities["prevalence_only"] = np.full(len(threshold_y), train_prevalence, dtype=np.float64)
    period = float(data.store["control_period_s"])
    threshold_probabilities["relative_motion"] = np.asarray([
        relative_motion_score(data.episodes[sample.trajectory_id].observations, sample.state_index, settings.horizon_steps, period)
        for sample in threshold_samples
    ], dtype=np.float64)
    threshold_episodes = _risk_episodes_for_roots(data, threshold_roots)
    operating_points = {}
    threshold_metrics = {}
    for model_name, probabilities in threshold_probabilities.items():
        operating = _select_operating_threshold(threshold_samples, threshold_episodes, probabilities, settings, period)
        operating_points[model_name] = operating
        threshold_metrics[model_name] = _risk_metrics_subset(
            model_name, probabilities, threshold_samples, threshold_episodes,
            float(operating["selected_threshold"]), settings, period,
        )
    if not len(calibration_samples):
        calibration_note = "No eligible calibration windows; raw logits retained and no calibration claim is made."
    elif any(not calibration[model]["fitted"] for model in RISK_MODELS):
        calibration_note = "Calibration was attempted on disjoint calibration roots; a one-class or boundary subset caused the existing safe raw-logit fallback."
    else:
        calibration_note = "Temperature scaling fitted only on the disjoint calibration roots."
    checkpoint = {
        "schema_id": "rewind-study-risk-v2",
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_order": list(RISK_FEATURE_ALLOWLIST),
        "input_order": list(RISK_INPUT_ORDER),
        "model_types": list(RISK_MODELS),
        "state_dicts": {name: network.state_dict() for name, network in networks.items()},
        "model_settings": {"history_length": settings.history_length, "gru_hidden_size": settings.gru_hidden_size},
        "risk_settings": asdict(settings),
        "scaler": scaler,
        "calibration": calibration,
        "training_prevalence": train_prevalence,
        "training_class_counts": {"negative": int(np.count_nonzero(train_y == 0)), "positive": int(np.count_nonzero(train_y == 1))},
        "training_root_scene_ids": train_roots,
        "validation_model_selection_root_scene_ids": selection_roots,
        "validation_threshold_root_scene_ids": threshold_roots,
        "calibration_root_scene_ids": calibration_roots,
        "root_split_checksum_sha256": manifest["root_split_manifest_sha256"],
        "study_manifest_checksum_sha256": manifest["checksum_sha256"],
        "study_config_sha256": manifest["config_sha256"],
        "control_period_s": period,
        "forecast_horizon_steps": settings.horizon_steps,
        "forecast_horizon_seconds": settings.horizon_steps * period,
        "selected_model": selected_model,
        "selected_threshold": operating_points[selected_model]["selected_threshold"],
        "operating_points": operating_points,
        "model_selection_metrics": select_metrics,
        "threshold_metrics": {name: {key: value for key, value in row.items() if key != "alerts_by_trajectory"} for name, row in threshold_metrics.items()},
        "calibration_note": calibration_note,
        "normalization_fit_root_scene_ids": scaler["fit_root_scene_ids"],
        "class_weight_fit_root_scene_ids": train_roots,
        "future_observations_used_as_inputs": False,
        "current_or_future_requested_action_used_as_input": False,
        "applied_actions_used_as_inputs": False,
        "event_or_disturbance_metadata_used_as_input": False,
        "labels_or_episode_outcome_used_as_input": False,
        "controller_information_used_as_input": False,
        "calibration_or_test_roots_used_for_fit": False,
        "official_test_roots_opened": False,
        "profile": profile_name,
        "seed": settings.seed,
        "device": "cpu",
        "torch_version": str(torch.__version__),
    }
    checkpoint_path = output / "risk-v2.pt"
    _atomic_checkpoint(checkpoint_path, checkpoint)
    loaded_checkpoint, loaded_networks = load_study_risk_checkpoint(checkpoint_path, manifest)
    if loaded_checkpoint["selected_model"] != selected_model:
        raise StudyV2Error("Reloaded risk checkpoint selected a different model.")
    post_reload_logits = _predict_logits(loaded_networks[selected_model], selected_model, threshold_x)
    original_logits = _predict_logits(networks[selected_model], selected_model, threshold_x)
    if not np.array_equal(post_reload_logits, original_logits):
        raise StudyV2Error("Reloaded study-v2 warning checkpoint does not reproduce logits bit-for-bit.")
    report = {
        "schema_id": "rewind-study-v2-risk-report-v1",
        "selected_model": selected_model,
        "model_selection_rule": "highest average precision on the disjoint validation model-selection roots; tie-break by lower Brier score",
        "model_selection_metrics": select_metrics,
        "calibration": calibration,
        "calibration_note": calibration_note,
        "threshold_source": "separate validation-threshold roots, excluding calibration and model-selection roots",
        "threshold_operating_points": operating_points,
        "threshold_metrics": {name: {key: value for key, value in row.items() if key != "alerts_by_trajectory"} for name, row in threshold_metrics.items()},
        "training_summary": training_summaries,
        "root_counts": {"training": len(train_roots), "validation_model_selection": len(selection_roots), "validation_threshold": len(threshold_roots), "calibration": len(calibration_roots)},
        "forecast_windows": {
            "training": {"positive": int(np.count_nonzero(train_y == 1)), "negative": int(np.count_nonzero(train_y == 0))},
            "validation_model_selection": {"positive": int(np.count_nonzero(select_y == 1)), "negative": int(np.count_nonzero(select_y == 0))},
            "validation_threshold": {"positive": int(np.count_nonzero(threshold_y == 1)), "negative": int(np.count_nonzero(threshold_y == 0))},
            "calibration": {"positive": int(np.count_nonzero(calibration_y == 1)), "negative": int(np.count_nonzero(calibration_y == 0))},
        },
        "event_counts_by_group": {
            group: {
                "event_count": int(sum(
                    len(episode.onset_state_indices)
                    for episode in data.episodes.values()
                    if episode.record.get("root_scene_id") in set(roots)
                    and episode.record.get("branch_role") in {"clean", "disturbed_baseline"}
                )),
                "event_root_count": int(len({
                    episode.record.get("root_scene_id")
                    for episode in data.episodes.values()
                    if episode.record.get("root_scene_id") in set(roots)
                    and episode.record.get("branch_role") in {"clean", "disturbed_baseline"}
                    and episode.onset_state_indices
                })),
            }
            for group, roots in (("training", train_roots), ("validation_model_selection", selection_roots), ("validation_threshold", threshold_roots), ("calibration", calibration_roots))
        },
        "selected_threshold": float(checkpoint["selected_threshold"]),
        "selected_threshold_status": operating_points[selected_model]["status"],
        "false_alarm_budget_per_100_clean_episodes": settings.false_alarms_per_100_clean_episodes,
        "horizon_seconds": settings.horizon_steps * period,
        "split_checksum_sha256": manifest["root_split_manifest_sha256"],
        "checkpoint": str(checkpoint_path.relative_to(DEFAULT_ROOT)),
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "checkpoint_reload_logits_identical": True,
        "forbidden_inputs_used": False,
    }
    _atomic_json(output / "risk-validation.json", report)
    return report


def load_study_risk_checkpoint(path: Path, manifest: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        import torch
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise StudyV2Error(f"Cannot safely load v2 warning checkpoint {path}: {error}") from error
    if checkpoint.get("schema_id") != "rewind-study-risk-v2" or checkpoint.get("feature_schema_id") != FEATURE_SCHEMA_ID:
        raise StudyV2Error("Risk checkpoint schema is not the study-v2 model contract.")
    if checkpoint.get("feature_order") != list(RISK_FEATURE_ALLOWLIST):
        raise StudyV2Error("Risk checkpoint feature order differs from the public observation allowlist.")
    if checkpoint.get("input_order") != list(RISK_INPUT_ORDER) or checkpoint.get("model_types") != list(RISK_MODELS):
        raise StudyV2Error("Risk checkpoint input order or model set is unsupported.")
    if checkpoint.get("study_manifest_checksum_sha256") != manifest.get("checksum_sha256") or checkpoint.get("root_split_checksum_sha256") != manifest.get("root_split_manifest_sha256") or checkpoint.get("study_config_sha256") != manifest.get("config_sha256"):
        raise StudyV2Error("Risk checkpoint is stale or paired with a different dataset split.")
    for key, group in (
        ("training_root_scene_ids", "training"),
        ("validation_model_selection_root_scene_ids", "validation_model_selection"),
        ("validation_threshold_root_scene_ids", "validation_threshold"),
        ("calibration_root_scene_ids", "calibration"),
    ):
        if checkpoint.get(key) != _selected_roots(manifest, group):
            raise StudyV2Error(f"Risk checkpoint root cohort {key} differs from the v2 manifest.")
    if set(checkpoint.get("normalization_fit_root_scene_ids", ())) != set(_selected_roots(manifest, "training")) or set(checkpoint.get("class_weight_fit_root_scene_ids", ())) != set(_selected_roots(manifest, "training")):
        raise StudyV2Error("Risk normalization or class weights were not fit on exactly the training roots.")
    if checkpoint.get("forecast_horizon_steps") != 10 or not math.isclose(float(checkpoint.get("forecast_horizon_seconds", -1)), 0.4, rel_tol=0.0, abs_tol=1e-12):
        raise StudyV2Error("Risk checkpoint changed the v2 ten-step/0.4-second warning target.")
    if checkpoint.get("calibration_root_scene_ids") != _selected_roots(manifest, "calibration"):
        raise StudyV2Error("Risk calibration root ids do not match the dataset manifest.")
    for key in (
        "future_observations_used_as_inputs", "current_or_future_requested_action_used_as_input",
        "applied_actions_used_as_inputs", "event_or_disturbance_metadata_used_as_input",
        "labels_or_episode_outcome_used_as_input", "controller_information_used_as_input",
        "calibration_or_test_roots_used_for_fit", "official_test_roots_opened",
    ):
        if checkpoint.get(key) is not False:
            raise StudyV2Error(f"Risk checkpoint violates its v2 leakage contract: {key}.")
    base = load_risk_settings(DEFAULT_ROOT / "configs" / "risk.toml")
    settings = replace(base, history_length=int(checkpoint["model_settings"]["history_length"]), gru_hidden_size=int(checkpoint["model_settings"]["gru_hidden_size"]))
    from rewind.risk import _make_risk_network
    networks = {}
    for model_type in RISK_MODELS:
        network = _make_risk_network(model_type, settings).cpu()
        network.load_state_dict(checkpoint["state_dicts"][model_type])
        network.eval()
        networks[model_type] = network
    return checkpoint, networks


def _export_validation_decision(
    output: Path,
    manifest: Mapping[str, Any],
    store: Mapping[str, Any],
    risk_data: RiskData,
    risk_checkpoint: Mapping[str, Any],
    risk_networks: Mapping[str, Any],
    dynamics_report: Mapping[str, Any],
    dynamics_paths: Mapping[str, Path],
    risk_path: Path,
) -> dict[str, Any]:
    selection_roots = set(_selected_roots(manifest, "validation_model_selection"))
    candidates = [sample for sample in risk_data.samples if sample.root_scene_id in selection_roots]
    if not candidates:
        raise StudyV2Error("No eligible baseline-continuation forecast window exists for the validation decision export.")
    sample = candidates[0]
    episode = risk_data.episodes[sample.trajectory_id]
    model_type = str(risk_checkpoint["selected_model"])
    threshold = float(risk_checkpoint["selected_threshold"])
    score = predict_risk_step(
        risk_checkpoint,
        risk_networks,
        model_type,
        episode.observations,
        episode.requested_actions,
        state_index=sample.state_index,
    )
    changed_observations = episode.observations.copy()
    changed_actions = episode.requested_actions.copy()
    changed_observations[sample.state_index + 1 :] += np.float32(0.123)
    changed_actions[sample.state_index :] = np.float32(0.0)
    perturbed_score = predict_risk_step(
        risk_checkpoint,
        risk_networks,
        model_type,
        changed_observations,
        changed_actions,
        state_index=sample.state_index,
    )
    if not math.isclose(score, perturbed_score, rel_tol=0.0, abs_tol=0.0):
        raise StudyV2Error("Validation decision changed when future states/actions were perturbed.")
    calibrated = bool(risk_checkpoint["calibration"][model_type].get("fitted"))
    reactive_fallback = bool(risk_checkpoint["operating_points"][model_type]["status"].startswith("no_useful_threshold"))
    warn = bool(score >= threshold) and not reactive_fallback
    checkpoint_hashes = {
        "selected_dynamics_model": {
            "model_type": dynamics_report["selected_model"],
            "path": str(dynamics_paths[dynamics_report["selected_model"]].relative_to(DEFAULT_ROOT)),
            "sha256": _sha256_file(dynamics_paths[dynamics_report["selected_model"]]),
        },
        "selected_risk_model": {"model_type": model_type, "path": str(risk_path.relative_to(DEFAULT_ROOT)), "sha256": _sha256_file(risk_path)},
    }
    document = {
        "schema_id": "rewind-study-v2-validation-decision-v1",
        "status": "PILOT_ONLY",
        "study_manifest_checksum_sha256": manifest["checksum_sha256"],
        "root_split_checksum_sha256": manifest["root_split_manifest_sha256"],
        "model_pair": checkpoint_hashes,
        "selection_scope": "new v2 validation model-selection roots; not the historical Phase 09 cohort",
        "decision_target": "new verified loss-of-grasp onset within the next ten controls under baseline continuation",
        "horizon_steps": int(risk_checkpoint["forecast_horizon_steps"]),
        "horizon_seconds": float(risk_checkpoint["forecast_horizon_seconds"]),
        "current_state_index": sample.state_index,
        "elapsed_seconds": sample.state_index * float(store["control_period_s"]),
        "decision": "REACTIVE_BASELINE" if reactive_fallback else "WARN" if warn else "CONTINUE",
        "reactive_fallback_active": reactive_fallback,
        "learned_score_used_to_intervene": not reactive_fallback,
        "risk_score": float(score),
        "score_semantics": "temperature-scaled risk probability" if calibrated else "uncalibrated sigmoid score; not a calibrated probability",
        "calibration_fitted": calibrated,
        "frozen_threshold": threshold,
        "threshold_source": "separate v2 validation-threshold roots",
        "dwell_steps": int(risk_checkpoint["risk_settings"]["minimum_dwell_steps"]),
        "release_threshold": float(risk_checkpoint["operating_points"][model_type]["release_threshold"]),
        "cooldown_steps": int(risk_checkpoint["risk_settings"]["cooldown_steps"]),
        "fallback": "reactive baseline retained if no validation threshold meets the false-alarm budget",
        "input_boundary": {
            "observations_through_current_s_t_only": True,
            "requested_actions_through_a_t_minus_1_only": True,
            "future_observations_or_actions_used": False,
            "applied_actions_used": False,
            "disturbance_schedule_or_event_metadata_used": False,
            "labels_or_outcome_used": False,
            "controller_stage_or_simulator_truth_used": False,
        },
        "future_perturbation_invariance": "exact score unchanged after changing all post-t observations and actions from a[t] onward",
        "decision_sample_provenance": {
            "root_scene_id": sample.root_scene_id,
            "trajectory_id": sample.trajectory_id,
            "branch_role": sample.branch_role,
            "event_kind_for_offline_audit_only": sample.event_kind,
            "label_for_offline_audit_only": bool(sample.target),
        },
        "final_roots_opened": False,
        "not_a_planner_action_or_confirmatory_result": True,
    }
    _atomic_json(output / "validation-decision.json", document)
    return document


def run_study_v2(
    *,
    profile_name: str = "smoke",
    dataset_directory: Path | None = None,
    output_directory: Path | None = None,
    resume: bool = False,
    project_root: Path = DEFAULT_ROOT,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    if sys.version_info[:2] != (3, 11):
        raise StudyV2Error(f"Study-v2 is pinned to Python 3.11; found {sys.version.split()[0]}.")
    config, _, config_sha256 = _load_config(root)
    if profile_name not in {"smoke", "research"}:
        raise StudyV2Error("Study-v2 profile must be smoke or research.")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex
    if dataset_directory is None:
        dataset = root / "artifacts" / "datasets" / f"study-v2-{profile_name}-{config_sha256[:12]}"
    else:
        dataset = Path(dataset_directory)
        if not dataset.is_absolute():
            dataset = root / dataset
        dataset = dataset.resolve()
    if output_directory is None:
        output = root / "artifacts" / "runs" / f"study-v2-{run_id}"
    else:
        output = Path(output_directory)
        if not output.is_absolute():
            output = root / output
        output = output.resolve()
    if root not in dataset.parents or root not in output.parents:
        raise StudyV2Error("Study-v2 data and output paths must remain beneath the repository root.")
    output.mkdir(parents=True, exist_ok=False)
    run_manifest_path = output / "run-manifest.json"
    run_manifest: dict[str, Any] = {
        "schema_id": PIPELINE_SCHEMA_ID,
        "status": "RUNNING",
        "run_id": run_id,
        "profile": profile_name,
        "dataset": str(dataset.relative_to(root)),
        "output": str(output.relative_to(root)),
        "config_sha256": config_sha256,
        "cpu_first": True,
        "workers": 1,
        "final_roots_opened": False,
        "historical_phase09_test_rerun": False,
        "claims": {"software_pipeline_only": True, "pilot_only": True, "generalization_claim": False, "phase09_study_claim": False},
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_json(run_manifest_path, run_manifest)
    try:
        collection = collect_study_dataset(
            project_root=root,
            dataset_directory=dataset,
            profile_name=profile_name,
            resume=resume,
            run_id=run_id,
        )
        audit = audit_study_dataset(dataset)
        _atomic_json(output / "data-audit.json", audit)
        study_manifest, store, dynamics_episodes, stage_arrays, risk_data = _load_study_data(dataset)
        profile = config["profiles"][profile_name]
        dynamics_settings, risk_settings = _settings_for_profile(
            root, profile_name, profile, int(config["study"]["seed"])
        )
        dynamics_report = _train_dynamics_v2(
            dataset, output, profile_name, profile, dynamics_settings, study_manifest, store, dynamics_episodes, stage_arrays
        )
        risk_report = _train_risk_v2(
            dataset, output, profile_name, profile, risk_settings, study_manifest, risk_data
        )
        dynamics_paths = {
            model_type: output / f"dynamics-{model_type}-v2.pt"
            for model_type in ("mlp", "gru")
        }
        risk_path = output / "risk-v2.pt"
        risk_checkpoint, risk_networks = load_study_risk_checkpoint(risk_path, study_manifest)
        dynamics_manifest_check = load_study_dynamics_checkpoint(
            dynamics_paths[dynamics_report["selected_model"]], study_manifest
        )
        if dynamics_manifest_check.model_type != dynamics_report["selected_model"]:
            raise StudyV2Error("Stale or mismatched dynamics/risk model pair selected for the validation export.")
        decision = _export_validation_decision(
            output, study_manifest, store, risk_data, risk_checkpoint, risk_networks,
            dynamics_report, dynamics_paths, risk_path,
        )
        coverage_complete = all(item["minimums_met"] for item in collection["coverage_gate"].values())
        status = "PASS_PIPELINE_SMOKE" if coverage_complete and audit["technical_failure_count"] == 0 else "PARTIAL_CAP_OR_TECHNICAL_FAILURES"
        report = {
            "schema_id": PIPELINE_SCHEMA_ID,
            "status": status,
            "profile": profile_name,
            "run_id": run_id,
            "dataset": str(dataset.relative_to(root)),
            "output": str(output.relative_to(root)),
            "config_sha256": config_sha256,
            "study_manifest_checksum_sha256": study_manifest["checksum_sha256"],
            "root_split_checksum_sha256": study_manifest["root_split_manifest_sha256"],
            "root_counts": collection["root_counts"],
            "coverage_counts": collection["coverage_counts"],
            "coverage_gate": collection["coverage_gate"],
            "collection_wall_seconds": collection["collection_wall_seconds"],
            "collection_cpu_seconds": collection["collection_cpu_seconds"],
            "dataset_bytes": collection["dataset_bytes"],
            "collection_block_summaries": collection["collection_block_summaries"],
            "forecast_counts_by_event_policy": audit["forecast_counts_by_event_policy"],
            "loss_events_by_event_policy": audit["loss_events_by_event_policy"],
            "technical_failure_count": audit["technical_failure_count"],
            "runtime_versions": _runtime_versions(),
            "data_audit_status": audit["status"],
            "dynamics": dynamics_report,
            "risk": risk_report,
            "validation_decision": str((output / "validation-decision.json").relative_to(root)),
            "validation_decision_sha256": _sha256_file(output / "validation-decision.json"),
            "final_roots_opened": False,
            "historical_phase09_test_rerun": False,
            "limitations": [
                "Development pilot only; no official or final held-out evaluation was opened.",
                "Dynamics early stopping and model selection share the v2 validation model-selection cohort; calibration and threshold roots are disjoint.",
                "The warning decision is a validation diagnostic, not a planner decision or confirmatory study result.",
                "When the research profile reaches its local block cap before event minima, the report remains PARTIAL and preserves the actual counts.",
            ],
        }
        _atomic_json(output / "study-v2-report.json", report)
        run_manifest.update({
            "status": status,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_manifest_sha256": study_manifest["checksum_sha256"],
            "report": str((output / "study-v2-report.json").relative_to(root)),
            "artifacts": [
                "data-audit.json", "dynamics-validation.json", "risk-validation.json",
                "validation-decision.json", "study-v2-report.json", "dynamics-mlp-v2.pt",
                "dynamics-gru-v2.pt", "risk-v2.pt",
            ],
        })
        _atomic_json(run_manifest_path, run_manifest)
        return report
    except Exception as error:
        run_manifest.update({
            "status": "FAILED",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "error": f"{type(error).__name__}: {error}",
        })
        _atomic_json(run_manifest_path, run_manifest)
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Root-disjoint reproducible REWIND research pipeline v2.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="collect, audit, train, reload, evaluate and export a v2 validation decision")
    run.add_argument("--profile", choices=("smoke", "research"), default="smoke")
    run.add_argument("--dataset", type=Path)
    run.add_argument("--output", type=Path)
    run.add_argument("--resume", action="store_true")
    audit = commands.add_parser("audit-data", help="audit a study-v2 dataset without training or simulation")
    audit.add_argument("--dataset", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        if arguments.command == "audit-data":
            result = audit_study_dataset(arguments.dataset)
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
            return 0
        result = run_study_v2(
            profile_name=arguments.profile,
            dataset_directory=arguments.dataset,
            output_directory=arguments.output,
            resume=arguments.resume,
        )
        print(f"Study-v2 pipeline: {result['status']} (development pilot only; final roots unopened)")
        print(f"Report: {result['output']}\\study-v2-report.json")
        return 0 if result["status"] == "PASS_PIPELINE_SMOKE" else 2
    except Exception as error:
        print(f"Study-v2 pipeline: FAIL ({type(error).__name__}: {error})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
