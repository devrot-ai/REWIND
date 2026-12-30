"""Append assigned validation and calibration roots to an existing episode store."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

from rewind.config import load_config
from rewind.control_config import load_controller_config
from rewind.episode_store import (
    STORE_SCHEMA_ID,
    EpisodeStore,
    _sha256_file,
    _write_json_atomic,
    audit_episode_store,
    canonical_json,
    read_jsonl,
    verify_split_manifest,
)
from rewind.environment import assert_finite_observation, make_environment
from rewind.experience_collection import (
    _collect_root_variants,
    _jsonable_hash,
    _pair_completed_branches,
    _runtime_contract,
    _write_labels_for_entries,
    load_loss_label_config,
)
from rewind.state import FetchState


SCHEMA_ID = "rewind-assigned-validation-calibration-v1"
MANIFEST_NAME = "validation-calibration-manifest.json"
AUDIT_NAME = "validation-calibration-audit.json"
DEFAULT_ROOT = Path(__file__).resolve().parents[3]
SOURCE_PATHS = (
    "src/rewind/study/assigned_collection.py",
    "src/rewind/experience_collection.py",
    "src/rewind/episode_store.py",
    "src/rewind/environment.py",
    "src/rewind/controller.py",
    "src/rewind/baseline.py",
    "src/rewind/recovery.py",
    "src/rewind/simulator.py",
    "src/rewind/state.py",
    "configs/default.toml",
    "configs/controller.toml",
    "configs/failure_labels.toml",
)


class AssignedCollectionError(RuntimeError):
    """Raised when assigned collection provenance or split boundaries are invalid."""


def _seal(document: Mapping[str, Any]) -> dict[str, Any]:
    sealed = dict(document)
    sealed.pop("checksum_sha256", None)
    sealed["checksum_sha256"] = hashlib.sha256(canonical_json(sealed)).hexdigest()
    return sealed


def _verify_seal(document: Mapping[str, Any]) -> bool:
    checksum = document.get("checksum_sha256")
    if not isinstance(checksum, str):
        return False
    unsigned = dict(document)
    unsigned.pop("checksum_sha256", None)
    return hashlib.sha256(canonical_json(unsigned)).hexdigest() == checksum


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AssignedCollectionError(f"Cannot read {path}: {error}") from error
    if not isinstance(value, dict):
        raise AssignedCollectionError(f"Expected a JSON object in {path}.")
    return value


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    sealed = _seal(manifest)
    manifest.clear()
    manifest.update(sealed)
    _write_json_atomic(path, manifest)


def _assigned_root_groups(split_manifest: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    if not verify_split_manifest(split_manifest):
        raise AssignedCollectionError("Existing split manifest checksum/schema is invalid.")
    roots = split_manifest.get("roots")
    calibration_ids = split_manifest.get("calibration_root_ids")
    if not isinstance(roots, list) or not isinstance(calibration_ids, list):
        raise AssignedCollectionError("Existing split manifest lacks roots or calibration_root_ids.")

    by_id: dict[str, dict[str, Any]] = {}
    validation_ids: set[str] = set()
    for row in roots:
        if not isinstance(row, dict):
            raise AssignedCollectionError("Existing split manifest contains a malformed root row.")
        root_id = row.get("root_scene_id")
        split = row.get("split")
        if not isinstance(root_id, str) or not root_id or root_id in by_id:
            raise AssignedCollectionError("Existing split manifest contains a missing or duplicate root ID.")
        if split not in {"train", "validation", "test"}:
            raise AssignedCollectionError(f"Unsupported outer split for {root_id}.")
        by_id[root_id] = dict(row)
        if split == "validation":
            validation_ids.add(root_id)

    if any(not isinstance(root_id, str) for root_id in calibration_ids) or len(calibration_ids) != len(set(calibration_ids)):
        raise AssignedCollectionError("Calibration root IDs are malformed or duplicated.")
    calibration = set(calibration_ids)
    if not calibration or not calibration.issubset(validation_ids):
        raise AssignedCollectionError("Calibration roots must be a non-empty subset of assigned validation roots.")

    validation_rows = [by_id[row["root_scene_id"]] for row in roots if row["split"] == "validation"]
    groups = {
        "validation": [row for row in validation_rows if row["root_scene_id"] not in calibration],
        "calibration": [row for row in validation_rows if row["root_scene_id"] in calibration],
    }
    if not groups["validation"] or not groups["calibration"]:
        raise AssignedCollectionError("The existing split must assign at least one root to both validation and calibration.")
    left = {row["root_scene_id"] for row in groups["validation"]}
    right = {row["root_scene_id"] for row in groups["calibration"]}
    if left & right or left | right != validation_ids:
        raise AssignedCollectionError("Validation and calibration root groups are not a disjoint partition.")
    return groups


def _source_hashes(project_root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for relative in SOURCE_PATHS:
        path = project_root / relative
        if not path.is_file():
            raise AssignedCollectionError(f"Required collection provenance input is missing: {relative}.")
        hashes[relative] = _sha256_file(path)
    return hashes


def _dataset_bytes(dataset: Path) -> int:
    return sum(path.stat().st_size for path in dataset.rglob("*") if path.is_file())


def estimate_assigned_collection(dataset_directory: Path, project_root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    root = Path(project_root).resolve()
    dataset = Path(dataset_directory)
    if not dataset.is_absolute():
        dataset = root / dataset
    dataset = dataset.resolve()
    if root not in dataset.parents:
        raise AssignedCollectionError("Dataset path must remain beneath the repository root.")
    split = _read_json(dataset / "splits.json")
    groups = _assigned_root_groups(split)
    summary = _read_json(dataset / "collection_summary.json")
    seconds_per_root = float(summary["mean_seconds_per_clean_root"])
    bytes_per_root = float(summary["mean_bytes_per_clean_root"])
    if seconds_per_root <= 0 or bytes_per_root <= 0:
        raise AssignedCollectionError("Existing collection summary has invalid per-root measurements.")
    assigned_count = sum(len(rows) for rows in groups.values())
    return {
        "schema_id": "rewind-assigned-collection-estimate-v1",
        "dataset": str(dataset.relative_to(root)),
        "split_manifest_sha256": split["checksum_sha256"],
        "root_counts": {group: len(rows) for group, rows in groups.items()},
        "total_assigned_validation_calibration_roots": assigned_count,
        "basis": "existing Phase 04 collection_summary.json mean seconds/bytes per clean training root",
        "historical_mean_seconds_per_root": seconds_per_root,
        "historical_mean_bytes_per_root": bytes_per_root,
        "two_root_smoke_estimated_seconds": 2.0 * seconds_per_root,
        "two_root_smoke_estimated_bytes": int(round(2.0 * bytes_per_root)),
        "all_assigned_estimated_seconds": assigned_count * seconds_per_root,
        "all_assigned_estimated_bytes": int(round(assigned_count * bytes_per_root)),
        "test_roots_included": False,
    }


def _new_manifest(
    *,
    dataset: Path,
    split_manifest: Mapping[str, Any],
    groups: Mapping[str, Sequence[Mapping[str, Any]]],
    profile: str,
    source_hashes: Mapping[str, str],
    store_metadata_sha256: str,
) -> dict[str, Any]:
    return _seal(
        {
            "schema_id": SCHEMA_ID,
            "collection_id": uuid.uuid4().hex,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "profile": profile,
            "roots_per_group_limit": 1 if profile == "smoke" else None,
            "dataset_directory_name": dataset.name,
            "split_manifest_sha256": split_manifest["checksum_sha256"],
            "store_metadata_sha256": store_metadata_sha256,
            "source_sha256": dict(source_hashes),
            "root_groups": {
                group: [str(row["root_scene_id"]) for row in rows] for group, rows in groups.items()
            },
            "selected_root_ids": {group: [] for group in groups},
            "screening": [],
            "root_status": {},
            "root_results": {},
            "collection_status": "RUNNING",
            "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex,
            "final_test_roots_opened": False,
            "test_root_resets": 0,
            "evaluation_seed_ids_loaded": False,
        }
    )


def _validate_resume_manifest(
    manifest: Mapping[str, Any],
    *,
    split_manifest: Mapping[str, Any],
    groups: Mapping[str, Sequence[Mapping[str, Any]]],
    profile: str,
    source_hashes: Mapping[str, str],
    store_metadata_sha256: str,
    dataset_name: str,
) -> None:
    expected_groups = {
        group: [str(row["root_scene_id"]) for row in rows] for group, rows in groups.items()
    }
    if not _verify_seal(manifest) or manifest.get("schema_id") != SCHEMA_ID:
        raise AssignedCollectionError("Resume refused: assigned collection manifest checksum/schema is invalid.")
    stored_profile = manifest.get("profile")
    profile_promotion = stored_profile == "smoke" and profile == "full"
    stored_sources = manifest.get("source_sha256")
    expected_sources = dict(source_hashes)
    implementation_path = SOURCE_PATHS[0]
    source_matches = stored_sources == expected_sources
    same_profile_implementation_update = (
        stored_profile == profile
        and isinstance(stored_sources, dict)
        and isinstance(stored_sources.get(implementation_path), str)
        and {
            key: value for key, value in stored_sources.items() if key != implementation_path
        }
        == {key: value for key, value in expected_sources.items() if key != implementation_path}
    )
    migration_matches = (
        profile_promotion
        and isinstance(stored_sources, dict)
        and isinstance(stored_sources.get(implementation_path), str)
        and {
            key: value for key, value in stored_sources.items() if key != implementation_path
        }
        == {key: value for key, value in expected_sources.items() if key != implementation_path}
    )
    if (
        manifest.get("split_manifest_sha256") != split_manifest.get("checksum_sha256")
        or manifest.get("root_groups") != expected_groups
        or (stored_profile != profile and not profile_promotion)
        or manifest.get("roots_per_group_limit") != (1 if stored_profile == "smoke" else None)
        or not (source_matches or migration_matches or same_profile_implementation_update)
        or manifest.get("store_metadata_sha256") != store_metadata_sha256
        or manifest.get("dataset_directory_name") != dataset_name
        or manifest.get("final_test_roots_opened") is not False
        or manifest.get("test_root_resets") != 0
    ):
        raise AssignedCollectionError("Resume refused: split, profile, store metadata, or source provenance changed.")
    selected = manifest.get("selected_root_ids")
    if not isinstance(selected, dict) or set(selected) != set(groups):
        raise AssignedCollectionError("Resume refused: selected-root groups are incomplete.")
    owners: dict[str, str] = {}
    for group, root_ids in selected.items():
        if not isinstance(root_ids, list) or not set(root_ids).issubset(set(expected_groups[group])):
            raise AssignedCollectionError(f"Resume refused: selected roots escaped the {group} assignment.")
        for root_id in root_ids:
            if root_id in owners:
                raise AssignedCollectionError(f"Resume refused: root {root_id} appears in two groups.")
            owners[root_id] = group


def _runtime_matches_store(
    metadata: Mapping[str, Any],
    environment_config: Any,
    controller_config: Any,
    runtime: Mapping[str, Any],
    label_config: Any,
) -> None:
    if (
        metadata.get("schema_id") != STORE_SCHEMA_ID
        or metadata.get("official_evaluation_seed_ids_loaded") is not False
        or metadata.get("task_id") != environment_config.id
        or int(metadata.get("max_episode_steps", -1)) != environment_config.max_episode_steps
        or metadata.get("controller_config_hash") != _jsonable_hash(controller_config.to_dict())
        or metadata.get("loss_label_config") != label_config.to_dict()
        or metadata.get("action_bounds") != runtime.get("action_bounds")
        or abs(float(metadata.get("control_period_s", -1.0)) - float(runtime["control_period_s"])) > 1e-12
    ):
        raise AssignedCollectionError("Existing store runtime/controller/label contract differs from current collection inputs.")


def _screen_root(environment: Any, root: Mapping[str, Any], control_period_s: float, lift_threshold_m: float) -> tuple[bool, float]:
    observation, _ = environment.reset(seed=int(root["seed"]))
    assert_finite_observation(observation)
    state = FetchState.from_observation(observation, control_period_s)
    lift = float(state.desired_goal[2] - state.object_position[2])
    return lift >= lift_threshold_m, lift


def _collect_one_root(
    *,
    store: EpisodeStore,
    manifest: dict[str, Any],
    root_row: Mapping[str, Any],
    group: str,
    environment_config: Any,
    controller_config: Any,
    runtime: Mapping[str, Any],
    label_config: Any,
    manifest_path: Path,
) -> int:
    root_id = str(root_row["root_scene_id"])
    manifest["root_status"][root_id] = "collecting"
    _write_manifest(manifest_path, manifest)
    completed_attempts = {
        row.get("attempt_id")
        for row in read_jsonl(store.directory / "attempts.jsonl")
        if row.get("status") == "completed"
    }
    completed, failures = _collect_root_variants(
        store,
        environment_config,
        controller_config,
        runtime,
        {**dict(root_row), "study_group": group},
        str(manifest["run_id"]),
        completed_attempts,
        label_config,
    )
    manifest["root_status"][root_id] = "complete" if failures == 0 else "technical_failure"
    manifest["root_results"][root_id] = {
        "group": group,
        "completed_branch_records": int(completed),
        "technical_failures_this_attempt": int(failures),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_manifest(manifest_path, manifest)
    return failures


def collect_assigned_roots(
    *,
    dataset_directory: Path,
    profile: str = "smoke",
    resume: bool = False,
    project_root: Path = DEFAULT_ROOT,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    if profile not in {"smoke", "full"}:
        raise AssignedCollectionError("Profile must be smoke or full.")
    dataset = Path(dataset_directory)
    if not dataset.is_absolute():
        dataset = root / dataset
    dataset = dataset.resolve()
    if root not in dataset.parents or not dataset.is_dir():
        raise AssignedCollectionError("Collection requires an existing episode store beneath the repository root.")

    metadata = _read_json(dataset / "store.json")
    split_manifest = _read_json(dataset / "splits.json")
    groups = _assigned_root_groups(split_manifest)
    source_hashes = _source_hashes(root)
    metadata_sha256 = _sha256_file(dataset / "store.json")
    manifest_path = dataset / MANIFEST_NAME
    if manifest_path.exists():
        if not resume:
            raise AssignedCollectionError("Assigned collection already exists; pass --resume to validate and continue it.")
        manifest = _read_json(manifest_path)
        _validate_resume_manifest(
            manifest,
            split_manifest=split_manifest,
            groups=groups,
            profile=profile,
            source_hashes=source_hashes,
            store_metadata_sha256=metadata_sha256,
            dataset_name=dataset.name,
        )
    else:
        existing_rows = read_jsonl(dataset / "manifest.jsonl")
        if any(row.get("split") != "train" for row in existing_rows):
            raise AssignedCollectionError(
                "Existing non-training episode rows have no assigned-collection manifest; refusing to adopt them."
            )
        manifest = _new_manifest(
            dataset=dataset,
            split_manifest=split_manifest,
            groups=groups,
            profile=profile,
            source_hashes=source_hashes,
            store_metadata_sha256=metadata_sha256,
        )
        _write_manifest(manifest_path, manifest)

    environment_config = load_config(root / "configs" / "default.toml")
    controller_config = load_controller_config(root / "configs" / "controller.toml")
    label_config = load_loss_label_config(root / "configs" / "failure_labels.toml")
    runtime = _runtime_contract(environment_config)
    _runtime_matches_store(metadata, environment_config, controller_config, runtime, label_config)
    existing_rows = read_jsonl(dataset / "manifest.jsonl")
    if any(row.get("split") == "test" for row in existing_rows):
        raise AssignedCollectionError("Existing store already contains a test episode; no collection was started.")
    selection = _read_json(dataset / "selection.json")
    selected_training = selection.get("selected_training_roots")
    if not isinstance(selected_training, list) or any(
        not isinstance(row, dict)
        or row.get("split") != "train"
        or row.get("root_scene_id") not in {
            item["root_scene_id"] for item in split_manifest["roots"] if item["split"] == "train"
        }
        for row in selected_training
    ):
        raise AssignedCollectionError("Training selection does not match the existing frozen split.")
    profile_changed = manifest["profile"] != profile
    implementation_changed = manifest["source_sha256"].get(SOURCE_PATHS[0]) != source_hashes[SOURCE_PATHS[0]]
    if profile_changed or implementation_changed:
        previous_hash = manifest["source_sha256"][SOURCE_PATHS[0]]
        current_hash = source_hashes[SOURCE_PATHS[0]]
        manifest.setdefault("implementation_migrations", []).append(
            {
                "from_profile": manifest["profile"],
                "to_profile": profile,
                "old_collector_sha256": previous_hash,
                "new_collector_sha256": current_hash,
                "reason": "continuation under unchanged split, store metadata, dependencies, and episode schema",
                "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        manifest["profile"] = profile
        manifest["roots_per_group_limit"] = 1 if profile == "smoke" else None
        manifest["source_sha256"] = dict(source_hashes)
        manifest["collection_status"] = "RUNNING"
        manifest.pop("last_error", None)
        _write_manifest(manifest_path, manifest)
    store = EpisodeStore(dataset, metadata, split_manifest, resume=True)

    assigned_by_id = {str(row["root_scene_id"]): row for rows in groups.values() for row in rows}
    selected_all = {root_id for ids in manifest["selected_root_ids"].values() for root_id in ids}
    existing_validation_ids = {
        str(row.get("root_scene_id")) for row in existing_rows if row.get("split") == "validation"
    }
    if existing_validation_ids - selected_all:
        raise AssignedCollectionError("Validation rows exist outside the checksummed selected root groups.")
    if any(root_id not in assigned_by_id for root_id in selected_all):
        raise AssignedCollectionError("Selected roots no longer match their assigned validation/calibration split.")

    started = time.perf_counter()
    cpu_started = time.process_time()
    bytes_before = _dataset_bytes(dataset)
    technical_failures_this_run = 0
    screening = {row["root_scene_id"]: row for row in manifest["screening"]}
    needs_reconciliation = False
    environment = make_environment(environment_config)
    try:
        for group in ("validation", "calibration"):
            candidates = groups[group]
            selected = manifest["selected_root_ids"][group]
            target = 1 if profile == "smoke" else len(candidates)
            for root_id in list(selected):
                if manifest["root_status"].get(root_id) != "complete":
                    needs_reconciliation = True
                    root_row = assigned_by_id[root_id]
                    prior_screen = screening.get(root_id, {})
                    if prior_screen.get("status") != "eligible":
                        raise AssignedCollectionError(f"Selected root {root_id} lacks a successful public pre-action screen.")
                    technical_failures_this_run += _collect_one_root(
                        store=store,
                        manifest=manifest,
                        root_row={**root_row, "initial_goal_lift_m": prior_screen["initial_goal_lift_m"]},
                        group=group,
                        environment_config=environment_config,
                        controller_config=controller_config,
                        runtime=runtime,
                        label_config=label_config,
                        manifest_path=manifest_path,
                    )
            for candidate in candidates:
                if len(selected) >= target:
                    break
                root_id = str(candidate["root_scene_id"])
                if root_id in selected:
                    continue
                prior_screen = screening.get(root_id)
                if prior_screen is None or prior_screen.get("status") == "technical_failure":
                    attempts = int((prior_screen or {}).get("screen_attempts", 0)) + 1
                    try:
                        eligible, initial_lift = _screen_root(
                            environment,
                            candidate,
                            runtime["control_period_s"],
                            controller_config.minimum_airborne_goal_lift_m,
                        )
                        prior_screen = {
                            "root_scene_id": root_id,
                            "seed": int(candidate["seed"]),
                            "group": group,
                            "status": "eligible" if eligible else "rejected",
                            "reason": None if eligible else "goal_below_airborne_threshold",
                            "initial_goal_lift_m": initial_lift,
                            "screen_attempts": attempts,
                            "selection_rule": "public pre-action airborne-goal filter; same rule for both groups",
                        }
                    except Exception as error:
                        prior_screen = {
                            "root_scene_id": root_id,
                            "seed": int(candidate["seed"]),
                            "group": group,
                            "status": "technical_failure",
                            "error_type": type(error).__name__,
                            "error": str(error),
                            "screen_attempts": attempts,
                        }
                    screening[root_id] = prior_screen
                    manifest["screening"] = list(screening.values())
                    _write_manifest(manifest_path, manifest)
                if prior_screen.get("status") != "eligible":
                    continue
                selected.append(root_id)
                selected.sort()
                needs_reconciliation = True
                manifest["root_status"][root_id] = "pending"
                _write_manifest(manifest_path, manifest)
                technical_failures_this_run += _collect_one_root(
                    store=store,
                    manifest=manifest,
                    root_row={**candidate, "initial_goal_lift_m": prior_screen["initial_goal_lift_m"]},
                    group=group,
                    environment_config=environment_config,
                    controller_config=controller_config,
                    runtime=runtime,
                    label_config=label_config,
                    manifest_path=manifest_path,
                )
        if needs_reconciliation:
            _write_labels_for_entries(store, label_config)
            _pair_completed_branches(store)
        manifest["collection_status"] = "COMPLETE"
        manifest["collection_wall_seconds"] = float(manifest.get("collection_wall_seconds", 0.0)) + (
            time.perf_counter() - started
        )
        manifest["collection_cpu_seconds"] = float(manifest.get("collection_cpu_seconds", 0.0)) + (
            time.process_time() - cpu_started
        )
        manifest["dataset_bytes_after_collection"] = _dataset_bytes(dataset)
        manifest["dataset_bytes_added_this_run"] = manifest["dataset_bytes_after_collection"] - bytes_before
        _write_manifest(manifest_path, manifest)
    except Exception as error:
        manifest["collection_status"] = "FAILED"
        manifest["last_error"] = f"{type(error).__name__}: {error}"
        _write_manifest(manifest_path, manifest)
        raise
    finally:
        environment.close()

    return audit_assigned_collection(dataset, project_root=root, technical_failures_this_run=technical_failures_this_run)


def audit_assigned_collection(
    dataset_directory: Path,
    *,
    project_root: Path = DEFAULT_ROOT,
    technical_failures_this_run: int = 0,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    dataset = Path(dataset_directory)
    if not dataset.is_absolute():
        dataset = root / dataset
    dataset = dataset.resolve()
    if root not in dataset.parents:
        raise AssignedCollectionError("Audit dataset must remain beneath the repository root.")
    manifest = _read_json(dataset / MANIFEST_NAME)
    split_manifest = _read_json(dataset / "splits.json")
    groups = _assigned_root_groups(split_manifest)
    _validate_resume_manifest(
        manifest,
        split_manifest=split_manifest,
        groups=groups,
        profile=str(manifest.get("profile")),
        source_hashes=_source_hashes(root),
        store_metadata_sha256=_sha256_file(dataset / "store.json"),
        dataset_name=dataset.name,
    )
    entries = read_jsonl(dataset / "manifest.jsonl")
    test_episode_count = sum(row.get("split") == "test" for row in entries)
    if test_episode_count:
        raise AssignedCollectionError("Test-split episode record exists; audit stopped before reading any test payload.")
    labels = read_jsonl(dataset / "labels.jsonl")
    pairs = read_jsonl(dataset / "pairs.jsonl")
    selected = manifest["selected_root_ids"]
    expected_owner = {root_id: group for group, root_ids in selected.items() for root_id in root_ids}
    selected_validation_entries = [row for row in entries if row.get("split") == "validation"]
    orphan_entries = [row for row in selected_validation_entries if row.get("root_scene_id") not in expected_owner]
    wrong_split_entries = [row for row in entries if row.get("root_scene_id") in expected_owner and row.get("split") != "validation"]
    missing_clean_roots = [
        root_id for root_id in expected_owner
        if not any(row.get("root_scene_id") == root_id and row.get("branch_role") == "clean" for row in entries)
    ]
    group_sets = {group: set(root_ids) for group, root_ids in manifest["root_groups"].items()}
    disjoint = group_sets["validation"].isdisjoint(group_sets["calibration"])
    outer_validation_only = all(row.get("split") == "validation" for group_rows in groups.values() for row in group_rows)
    selected_within_assignment = all(set(selected[group]).issubset(group_sets[group]) for group in groups)
    store_audit = audit_episode_store(dataset, require_both_classes=False)
    complete = all(manifest["root_status"].get(root_id) == "complete" for root_id in expected_owner)
    checks = {
        "split_manifest_checksum": verify_split_manifest(split_manifest),
        "collection_manifest_checksum": _verify_seal(manifest),
        "root_groups_disjoint": disjoint,
        "assigned_roots_are_validation_only": outer_validation_only,
        "selected_roots_within_assignment": selected_within_assignment,
        "zero_test_episodes": test_episode_count == 0,
        "no_unselected_validation_episodes": not orphan_entries,
        "episode_split_matches_selected_root": not wrong_split_entries,
        "clean_episode_for_each_selected_root": not missing_clean_roots,
        "episode_store_integrity": bool(store_audit["gate_passed"]),
    }
    labels_by_group: dict[str, Counter[str]] = {group: Counter() for group in groups}
    for row in labels:
        owner = expected_owner.get(row.get("root_scene_id"))
        if owner is None or row.get("split") != "validation":
            continue
        if row.get("label_kind") == "loss_of_grasp_forecast":
            labels_by_group[owner]["positive" if row.get("target") is True else "negative"] += 1
        elif row.get("label_kind") == "loss_of_grasp_onset":
            labels_by_group[owner]["events"] += 1
    episodes_by_group = {
        group: sum(expected_owner.get(row.get("root_scene_id")) == group for row in entries)
        for group in groups
    }
    pairs_by_group = {
        group: sum(expected_owner.get(row.get("root_scene_id")) == group for row in pairs)
        for group in groups
    }
    status_counts = Counter(manifest["root_status"].values())
    screening_rows = manifest["screening"]
    screening_by_id = {row["root_scene_id"]: row for row in screening_rows}
    screening_counts: dict[str, Counter[str]] = {group: Counter() for group in groups}
    for row in screening_rows:
        group = row.get("group")
        if group in screening_counts:
            screening_counts[group][str(row.get("status"))] += 1
    screening_technical_failures = sum(
        row.get("status") == "technical_failure" for row in screening_rows
    )
    selected_ids = set(expected_owner)
    if manifest["profile"] == "smoke":
        profile_coverage = all(len(selected[group]) >= 1 for group in groups)
    else:
        all_assigned_ids = set().union(*(set(root_ids) for root_ids in manifest["root_groups"].values()))
        eligible_ids = {root_id for root_id, row in screening_by_id.items() if row.get("status") == "eligible"}
        profile_coverage = set(screening_by_id) == all_assigned_ids and eligible_ids == selected_ids
    checks["profile_root_coverage"] = profile_coverage
    checks["selected_roots_complete"] = complete
    checks["zero_screening_technical_failures"] = screening_technical_failures == 0
    gate_passed = all(checks.values()) and int(store_audit["technical_failure_count"]) == 0
    report = {
        "schema_id": "rewind-assigned-validation-calibration-audit-v1",
        "status": "PASS_COLLECTION_AUDIT" if gate_passed else "PARTIAL_OR_FAILED_AUDIT",
        "gate_passed": gate_passed,
        "profile": manifest["profile"],
        "dataset_directory": str(dataset),
        "split_manifest_sha256": split_manifest["checksum_sha256"],
        "collection_manifest_sha256": manifest["checksum_sha256"],
        "assigned_root_counts": {group: len(rows) for group, rows in groups.items()},
        "selected_root_counts": {group: len(selected[group]) for group in groups},
        "screening_counts_by_group": {group: dict(counts) for group, counts in screening_counts.items()},
        "root_status_counts": dict(status_counts),
        "episode_counts_by_group": episodes_by_group,
        "pair_counts_by_group": pairs_by_group,
        "label_counts_by_group": {group: dict(counts) for group, counts in labels_by_group.items()},
        "test_episode_count": test_episode_count,
        "technical_failure_count": int(store_audit["technical_failure_count"]) + screening_technical_failures,
        "screening_technical_failure_count": screening_technical_failures,
        "technical_failures_this_run": int(technical_failures_this_run),
        "collection_wall_seconds": float(manifest.get("collection_wall_seconds", 0.0)),
        "collection_cpu_seconds": float(manifest.get("collection_cpu_seconds", 0.0)),
        "dataset_bytes_added_this_run": int(manifest.get("dataset_bytes_added_this_run", 0)),
        "checks": checks,
        "episode_store_audit": store_audit,
        "final_test_roots_opened": False,
    }
    _write_json_atomic(dataset / AUDIT_NAME, report)
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect/audit assigned validation and calibration roots only.")
    commands = parser.add_subparsers(dest="command", required=True)
    estimate = commands.add_parser("estimate", help="estimate CPU time and disk from the existing train pilot")
    estimate.add_argument("--dataset", type=Path, required=True)
    collect = commands.add_parser("collect", help="append validation/calibration roots to an existing store")
    collect.add_argument("--dataset", type=Path, required=True)
    collect.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    collect.add_argument("--resume", action="store_true")
    audit = commands.add_parser("audit", help="audit split groups, store payloads, labels, and test exclusion")
    audit.add_argument("--dataset", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "estimate":
            result = estimate_assigned_collection(args.dataset)
        elif args.command == "collect":
            result = collect_assigned_roots(dataset_directory=args.dataset, profile=args.profile, resume=args.resume)
        else:
            result = audit_assigned_collection(args.dataset)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0 if args.command == "estimate" or result.get("gate_passed") else 2
    except Exception as error:
        print(f"Assigned validation/calibration collection: FAIL ({type(error).__name__}: {error})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())