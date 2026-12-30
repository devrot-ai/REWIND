from __future__ import annotations

import json
from pathlib import Path

import pytest

from rewind.episode_store import STORE_SCHEMA_ID, _seal_split_manifest, _sha256_file, build_split_manifest
from rewind.study import assigned_collection
from rewind.study.assigned_collection import (
    AssignedCollectionError,
    SOURCE_PATHS,
    _assigned_root_groups,
    _new_manifest,
    _seal,
    _validate_resume_manifest,
)


def _split_manifest() -> dict:
    return build_split_manifest(seed_start=2000, pool_size=160, heldout_count=4)


def test_assigned_groups_are_disjoint_and_exclude_every_test_root() -> None:
    split = _split_manifest()
    groups = _assigned_root_groups(split)
    validation = {row["root_scene_id"] for row in groups["validation"]}
    calibration = {row["root_scene_id"] for row in groups["calibration"]}
    test = {row["root_scene_id"] for row in split["roots"] if row["split"] == "test"}
    test.update(row["root_scene_id"] for row in split["heldout_disturbance_roots"])

    assert validation
    assert calibration
    assert validation.isdisjoint(calibration)
    assert validation.isdisjoint(test)
    assert calibration.isdisjoint(test)
    assert validation | calibration == {
        row["root_scene_id"] for row in split["roots"] if row["split"] == "validation"
    }


def test_assigned_groups_reject_tampered_or_nonvalidation_calibration_roots() -> None:
    split = _split_manifest()
    tampered = {**split, "calibration_root_ids": split["calibration_root_ids"][:-1]}
    with pytest.raises(AssignedCollectionError, match="checksum"):
        _assigned_root_groups(tampered)

    train_id = next(row["root_scene_id"] for row in split["roots"] if row["split"] == "train")
    wrong_assignment = {**split, "calibration_root_ids": [*split["calibration_root_ids"], train_id]}
    wrong_assignment = _seal_split_manifest(wrong_assignment)
    with pytest.raises(AssignedCollectionError, match="subset"):
        _assigned_root_groups(wrong_assignment)


def test_assigned_collection_manifest_resume_binds_split_profile_and_sources(tmp_path: Path) -> None:
    split = _split_manifest()
    groups = _assigned_root_groups(split)
    manifest = _new_manifest(
        dataset=tmp_path / "dataset",
        split_manifest=split,
        groups=groups,
        profile="smoke",
        source_hashes={"module": "abc"},
        store_metadata_sha256="def",
    )
    _validate_resume_manifest(
        manifest,
        split_manifest=split,
        groups=groups,
        profile="smoke",
        source_hashes={"module": "abc"},
        store_metadata_sha256="def",
        dataset_name="dataset",
    )

    with pytest.raises(AssignedCollectionError, match="provenance"):
        _validate_resume_manifest(
            manifest,
            split_manifest=split,
            groups=groups,
            profile="smoke",
            source_hashes={"module": "changed"},
            store_metadata_sha256="def",
            dataset_name="dataset",
        )


def test_assigned_collection_manifest_rejects_root_from_another_group_even_with_fresh_checksum(tmp_path: Path) -> None:
    split = _split_manifest()
    groups = _assigned_root_groups(split)
    manifest = _new_manifest(
        dataset=tmp_path / "dataset",
        split_manifest=split,
        groups=groups,
        profile="smoke",
        source_hashes={},
        store_metadata_sha256="def",
    )
    validation_id = groups["validation"][0]["root_scene_id"]
    manifest["selected_root_ids"]["validation"] = [validation_id]
    manifest["selected_root_ids"]["calibration"] = [validation_id]
    manifest = _seal(manifest)
    with pytest.raises(AssignedCollectionError, match="escaped the calibration assignment"):
        _validate_resume_manifest(
            manifest,
            split_manifest=split,
            groups=groups,
            profile="smoke",
            source_hashes={},
            store_metadata_sha256="def",
            dataset_name="dataset",
        )


def test_smoke_manifest_can_promote_to_full_only_with_unchanged_dependencies(tmp_path: Path) -> None:
    split = _split_manifest()
    groups = _assigned_root_groups(split)
    implementation = SOURCE_PATHS[0]
    old_sources = {implementation: "old-collector", "dependency": "same"}
    manifest = _new_manifest(
        dataset=tmp_path / "dataset",
        split_manifest=split,
        groups=groups,
        profile="smoke",
        source_hashes=old_sources,
        store_metadata_sha256="store",
    )
    _validate_resume_manifest(
        manifest,
        split_manifest=split,
        groups=groups,
        profile="full",
        source_hashes={implementation: "new-collector", "dependency": "same"},
        store_metadata_sha256="store",
        dataset_name="dataset",
    )

    with pytest.raises(AssignedCollectionError, match="provenance"):
        _validate_resume_manifest(
            manifest,
            split_manifest=split,
            groups=groups,
            profile="full",
            source_hashes={implementation: "new-collector", "dependency": "changed"},
            store_metadata_sha256="store",
            dataset_name="dataset",
        )


def test_full_resume_accepts_collector_only_migration_but_rejects_dependency_changes(tmp_path: Path) -> None:
    split = _split_manifest()
    groups = _assigned_root_groups(split)
    implementation = SOURCE_PATHS[0]
    manifest = _new_manifest(
        dataset=tmp_path / "dataset",
        split_manifest=split,
        groups=groups,
        profile="full",
        source_hashes={implementation: "old-collector", "dependency": "same"},
        store_metadata_sha256="store",
    )
    _validate_resume_manifest(
        manifest,
        split_manifest=split,
        groups=groups,
        profile="full",
        source_hashes={implementation: "new-collector", "dependency": "same"},
        store_metadata_sha256="store",
        dataset_name="dataset",
    )
    with pytest.raises(AssignedCollectionError, match="provenance"):
        _validate_resume_manifest(
            manifest,
            split_manifest=split,
            groups=groups,
            profile="full",
            source_hashes={implementation: "new-collector", "dependency": "changed"},
            store_metadata_sha256="store",
            dataset_name="dataset",
        )


def test_audit_refuses_test_episode_before_opening_store_payloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    split = _split_manifest()
    groups = _assigned_root_groups(split)
    (dataset / "splits.json").write_text(json.dumps(split), encoding="utf-8")
    store_path = dataset / "store.json"
    store_path.write_text(json.dumps({"schema_id": STORE_SCHEMA_ID}), encoding="utf-8")
    test_root = next(row["root_scene_id"] for row in split["roots"] if row["split"] == "test")
    (dataset / "manifest.jsonl").write_text(
        json.dumps({"trajectory_id": "test-row", "root_scene_id": test_root, "split": "test"}) + "\n",
        encoding="utf-8",
    )
    manifest = _new_manifest(
        dataset=dataset,
        split_manifest=split,
        groups=groups,
        profile="smoke",
        source_hashes={},
        store_metadata_sha256=_sha256_file(store_path),
    )
    (dataset / assigned_collection.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(assigned_collection, "_source_hashes", lambda _root: {})
    monkeypatch.setattr(
        assigned_collection,
        "audit_episode_store",
        lambda *_args, **_kwargs: pytest.fail("test payload audit must not run"),
    )

    with pytest.raises(AssignedCollectionError, match="Test-split episode"):
        assigned_collection.audit_assigned_collection(dataset, project_root=tmp_path)