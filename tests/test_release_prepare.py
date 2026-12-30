from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from rewind.study.release_prepare import (
    ReleasePreparationError,
    _checkpoint_records,
    package_review_assets,
    package_replay_sample,
    regenerate_failure_gallery,
)


def _write_minimal_bundle(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = path.parent / "episodes" / "pair.npz"
    arrays.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(arrays, observations=np.zeros((2, 31)), requested_actions=np.zeros((1, 4)))
    digest = hashlib.sha256(arrays.read_bytes()).hexdigest()
    branch = {"trajectory_id": "pair", "arrays_file": "episodes/pair.npz", "arrays_sha256": digest}
    path.write_text(json.dumps({
        "schema_id": "rewind-interactive-replay-v1",
        "control_period_s": 0.04,
        "cases": [{"case_id": "rescue", "branches": {"baseline": branch, "recovery": branch}}],
    }), encoding="utf-8")


def test_replay_sample_package_preserves_validated_bundle_and_arrays(tmp_path: Path) -> None:
    source = tmp_path / "source" / "replay-demo.json"
    _write_minimal_bundle(source)

    result = package_replay_sample(project_root=tmp_path, source_bundle=source, output_path=Path("examples/sample.zip"))

    assert result["case_count"] == 1
    assert result["array_count"] == 1
    with zipfile.ZipFile(tmp_path / "examples" / "sample.zip") as archive:
        assert set(archive.namelist()) == {"replay-demo.json", "episodes/pair.npz"}


def test_checkpoint_report_deduplicates_same_hash_and_rejects_conflict() -> None:
    report = {"replicates": [
        {"checkpoint_path": "one/model.pt", "checkpoint_sha256": "a" * 64},
        {"checkpoint_path": "two/model.pt", "checkpoint_sha256": "a" * 64},
    ]}
    assert _checkpoint_records(report) == {"model.pt": "a" * 64}

    report["replicates"][1]["checkpoint_sha256"] = "b" * 64
    with pytest.raises(ReleasePreparationError, match="conflicting hashes"):
        _checkpoint_records(report)


def test_failure_gallery_uses_saved_raw_rows_without_simulation(tmp_path: Path) -> None:
    run = tmp_path / "raw-run"
    run.mkdir()
    with (run / "benchmark-episodes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["condition", "policy", "status", "study_success", "scenario_id", "seed"])
        writer.writeheader()
        writer.writerow({"condition": "familiar_disturbed", "policy": "A", "status": "completed", "study_success": "False", "scenario_id": "case-1", "seed": 7})
    with (run / "benchmark-traces.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["scenario_id", "policy", "time_seconds", "cube_z_m"])
        writer.writeheader()
        for policy, height in (("A", 0.4), ("B", 0.5), ("D", 0.3)):
            writer.writerow({"scenario_id": "case-1", "policy": policy, "time_seconds": 0.04, "cube_z_m": height})

    result = regenerate_failure_gallery(project_root=tmp_path, benchmark_run=run)

    gallery = tmp_path / "docs" / "assets" / "failure-gallery-phase09-v1.svg"
    assert result["selected_scenario_id"] == "case-1"
    assert gallery.is_file()
    assert "Observed cube height" in gallery.read_text(encoding="utf-8")


def test_review_asset_package_contains_only_hash_verified_checkpoint_files(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "store.json").write_text("{}\n", encoding="utf-8")
    model_run = tmp_path / "models"
    model_run.mkdir()
    checkpoint = model_run / "selected.pt"
    checkpoint.write_bytes(b"checkpoint")
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (model_run / "model-replicates-report.json").write_text(json.dumps({
        "dynamics": {"selected": {"checkpoint_path": checkpoint.name, "checkpoint_sha256": checkpoint_hash}},
    }), encoding="utf-8")

    result = package_review_assets(
        project_root=tmp_path,
        dataset_directory=dataset,
        model_run_directory=model_run,
        output_directory=Path("artifacts/releases/review"),
    )

    assert result["status"] == "PREPARED_FOR_USER_REVIEW_NOT_UPLOADED"
    assert len(result["assets"]) == 3
    assert (tmp_path / "artifacts/releases/review" / "SHA256SUMS.txt").is_file()
    with zipfile.ZipFile(tmp_path / "artifacts/releases/review" / "rewind-phase04-pilot-final-20261226.zip") as archive:
        assert archive.read("phase04-pilot-final-20261226/store.json").replace(b"\r\n", b"\n") == b"{}\n"