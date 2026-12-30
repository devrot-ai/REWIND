from __future__ import annotations

from pathlib import Path

import pytest

from rewind.episode_store import build_split_manifest
from rewind.study.assigned_collection import _assigned_root_groups, _new_manifest, _seal
from rewind.study.model_replicates import (
    ModelReplicatesError,
    _resolve_root_groups,
    _select_dynamics_replicate,
    _select_risk_replicate,
    _summary,
    _training_batch_inputs,
)


def _assigned_fixture() -> tuple[dict, dict, list[dict]]:
    split = build_split_manifest(seed_start=2000, pool_size=100, heldout_count=4)
    split_groups = _assigned_root_groups(split)
    assigned = _new_manifest(
        dataset=Path("fixture"),
        split_manifest=split,
        groups=split_groups,
        profile="full",
        source_hashes={},
        store_metadata_sha256="store-hash",
    )
    assigned["selected_root_ids"] = {
        "validation": [row["root_scene_id"] for row in split_groups["validation"][:2]],
        "calibration": [row["root_scene_id"] for row in split_groups["calibration"][:2]],
    }
    assigned["collection_status"] = "COMPLETE"
    assigned = _seal(assigned)
    train_root = next(row["root_scene_id"] for row in split["roots"] if row["split"] == "train")
    entries = [
        {"root_scene_id": train_root, "split": "train"},
        *({"root_scene_id": root_id, "split": "validation"} for root_id in assigned["selected_root_ids"]["validation"]),
        *({"root_scene_id": root_id, "split": "validation"} for root_id in assigned["selected_root_ids"]["calibration"]),
    ]
    return split, assigned, entries


def test_model_root_groups_are_disjoint_and_follow_frozen_assignments() -> None:
    split, assigned, entries = _assigned_fixture()

    groups = _resolve_root_groups(split, assigned, entries)

    assert len(groups["training"]) == 1
    assert len(groups["validation"]) == 2
    assert len(groups["calibration"]) == 2
    assert not (set(groups["training"]) & set(groups["validation"]))
    assert not (set(groups["training"]) & set(groups["calibration"]))
    assert not (set(groups["calibration"]) & set(groups["validation"]))


def test_model_root_groups_reject_test_episode_metadata_before_payload_load() -> None:
    split, assigned, entries = _assigned_fixture()
    test_root = next(row["root_scene_id"] for row in split["roots"] if row["split"] == "test")

    with pytest.raises(ModelReplicatesError, match="Test-split episode metadata"):
        _resolve_root_groups(split, assigned, [*entries, {"root_scene_id": test_root, "split": "test"}])


def test_dynamics_and_risk_selection_use_calibration_fields_only() -> None:
    dynamics = [
        {
            "model_type": "mlp",
            "seed": 1,
            "calibration_metrics": {"by_horizon": {"5": {"combined_position_error_m": {"mean": 0.2}}}},
            "validation_metrics": {"misleading": 0.0},
        },
        {
            "model_type": "gru",
            "seed": 2,
            "calibration_metrics": {"by_horizon": {"5": {"combined_position_error_m": {"mean": 0.3}}}},
            "validation_metrics": {"misleading": -10.0},
        },
    ]
    risks = [
        {"model_type": "logistic", "seed": 1, "calibration_average_precision": 0.4, "calibration_brier_score": 0.2, "validation_metrics": {"misleading": 0.0}},
        {"model_type": "gru", "seed": 2, "calibration_average_precision": 0.3, "calibration_brier_score": 0.1, "validation_metrics": {"misleading": 1.0}},
    ]

    assert _select_dynamics_replicate(dynamics, 5)["model_type"] == "mlp"
    assert _select_risk_replicate(risks)["model_type"] == "logistic"


def test_summary_reports_mean_and_sample_spread_without_rounding() -> None:
    assert _summary([1.0, 3.0]) == {"count": 2, "mean": 2.0, "sample_sd": pytest.approx(2**0.5)}
    assert _summary([]) == {"count": 0, "mean": None, "sample_sd": None}


def test_training_batch_adapter_preserves_mlp_and_gru_ranks() -> None:
    import numpy as np

    mlp = np.zeros((4, 35), dtype=np.float32)
    gru = np.zeros((4, 8, 36), dtype=np.float32)

    assert _training_batch_inputs(mlp, np.asarray([0, 2]), "mlp").shape == (2, 35)
    assert _training_batch_inputs(gru, np.asarray([1, 3]), "gru").shape == (2, 8, 36)