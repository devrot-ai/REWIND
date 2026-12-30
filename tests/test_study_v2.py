import json
from pathlib import Path

import numpy as np
import pytest

from rewind.dynamics import FEATURE_ALLOWLIST, PHYSICAL_STATE_ORDER, _stable_internal_partition
from rewind.episode_store import FEATURE_SCHEMA_ID, verify_split_manifest
from rewind.risk import FEATURE_ALLOWLIST as RISK_FEATURE_ALLOWLIST, RiskSettings, build_stream_features, load_risk_settings, partition_training_roots
from rewind.study_v2 import (
    DEFAULT_ROOT,
    StudyV2Error,
    _candidate_groups,
    _coverage_satisfied,
    _load_config,
    _make_root_split_manifest,
    _root_assignment,
    _assert_frozen_assignments,
    _validate_forecast_window,
    load_study_dynamics_checkpoint,
    load_study_risk_checkpoint,
    verify_seal,
)


def test_v2_root_assignment_is_stable_disjoint_and_calibration_is_not_validation_selection() -> None:
    config, _, _ = _load_config(DEFAULT_ROOT)
    split, info = _make_root_split_manifest(config)
    repeated, repeated_info = _make_root_split_manifest(config)

    assert split == repeated
    assert info == repeated_info
    assert verify_split_manifest(split)
    groups = info["root_groups"]
    sets = {name: set(roots) for name, roots in groups.items()}
    assert not any(sets[left] & sets[right] for left in sets for right in sets if left != right)
    assert set(split["calibration_root_ids"]) == sets["calibration"]
    assert sets["calibration"].isdisjoint(sets["validation_model_selection"])
    assert sets["calibration"].isdisjoint(sets["validation_threshold"])
    assert all(_root_assignment(row["root_scene_id"], split["split_salt"]) == row["split"] for row in split["roots"])
    assert len(sets["final_test"]) > 0


def test_candidate_adapter_never_offers_reserved_final_roots_for_collection() -> None:
    config, _, _ = _load_config(DEFAULT_ROOT)
    split, info = _make_root_split_manifest(config)
    candidates = _candidate_groups(split, info["root_groups"])

    assert "final_test" not in candidates
    assert set(candidates) == {"training", "validation_model_selection", "validation_threshold", "calibration"}
    assert all(row["split"] != "test" for rows in candidates.values() for row in rows)


def test_frozen_split_check_rejects_relabeling_a_test_root_as_training() -> None:
    config, _, _ = _load_config(DEFAULT_ROOT)
    split, info = _make_root_split_manifest(config)
    manifest = {
        "root_split_manifest_sha256": split["checksum_sha256"],
        "split_manifest": split,
        "root_groups": info["root_groups"],
        "fresh_final_root_ids": sorted(set(info["fresh_final_root_ids"]) | set(info["root_groups"]["final_test"])),
    }
    altered = {**manifest, "root_groups": {key: list(value) for key, value in info["root_groups"].items()}}
    test_root = altered["root_groups"]["final_test"].pop()
    altered["root_groups"]["training"].append(test_root)

    with pytest.raises(StudyV2Error, match="recomputed frozen root assignments"):
        _assert_frozen_assignments(altered, split, info)


def test_v2_seed_namespaces_do_not_overlap_historical_experiments() -> None:
    config, seed_ledger, _ = _load_config(DEFAULT_ROOT)
    historical = seed_ledger["historical"]
    start = int(config["study"]["root_seed_start"])
    end = start + int(config["study"]["root_pool_size"])
    final_start = int(config["study"]["fresh_final_seed_start"])
    final_end = final_start + int(config["study"]["fresh_final_root_count"])
    ranges = (
        historical["phase01_development_attempt_range"],
        historical["phase01_evaluation_attempt_range"],
        historical["phase04_phase05_phase06_phase07_phase08_phase09_phase11_root_pool"],
        historical["phase04_heldout_disturbance_root_range"],
    )
    for old_start, old_end in ranges:
        assert end <= old_start or start >= old_end
        assert final_end <= old_start or final_start >= old_end
    assert historical["phase11_additional_train_roots"] == [3073, 3193]
    assert historical["phase09_test_root_exposure"].startswith("Conservatively mark every Phase 04")


def test_study_v2_input_builder_ignores_future_states_and_commands() -> None:
    observations = np.zeros((4, 31), dtype=np.float32)
    observations[:, 0:3] = np.asarray([[0.1, 0.2, 0.3], [0.2, 0.2, 0.3], [0.3, 0.2, 0.3], [0.4, 0.2, 0.3]])
    observations[:, 3:6] = np.asarray([[0.4, 0.5, 0.6], [0.5, 0.5, 0.6], [0.6, 0.5, 0.6], [0.7, 0.5, 0.6]])
    observations[:, 6:9] = observations[:, 3:6] - observations[:, 0:3]
    observations[:, 25:28] = observations[:, 3:6]
    observations[:, 28:31] = np.asarray([0.8, 0.5, 0.7], dtype=np.float32)
    actions = np.arange(12, dtype=np.float32).reshape(3, 4) / 10.0
    mean = np.zeros(31, dtype=np.float32)
    scale = np.ones(31, dtype=np.float32)

    features = build_stream_features(observations, actions, 2, 4, mean, scale)
    changed_observations = observations.copy()
    changed_observations[3] += 42.0
    changed_actions = actions.copy()
    changed_actions[2] += 5.0
    perturbed = build_stream_features(changed_observations, changed_actions, 2, 4, mean, scale)

    assert np.array_equal(features, perturbed)
    assert np.array_equal(features[-1, 31:35], actions[1])
    assert features.shape == (4, 36)


def test_v2_forecast_audit_rejects_post_onset_and_active_intervention_windows() -> None:
    transition_count = 20
    arrays = {
        "verified_lift": np.ones(transition_count + 1, dtype=np.bool_),
        "event_active": np.zeros(transition_count, dtype=np.bool_),
    }
    entry = {"transition_count": transition_count, "episode_outcome": {"valid": True}}
    post_onset = {
        "state_index": 10,
        "target": False,
        "positive_onset_state_index": 10,
        "forecast_horizon_steps": 10,
    }
    with pytest.raises(StudyV2Error, match="Post-onset"):
        _validate_forecast_window(post_onset, entry, arrays)

    eligible = {"state_index": 5, "target": True, "positive_onset_state_index": 15, "forecast_horizon_steps": 10}
    _validate_forecast_window(eligible, entry, arrays)
    arrays["event_active"][7] = True
    with pytest.raises(StudyV2Error, match="active disturbance"):
        _validate_forecast_window(eligible, entry, arrays)


def test_v2_coverage_gate_uses_declared_class_and_event_root_minima() -> None:
    profile = {"minimum_positive_windows": 2, "minimum_negative_windows": 10, "minimum_event_roots": 2}
    counts = {"training": {"positive": 2, "negative": 10, "roots_with_events": 2}}
    assert _coverage_satisfied("training", counts, profile)
    counts["training"]["roots_with_events"] = 1
    assert not _coverage_satisfied("training", counts, profile)


def test_legacy_validation_helpers_keep_their_internal_training_root_semantics() -> None:
    train_roots = [f"root-{index:07d}" for index in range(20)]
    fit_roots, internal_validation_roots, checksum = _stable_internal_partition(train_roots, 0.2)
    risk_partition = partition_training_roots(train_roots, load_risk_settings(DEFAULT_ROOT / "configs" / "risk.toml"))

    assert fit_roots and internal_validation_roots
    assert set(fit_roots).isdisjoint(internal_validation_roots)
    assert len(checksum) == 64
    assert risk_partition["source_split"].startswith("Phase 04 training roots only")
    assert set(risk_partition["training_root_scene_ids"]).isdisjoint(risk_partition["validation_root_scene_ids"])


def test_dynamics_checkpoint_rejects_wrong_schema_and_stale_v2_split(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    manifest = {
        "checksum_sha256": "manifest-current",
        "root_split_manifest_sha256": "split-current",
        "config_sha256": "config-current",
        "selected_root_ids": {"training": ["root-9000000"]},
    }
    path = tmp_path / "dynamics.pt"
    torch.save({"schema_id": "rewind-dynamics-v1"}, path)
    with pytest.raises(StudyV2Error, match="schema"):
        load_study_dynamics_checkpoint(path, manifest)
    torch.save({
        "schema_id": "rewind-study-dynamics-v2",
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_order": list(FEATURE_ALLOWLIST),
        "physical_state_order": list(PHYSICAL_STATE_ORDER),
        "study_manifest_checksum_sha256": "stale-manifest",
        "root_split_checksum_sha256": "split-current",
    }, path)
    with pytest.raises(StudyV2Error, match="stale"):
        load_study_dynamics_checkpoint(path, manifest)


def test_risk_checkpoint_rejects_wrong_schema_and_stale_model_pair(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    manifest = {
        "checksum_sha256": "manifest-current",
        "root_split_manifest_sha256": "split-current",
        "config_sha256": "config-current",
        "selected_root_ids": {"calibration": ["root-9100000"]},
    }
    path = tmp_path / "risk.pt"
    torch.save({"schema_id": "rewind-risk-v1"}, path)
    with pytest.raises(StudyV2Error, match="schema"):
        load_study_risk_checkpoint(path, manifest)
    torch.save({
        "schema_id": "rewind-study-risk-v2",
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_order": list(RISK_FEATURE_ALLOWLIST),
        "input_order": __import__("rewind.risk", fromlist=["RISK_INPUT_ORDER"]).RISK_INPUT_ORDER,
        "model_types": ["logistic", "gru"],
        "study_manifest_checksum_sha256": "stale-manifest",
        "root_split_checksum_sha256": "split-current",
    }, path)
    with pytest.raises(StudyV2Error, match="stale"):
        load_study_risk_checkpoint(path, manifest)


def test_manifest_checksum_detects_tampering() -> None:
    document = {"schema_id": "test", "roots": ["root-9000001"]}
    from rewind.study_v2 import _seal

    sealed = _seal(document)
    assert verify_seal(sealed)
    sealed["roots"] = ["root-9000002"]
    assert not verify_seal(sealed)