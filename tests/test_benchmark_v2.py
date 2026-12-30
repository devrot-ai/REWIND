from __future__ import annotations

from typing import Any
import hashlib
import json
from pathlib import Path
import tomllib

import pytest

from rewind.episode_store import _seal_split_manifest
from rewind.study.benchmark_v2 import (
    BenchmarkV2Error,
    _seal,
    _adapt_risk_replicate_checkpoint,
    _reserve_one_shot_marker,
    _verify_input_hashes,
    DEFAULT_CONFIG,
    _validate_protocol_contract,
    recompute_test_report,
    run_frozen_test,
    _validate_frozen_test_root_partition,
    select_development_screen_roots,
    select_force_strengths,
    _validate_selected_model_report,
)


def test_force_selection_matches_targets_with_distinct_assignments() -> None:
    outcomes = {
        0.5: [True] * 10,
        2.0: [True] * 8 + [False] * 2,
        5.0: [True] * 5 + [False] * 5,
        10.0: [True] * 2 + [False] * 8,
        20.0: [False] * 10,
    }

    selected = select_force_strengths(outcomes)

    assert selected["selected_by_target_order_newtons"] == [2.0, 5.0, 10.0]
    assert selected["selected_force_levels_newtons"] == [2.0, 5.0, 10.0]
    assert selected["absolute_rate_deviation"] == 0.0
    assert selected["eligible_root_denominator"] == 10


def test_force_selection_enumerates_permutations_and_breaks_ties_low() -> None:
    outcomes = {force: [True, False] for force in (20.0, 5.0, 10.0, 2.0, 0.5)}

    selected = select_force_strengths(outcomes)

    assert selected["selected_force_levels_newtons"] == [0.5, 2.0, 5.0]
    assert selected["selected_by_target_order_newtons"] == [0.5, 2.0, 5.0]


def _prior_manifest(screened_roots: list[str]) -> dict[str, Any]:
    return _seal({
        "schema_id": "rewind-study-v2-manifest-v1",
        "screening": [{"root_scene_id": root_id} for root_id in screened_roots],
        "selected_root_ids": {"training": ["root-9000005"]},
        "root_collection_status": {"root-9000005": "complete"},
    })


def test_development_selection_uses_only_unseen_training_roots() -> None:
    split = _seal_split_manifest({
        "schema_id": "rewind-root-splits-v1",
        "study_schema_id": "rewind-study-v2-root-splits-v1",
        "roots": [
            {"root_scene_id": "root-9000000", "seed": 9000000, "split": "train", "cohort": "study_v2_candidate"},
            {"root_scene_id": "root-9000001", "seed": 9000001, "split": "validation", "cohort": "study_v2_candidate"},
            {"root_scene_id": "root-9000002", "seed": 9000002, "split": "train", "cohort": "study_v2_candidate"},
            {"root_scene_id": "root-9000003", "seed": 9000003, "split": "test", "cohort": "study_v2_candidate"},
        ],
    })
    prior = _prior_manifest(["root-9000000"])

    roots, accessed = select_development_screen_roots(split, prior, 1)

    assert [row["root_scene_id"] for row in roots] == ["root-9000002"]
    assert accessed == ["root-9000000", "root-9000005"]
    assert all(row["split"] == "train" for row in roots)


def test_development_selection_excludes_roots_from_failed_prior_screen() -> None:
    split = _seal_split_manifest({
        "schema_id": "rewind-root-splits-v1",
        "study_schema_id": "rewind-study-v2-root-splits-v1",
        "roots": [
            {"root_scene_id": "root-9000000", "seed": 9000000, "split": "train", "cohort": "study_v2_candidate"},
            {"root_scene_id": "root-9000001", "seed": 9000001, "split": "train", "cohort": "study_v2_candidate"},
        ],
    })

    roots, accessed = select_development_screen_roots(split, _prior_manifest([]), 1, ["root-9000000"])

    assert [row["root_scene_id"] for row in roots] == ["root-9000001"]
    assert accessed == ["root-9000000", "root-9000005"]


def test_development_selection_rejects_bad_split_or_insufficient_fresh_roots() -> None:
    split = _seal_split_manifest({
        "schema_id": "rewind-root-splits-v1",
        "study_schema_id": "rewind-study-v2-root-splits-v1",
        "roots": [{"root_scene_id": "root-9000000", "seed": 9000000, "split": "train", "cohort": "study_v2_candidate"}],
    })
    prior = _prior_manifest(["root-9000000"])

    with pytest.raises(BenchmarkV2Error, match="Only 0 unused"):
        select_development_screen_roots(split, prior, 1)

    altered = dict(split)
    altered["checksum_sha256"] = "0" * 64
    with pytest.raises(BenchmarkV2Error, match="checksum"):
        select_development_screen_roots(altered, prior, 1)


def test_force_selection_rejects_unequal_denominators_and_invalid_forces() -> None:
    with pytest.raises(BenchmarkV2Error, match="same eligible-root denominator"):
        select_force_strengths({0.5: [True, False], 2.0: [True], 5.0: [False, False]})

    with pytest.raises(BenchmarkV2Error, match=r"25\] N"):
        select_force_strengths({0.5: [True], 2.0: [False], 30.0: [False]})


def test_selected_models_must_match_calibration_report_and_checkpoint_hashes() -> None:
    config = {
        "models": {
            "dynamics_model": "mlp",
            "dynamics_seed": 20261229,
            "dynamics_checkpoint": "dynamics-mlp-seed-20261229.pt",
            "dynamics_checkpoint_sha256": "d" * 64,
            "risk_seed": 20261230,
            "risk_checkpoint": "risk-gru-seed-20261230.pt",
            "risk_checkpoint_sha256": "r" * 64,
        },
        "warning": {"model": "gru", "threshold": 0.9},
    }
    report = {
        "dynamics": {
            "replicates": [{"model_type": "mlp", "seed": 20261229, "checkpoint_path": "dynamics-mlp-seed-20261229.pt", "checkpoint_sha256": "d" * 64}],
            "selected_on_calibration": {"model_type": "mlp", "seed": 20261229},
        },
        "risk": {
            "replicates": [{"model_type": "gru", "seed": 20261230, "checkpoint_path": "risk-gru-seed-20261230.pt", "checkpoint_sha256": "r" * 64}],
            "selected_on_calibration": {"model_type": "gru", "seed": 20261230, "threshold": {"selected_threshold": 0.9}},
        },
    }

    _validate_selected_model_report(report, config)

    report["risk"]["selected_on_calibration"]["threshold"]["selected_threshold"] = 0.8
    with pytest.raises(BenchmarkV2Error, match="threshold"):
        _validate_selected_model_report(report, config)


def test_v2_config_matches_frozen_task_and_cost_contract() -> None:
    with DEFAULT_CONFIG.open("rb") as file:
        config = tomllib.load(file)

    _validate_protocol_contract(config)

    altered = {**config, "planner": {**config["planner"], "goal_weight": 1.1}}
    with pytest.raises(BenchmarkV2Error, match="cost weights"):
        _validate_protocol_contract(altered)


def test_finish06_risk_checkpoint_adapter_checks_public_input_contract() -> None:
    from rewind.episode_store import FEATURE_ALLOWLIST, FEATURE_SCHEMA_ID, FEATURE_WIDTHS
    from rewind.risk import RISK_HISTORY_WIDTH, RISK_INPUT_ORDER, RiskSettings

    width = sum(FEATURE_WIDTHS[name] for name in FEATURE_ALLOWLIST)
    settings = RiskSettings(seed=20261230)
    checkpoint = {
        "schema_id": "rewind-risk-model-replicate-v1",
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_order": list(FEATURE_ALLOWLIST),
        "input_order": RISK_INPUT_ORDER,
        "risk_history_width": RISK_HISTORY_WIDTH,
        "model_type": "gru",
        "training_seed": 20261230,
        "frozen_split_checksum_sha256": "a" * 64,
        "future_actions_or_observations_used_as_inputs": False,
        "disturbance_metadata_used_as_input": False,
        "controller_information_used_as_input": False,
        "simulator_state_used_as_input": False,
        "official_test_roots_loaded": False,
        "risk_settings": dict(settings.__dict__),
        "scaler": {"observation_mean": [0.0] * width, "observation_scale": [1.0] * width, "fit_root_scene_ids": ["root-0002000"]},
        "temperature_calibration": {"temperature": 1.0},
        "training_root_scene_ids": ["root-0002000"],
        "calibration_root_scene_ids": ["root-0002001"],
        "state_dict": {},
    }

    adapted, loaded_settings = _adapt_risk_replicate_checkpoint(
        checkpoint, split_checksum="a" * 64, expected_seed=20261230, expected_temperature=1.0
    )

    assert adapted["calibration"]["gru"]["temperature"] == 1.0
    assert adapted["model_settings"]["history_length"] == loaded_settings.history_length
    checkpoint["simulator_state_used_as_input"] = True
    with pytest.raises(BenchmarkV2Error, match="input boundary"):
        _adapt_risk_replicate_checkpoint(
            checkpoint, split_checksum="a" * 64, expected_seed=20261230, expected_temperature=1.0
        )


def test_frozen_test_requires_explicit_confirmation_before_any_input_or_reset(tmp_path: Path) -> None:
    with pytest.raises(BenchmarkV2Error, match="explicit user approval"):
        run_frozen_test(
            project_root=tmp_path,
            config_path=tmp_path / "missing.toml",
            freeze_path=tmp_path / "missing.json",
            output_directory=tmp_path / "not-run",
            confirmed=False,
        )
    assert not (tmp_path / "not-run").exists()


def test_one_shot_marker_is_exclusive_and_durable(tmp_path: Path) -> None:
    marker = tmp_path / "once.json"
    payload = {"status": "STARTED", "root_hash": "a" * 64}

    _reserve_one_shot_marker(marker, payload)

    assert json.loads(marker.read_text(encoding="utf-8"))["root_hash"] == "a" * 64
    with pytest.raises(BenchmarkV2Error, match="one-shot"):
        _reserve_one_shot_marker(marker, payload)


def test_frozen_input_hash_guard_rejects_tampering(tmp_path: Path) -> None:
    path = tmp_path / "locked-input.txt"
    path.write_bytes(b"frozen\n")
    expected = hashlib.sha256(path.read_bytes()).hexdigest()

    _verify_input_hashes(tmp_path, {"locked-input.txt": expected})
    path.write_bytes(b"edited\n")
    with pytest.raises(BenchmarkV2Error, match="changed"):
        _verify_input_hashes(tmp_path, {"locked-input.txt": expected})


def test_frozen_test_root_allowlist_rejects_consumed_or_reserved_roots() -> None:
    roots = [{"root_scene_id": f"root-{index:04d}", "seed": index} for index in range(184)]
    root_ids = [row["root_scene_id"] for row in roots]
    split = {"checksum_sha256": "s" * 64, "heldout_disturbance_root_ids": ["root-consumed"]}
    frozen = {
        "path": "split.json",
        "file_sha256": "f" * 64,
        "internal_checksum_sha256": split["checksum_sha256"],
        "candidate_pool_test_root_count": 184,
        "candidate_pool_test_root_ids": root_ids,
        "candidate_pool_test_root_ids_sha256": hashlib.sha256(json.dumps(root_ids, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "consumed_phase09_heldout_root_ids_excluded": ["root-consumed"],
        "reserved_evaluation_seed_ids_excluded": [9000],
        "test_root_resets": 0,
    }

    _validate_frozen_test_root_partition(frozen, split, roots, [9000])

    altered_roots = [*roots[:-1], {"root_scene_id": "root-consumed", "seed": 183}]
    with pytest.raises(BenchmarkV2Error, match="unused Phase 04"):
        _validate_frozen_test_root_partition(frozen, split, altered_roots, [9000])

    with pytest.raises(BenchmarkV2Error, match="unused Phase 04"):
        _validate_frozen_test_root_partition(frozen, split, roots, [42])


def test_raw_report_recomputes_paired_denominators_and_root_bootstrap() -> None:
    conditions = ["clean", "force_0.5N", "force_2N", "force_5N"]
    policies = ["A", "B", "C", "D", "E"]
    assignments: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for condition in conditions:
        for policy in policies:
            assignments.append({"root_scene_id": "root-1", "seed": 1, "condition": condition, "policy": policy})
            rows.append({
                "root_scene_id": "root-1",
                "seed": "1",
                "condition": condition,
                "policy": policy,
                "status": "completed",
                "study_success": policy == "D" and condition != "clean",
                "technical_failure": False,
                "censored": False,
                "intervention_count": 1 if policy == "D" else 0,
                "prediction_failures": 0,
                "decision_latency_ms_json": "[12.0]" if policy == "D" else "[]",
                "risk_model_inference_ms_json": "[]",
                "planner_latency_ms_json": "[]",
            })
    freeze = {
        "scenario": {"clean_control_plus_force_levels_newtons": [0.5, 2.0, 5.0]},
        "bootstrap": {"seed": 17, "replicates": 100},
    }
    eligibility = [{"root_scene_id": "root-1", "seed": 1, "eligible": True}]

    report = recompute_test_report(assignments, rows, freeze, eligibility_rows=eligibility)

    assert report["status"] == "COMPLETE"
    assert report["outcome_counts"]["assigned"] == 20
    assert report["outcome_counts"]["completed"] == 20
    assert report["primary"]["estimate_percentage_points"] == 100.0
    assert report["primary"]["ci95_percentage_points"] == [100.0, 100.0]
    assert report["primary"]["clean_secondary"]["estimate_percentage_points"] == 0.0
    assert report["counts_by_arm_condition"]["D:force_0.5N"]["successful"] == 1
    assert report["latency_by_policy"]["D"]["decision_p95_ms"] == 12.0

    rows[0]["technical_failure"] = True
    rows[1]["censored"] = True
    rows[1]["study_success"] = True
    explicit_failures = recompute_test_report(assignments, rows, freeze, eligibility_rows=eligibility)
    assert explicit_failures["outcome_counts"]["assigned"] == 20
    assert explicit_failures["outcome_counts"]["completed"] == 18
    assert explicit_failures["outcome_counts"]["technical"] == 1
    assert explicit_failures["outcome_counts"]["censored"] == 1
    assert explicit_failures["outcome_counts"]["successful"] == 3

    partial = recompute_test_report(assignments, rows[:-1], freeze, run_status="RUNNING_EPISODES", eligibility_rows=eligibility)
    assert partial["status"] == "INCOMPLETE"
    assert partial["primary"]["estimate_percentage_points"] is None
    assert partial["outcome_counts"]["unattempted"] == 1