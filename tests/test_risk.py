from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rewind.cli import build_parser
from rewind.episode_store import LossLabelConfig, STORE_SCHEMA_ID, build_split_manifest, derive_loss_of_grasp_labels
from rewind.risk import (
    RISK_HISTORY_WIDTH,
    RiskEpisode,
    RiskError,
    RiskSample,
    RiskSettings,
    _make_risk_network,
    _require_binary_classes,
    _score_events,
    average_precision,
    build_stream_features,
    fit_temperature,
    load_risk_data,
    partition_training_roots,
    predict_risk_step,
)


def _observation_rows(count: int) -> np.ndarray:
    observations = np.zeros((count, 31), dtype=np.float32)
    observations[:, 0:3] = [0.5, 0.0, 0.5]
    observations[:, 3:6] = [0.5, 0.0, 0.42]
    observations[:, 6:9] = observations[:, 3:6] - observations[:, 0:3]
    observations[:, 9:11] = [0.02, 0.02]
    observations[:, 25:28] = observations[:, 3:6]
    observations[:, 28:31] = [0.5, 0.0, 0.62]
    return observations


def test_forecast_window_alignment_uses_onset_and_excludes_onset_state() -> None:
    transition_count = 40
    observations = _observation_rows(transition_count + 1)
    observations[:2, 0:3] = [0.5, 0.0, 0.42]
    observations[:2, 3:6] = [0.5, 0.0, 0.42]
    observations[:2, 6:9] = observations[:2, 3:6] - observations[:2, 0:3]
    observations[:2, 25:28] = observations[:2, 3:6]
    observations[2:30, 0:3] = [0.5, 0.0, 0.58]
    observations[2:30, 3:6] = [0.5, 0.0, 0.50]
    observations[2:30, 6:9] = observations[2:30, 3:6] - observations[2:30, 0:3]
    observations[2:30, 25:28] = observations[2:30, 3:6]
    observations[30:, 0:3] = [0.5, 0.0, 0.58]
    observations[30:, 3:6] = [0.5, 0.0, 0.43]
    observations[30:, 6:9] = observations[30:, 3:6] - observations[30:, 0:3]
    observations[30:, 25:28] = observations[30:, 3:6]
    arrays = {
        "observations": observations,
        "requested_actions": np.zeros((transition_count, 4), dtype=np.float32),
        "applied_actions": np.zeros((transition_count, 4), dtype=np.float32),
        "rewards": np.zeros(transition_count, dtype=np.float32),
        "terminated": np.zeros(transition_count, dtype=np.bool_),
        "truncated": np.zeros(transition_count, dtype=np.bool_),
        "native_is_success": np.zeros(transition_count, dtype=np.bool_),
        "controller_stages": np.full(transition_count, "hold", dtype="U16"),
        "recovery_skills": np.full(transition_count, "CONTINUE", dtype="U16"),
        "event_active": np.zeros(transition_count, dtype=np.bool_),
        "verified_lift": np.zeros(transition_count + 1, dtype=np.bool_),
    }
    arrays["verified_lift"][2:] = True
    arrays["truncated"][-1] = True

    labels = derive_loss_of_grasp_labels(
        trajectory_id="root-2000--clean--clean",
        root_scene_id="root-2000",
        split="train",
        branch_role="clean",
        event_kind="none",
        arrays=arrays,
        config=LossLabelConfig(forecast_horizon_steps=10),
    )
    forecast = {row["state_index"]: row["target"] for row in labels if row["label_kind"] == "loss_of_grasp_forecast"}

    assert forecast[19] is False
    assert all(forecast[index] is True for index in range(20, 30))
    assert 30 not in forecast


def test_stream_features_and_prediction_ignore_future_observations_and_current_request() -> None:
    torch = pytest.importorskip("torch")
    observations = _observation_rows(7)
    actions = np.arange(24, dtype=np.float32).reshape(6, 4) / 24
    mean = np.zeros(31, dtype=np.float32)
    scale = np.ones(31, dtype=np.float32)
    features = build_stream_features(observations, actions, 3, 4, mean, scale)
    changed_observations = observations.copy()
    changed_observations[4:] += 100.0
    changed_actions = actions.copy()
    changed_actions[3:] *= -5.0
    changed_features = build_stream_features(changed_observations, changed_actions, 3, 4, mean, scale)
    np.testing.assert_array_equal(features, changed_features)
    assert features.shape == (4, RISK_HISTORY_WIDTH)
    assert features[-1, 35] == 1.0
    np.testing.assert_array_equal(features[-1, 31:35], actions[2])

    settings = RiskSettings(history_length=4, gru_hidden_size=8)
    torch.manual_seed(7)
    network = _make_risk_network("logistic", settings).eval()
    checkpoint = {
        "model_settings": {"history_length": 4, "gru_hidden_size": 8},
        "scaler": {"observation_mean": mean.tolist(), "observation_scale": scale.tolist()},
        "calibration": {"logistic": {"temperature": 1.0}},
    }
    before = predict_risk_step(checkpoint, {"logistic": network}, "logistic", observations, actions, 3)
    after = predict_risk_step(checkpoint, {"logistic": network}, "logistic", changed_observations, changed_actions, 3)
    assert before == after


def test_root_partitions_are_stable_disjoint_and_include_all_roots() -> None:
    roots = [f"root-{index:07d}" for index in range(30)]
    settings = RiskSettings()
    first = partition_training_roots(roots, settings)
    second = partition_training_roots(list(reversed(roots)), settings)
    assert first == second
    groups = [
        set(first["training_root_scene_ids"]),
        set(first["calibration_root_scene_ids"]),
        set(first["validation_root_scene_ids"]),
    ]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert set.union(*groups) == set(roots)
    assert len(groups[0]) == 18
    assert len(groups[1]) == len(groups[2]) == 6


def test_missing_forecast_labels_and_one_class_splits_are_reported(tmp_path: Path) -> None:
    split_manifest = build_split_manifest(seed_start=2000, pool_size=100, heldout_count=4)
    root = next(row for row in split_manifest["roots"] if row["split"] == "train")
    directory = tmp_path / "risk_missing_labels"
    (directory / "episodes" / "trajectory-id").mkdir(parents=True)
    (directory / "store.json").write_text(
        json.dumps(
            {
                "schema_id": STORE_SCHEMA_ID,
                "feature_schema_id": "fetchstate-31-v1",
                "development_demo_scenes_included": False,
                "official_evaluation_seed_ids_loaded": False,
                "control_period_s": 0.04,
            }
        ),
        encoding="utf-8",
    )
    (directory / "splits.json").write_text(json.dumps(split_manifest), encoding="utf-8")
    observations = _observation_rows(3)
    np.savez_compressed(
        directory / "episodes" / "trajectory-id" / "arrays.npz",
        observations=observations,
        requested_actions=np.zeros((2, 4), dtype=np.float32),
    )
    (directory / "manifest.jsonl").write_text(
        json.dumps(
            {
                "trajectory_id": "trajectory-id",
                "root_scene_id": root["root_scene_id"],
                "split": "train",
                "arrays_path": "episodes/trajectory-id/arrays.npz",
                "branch_role": "clean",
                "event": None,
                "episode_outcome": {"valid": True, "status": "complete"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RiskError, match="no complete eligible"):
        load_risk_data(directory)
    with pytest.raises(RiskError, match="both binary classes"):
        _require_binary_classes(np.asarray([0.0, 0.0]), "one-class validation split")
    assert fit_temperature(np.asarray([0.1, 0.2]), np.asarray([0.0, 0.0]))["fitted"] is False
    boundary_fit = fit_temperature(np.asarray([10.0, -10.0]), np.asarray([1.0, 0.0]))
    assert boundary_fit["at_search_boundary"] is True
    assert boundary_fit["fitted"] is False
    assert boundary_fit["temperature"] == 1.0
    assert average_precision([False, False], [0.1, 0.2]) is None


def test_alert_dwell_release_and_cooldown_prevent_repeated_warnings() -> None:
    from rewind.risk import generate_alerts

    scores = [(index, 0.9) for index in range(13)]
    scores[2] = (2, 0.4)
    alerts = generate_alerts(scores, 0.8, minimum_dwell_steps=2, release_threshold=0.5, cooldown_steps=10)
    assert alerts == [1, 12]


def test_alert_matches_future_event_once_and_reports_warning_seconds() -> None:
    settings = RiskSettings(history_length=8, minimum_dwell_steps=2, cooldown_steps=10)
    record = {
        "trajectory_id": "root-0002000--disturbed_baseline--after_lift_00",
        "root_scene_id": "root-0002000",
        "branch_role": "disturbed_baseline",
        "event": {"kind": "gripper_open"},
    }
    episode = RiskEpisode(record, _observation_rows(41), np.zeros((40, 4), dtype=np.float32), (), (30,))
    samples = [
        RiskSample("root-0002000", record["trajectory_id"], index, True, 30, "gripper_open", "disturbed_baseline")
        for index in range(20, 30)
    ]
    metrics = _score_events(samples, {record["trajectory_id"]: episode}, np.full(10, 0.9), 0.8, settings, 0.04)

    assert metrics["event_count"] == 1
    assert metrics["detected_events"] == 1
    assert metrics["missed_events"] == 0
    assert metrics["median_warning_time_seconds"] == pytest.approx(0.36)
    assert metrics["sudden_disturbance"]["event_recall"] == 1.0


def test_phase06_cli_commands_are_exposed() -> None:
    parser = build_parser()
    train = parser.parse_args(["train-risk", "--profile", "smoke"])
    evaluate = parser.parse_args(["eval-risk", "--split", "validation"])
    assert train.command == "train-risk"
    assert evaluate.command == "eval-risk"
    with pytest.raises(SystemExit):
        parser.parse_args(["eval-risk", "--split", "test"])
