import json
from pathlib import Path

import numpy as np
import pytest

from rewind.episode_store import (
    EpisodeStore,
    LossLabelConfig,
    STORE_SCHEMA_ID,
    assign_root_split,
    build_split_manifest,
    derive_loss_of_grasp_labels,
    derive_model_inputs,
    deterministic_episode_id,
)


def _arrays(steps: int = 2) -> dict[str, np.ndarray]:
    observations = np.zeros((steps + 1, 31), dtype=np.float32)
    observations[:, 0:3] = [0.5, 0.0, 0.5]
    observations[:, 3:6] = [0.5, 0.0, 0.42]
    observations[:, 6:9] = observations[:, 3:6] - observations[:, 0:3]
    observations[:, 25:28] = observations[:, 3:6]
    observations[:, 28:31] = [0.5, 0.0, 0.62]
    arrays = {
        "observations": observations,
        "requested_actions": np.zeros((steps, 4), dtype=np.float32),
        "applied_actions": np.zeros((steps, 4), dtype=np.float32),
        "rewards": np.full(steps, -1.0, dtype=np.float32),
        "terminated": np.zeros(steps, dtype=np.bool_),
        "truncated": np.zeros(steps, dtype=np.bool_),
        "native_is_success": np.zeros(steps, dtype=np.bool_),
        "controller_stages": np.full(steps, "hold", dtype="U32"),
        "recovery_skills": np.full(steps, "CONTINUE", dtype="U24"),
        "event_active": np.zeros(steps, dtype=np.bool_),
        "verified_lift": np.zeros(steps + 1, dtype=np.bool_),
    }
    arrays["truncated"][-1] = True
    return arrays


def _store_metadata() -> dict[str, object]:
    return {
        "schema_id": STORE_SCHEMA_ID,
        "profile": "smoke",
        "target_training_roots": 1,
        "action_bounds": {"low": [-1.0] * 4, "high": [1.0] * 4},
        "study_thresholds": {"goal_distance_threshold_m": 0.05, "final_hold_count": 5},
    }


def test_root_split_mapping_is_stable_disjoint_and_calibration_is_validation_only() -> None:
    first = build_split_manifest(seed_start=2000, pool_size=100, heldout_count=4)
    second = build_split_manifest(seed_start=2000, pool_size=100, heldout_count=4)

    assert first == second
    groups = {row["root_scene_id"]: row["split"] for row in first["roots"]}
    assert len(groups) == len(first["roots"])
    assert set(groups.values()) == {"train", "validation", "test"}
    assert all(groups[root_id] == "validation" for root_id in first["calibration_root_ids"])
    assert all(root_id not in groups for root_id in first["heldout_disturbance_root_ids"])
    assert assign_root_split("root-scene-42") == assign_root_split("root-scene-42")


def test_model_inputs_are_observation_allowlist_only() -> None:
    observations = _arrays()["observations"]
    inputs_before = derive_model_inputs(observations)
    changed_future_actions = np.full((2, 4), 1.0, dtype=np.float32)
    changed_future_outcome = {"study_success": True, "event": {"kind": "gripper_open"}}
    inputs_after = derive_model_inputs(observations)

    assert changed_future_actions.shape == (2, 4)
    assert changed_future_outcome["study_success"]
    np.testing.assert_array_equal(inputs_before, observations)
    np.testing.assert_array_equal(inputs_after, inputs_before)
    with pytest.raises(ValueError, match="public observation rows"):
        derive_model_inputs(
            {
                "observations": observations,
                "future_actions": changed_future_actions,
                "study_success": changed_future_outcome["study_success"],
            }
        )
    with pytest.raises(ValueError, match="31"):
        derive_model_inputs(np.zeros((3, 32), dtype=np.float32))


def test_loss_forecasts_use_onset_not_confirmation_and_skip_censored_windows() -> None:
    arrays = _arrays(steps=14)
    observations = arrays["observations"]
    arrays["verified_lift"][2:] = True
    observations[2:6, 3:6] = [0.5, 0.0, 0.50]
    observations[2:6, 0:3] = [0.5, 0.0, 0.58]
    observations[2:6, 6:9] = observations[2:6, 3:6] - observations[2:6, 0:3]
    observations[2:6, 25:28] = observations[2:6, 3:6]
    observations[6:9, 3:6] = [0.5, 0.0, 0.38]
    observations[6:9, 0:3] = [0.5, 0.0, 0.58]
    observations[6:9, 6:9] = observations[6:9, 3:6] - observations[6:9, 0:3]
    observations[6:9, 25:28] = observations[6:9, 3:6]
    config = LossLabelConfig(
        forecast_horizon_steps=4,
        minimum_verified_lift_m=0.05,
        relative_drop_m=0.05,
        physical_separation_m=0.04,
        sustained_steps=3,
    )

    labels = derive_loss_of_grasp_labels(
        trajectory_id="root-2000--clean",
        root_scene_id="root-2000",
        split="train",
        branch_role="clean",
        event_kind="none",
        arrays=arrays,
        config=config,
    )

    onset = next(row for row in labels if row["label_kind"] == "loss_of_grasp_onset")
    forecasts = [row for row in labels if row["label_kind"] == "loss_of_grasp_forecast"]
    assert onset["onset_state_index"] == 6
    assert onset["confirmation_state_index"] == 8
    assert all(row["state_index"] < onset["onset_state_index"] for row in forecasts)
    assert any(row["target"] is True for row in forecasts)
    assert all(row["state_index"] + 4 <= len(observations) - 1 for row in forecasts)

    arrays["event_active"][4] = True
    censored = derive_loss_of_grasp_labels(
        trajectory_id="root-2000--clean",
        root_scene_id="root-2000",
        split="train",
        branch_role="clean",
        event_kind="gripper_open",
        arrays=arrays,
        config=config,
    )
    assert not any(
        row["state_index"] <= 4 < row["state_index"] + 4
        for row in censored
        if row["label_kind"] == "loss_of_grasp_forecast"
    )


def test_loss_label_censors_keep_missed_grasp_timeout_and_intentional_release_distinct() -> None:
    arrays = _arrays(steps=14)
    config = LossLabelConfig()
    missed = derive_loss_of_grasp_labels(
        trajectory_id="root-2000--missed",
        root_scene_id="root-2000",
        split="train",
        branch_role="clean",
        event_kind="none",
        arrays=arrays,
        config=config,
        episode_failure_stage="lift",
    )
    missed_reasons = {row["censor_reason"] for row in missed if row["label_kind"] == "loss_of_grasp_censor"}
    assert missed_reasons == {"missed_initial_grasp", "task_timeout"}
    assert not any(row["label_kind"] == "loss_of_grasp_forecast" for row in missed)

    arrays["verified_lift"][2:] = True
    arrays["observations"][2:, 3:6] = [0.5, 0.0, 0.50]
    arrays["observations"][2:, 0:3] = [0.5, 0.0, 0.58]
    arrays["observations"][2:, 6:9] = arrays["observations"][2:, 3:6] - arrays["observations"][2:, 0:3]
    arrays["observations"][2:, 25:28] = arrays["observations"][2:, 3:6]
    released = derive_loss_of_grasp_labels(
        trajectory_id="root-2000--intentional-release",
        root_scene_id="root-2000",
        split="train",
        branch_role="intentional_release",
        event_kind="gripper_open",
        arrays=arrays,
        config=config,
        branch_step=2,
    )
    assert [row["censor_reason"] for row in released] == ["intentional_release"]


def test_episode_store_validates_alignment_and_resumes_without_duplicate_records(tmp_path: Path) -> None:
    split_manifest = build_split_manifest(seed_start=2000, pool_size=100, heldout_count=4)
    root = next(row for row in split_manifest["roots"] if row["split"] == "train")
    store = EpisodeStore(tmp_path / "pilot", _store_metadata(), split_manifest)
    record = {
        "trajectory_id": deterministic_episode_id(root["root_scene_id"], "clean", "clean"),
        "root_scene_id": root["root_scene_id"],
        "seed": root["seed"],
        "split": "train",
        "branch_role": "clean",
        "phase": "clean",
        "branch_step": None,
        "parent_id": None,
        "event": None,
        "episode_outcome": {"study_success": True},
    }
    arrays = _arrays()

    assert store.write_episode(record, arrays)
    resumed = EpisodeStore(tmp_path / "pilot", _store_metadata(), split_manifest, resume=True)
    assert not resumed.write_episode(record, arrays)
    manifest_lines = (tmp_path / "pilot" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(manifest_lines) == 1
    saved = json.loads(manifest_lines[0])
    assert saved["trajectory_id"] == record["trajectory_id"]
    assert saved["transition_count"] == 2
    assert saved["observation_count"] == 3

    broken = _arrays()
    broken["observations"] = np.zeros((2, 31), dtype=np.float32)
    with pytest.raises(ValueError, match=r"T\+1"):
        resumed.write_episode({**record, "trajectory_id": "bad-alignment"}, broken)