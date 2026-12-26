from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from rewind.replay_viewer import (
    REPLAY_DEMO_SCHEMA_ID,
    ReplayViewerError,
    branch_state_at,
    recompute_cache_key,
    validate_demo_bundle,
)


def _branch_arrays(state_count: int) -> dict[str, np.ndarray]:
    observations = np.zeros((state_count, 31), dtype=np.float32)
    observations[:, 0] = np.arange(state_count, dtype=np.float32) * 0.01
    observations[:, 2] = 0.5
    observations[:, 3] = 0.1 + np.arange(state_count, dtype=np.float32) * 0.01
    observations[:, 5] = 0.45
    observations[:, 28:31] = [0.6, 0.0, 0.5]
    transitions = state_count - 1
    return {
        "observations": observations,
        "requested_actions": np.zeros((transitions, 4), dtype=np.float32),
        "applied_actions": np.zeros((transitions, 4), dtype=np.float32),
        "rewards": np.zeros(transitions, dtype=np.float32),
        "terminated": np.zeros(transitions, dtype=np.bool_),
        "truncated": np.zeros(transitions, dtype=np.bool_),
        "native_is_success": np.zeros(transitions, dtype=np.bool_),
        "controller_stages": np.full(transitions, "transport"),
        "recovery_skills": np.full(transitions, "CONTINUE"),
        "event_active": np.zeros(transitions, dtype=np.bool_),
        "verified_lift": np.ones(state_count, dtype=np.bool_),
    }


def _write_bundle(directory: Path, *, short_alternative: bool = False) -> Path:
    episode_directory = directory / "episodes"
    episode_directory.mkdir(parents=True)
    branches = {}
    for side, state_count in (("baseline", 3), ("recovery", 2 if short_alternative else 3)):
        relative = f"episodes/{side}.npz"
        target = directory / relative
        np.savez_compressed(target, **_branch_arrays(state_count))
        branches[side] = {
            "trajectory_id": f"root-0002000--{side}",
            "policy": "scripted_baseline" if side == "baseline" else "reactive_recovery",
            "arrays_file": relative,
            "arrays_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "study_outcome": {"study_success": side == "recovery"},
            "markers": {"branch_state_index": 1},
        }
    bundle = {
        "schema_id": REPLAY_DEMO_SCHEMA_ID,
        "requested_split": "validation",
        "dataset_store_id": "test-fixture",
        "control_period_s": 0.04,
        "render_mode": "plot_only",
        "render_note": "No matching camera frames are stored. Plot-only replay.",
        "cases": [
            {
                "case_id": "rescue",
                "title": "Recorded rescue",
                "root_scene_id": "root-0002000",
                "seed": 2000,
                "controller_version": "phase01-scripted-v1.1",
                "model_version": None,
                "branch_state_index": 1,
                "disturbance": {"kind": "gripper_open", "event_start_step_1_based": 2},
                "selected_skill": "RETRY_FROM_ABOVE",
                "selection_reason": "Recorded reactive trigger.",
                "baseline_study_success": False,
                "recovery_study_success": True,
                "branches": branches,
            }
        ],
        "benchmark_results": {"title": "Pilot only", "clean_baseline": {"successes": 1, "episodes": 1}},
        "planner_probe": None,
        "recompute": {"status": "unavailable_for_arbitrary_checkpoints", "pending": False},
    }
    bundle_path = directory / "replay-demo.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    return bundle_path


def test_shared_state_index_and_end_of_shorter_branch(tmp_path: Path) -> None:
    bundle_path = _write_bundle(tmp_path, short_alternative=True)
    bundle = validate_demo_bundle(bundle_path)
    case = bundle["cases"][0]
    baseline = np.load(tmp_path / case["branches"]["baseline"]["arrays_file"], allow_pickle=False)
    recovery = np.load(tmp_path / case["branches"]["recovery"]["arrays_file"], allow_pickle=False)
    baseline_arrays = {key: baseline[key] for key in baseline.files}
    recovery_arrays = {key: recovery[key] for key in recovery.files}
    assert branch_state_at(baseline_arrays, 1)[0] == pytest.approx(0.01)
    assert branch_state_at(recovery_arrays, 1)[0] == pytest.approx(0.01)
    assert branch_state_at(baseline_arrays, 2) is not None
    assert branch_state_at(recovery_arrays, 2) is None


def test_corrupt_manifest_is_rejected(tmp_path: Path) -> None:
    manifest = tmp_path / "replay-demo.json"
    manifest.write_text('{"schema_id":', encoding="utf-8")
    with pytest.raises(ReplayViewerError, match="Cannot read JSON"):
        validate_demo_bundle(manifest)


def test_empty_state_is_rejected() -> None:
    with pytest.raises(ReplayViewerError, match="empty or malformed"):
        branch_state_at({"observations": np.empty((0, 31), dtype=np.float32)}, 0)


def test_recompute_cache_key_binds_snapshot_action_horizon_and_model() -> None:
    base = recompute_cache_key("snapshot", [0.1, 0.2, 0.3, -1.0], 10, "model")
    assert base == recompute_cache_key("snapshot", [0.1, 0.2, 0.3, -1.0], 10, "model")
    assert base != recompute_cache_key("snapshot", [0.1, 0.2, 0.3, 1.0], 10, "model")
    assert base != recompute_cache_key("snapshot", [0.1, 0.2, 0.3, -1.0], 11, "model")
    assert base != recompute_cache_key("snapshot", [0.1, 0.2, 0.3, -1.0], 10, "other-model")


def test_streamlit_smoke_and_shared_slider_updates_both_panels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    bundle_path = _write_bundle(tmp_path)
    app_path = Path(__file__).parents[1] / "src" / "rewind" / "viewer_app.py"
    monkeypatch.setenv("REWIND_DEMO_BUNDLE", str(bundle_path))
    app = streamlit_testing.AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception
    assert any("No matching camera frames" in info.value for info in app.info)
    assert len(app.slider) == 1
    app.slider[0].set_value(1).run()
    assert not app.exception
    step_captions = [caption.value for caption in app.caption if "s[1]" in caption.value]
    assert len(step_captions) == 2
    assert all("0.040 s" in caption for caption in step_captions)
