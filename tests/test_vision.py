from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from rewind.control_config import load_controller_config
from rewind.study.vision import (
    CameraCalibration,
    CameraExtrinsicGuard,
    CameraTrack,
    CausalTrackHistory,
    RGBDCubeTracker,
    TrackEstimate,
    VisionSettings,
    VisionStudyError,
    _assign_seed_split,
    _seed_split_manifest,
    _atomic_json,
    _largest_components,
    _occlude_at_last_pixel,
    _save_rgb_sample,
    _validate_seed_split_manifest,
    backproject_pixel_depth,
    bounded_vision_fallback,
    extract_public_proprioception,
    fuse_camera_tracks,
    hybrid_fetch_state,
    make_camera_calibration,
    project_world_point,
    select_delayed_estimate,
    verify_projection_round_trip,
    vision_model_input,
    _relative_viewer_artifacts,
    _write_viewer_case,
)
from rewind.controller import ScriptedFetchController


def _calibration(name: str = "test") -> CameraCalibration:
    return make_camera_calibration(
        name,
        80,
        80,
        60.0,
        (0.0, 0.0, 0.0),
        np.eye(3),
        "test calibration",
    )


def _valid_estimate(position: tuple[float, float, float] = (1.3, 0.7, 0.45), index: int = 0) -> TrackEstimate:
    return TrackEstimate(
        position,
        (0.0, 0.0, 0.0),
        0.9,
        0.005,
        index * 0.04,
        True,
        2,
        {"camera_a": (20.0, 20.0), "camera_b": (21.0, 20.0)},
        "test",
    )


def _reference_components(mask: np.ndarray, minimum_pixels: int) -> list[set[tuple[int, int]]]:
    remaining = {tuple(int(value) for value in point) for point in np.argwhere(mask)}
    components: list[set[tuple[int, int]]] = []
    while remaining:
        seed = remaining.pop()
        pending = [seed]
        component = {seed}
        while pending:
            row, column = pending.pop()
            for row_delta in (-1, 0, 1):
                for column_delta in (-1, 0, 1):
                    neighbor = (row + row_delta, column + column_delta)
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        component.add(neighbor)
                        pending.append(neighbor)
        if len(component) >= minimum_pixels:
            components.append(component)
    return components


def test_projection_roundtrip_pixel_origin_and_axis_signs() -> None:
    calibration = _calibration()
    checks = verify_projection_round_trip(calibration)
    assert checks["passed"]
    assert checks["round_trip_max_error_m"] < 1e-10
    u, v, depth = project_world_point(calibration, (0.1, -0.05, -1.0))
    recovered = backproject_pixel_depth(calibration, u, v, depth)
    assert np.allclose(recovered, [0.1, -0.05, -1.0], atol=1e-10)
    assert u > calibration.cx_px
    assert v > calibration.cy_px


def test_camera_calibration_guard_rejects_translation_and_accepts_small_drift() -> None:
    baseline = _calibration("camera")
    guard = CameraExtrinsicGuard({"camera": baseline})
    unchanged, unchanged_delta = guard.check(baseline)
    assert unchanged
    assert unchanged_delta["translation_m"] == 0.0
    shifted = make_camera_calibration(
        "camera", 80, 80, 60.0, (0.02, 0.0, 0.0), np.eye(3), "shifted"
    )
    accepted, delta = guard.check(shifted)
    assert not accepted
    assert delta["translation_m"] == pytest.approx(0.02)


def test_camera_guard_accepts_only_small_freshly_calibrated_motion() -> None:
    baseline = _calibration("camera")
    guard = CameraExtrinsicGuard({"camera": baseline})
    shifted = make_camera_calibration(
        "camera", 80, 80, 60.0, (0.03, 0.0, 0.0), np.eye(3), "per-frame calibration"
    )
    accepted, delta = guard.accept_frame_calibration(
        shifted, maximum_translation_m=0.05, maximum_rotation_deg=5.0
    )
    assert accepted
    assert delta["translation_m"] == pytest.approx(0.03)

    far_shift = make_camera_calibration(
        "camera", 80, 80, 60.0, (0.20, 0.0, 0.0), np.eye(3), "per-frame calibration"
    )
    accepted, _ = guard.accept_frame_calibration(
        far_shift, maximum_translation_m=0.05, maximum_rotation_deg=5.0
    )
    assert not accepted


def test_run_length_components_match_eight_connected_reference() -> None:
    rng = np.random.default_rng(451)
    masks = [np.zeros((12, 15), dtype=bool), rng.random((12, 15)) < 0.28]
    masks[0][0, 0] = True
    masks[0][1, 1] = True
    masks[0][5:8, 8:12] = True
    masks[0][10, 14] = True
    for mask in masks:
        for minimum_pixels in (1, 3, 8):
            actual = _largest_components(mask, minimum_pixels)
            actual_components = {frozenset(map(tuple, component)) for component in actual}
            expected_components = {frozenset(component) for component in _reference_components(mask, minimum_pixels)}
            assert actual_components == expected_components
            assert [len(component) for component in actual] == sorted(
                (len(component) for component in expected_components), reverse=True
            )


def test_run_length_components_reject_nondimensional_masks() -> None:
    with pytest.raises(ValueError, match="two-dimensional"):
        _largest_components(np.ones(4, dtype=bool), 1)


def test_tracker_profile_reports_stages_without_changing_estimate() -> None:
    settings = VisionSettings.load()
    tracker = RGBDCubeTracker(settings)
    calibration = _calibration()
    rgb = np.full((calibration.height, calibration.width, 3), 255, dtype=np.uint8)
    depth = np.full((calibration.height, calibration.width), 1.0, dtype=np.float64)
    expected = tracker.track(rgb, depth, calibration, prior_position_world_m=None, initial_scene=True)
    timings: dict[str, float] = {}
    actual = tracker.track(
        rgb,
        depth,
        calibration,
        prior_position_world_m=None,
        initial_scene=True,
        profile_timings_ms=timings,
    )
    assert actual == expected
    assert set(timings) == {
        "frame_prepare_ms",
        "backprojection_ms",
        "mask_construction_ms",
        "component_labeling_ms",
        "candidate_scoring_ms",
    }
    assert all(value >= 0.0 and np.isfinite(value) for value in timings.values())


def test_causal_track_history_predicts_brief_occlusion_then_abstains() -> None:
    history = CausalTrackHistory(
        control_period_s=0.04,
        maximum_prediction_steps=3,
        uncertainty_growth_m_per_step=0.005,
        maximum_uncertainty_m=0.03,
    )
    first = TrackEstimate((1.0, 0.5, 0.45), (0.0, 0.0, 0.0), 0.9, 0.005, 0.0, True, 2, {}, "measurement")
    second = TrackEstimate((1.01, 0.5, 0.45), (0.0, 0.0, 0.0), 0.9, 0.005, 0.04, True, 2, {}, "measurement")
    history.update(first)
    measured = history.update(second)
    assert measured.velocity_world_m_s[0] == pytest.approx(0.25)

    missing = TrackEstimate(None, (0.0, 0.0, 0.0), 0.0, float("inf"), 0.08, False, 0, {}, "occluded")
    predicted = history.update(missing)
    assert predicted.valid
    assert predicted.position_world_m == pytest.approx((1.02, 0.5, 0.45))
    assert predicted.prediction_steps == 1
    assert predicted.uncertainty_m == pytest.approx(0.01)

    second_missing = replace(missing, timestamp_s=0.12)
    assert history.update(second_missing).prediction_steps == 2
    third_missing = replace(missing, timestamp_s=0.16)
    assert history.update(third_missing).prediction_steps == 3
    expired = history.update(replace(missing, timestamp_s=0.20))
    assert not expired.valid
    assert expired.reason == "prediction_horizon_exceeded"


def test_public_proprioception_ignores_all_privileged_cube_fields() -> None:
    observation = np.zeros(25, dtype=np.float64)
    observation[0:3] = [1.2, 0.7, 0.6]
    observation[9:11] = [0.02, 0.02]
    observation[20:23] = [0.001, -0.002, 0.003]
    observation[23:25] = [0.0002, -0.0002]
    first = {
        "observation": observation.copy(),
        "desired_goal": np.asarray([1.4, 0.8, 0.7]),
        "achieved_goal": np.asarray([1.2, 0.7, 0.6]),
    }
    changed = {
        "observation": observation.copy(),
        "desired_goal": np.asarray([1.4, 0.8, 0.7]),
        "achieved_goal": np.asarray([-500.0, 1000.0, 90.0]),
    }
    changed["observation"][3:9] = np.nan
    changed["observation"][11:20] = 123456.0
    p1 = extract_public_proprioception(first, 0.04)
    p2 = extract_public_proprioception(changed, 0.04)
    assert p1 == p2

    estimate = _valid_estimate()
    state1 = hybrid_fetch_state(p1, estimate)
    state2 = hybrid_fetch_state(p2, estimate)
    assert np.array_equal(vision_model_input(state1), vision_model_input(state2))
    assert np.allclose(state1.object_relative_position, np.asarray(estimate.position_world_m) - state1.gripper_position)
    assert state1.achieved_goal.tolist() == list(estimate.position_world_m)


def test_same_sensory_state_produces_same_scripted_action_after_truth_perturbation() -> None:
    settings = VisionSettings.load()
    observation = np.zeros(25, dtype=np.float64)
    observation[0:3] = [1.3, 0.7, 0.55]
    observation[9:11] = [0.02, 0.02]
    observation[20:23] = [0.0, 0.0, 0.0]
    observation[23:25] = [0.0, 0.0]
    public = {
        "observation": observation,
        "desired_goal": np.asarray([1.4, 0.8, 0.7]),
        "achieved_goal": np.asarray([1.3, 0.7, 0.55]),
    }
    modified = {
        "observation": observation.copy(),
        "desired_goal": public["desired_goal"].copy(),
        "achieved_goal": np.asarray([700.0, -300.0, 999.0]),
    }
    modified["observation"][3:9] = [-10.0, 100.0, 7.0, 5.0, 6.0, 7.0]
    modified["observation"][11:20] = np.arange(9, dtype=np.float64) * -700.0
    p1 = extract_public_proprioception(public, 0.04)
    p2 = extract_public_proprioception(modified, 0.04)
    estimate = _valid_estimate((1.38, 0.66, 0.43))
    state1, state2 = hybrid_fetch_state(p1, estimate), hybrid_fetch_state(p2, estimate)
    config = load_controller_config(Path(__file__).resolve().parents[1] / "configs" / "controller.toml")
    action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
    c1 = ScriptedFetchController(config, state1, action_space, 0.05)
    c2 = ScriptedFetchController(config, state2, action_space, 0.05)
    action1, action2 = c1.act(state1), c2.act(state2)
    assert np.array_equal(action1, action2)
    assert vision_model_input(state1).shape == (31,)
    assert settings.frame_rate_hz == 25


def test_rgbd_tracker_uses_depth_and_cube_half_size_prior() -> None:
    settings = replace(
        VisionSettings.load(),
        width=80,
        height=80,
        table_top_z_m=-1.05,
        workspace_x_m=(-1.0, 1.0),
        workspace_y_m=(-1.0, 1.0),
        minimum_component_pixels=8,
        minimum_valid_views=1,
    )
    calibration = _calibration()
    rgb = np.full((80, 80, 3), 220, dtype=np.uint8)
    rgb[35:45, 35:45] = 20
    depth = np.ones((80, 80), dtype=np.float32)
    tracker = RGBDCubeTracker(settings)
    track = tracker.track(rgb, depth, calibration, prior_position_world_m=None)
    assert track.valid
    assert track.position_world_m is not None
    assert track.position_world_m[2] == pytest.approx(-1.025, abs=1e-6)
    assert abs(track.position_world_m[0]) < 0.01
    assert abs(track.position_world_m[1]) < 0.01
    assert track.pixel_count == 100


def test_rgbd_tracker_keeps_visible_cube_pixels_when_occluder_invalidates_local_depth() -> None:
    settings = replace(
        VisionSettings.load(),
        width=80,
        height=80,
        table_top_z_m=-1.05,
        workspace_x_m=(-1.0, 1.0),
        workspace_y_m=(-1.0, 1.0),
        minimum_component_pixels=8,
        minimum_valid_views=1,
    )
    calibration = _calibration()
    rgb = np.full((80, 80, 3), 220, dtype=np.uint8)
    rgb[35:45, 35:45] = 20
    depth = np.ones((80, 80), dtype=np.float32)

    class View:
        pass

    view = View()
    view.rgb = rgb
    view.depth_m = depth
    view.calibration = calibration
    view.segmentation = None
    occluded = _occlude_at_last_pixel(view, (40.0, 40.0), 3)
    track = RGBDCubeTracker(settings).track(
        occluded.rgb,
        occluded.depth_m,
        calibration,
        prior_position_world_m=(0.0, 0.0, -1.025),
    )
    assert track.valid
    assert 8 <= track.pixel_count < 100
    assert track.position_world_m == pytest.approx((0.0, 0.0, -1.025), abs=0.01)


def test_initial_scene_filter_rejects_nearby_robot_contour_above_table() -> None:
    settings = replace(
        VisionSettings.load(),
        width=80,
        height=80,
        table_top_z_m=-1.05,
        workspace_x_m=(-1.0, 1.0),
        workspace_y_m=(-1.0, 1.0),
        minimum_component_pixels=8,
        minimum_valid_views=1,
    )
    calibration = _calibration()
    rgb = np.full((80, 80, 3), 220, dtype=np.uint8)
    rgb[8:24, 8:24] = 15
    rgb[35:45, 35:45] = 20
    depth = np.ones((80, 80), dtype=np.float32)
    depth[8:24, 8:24] = 0.5
    track = RGBDCubeTracker(settings).track(
        rgb,
        depth,
        calibration,
        prior_position_world_m=None,
        initial_scene=True,
    )
    assert track.valid
    assert track.position_world_m is not None
    assert track.position_world_m[2] == pytest.approx(-1.025, abs=1e-6)
    assert track.pixel_count == 100

    prior_track = RGBDCubeTracker(settings).track(
        rgb,
        depth,
        calibration,
        prior_position_world_m=(0.0, 0.0, -1.025),
    )
    assert prior_track.valid
    assert prior_track.position_world_m == pytest.approx(track.position_world_m)
    assert 50 < prior_track.pixel_count < 100


def test_two_view_fusion_abstains_on_disagreement_and_missing_camera() -> None:
    settings = replace(VisionSettings.load(), maximum_camera_disagreement_m=0.03)
    first = CameraTrack("a", (1.0, 0.0, 0.5), (10.0, 10.0), 0.8, 0.005, 60, True, "visible")
    second = CameraTrack("b", (1.1, 0.0, 0.5), (20.0, 20.0), 0.8, 0.005, 60, True, "visible")
    disagreement = fuse_camera_tracks([first, second], settings, 0.0)
    assert not disagreement.valid
    prior_consistent = fuse_camera_tracks(
        [first, second],
        settings,
        0.04,
        prior_position_world_m=(1.01, 0.0, 0.5),
    )
    assert prior_consistent.valid
    assert prior_consistent.valid_camera_count == 1
    assert prior_consistent.reason == "single_view_prior_consistent"
    assert prior_consistent.position_world_m == first.position_world_m
    assert prior_consistent.uncertainty_m == pytest.approx(settings.single_view_uncertainty_floor_m)
    missing = CameraTrack("b", None, None, 0.0, float("inf"), 0, False, "occluded")
    single_view = fuse_camera_tracks([first, missing], settings, 0.0)
    assert not single_view.valid
    assert single_view.reason == "insufficient_visible_views"


def test_occlusion_and_sensor_age_cause_safe_abstention() -> None:
    view_rgb = np.full((80, 80, 3), 100, dtype=np.uint8)
    view_depth = np.full((80, 80), 1.0, dtype=np.float32)

    class View:
        rgb = view_rgb
        depth_m = view_depth
        calibration = _calibration()
        segmentation = None

    occluded = _occlude_at_last_pixel(View(), (40.0, 40.0), 10)
    assert np.isnan(occluded.depth_m[40, 40])
    assert occluded.rgb[40, 40].tolist() == [220, 220, 220]
    old = _valid_estimate(index=0)
    newest = _valid_estimate(index=1)
    assert not select_delayed_estimate([old, newest], 1, 1, 0).valid
    assert select_delayed_estimate([old, newest], 1, 1, 1).valid
    action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
    fallback = bounded_vision_fallback(action_space, -0.5)
    assert fallback.tolist() == [0.0, 0.0, 0.0, -0.5]


def test_seed_split_is_stable_and_sealed_bucket_exists() -> None:
    first = [_assign_seed_split(seed) for seed in range(98_000_000, 98_000_200)]
    second = [_assign_seed_split(seed) for seed in range(98_000_000, 98_000_200)]
    assert first == second
    assert set(first) == {"train", "validation", "test_sealed"}


def test_seed_split_manifest_checksum_and_tamper_detection() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = _seed_split_manifest(VisionSettings.load(), root)
    _validate_seed_split_manifest(manifest)
    manifest["roots"][0]["root_scene_id"] = "tampered-root-id"
    with pytest.raises(VisionStudyError, match="checksum mismatch"):
        _validate_seed_split_manifest(manifest)


def test_viewer_artifact_paths_are_resolved_without_string_path_assumptions(tmp_path) -> None:
    episode = {
        "root_scene_id": "vision-root-98000001",
        "root_seed": 98000001,
        "condition": "clean",
        "policy_id": "camera_baseline",
    }
    steps = [
        {
            "state_index": 0,
            "elapsed_seconds": 0.0,
            "estimated_object_position_world_m": [1.2, 0.6, 0.45],
            "object_position_world_m_evaluator_only": [1.2, 0.6, 0.45],
            "segmentation_reference_positions_evaluator_only": {},
            "track_valid": True,
            "track_uncertainty_m": 0.005,
            "fallback": False,
            "recovery_skill_policy_visible": None,
            "requested_action": [0.0, 0.0, 0.0, -0.5],
        }
    ]
    artifacts = _write_viewer_case(tmp_path, episode, steps)
    relative = _relative_viewer_artifacts(tmp_path.parent, artifacts)
    assert set(relative) == {"viewer_case", "trajectory_plot"}
    assert all((tmp_path.parent / path).is_file() for path in relative.values())


def test_atomic_artifact_writer_normalizes_numpy_scalars_without_nonfinite_values(tmp_path) -> None:
    path = tmp_path / "manifest.json"
    _atomic_json(path, {"flag": np.bool_(True), "count": np.int64(3)})
    import json

    assert json.loads(path.read_text(encoding="utf-8")) == {"flag": True, "count": 3}


def test_rgb_sample_writer_saves_an_rgb_png_without_deprecated_mode_argument(tmp_path) -> None:
    import struct
    import zlib

    path = tmp_path / "sample.png"
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    rgb[:, :, 0] = 220
    assert _save_rgb_sample(path, rgb)
    payload = path.read_bytes()
    assert payload[:8] == b"\x89PNG\r\n\x1a\n"
    offset = 8
    chunks: dict[bytes, list[bytes]] = {}
    while offset < len(payload):
        length = struct.unpack(">I", payload[offset : offset + 4])[0]
        chunk_type = payload[offset + 4 : offset + 8]
        chunk_data = payload[offset + 8 : offset + 8 + length]
        crc = struct.unpack(">I", payload[offset + 8 + length : offset + 12 + length])[0]
        assert crc == zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        chunks.setdefault(chunk_type, []).append(chunk_data)
        offset += length + 12
    assert struct.unpack(">IIBBBBB", chunks[b"IHDR"][0]) == (8, 8, 8, 2, 0, 0, 0)
    decoded = zlib.decompress(b"".join(chunks[b"IDAT"]))
    assert decoded[:4] == b"\x00\xdc\x00\x00"
    assert chunks[b"IEND"] == [b""]
