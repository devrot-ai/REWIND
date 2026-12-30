"""Causal RGB-D perception experiment kept separate from frozen Phase 09 code."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import struct
import sys
import time
import tomllib
import uuid
import zlib
from typing import Any, Mapping, Sequence

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import mujoco
import numpy as np

from rewind.config import load_config
from rewind.control_config import load_controller_config
from rewind.controller import ScriptedFetchController
from rewind.environment import make_environment
from rewind.episode_store import feature_vector
from rewind.recovery import RecoverySkill, SkillName
from rewind.state import FetchState


SCHEMA_ID = "rewind-vision-v2-report-v1"
CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "vision-v2.toml"
DEVELOPMENT_SEEDS_PATH = Path(__file__).resolve().parents[3] / "configs" / "development_seeds.json"
EVALUATION_SEEDS_PATH = Path(__file__).resolve().parents[3] / "configs" / "evaluation_seeds.json"
TAPNEXTPP_REVISION = "730cda1c730877cfedbe01bf87fb1cadb78a565d"


class VisionStudyError(RuntimeError):
    """Raised when a vision-v2 input, calibration, or episode gate fails."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(document: Mapping[str, Any]) -> str:
    payload = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return _sha256_bytes(payload)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def _json_dumps(value: Any, **kwargs: Any) -> str:
    return json.dumps(value, default=_json_default, **kwargs)


def _atomic_json(path: Path, document: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(_json_dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, destination)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(_json_dumps(dict(row), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    os.replace(temporary, destination)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    columns = sorted({str(key) for row in rows for key in row})
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: _json_dumps(value, separators=(",", ":"), allow_nan=False)
                    if isinstance(value, (dict, list, tuple))
                    else value
                    for key, value in row.items()
                }
            )
    os.replace(temporary, destination)


@dataclass(frozen=True)
class VisionSettings:
    seed_start: int
    pool_size: int
    train_percent: int
    validation_percent: int
    test_percent: int
    smoke_train_roots: int
    smoke_validation_roots: int
    pilot_train_roots: int
    pilot_validation_roots: int
    minimum_goal_lift_m: float
    width: int
    height: int
    frame_rate_hz: int
    color_max_channel: int
    maximum_depth_m: float
    table_top_z_m: float
    cube_side_m: float
    initial_reset_height_allowance_m: float
    causal_prior_radius_m: float
    minimum_component_pixels: int
    maximum_camera_disagreement_m: float
    maximum_single_view_prior_jump_m: float
    single_view_uncertainty_floor_m: float
    maximum_position_uncertainty_m: float
    maximum_calibrated_camera_translation_m: float
    maximum_calibrated_camera_rotation_deg: float
    maximum_prediction_gap_steps: int
    prediction_uncertainty_growth_m_per_step: float
    minimum_valid_views: int
    workspace_x_m: tuple[float, float]
    workspace_y_m: tuple[float, float]
    secondary_lookat_m: tuple[float, float, float]
    secondary_distance_m: float
    secondary_azimuth_deg: float
    secondary_elevation_deg: float
    sensor_latency_steps: int
    maximum_observation_age_steps: int
    latency_stress_steps: int
    reactive_relative_displacement_m: float
    reactive_dwell_steps: int
    fallback_gripper_action: float
    gripper_open_start_action_index: int
    gripper_open_duration_steps: int
    gripper_open_applied_action: float
    occlusion_start_state_index: int
    occlusion_end_state_index: int
    occlusion_radius_pixels: int
    camera_shift_state_index: int
    camera_shift_lookat_x_m: float
    segmentation_reference_stride: int

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "VisionSettings":
        try:
            with Path(path).open("rb") as file:
                document = tomllib.load(file)
            roots, render, tracking = document["roots"], document["render"], document["tracking"]
            secondary = document["camera"]["secondary"]
            policy, scenarios = document["policy"], document["scenarios"]
            settings = cls(
                seed_start=int(roots["seed_start"]),
                pool_size=int(roots["pool_size"]),
                train_percent=int(roots["train_percent"]),
                validation_percent=int(roots["validation_percent"]),
                test_percent=int(roots["test_percent"]),
                smoke_train_roots=int(roots["smoke_train_roots"]),
                smoke_validation_roots=int(roots["smoke_validation_roots"]),
                pilot_train_roots=int(roots["pilot_train_roots"]),
                pilot_validation_roots=int(roots["pilot_validation_roots"]),
                minimum_goal_lift_m=float(roots["minimum_goal_lift_m"]),
                width=int(render["width"]),
                height=int(render["height"]),
                frame_rate_hz=int(render["frame_rate_hz"]),
                color_max_channel=int(render["color_max_channel"]),
                maximum_depth_m=float(render["maximum_depth_m"]),
                table_top_z_m=float(tracking["table_top_z_m"]),
                cube_side_m=float(tracking["cube_side_m"]),
                initial_reset_height_allowance_m=float(tracking["initial_reset_height_allowance_m"]),
                causal_prior_radius_m=float(tracking["causal_prior_radius_m"]),
                minimum_component_pixels=int(tracking["minimum_component_pixels"]),
                maximum_camera_disagreement_m=float(tracking["maximum_camera_disagreement_m"]),
                maximum_single_view_prior_jump_m=float(tracking["maximum_single_view_prior_jump_m"]),
                single_view_uncertainty_floor_m=float(tracking["single_view_uncertainty_floor_m"]),
                maximum_position_uncertainty_m=float(tracking["maximum_position_uncertainty_m"]),
                maximum_calibrated_camera_translation_m=float(tracking["maximum_calibrated_camera_translation_m"]),
                maximum_calibrated_camera_rotation_deg=float(tracking["maximum_calibrated_camera_rotation_deg"]),
                maximum_prediction_gap_steps=int(tracking["maximum_prediction_gap_steps"]),
                prediction_uncertainty_growth_m_per_step=float(tracking["prediction_uncertainty_growth_m_per_step"]),
                minimum_valid_views=int(tracking["minimum_valid_views"]),
                workspace_x_m=tuple(float(value) for value in tracking["workspace_x_m"]),
                workspace_y_m=tuple(float(value) for value in tracking["workspace_y_m"]),
                secondary_lookat_m=tuple(float(value) for value in secondary["lookat_m"]),
                secondary_distance_m=float(secondary["distance_m"]),
                secondary_azimuth_deg=float(secondary["azimuth_deg"]),
                secondary_elevation_deg=float(secondary["elevation_deg"]),
                sensor_latency_steps=int(policy["sensor_latency_steps"]),
                maximum_observation_age_steps=int(policy["maximum_observation_age_steps"]),
                latency_stress_steps=int(policy["latency_stress_steps"]),
                reactive_relative_displacement_m=float(policy["reactive_relative_displacement_m"]),
                reactive_dwell_steps=int(policy["reactive_dwell_steps"]),
                fallback_gripper_action=float(policy["fallback_gripper_action"]),
                gripper_open_start_action_index=int(scenarios["gripper_open_start_action_index"]),
                gripper_open_duration_steps=int(scenarios["gripper_open_duration_steps"]),
                gripper_open_applied_action=float(scenarios["gripper_open_applied_action"]),
                occlusion_start_state_index=int(scenarios["occlusion_start_state_index"]),
                occlusion_end_state_index=int(scenarios["occlusion_end_state_index"]),
                occlusion_radius_pixels=int(scenarios["occlusion_radius_pixels"]),
                camera_shift_state_index=int(scenarios["camera_shift_state_index"]),
                camera_shift_lookat_x_m=float(scenarios["camera_shift_lookat_x_m"]),
                segmentation_reference_stride=int(scenarios["segmentation_reference_stride"]),
            )
        except (OSError, KeyError, TypeError, ValueError, tomllib.TOMLDecodeError) as error:
            raise VisionStudyError(f"Invalid vision-v2 configuration {path}: {error}") from error
        if settings.train_percent + settings.validation_percent + settings.test_percent != 100:
            raise VisionStudyError("Root split percentages must sum to 100.")
        if settings.width < 64 or settings.height < 64 or settings.frame_rate_hz <= 0:
            raise VisionStudyError("Render dimensions and frame rate are invalid.")
        if (
            settings.minimum_valid_views != 2
            or settings.sensor_latency_steps < 0
            or settings.maximum_observation_age_steps < 0
            or settings.latency_stress_steps < 1
        ):
            raise VisionStudyError("This profile requires both calibrated views and a nonnegative sensor delay.")
        if (
            settings.maximum_calibrated_camera_translation_m <= 0
            or settings.maximum_calibrated_camera_rotation_deg <= 0
            or settings.maximum_prediction_gap_steps < 0
            or settings.prediction_uncertainty_growth_m_per_step < 0
            or settings.maximum_position_uncertainty_m <= 0
            or not math.isfinite(settings.maximum_calibrated_camera_translation_m)
            or not math.isfinite(settings.maximum_calibrated_camera_rotation_deg)
            or not math.isfinite(settings.prediction_uncertainty_growth_m_per_step)
            or not math.isfinite(settings.maximum_position_uncertainty_m)
        ):
            raise VisionStudyError("Camera-motion and bounded prediction settings must be nonnegative and finite.")
        if settings.seed_start < 0 or settings.pool_size <= 0 or settings.seed_start + settings.pool_size > 2**32:
            raise VisionStudyError("Vision seed pool is outside Gymnasium's supported seed range.")
        return settings


@dataclass(frozen=True)
class CameraCalibration:
    name: str
    width: int
    height: int
    fx_px: float
    fy_px: float
    cx_px: float
    cy_px: float
    position_world_m: tuple[float, float, float]
    rotation_world_from_camera: tuple[tuple[float, float, float], ...]
    fovy_deg: float
    calibration_source: str
    pixel_origin: str = "upper-left pixel centers"
    depth_convention: str = "metric camera-axis distance in metres; camera looks along -Z"

    def __post_init__(self) -> None:
        position = np.asarray(self.position_world_m, dtype=np.float64)
        rotation = np.asarray(self.rotation_world_from_camera, dtype=np.float64)
        if (
            self.width <= 0
            or self.height <= 0
            or not np.isfinite((self.fx_px, self.fy_px, self.cx_px, self.cy_px, self.fovy_deg)).all()
            or self.fx_px <= 0
            or self.fy_px <= 0
            or position.shape != (3,)
            or rotation.shape != (3, 3)
            or not np.isfinite(position).all()
            or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0.0)
            or np.linalg.det(rotation) < 0.999
        ):
            raise ValueError("Camera calibration must contain a finite, right-handed rigid transform and intrinsics.")

    @property
    def position(self) -> np.ndarray:
        return np.asarray(self.position_world_m, dtype=np.float64)

    @property
    def rotation(self) -> np.ndarray:
        return np.asarray(self.rotation_world_from_camera, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "resolution_pixels": [self.width, self.height],
            "intrinsics_pixels": {"fx": self.fx_px, "fy": self.fy_px, "cx": self.cx_px, "cy": self.cy_px},
            "position_world_m": list(self.position_world_m),
            "rotation_world_from_camera": [list(row) for row in self.rotation_world_from_camera],
            "fovy_deg": self.fovy_deg,
            "calibration_source": self.calibration_source,
            "pixel_origin": self.pixel_origin,
            "depth_convention": self.depth_convention,
        }


def _rotation_from_forward_up(forward: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = np.asarray(forward, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    corrected_up = np.cross(right, forward)
    corrected_up /= np.linalg.norm(corrected_up)
    return np.column_stack((right, corrected_up, -forward))


def make_camera_calibration(
    name: str,
    width: int,
    height: int,
    fovy_deg: float,
    position_world_m: Sequence[float],
    rotation_world_from_camera: np.ndarray,
    calibration_source: str,
) -> CameraCalibration:
    fovy = math.radians(float(fovy_deg))
    focal = height / (2.0 * math.tan(fovy / 2.0))
    rotation = np.asarray(rotation_world_from_camera, dtype=np.float64)
    return CameraCalibration(
        name=name,
        width=width,
        height=height,
        fx_px=focal,
        fy_px=focal,
        cx_px=(width - 1) / 2.0,
        cy_px=(height - 1) / 2.0,
        position_world_m=tuple(float(value) for value in position_world_m),
        rotation_world_from_camera=tuple(tuple(float(value) for value in row) for row in rotation),
        fovy_deg=float(fovy_deg),
        calibration_source=calibration_source,
    )


def project_world_point(calibration: CameraCalibration, point_world_m: Sequence[float]) -> tuple[float, float, float]:
    point = np.asarray(point_world_m, dtype=np.float64)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("World point must be a finite three-vector.")
    point_camera = calibration.rotation.T @ (point - calibration.position)
    depth = -float(point_camera[2])
    if depth <= 0:
        raise ValueError("Point is behind the calibrated camera plane.")
    u = calibration.cx_px + calibration.fx_px * float(point_camera[0]) / depth
    v = calibration.cy_px - calibration.fy_px * float(point_camera[1]) / depth
    return u, v, depth


def backproject_pixel_depth(
    calibration: CameraCalibration, u_px: float, v_px: float, depth_m: float
) -> np.ndarray:
    values = np.asarray((u_px, v_px, depth_m), dtype=np.float64)
    if not np.isfinite(values).all() or depth_m <= 0:
        raise ValueError("Pixel and camera-axis depth must be finite, with positive depth in metres.")
    point_camera = np.asarray(
        [
            (u_px - calibration.cx_px) * depth_m / calibration.fx_px,
            -(v_px - calibration.cy_px) * depth_m / calibration.fy_px,
            -depth_m,
        ],
        dtype=np.float64,
    )
    return calibration.position + calibration.rotation @ point_camera


def _backproject_pixels(calibration: CameraCalibration, pixels_xy: np.ndarray, depths_m: np.ndarray) -> np.ndarray:
    pixels = np.asarray(pixels_xy, dtype=np.float64)
    depths = np.asarray(depths_m, dtype=np.float64)
    if pixels.ndim != 2 or pixels.shape[1] != 2 or depths.shape != (pixels.shape[0],):
        raise ValueError("Vectorized backprojection expects pixels[N,2] and depths[N].")
    camera_points = np.column_stack(
        (
            (pixels[:, 0] - calibration.cx_px) * depths / calibration.fx_px,
            -(pixels[:, 1] - calibration.cy_px) * depths / calibration.fy_px,
            -depths,
        )
    )
    return camera_points @ calibration.rotation.T + calibration.position


def verify_projection_round_trip(calibration: CameraCalibration) -> dict[str, Any]:
    local_points = np.asarray(
        [[0.0, 0.0, -0.75], [0.08, 0.04, -1.2], [-0.06, 0.09, -2.0], [0.02, -0.07, -1.5]],
        dtype=np.float64,
    )
    world_points = np.asarray(
        [calibration.position + calibration.rotation @ point for point in local_points], dtype=np.float64
    )
    errors = []
    for point_world, point_camera in zip(world_points, local_points, strict=True):
        u, v, depth = project_world_point(calibration, point_world)
        recovered = backproject_pixel_depth(calibration, u, v, depth)
        errors.append(float(np.linalg.norm(recovered - point_world)))
        if not math.isclose(depth, -float(point_camera[2]), rel_tol=0.0, abs_tol=1e-12):
            raise VisionStudyError("Projection round trip changed camera-axis depth.")

    origin = calibration.position + calibration.rotation @ np.asarray([0.0, 0.0, -1.0])
    center_u, center_v, _ = project_world_point(calibration, origin)
    right_u, _, _ = project_world_point(
        calibration, origin + calibration.rotation[:, 0] * 0.02
    )
    _, up_v, _ = project_world_point(calibration, origin + calibration.rotation[:, 1] * 0.02)
    checks = {
        "round_trip_max_error_m": max(errors, default=0.0),
        "pixel_origin_center_error_px": max(abs(center_u - calibration.cx_px), abs(center_v - calibration.cy_px)),
        "positive_camera_x_moves_right": right_u > center_u,
        "positive_camera_y_moves_up": up_v < center_v,
        "depth_is_positive_camera_axis_m": True,
    }
    checks["passed"] = (
        checks["round_trip_max_error_m"] <= 1e-10
        and checks["pixel_origin_center_error_px"] <= 1e-10
        and checks["positive_camera_x_moves_right"]
        and checks["positive_camera_y_moves_up"]
    )
    return checks


@dataclass(frozen=True)
class CameraTrack:
    camera_name: str
    position_world_m: tuple[float, float, float] | None
    pixel_xy: tuple[float, float] | None
    confidence: float
    uncertainty_m: float
    pixel_count: int
    valid: bool
    reason: str


@dataclass(frozen=True)
class TrackEstimate:
    position_world_m: tuple[float, float, float] | None
    velocity_world_m_s: tuple[float, float, float]
    confidence: float
    uncertainty_m: float
    timestamp_s: float
    valid: bool
    valid_camera_count: int
    camera_points_xy: Mapping[str, tuple[float, float] | None]
    reason: str
    prediction_steps: int = 0


def _largest_components(mask: np.ndarray, minimum_pixels: int) -> list[np.ndarray]:
    binary = np.asarray(mask, dtype=np.bool_)
    if binary.ndim != 2:
        raise ValueError("Connected-component masks must be two-dimensional.")
    if binary.size == 0 or not np.any(binary):
        return []

    parents: list[int] = []
    runs: list[tuple[int, int, int, int]] = []
    previous_row: list[tuple[int, int, int]] = []

    def find(label: int) -> int:
        while parents[label] != label:
            parents[label] = parents[parents[label]]
            label = parents[label]
        return label

    def join(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    active_rows = np.flatnonzero(np.any(binary, axis=1))
    previous_row_index: int | None = None
    for row_index_value in active_rows:
        row_index = int(row_index_value)
        row = binary[row_index]
        if previous_row_index is None or row_index != previous_row_index + 1:
            previous_row = []
        padded = np.empty(row.size + 2, dtype=np.int8)
        padded[0] = 0
        padded[-1] = 0
        padded[1:-1] = row
        edges = np.diff(padded)
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1) - 1
        current_row: list[tuple[int, int, int]] = []
        previous_start_index = 0
        for start_value, end_value in zip(starts, ends, strict=True):
            start = int(start_value)
            end = int(end_value)
            label = len(parents)
            parents.append(label)
            while (
                previous_start_index < len(previous_row)
                and previous_row[previous_start_index][1] < start - 1
            ):
                previous_start_index += 1
            previous_index = previous_start_index
            while previous_index < len(previous_row) and previous_row[previous_index][0] <= end + 1:
                join(label, previous_row[previous_index][2])
                previous_index += 1
            current_row.append((start, end, label))
            runs.append((row_index, start, end, label))
        previous_row = current_row
        previous_row_index = row_index

    grouped_runs: dict[int, list[tuple[int, int, int]]] = {}
    for row, start, end, label in runs:
        grouped_runs.setdefault(find(label), []).append((row, start, end))

    components: list[np.ndarray] = []
    for component_runs in grouped_runs.values():
        pixel_count = sum(end - start + 1 for _, start, end in component_runs)
        if pixel_count < minimum_pixels:
            continue
        component = np.empty((pixel_count, 2), dtype=np.int64)
        offset = 0
        for row, start, end in component_runs:
            width = end - start + 1
            component[offset : offset + width, 0] = row
            component[offset : offset + width, 1] = np.arange(start, end + 1, dtype=np.int64)
            offset += width
        components.append(component)
    return sorted(components, key=len, reverse=True)


class RGBDCubeTracker:
    """Causal dark-contour RGB-D tracker; center correction uses the fixed cube-size prior."""

    def __init__(self, settings: VisionSettings) -> None:
        self.settings = settings

    def track(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        calibration: CameraCalibration,
        *,
        prior_position_world_m: Sequence[float] | None,
        initial_scene: bool = False,
        profile_timings_ms: dict[str, float] | None = None,
    ) -> CameraTrack:
        if profile_timings_ms is not None:
            profile_timings_ms.clear()
            stage_started_ns = time.perf_counter_ns()
        color = np.asarray(rgb)
        depth = np.asarray(depth_m, dtype=np.float64)
        if color.shape != (calibration.height, calibration.width, 3) or depth.shape != color.shape[:2]:
            return self._missing(calibration.name, "rgb_depth_shape_mismatch")
        if color.dtype != np.uint8:
            return self._missing(calibration.name, "rgb_invalid")

        row_grid, column_grid = np.indices(depth.shape)
        pixels = np.column_stack((column_grid.ravel(), row_grid.ravel()))
        flat_depth = depth.ravel()
        if profile_timings_ms is not None:
            profile_timings_ms["frame_prepare_ms"] = (time.perf_counter_ns() - stage_started_ns) / 1_000_000.0
            stage_started_ns = time.perf_counter_ns()
        world = _backproject_pixels(calibration, pixels, flat_depth)
        world_image = world.reshape(calibration.height, calibration.width, 3)
        if profile_timings_ms is not None:
            profile_timings_ms["backprojection_ms"] = (time.perf_counter_ns() - stage_started_ns) / 1_000_000.0
            stage_started_ns = time.perf_counter_ns()
        valid = (
            np.isfinite(depth)
            & (color.max(axis=2) <= self.settings.color_max_channel)
            & (depth > 0.10)
            & (depth <= self.settings.maximum_depth_m)
            & (world_image[:, :, 0] >= self.settings.workspace_x_m[0])
            & (world_image[:, :, 0] <= self.settings.workspace_x_m[1])
            & (world_image[:, :, 1] >= self.settings.workspace_y_m[0])
            & (world_image[:, :, 1] <= self.settings.workspace_y_m[1])
            & (world_image[:, :, 2] >= self.settings.table_top_z_m - 0.012)
            & (world_image[:, :, 2] <= self.settings.table_top_z_m + 0.60)
        )
        prior = None if prior_position_world_m is None else np.asarray(prior_position_world_m, dtype=np.float64)
        if prior is not None:
            if prior.shape != (3,) or not np.isfinite(prior).all():
                return self._missing(calibration.name, "invalid_causal_prior")
            valid &= np.linalg.norm(world_image - prior[None, None, :], axis=2) <= self.settings.causal_prior_radius_m
        elif initial_scene:
            valid &= world_image[:, :, 2] <= (
                self.settings.table_top_z_m + self.settings.initial_reset_height_allowance_m
            )

        if profile_timings_ms is not None:
            profile_timings_ms["mask_construction_ms"] = (time.perf_counter_ns() - stage_started_ns) / 1_000_000.0
            stage_started_ns = time.perf_counter_ns()
        components = _largest_components(valid, self.settings.minimum_component_pixels)
        if profile_timings_ms is not None:
            profile_timings_ms["component_labeling_ms"] = (time.perf_counter_ns() - stage_started_ns) / 1_000_000.0
            stage_started_ns = time.perf_counter_ns()
        candidates: list[tuple[float, np.ndarray, np.ndarray]] = []
        for component in components:
            row_column = component
            points = world_image[row_column[:, 0], row_column[:, 1]]
            if len(points) < self.settings.minimum_component_pixels:
                continue
            top_quantile = float(np.quantile(points[:, 2], 0.98))
            top_rows = points[:, 2] >= top_quantile - max(0.004, self.settings.cube_side_m * 0.12)
            top_points = points[top_rows]
            if len(top_points) < 3:
                continue
            center = np.asarray(
                [
                    float(np.median(top_points[:, 0])),
                    float(np.median(top_points[:, 1])),
                    top_quantile - self.settings.cube_side_m / 2.0,
                ],
                dtype=np.float64,
            )
            score = float(len(component))
            if prior is not None:
                distance = float(np.linalg.norm(center - prior))
                score /= (0.02 + distance) ** 2
            candidates.append((score, center, row_column))

        if profile_timings_ms is not None:
            profile_timings_ms["candidate_scoring_ms"] = (time.perf_counter_ns() - stage_started_ns) / 1_000_000.0
        if not candidates:
            return self._missing(calibration.name, "no_visible_cube_component")
        _, center, selected = max(candidates, key=lambda item: item[0])
        pixel_xy = (float(np.median(selected[:, 1])), float(np.median(selected[:, 0])))
        confidence = min(1.0, len(selected) / 120.0)
        uncertainty = 0.004 + (1.0 - confidence) * 0.018
        return CameraTrack(
            camera_name=calibration.name,
            position_world_m=tuple(float(value) for value in center),
            pixel_xy=pixel_xy,
            confidence=confidence,
            uncertainty_m=uncertainty,
            pixel_count=len(selected),
            valid=True,
            reason="causal_rgbd_dark_contour",
        )

    def track_privileged_segmentation(
        self,
        segmentation: np.ndarray,
        depth_m: np.ndarray,
        calibration: CameraCalibration,
        object_geom_id: int,
    ) -> CameraTrack:
        values = np.asarray(segmentation)
        if values.shape != (calibration.height, calibration.width, 2):
            return self._missing(calibration.name, "segmentation_shape_mismatch")
        object_mask = (values[:, :, 0] == object_geom_id) & (
            values[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        )
        return self._track_mask(object_mask, depth_m, calibration, "privileged_geom_segmentation")

    def _track_mask(
        self, mask: np.ndarray, depth_m: np.ndarray, calibration: CameraCalibration, label: str
    ) -> CameraTrack:
        depth = np.asarray(depth_m, dtype=np.float64)
        valid = (
            np.asarray(mask, dtype=bool)
            & np.isfinite(depth)
            & (depth > 0.10)
            & (depth <= self.settings.maximum_depth_m)
        )
        rows, columns = np.nonzero(valid)
        if len(rows) < self.settings.minimum_component_pixels:
            return self._missing(calibration.name, "reference_mask_empty")
        points = _backproject_pixels(
            calibration,
            np.column_stack((columns, rows)),
            depth[rows, columns],
        )
        top_quantile = float(np.quantile(points[:, 2], 0.98))
        top = points[:, 2] >= top_quantile - max(0.004, self.settings.cube_side_m * 0.12)
        if int(top.sum()) < 3:
            return self._missing(calibration.name, "reference_top_surface_missing")
        center = np.asarray(
            [
                float(np.median(points[top, 0])),
                float(np.median(points[top, 1])),
                top_quantile - self.settings.cube_side_m / 2.0,
            ]
        )
        return CameraTrack(
            camera_name=calibration.name,
            position_world_m=tuple(float(value) for value in center),
            pixel_xy=(float(np.median(columns[top])), float(np.median(rows[top]))),
            confidence=1.0,
            uncertainty_m=0.002,
            pixel_count=len(rows),
            valid=True,
            reason=label,
        )

    @staticmethod
    def _missing(camera_name: str, reason: str) -> CameraTrack:
        return CameraTrack(camera_name, None, None, 0.0, math.inf, 0, False, reason)


def fuse_camera_tracks(
    tracks: Sequence[CameraTrack],
    settings: VisionSettings,
    timestamp_s: float,
    prior_position_world_m: Sequence[float] | None = None,
) -> TrackEstimate:
    valid = [track for track in tracks if track.valid and track.position_world_m is not None]
    points = {track.camera_name: track.pixel_xy for track in tracks}
    prior = None if prior_position_world_m is None else np.asarray(prior_position_world_m, dtype=np.float64)
    if prior is not None and (prior.shape != (3,) or not np.isfinite(prior).all()):
        raise ValueError("Fusion prior must be a finite world-position vector.")

    def prior_consistent_single(candidate_tracks: Sequence[CameraTrack]) -> TrackEstimate | None:
        if prior is None or not candidate_tracks:
            return None
        distances = [float(np.linalg.norm(np.asarray(track.position_world_m) - prior)) for track in candidate_tracks]
        order = np.argsort(distances)
        nearest = int(order[0])
        nearest_distance = distances[nearest]
        if nearest_distance > settings.maximum_single_view_prior_jump_m:
            return None
        if len(order) > 1 and distances[int(order[1])] - nearest_distance < 0.02:
            return None
        track = candidate_tracks[nearest]
        uncertainty = max(settings.single_view_uncertainty_floor_m, track.uncertainty_m + 0.005)
        if uncertainty > settings.maximum_position_uncertainty_m:
            return None
        return TrackEstimate(
            track.position_world_m,
            (0.0, 0.0, 0.0),
            track.confidence * 0.8,
            uncertainty,
            timestamp_s,
            True,
            1,
            points,
            "single_view_prior_consistent",
        )

    if len(valid) < settings.minimum_valid_views:
        selected = prior_consistent_single(valid)
        if selected is not None:
            return selected
        return TrackEstimate(None, (0.0, 0.0, 0.0), 0.0, math.inf, timestamp_s, False, len(valid), points, "insufficient_visible_views")
    positions = np.asarray([track.position_world_m for track in valid], dtype=np.float64)
    if len(positions) > 1 and float(np.max(np.linalg.norm(positions - positions[0], axis=1))) > settings.maximum_camera_disagreement_m:
        selected = prior_consistent_single(valid)
        if selected is not None:
            return selected
        return TrackEstimate(None, (0.0, 0.0, 0.0), 0.0, math.inf, timestamp_s, False, len(valid), points, "camera_estimates_disagree")
    weights = np.asarray(
        [max(0.05, track.confidence) / max(track.uncertainty_m**2, 1e-8) for track in valid], dtype=np.float64
    )
    position = np.average(positions, axis=0, weights=weights)
    scatter = float(np.sqrt(np.average(np.sum((positions - position) ** 2, axis=1), weights=weights)))
    base_uncertainty = float(np.sqrt(1.0 / weights.sum()))
    uncertainty = math.sqrt(base_uncertainty**2 + scatter**2)
    confidence = float(np.average([track.confidence for track in valid], weights=weights))
    if uncertainty > settings.maximum_position_uncertainty_m:
        return TrackEstimate(None, (0.0, 0.0, 0.0), confidence, uncertainty, timestamp_s, False, len(valid), points, "uncertainty_above_policy_limit")
    return TrackEstimate(
        tuple(float(value) for value in position),
        (0.0, 0.0, 0.0),
        confidence,
        uncertainty,
        timestamp_s,
        True,
        len(valid),
        points,
        "rgbd_two_view_fusion",
    )


class CameraExtrinsicGuard:
    def __init__(self, expected: Mapping[str, CameraCalibration], position_tolerance_m: float = 0.005, rotation_tolerance_deg: float = 0.5) -> None:
        if not expected or position_tolerance_m <= 0 or rotation_tolerance_deg <= 0:
            raise ValueError("Camera extrinsic guard needs a baseline and positive tolerances.")
        self.expected = dict(expected)
        self.position_tolerance_m = float(position_tolerance_m)
        self.rotation_tolerance_deg = float(rotation_tolerance_deg)

    def check(self, current: CameraCalibration) -> tuple[bool, dict[str, float]]:
        expected = self.expected.get(current.name)
        if expected is None:
            return False, {"translation_m": math.inf, "rotation_deg": math.inf}
        translation = float(np.linalg.norm(current.position - expected.position))
        relative = expected.rotation.T @ current.rotation
        cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
        rotation_deg = math.degrees(math.acos(cosine))
        return (
            translation <= self.position_tolerance_m and rotation_deg <= self.rotation_tolerance_deg,
            {"translation_m": translation, "rotation_deg": rotation_deg},
        )

    def accept_frame_calibration(
        self,
        current: CameraCalibration,
        *,
        maximum_translation_m: float,
        maximum_rotation_deg: float,
    ) -> tuple[bool, dict[str, float]]:
        """Accept a bounded pose change only when the current frame carries its own calibration."""
        if maximum_translation_m <= 0 or maximum_rotation_deg <= 0:
            raise ValueError("Frame-calibration motion bounds must be positive.")
        expected = self.expected.get(current.name)
        if expected is None:
            return False, {"translation_m": math.inf, "rotation_deg": math.inf}
        translation = float(np.linalg.norm(current.position - expected.position))
        relative = expected.rotation.T @ current.rotation
        cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
        rotation_deg = math.degrees(math.acos(cosine))
        return (
            translation <= maximum_translation_m and rotation_deg <= maximum_rotation_deg,
            {"translation_m": translation, "rotation_deg": rotation_deg},
        )


@dataclass(frozen=True)
class Proprioception:
    gripper_position_m: tuple[float, float, float]
    finger_positions_m: tuple[float, float]
    gripper_velocity_m_s: tuple[float, float, float]
    finger_velocity_m_s: tuple[float, float]
    desired_goal_m: tuple[float, float, float]


def extract_public_proprioception(observation: Mapping[str, Any], control_period_s: float) -> Proprioception:
    """Read only gripper, finger, and goal fields; deliberately ignore cube truth in Fetch's flat vector."""
    if not math.isfinite(control_period_s) or control_period_s <= 0:
        raise ValueError("control_period_s must be finite and positive.")
    try:
        flat = np.asarray(observation["observation"], dtype=np.float64)
        desired_goal = np.asarray(observation["desired_goal"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as error:
        raise VisionStudyError("Observation lacks Fetch proprioception or the public task goal.") from error
    if flat.shape != (25,) or desired_goal.shape != (3,) or not np.isfinite(desired_goal).all():
        raise VisionStudyError("Unexpected or non-finite Fetch proprioception shape.")
    allowed = np.concatenate((flat[0:3], flat[9:11], flat[20:25]))
    if not np.isfinite(allowed).all():
        raise VisionStudyError("Public gripper/finger proprioception contains non-finite values.")
    return Proprioception(
        gripper_position_m=tuple(float(value) for value in flat[0:3]),
        finger_positions_m=tuple(float(value) for value in flat[9:11]),
        gripper_velocity_m_s=tuple(float(value) for value in flat[20:23] / control_period_s),
        finger_velocity_m_s=tuple(float(value) for value in flat[23:25] / control_period_s),
        desired_goal_m=tuple(float(value) for value in desired_goal),
    )


def hybrid_fetch_state(proprioception: Proprioception, track: TrackEstimate) -> FetchState:
    if not track.valid or track.position_world_m is None:
        raise VisionStudyError("Cannot construct a controller state from a missing/uncertain cube track.")
    gripper = np.asarray(proprioception.gripper_position_m, dtype=np.float64)
    cube = np.asarray(track.position_world_m, dtype=np.float64)
    gripper_velocity = np.asarray(proprioception.gripper_velocity_m_s, dtype=np.float64)
    cube_velocity = np.asarray(track.velocity_world_m_s, dtype=np.float64)
    return FetchState(
        gripper_position=gripper.copy(),
        object_position=cube.copy(),
        object_relative_position=cube - gripper,
        gripper_finger_positions=np.asarray(proprioception.finger_positions_m, dtype=np.float64).copy(),
        object_rotation=np.zeros(3, dtype=np.float64),
        object_relative_velocity_m_s=cube_velocity - gripper_velocity,
        object_angular_velocity_rad_s=np.zeros(3, dtype=np.float64),
        gripper_velocity_m_s=gripper_velocity.copy(),
        gripper_finger_velocity_m_s=np.asarray(proprioception.finger_velocity_m_s, dtype=np.float64).copy(),
        achieved_goal=cube.copy(),
        desired_goal=np.asarray(proprioception.desired_goal_m, dtype=np.float64).copy(),
    )


def vision_model_input(state: FetchState) -> np.ndarray:
    """Adapt the estimated hybrid state to the existing public 31-feature schema."""
    values = feature_vector(state)
    if values.shape != (31,) or not np.isfinite(values).all():
        raise VisionStudyError("Vision model adapter violated the public 31-feature input contract.")
    return values


def bounded_vision_fallback(action_space: Any, gripper_action: float) -> np.ndarray:
    low = np.asarray(action_space.low, dtype=np.float64)
    high = np.asarray(action_space.high, dtype=np.float64)
    if low.shape != (4,) or high.shape != (4,) or np.any(low > high):
        raise ValueError("Vision fallback requires finite four-dimensional action bounds.")
    action = np.asarray([0.0, 0.0, 0.0, gripper_action], dtype=np.float64)
    return np.clip(action, low, high).astype(np.float32)


@dataclass(frozen=True)
class RenderedView:
    rgb: np.ndarray
    depth_m: np.ndarray
    calibration: CameraCalibration
    segmentation: np.ndarray | None


class FixedCameraRenderer:
    """Renders two synchronized, fixed MuJoCo views without exposing segmentation to the policy."""

    def __init__(self, environment: Any, settings: VisionSettings) -> None:
        self.environment = environment
        self.settings = settings
        self.model = environment.unwrapped.model
        self.data = environment.unwrapped.data
        self.renderer = mujoco.Renderer(self.model, height=settings.height, width=settings.width)
        self.secondary = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.secondary)
        self.secondary.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.secondary.lookat[:] = settings.secondary_lookat_m
        self.secondary.distance = settings.secondary_distance_m
        self.secondary.azimuth = settings.secondary_azimuth_deg
        self.secondary.elevation = settings.secondary_elevation_deg
        self.secondary_name = "fixed_oblique_b"
        self.fixed_camera_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "external_camera_0")
        )
        if self.fixed_camera_id < 0:
            raise VisionStudyError("The required fixed external_camera_0 is missing from the task model.")
        self.object_geom_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "object0"))
        if self.object_geom_id < 0:
            raise VisionStudyError("The evaluator cannot resolve the named object0 geometry.")

    def _camera(self, name: str) -> Any:
        return "external_camera_0" if name == "external_camera_0" else self.secondary

    def _calibration(self, name: str, camera: Any) -> CameraCalibration:
        self.renderer.update_scene(self.data, camera=camera)
        if name == "external_camera_0":
            position = self.data.cam_xpos[self.fixed_camera_id].copy()
            rotation = self.data.cam_xmat[self.fixed_camera_id].reshape(3, 3).copy()
            fovy = float(self.model.cam_fovy[self.fixed_camera_id])
            source = "MuJoCo fixed camera external_camera_0; model cam_xpos/cam_xmat/cam_fovy"
        else:
            gl_camera = self.renderer.scene.camera[0]
            position = np.asarray(gl_camera.pos, dtype=np.float64).copy()
            rotation = _rotation_from_forward_up(gl_camera.forward, gl_camera.up)
            fovy = float(self.model.vis.global_.fovy)
            source = "MuJoCo fixed free-camera pose; scene camera position/forward/up and model global fovy"
        return make_camera_calibration(
            name,
            self.settings.width,
            self.settings.height,
            fovy,
            position,
            rotation,
            source,
        )

    def render(self, name: str, *, include_segmentation: bool = False) -> RenderedView:
        camera = self._camera(name)
        calibration = self._calibration(name, camera)
        self.renderer.update_scene(self.data, camera=camera)
        rgb = np.asarray(self.renderer.render()).copy()
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera=camera)
        depth = np.asarray(self.renderer.render()).copy()
        self.renderer.disable_depth_rendering()
        segmentation = None
        if include_segmentation:
            self.renderer.enable_segmentation_rendering()
            self.renderer.update_scene(self.data, camera=camera)
            segmentation = np.asarray(self.renderer.render()).copy()
            self.renderer.disable_segmentation_rendering()
        if rgb.shape != (self.settings.height, self.settings.width, 3) or rgb.dtype != np.uint8:
            raise VisionStudyError("MuJoCo RGB render has an unexpected shape or dtype.")
        if depth.shape != (self.settings.height, self.settings.width) or not np.isfinite(depth).all():
            raise VisionStudyError("MuJoCo metric depth render has an unexpected shape or non-finite values.")
        return RenderedView(rgb, depth, calibration, segmentation)

    def render_segmentation(self, name: str) -> np.ndarray:
        camera = self._camera(name)
        self.renderer.update_scene(self.data, camera=camera)
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=camera)
        segmentation = np.asarray(self.renderer.render()).copy()
        self.renderer.disable_segmentation_rendering()
        if segmentation.shape != (self.settings.height, self.settings.width, 2):
            raise VisionStudyError("MuJoCo segmentation output has an unexpected shape.")
        return segmentation

    def close(self) -> None:
        self.renderer.close()


def _occlude_at_last_pixel(view: RenderedView, center_xy: tuple[float, float] | None, radius: int) -> RenderedView:
    if center_xy is None:
        return view
    rgb = view.rgb.copy()
    depth = view.depth_m.copy()
    x_center, y_center = (int(round(value)) for value in center_xy)
    x0, x1 = max(0, x_center - radius), min(rgb.shape[1], x_center + radius + 1)
    y0, y1 = max(0, y_center - radius), min(rgb.shape[0], y_center + radius + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    patch = (xx - x_center) ** 2 + (yy - y_center) ** 2 <= radius**2
    rgb[y0:y1, x0:x1][patch] = 220
    depth[y0:y1, x0:x1][patch] = np.nan
    return RenderedView(rgb, depth, view.calibration, view.segmentation)


def _camera_scene_projection_check(
    calibration: CameraCalibration,
    segmentation: np.ndarray,
    truth_position_m: Sequence[float],
    object_geom_id: int,
    cube_side_m: float,
) -> dict[str, Any]:
    mask = (segmentation[:, :, 0] == object_geom_id) & (
        segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    )
    if not mask.any():
        return {"passed": False, "reason": "object_geom_not_visible"}
    rows, columns = np.nonzero(mask)
    u, v, depth = project_world_point(calibration, truth_position_m)
    half_projected_side = 0.75 * max(calibration.fx_px, calibration.fy_px) * cube_side_m / depth
    distance_x = max(float(columns.min()) - u, 0.0, u - float(columns.max()))
    distance_y = max(float(rows.min()) - v, 0.0, v - float(rows.max()))
    residual = float(math.hypot(distance_x, distance_y))
    return {
        "passed": residual <= half_projected_side + 2.0,
        "projected_truth_pixel_xy_evaluator_only": [u, v],
        "segmentation_bbox_xyxy_evaluator_only": [int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())],
        "projection_residual_px": residual,
        "allowed_residual_px": half_projected_side + 2.0,
    }


def _assign_seed_split(seed: int) -> str:
    root_id = f"vision-root-{seed}"
    bucket = int(hashlib.sha256(f"rewind-vision-v2-split-v1:{root_id}".encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 90:
        return "validation"
    return "test_sealed"


def _validate_seed_split_manifest(document: Mapping[str, Any]) -> None:
    if document.get("schema_id") != "rewind-vision-v2-root-split-v1":
        raise VisionStudyError("Unexpected vision-v2 root-split schema.")
    checksum = document.get("checksum_sha256")
    unsigned = {key: value for key, value in document.items() if key != "checksum_sha256"}
    if not isinstance(checksum, str) or _canonical_sha256(unsigned) != checksum:
        raise VisionStudyError("Vision-v2 root-split manifest checksum mismatch.")
    roots = document.get("roots")
    if not isinstance(roots, list) or not roots:
        raise VisionStudyError("Vision-v2 root-split manifest is empty or malformed.")
    seed_values = [int(row["seed"]) for row in roots]
    scene_ids = [str(row["root_scene_id"]) for row in roots]
    if len(seed_values) != len(set(seed_values)) or len(scene_ids) != len(set(scene_ids)):
        raise VisionStudyError("Vision-v2 split assigns duplicate seeds or root identities.")
    if any(str(row["split"]) != _assign_seed_split(int(row["seed"])) for row in roots):
        raise VisionStudyError("Vision-v2 root group does not match the stable mapping.")


def _collect_seed_values(value: Any) -> set[int]:
    values: set[int] = set()
    if isinstance(value, bool):
        return values
    if isinstance(value, int):
        values.add(value)
    elif isinstance(value, Mapping):
        for item in value.values():
            values.update(_collect_seed_values(item))
    elif isinstance(value, list):
        for item in value:
            values.update(_collect_seed_values(item))
    return values


def _seed_split_manifest(settings: VisionSettings, project_root: Path) -> dict[str, Any]:
    candidates = list(range(settings.seed_start, settings.seed_start + settings.pool_size))
    known: set[int] = set()
    provenance: dict[str, str] = {}
    for path in (DEVELOPMENT_SEEDS_PATH, EVALUATION_SEEDS_PATH, project_root / "configs" / "study-v2-seeds.json"):
        if path.is_file():
            document = json.loads(path.read_text(encoding="utf-8"))
            known.update(_collect_seed_values(document))
            provenance[str(path.relative_to(project_root))] = _sha256_file(path)
    overlap = set(candidates) & known
    if overlap:
        raise VisionStudyError(f"Fresh vision candidate seed pool overlaps a known seed ledger: {sorted(overlap)[:5]}.")
    rows = [
        {"root_scene_id": f"vision-root-{seed}", "seed": seed, "split": _assign_seed_split(seed)}
        for seed in candidates
    ]
    document: dict[str, Any] = {
        "schema_id": "rewind-vision-v2-root-split-v1",
        "assignment": "SHA-256(root id, fixed v1 salt) modulo 100; train 70%, validation 20%, sealed test 10%",
        "salt": "rewind-vision-v2-split-v1",
        "candidate_seed_start": settings.seed_start,
        "candidate_seed_count": settings.pool_size,
        "known_seed_ledgers_sha256": provenance,
        "known_seed_overlap_count": 0,
        "roots": rows,
        "test_roots_opened": False,
        "final_evaluation_claim": False,
    }
    document["checksum_sha256"] = _canonical_sha256(document)
    _validate_seed_split_manifest(document)
    return document


def _screen_roots(
    environment_config: Any,
    settings: VisionSettings,
    split_manifest: Mapping[str, Any],
    train_target: int,
    validation_target: int,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    targets = {"train": train_target, "validation": validation_target}
    selected = {name: [] for name in targets}
    screen_rows: list[dict[str, Any]] = []
    candidates = [row for row in split_manifest["roots"] if row["split"] in targets]
    environment = make_environment(environment_config)
    try:
        for candidate in candidates:
            split = str(candidate["split"])
            if len(selected[split]) >= targets[split]:
                continue
            observation, _ = environment.reset(seed=int(candidate["seed"]))
            achieved = np.asarray(observation["achieved_goal"], dtype=np.float64)
            goal = np.asarray(observation["desired_goal"], dtype=np.float64)
            lift = float(goal[2] - achieved[2])
            accepted = lift >= settings.minimum_goal_lift_m
            record = {
                **candidate,
                "screening": "pre_action_reset_observation_only",
                "goal_lift_m": lift,
                "accepted": accepted,
                "reason": "airborne_goal_eligible" if accepted else "goal_lift_below_configured_minimum",
            }
            screen_rows.append(record)
            if accepted:
                selected[split].append(record)
            if all(len(selected[group]) >= target for group, target in targets.items()):
                break
    finally:
        environment.close()
    missing = {name: target - len(selected[name]) for name, target in targets.items() if len(selected[name]) < target}
    if missing:
        raise VisionStudyError(f"The predetermined seed block did not supply the requested eligible roots: {missing}.")
    return selected, screen_rows


def _table_surface_z(environment: Any, expected_z_m: float) -> tuple[float, dict[str, Any]]:
    model, data = environment.unwrapped.model, environment.unwrapped.data
    table_body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table0"))
    if table_body_id < 0:
        raise VisionStudyError("Static table0 geometry is required for the fixed cube-size center prior.")
    geom_ids = np.flatnonzero(model.geom_bodyid == table_body_id)
    if len(geom_ids) != 1:
        raise VisionStudyError("Expected one static table geom for the vision calibration profile.")
    geom_id = int(geom_ids[0])
    measured = float(data.geom_xpos[geom_id, 2] + model.geom_size[geom_id, 2])
    if not math.isclose(measured, expected_z_m, rel_tol=0.0, abs_tol=1e-6):
        raise VisionStudyError(f"Configured table plane {expected_z_m} m differs from static geometry {measured} m.")
    return measured, {
        "source": "static table0 geometry for calibration only; not object state",
        "table_geom_id": geom_id,
        "table_top_z_m": measured,
        "configured_table_top_z_m": expected_z_m,
    }


class CausalTrackHistory:
    def __init__(
        self,
        *,
        control_period_s: float = 0.04,
        maximum_prediction_steps: int = 0,
        uncertainty_growth_m_per_step: float = 0.0,
        maximum_uncertainty_m: float = 0.03,
    ) -> None:
        if (
            not math.isfinite(control_period_s)
            or control_period_s <= 0
            or maximum_prediction_steps < 0
            or not math.isfinite(uncertainty_growth_m_per_step)
            or uncertainty_growth_m_per_step < 0
            or not math.isfinite(maximum_uncertainty_m)
            or maximum_uncertainty_m <= 0
        ):
            raise ValueError("Causal track-history limits must be finite and nonnegative.")
        self.control_period_s = float(control_period_s)
        self.maximum_prediction_steps = int(maximum_prediction_steps)
        self.uncertainty_growth_m_per_step = float(uncertainty_growth_m_per_step)
        self.maximum_uncertainty_m = float(maximum_uncertainty_m)
        self.previous: TrackEstimate | None = None

    def update(self, estimate: TrackEstimate) -> TrackEstimate:
        if not estimate.valid or estimate.position_world_m is None:
            previous = self.previous
            if previous is None or previous.position_world_m is None:
                return estimate
            elapsed = estimate.timestamp_s - previous.timestamp_s
            if elapsed <= 0:
                return TrackEstimate(
                    None, (0.0, 0.0, 0.0), 0.0, math.inf, estimate.timestamp_s, False, 0,
                    estimate.camera_points_xy, "nonmonotone_timestamp",
                )
            gap_steps = int(round(elapsed / self.control_period_s))
            if gap_steps <= 0 or not math.isclose(
                elapsed, gap_steps * self.control_period_s, rel_tol=0.0, abs_tol=1e-6
            ):
                return TrackEstimate(
                    None, (0.0, 0.0, 0.0), 0.0, math.inf, estimate.timestamp_s, False, 0,
                    estimate.camera_points_xy, "noncontrol_interval_timestamp",
                )
            uncertainty = previous.uncertainty_m + self.uncertainty_growth_m_per_step * gap_steps
            if gap_steps > self.maximum_prediction_steps:
                reason = "prediction_horizon_exceeded"
            elif uncertainty > self.maximum_uncertainty_m:
                reason = "prediction_uncertainty_exceeded"
            else:
                position = np.asarray(previous.position_world_m) + np.asarray(previous.velocity_world_m_s) * elapsed
                return TrackEstimate(
                    tuple(float(value) for value in position),
                    previous.velocity_world_m_s,
                    previous.confidence * (0.75**gap_steps),
                    uncertainty,
                    estimate.timestamp_s,
                    True,
                    0,
                    estimate.camera_points_xy,
                    "causal_constant_velocity_prediction",
                    gap_steps,
                )
            return TrackEstimate(
                None, (0.0, 0.0, 0.0), 0.0, uncertainty, estimate.timestamp_s, False, 0,
                estimate.camera_points_xy, reason, gap_steps,
            )
        velocity = np.zeros(3, dtype=np.float64)
        if self.previous is not None and self.previous.valid and self.previous.position_world_m is not None:
            interval = estimate.timestamp_s - self.previous.timestamp_s
            if interval <= 0:
                return TrackEstimate(None, (0.0, 0.0, 0.0), 0.0, math.inf, estimate.timestamp_s, False, 0, estimate.camera_points_xy, "nonmonotone_timestamp")
            velocity = (np.asarray(estimate.position_world_m) - np.asarray(self.previous.position_world_m)) / interval
            if not np.isfinite(velocity).all() or float(np.linalg.norm(velocity)) > 2.0:
                return TrackEstimate(None, (0.0, 0.0, 0.0), 0.0, math.inf, estimate.timestamp_s, False, 0, estimate.camera_points_xy, "implausible_causal_velocity")
        result = TrackEstimate(
            estimate.position_world_m,
            tuple(float(value) for value in velocity),
            estimate.confidence,
            estimate.uncertainty_m,
            estimate.timestamp_s,
            estimate.valid,
            estimate.valid_camera_count,
            estimate.camera_points_xy,
            estimate.reason,
            0,
        )
        self.previous = result
        return result


def select_delayed_estimate(
    history: Sequence[TrackEstimate], current_state_index: int, latency_steps: int, maximum_age_steps: int
) -> TrackEstimate:
    if latency_steps < 0 or maximum_age_steps < 0:
        raise ValueError("Sensor latency and maximum age must be nonnegative control-step counts.")
    target_index = current_state_index - latency_steps
    if target_index < 0 or target_index >= len(history):
        return TrackEstimate(None, (0.0, 0.0, 0.0), 0.0, math.inf, current_state_index, False, 0, {}, "sensor_queue_not_ready")
    estimate = history[target_index]
    age = current_state_index - target_index
    if age > maximum_age_steps or not estimate.valid:
        return TrackEstimate(None, (0.0, 0.0, 0.0), 0.0, math.inf, estimate.timestamp_s, False, 0, estimate.camera_points_xy, "sensor_observation_stale_or_missing")
    return estimate


def _policy_action(
    *,
    policy_id: str,
    estimate: TrackEstimate,
    proprioception: Proprioception,
    controller: ScriptedFetchController | None,
    recovery: RecoverySkill | None,
    action_space: Any,
    controller_config: Any,
    goal_threshold_m: float,
    settings: VisionSettings,
    step_index: int,
    remaining_steps: int,
    trigger_count: int,
    cooldown_until: int,
) -> tuple[np.ndarray, ScriptedFetchController | None, RecoverySkill | None, int, int, FetchState | None, np.ndarray | None, dict[str, Any]]:
    if not estimate.valid or estimate.position_world_m is None or estimate.uncertainty_m > settings.maximum_position_uncertainty_m:
        action = bounded_vision_fallback(action_space, settings.fallback_gripper_action)
        return action, controller, recovery, trigger_count, cooldown_until, None, None, {
            "decision": "ABSTAIN",
            "reason": estimate.reason,
            "fallback": True,
            "intervention_started": False,
        }

    state = hybrid_fetch_state(proprioception, estimate)
    model_input = vision_model_input(state)
    if controller is None:
        controller = ScriptedFetchController(controller_config, state, action_space, goal_threshold_m)
    controller.observe(state)
    if recovery is not None:
        recovery.observe(state)
        if recovery.done:
            recovery = None

    intervention_started = False
    if policy_id == "camera_reactive" and recovery is None and controller.grasp_relative_position is not None:
        relative_error = float(np.linalg.norm(state.object_relative_position - controller.grasp_relative_position))
        trigger_count = trigger_count + 1 if controller.has_lifted and relative_error >= settings.reactive_relative_displacement_m else 0
        if trigger_count >= settings.reactive_dwell_steps and step_index >= cooldown_until:
            recovery = RecoverySkill(
                SkillName.RETRY_FROM_ABOVE,
                controller,
                action_space,
                controller.grasp_relative_position,
                state,
                timeout_steps=44,
            )
            cooldown_until = step_index + 15
            trigger_count = 0
            intervention_started = True

    if recovery is not None:
        action = recovery.act(state, remaining_steps)
        decision = "RECOVERY_SKILL"
    else:
        action = controller.act(state)
        decision = "SCRIPTED_BASELINE"
    bounded = np.clip(np.asarray(action, dtype=np.float64), action_space.low, action_space.high).astype(np.float32)
    return bounded, controller, recovery, trigger_count, cooldown_until, state, model_input, {
        "decision": decision,
        "reason": "current_causal_rgbd_estimate",
        "fallback": False,
        "intervention_started": intervention_started,
        "recovery_skill": None if recovery is None else recovery.name.value,
    }


def _state_success_evaluator(
    *,
    object_truth_m: np.ndarray,
    gripper_position_m: np.ndarray,
    desired_goal_m: np.ndarray,
    initial_object_truth_m: np.ndarray,
    truth_grasp_relative_m: np.ndarray | None,
    prior_true_lifted: bool,
    previous_hold_steps: int,
    goal_threshold_m: float,
) -> tuple[bool, int, bool]:
    true_lifted = prior_true_lifted
    if truth_grasp_relative_m is not None:
        relative = object_truth_m - gripper_position_m
        true_lifted = true_lifted or (
            object_truth_m[2] - initial_object_truth_m[2] >= 0.05
            and float(np.linalg.norm(relative - truth_grasp_relative_m)) <= 0.04
        )
    in_goal = float(np.linalg.norm(object_truth_m - desired_goal_m)) < goal_threshold_m
    hold_steps = previous_hold_steps + 1 if in_goal else 0
    return true_lifted, hold_steps, true_lifted and hold_steps >= 5


def _safe_float(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def _pixel_box_area(mask: np.ndarray) -> int:
    return int(np.asarray(mask, dtype=bool).sum())


def _save_rgb_sample(path: Path, rgb: np.ndarray) -> bool:
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        return False
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    height, width = image.shape[:2]
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    rows = b"".join(b"\x00" + np.ascontiguousarray(image[row]).tobytes() for row in range(height))
    payload = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(rows, level=6))
        + _png_chunk(b"IEND", b"")
    )
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, destination)
    return True


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    checksum = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", checksum)


def _capture_sensor_state(
    *,
    renderer: FixedCameraRenderer,
    settings: VisionSettings,
    tracker: RGBDCubeTracker,
    guard: CameraExtrinsicGuard | None,
    prior_position_m: np.ndarray | None,
    last_pixels: dict[str, tuple[float, float] | None],
    state_index: int,
    control_period_s: float,
    occlusion: bool,
    occlusion_target_world_m: Sequence[float] | None = None,
) -> tuple[TrackEstimate, list[CameraTrack], dict[str, RenderedView], CameraExtrinsicGuard, dict[str, Any], float]:
    started = time.perf_counter()
    views: dict[str, RenderedView] = {}
    camera_tracks: list[CameraTrack] = []
    diagnostics: dict[str, Any] = {}
    for name in ("external_camera_0", renderer.secondary_name):
        view = renderer.render(name)
        if guard is not None:
            calibration_ok, delta = guard.check(view.calibration)
            frame_calibration_accepted = False
            if not calibration_ok:
                frame_calibration_accepted, _ = guard.accept_frame_calibration(
                    view.calibration,
                    maximum_translation_m=settings.maximum_calibrated_camera_translation_m,
                    maximum_rotation_deg=settings.maximum_calibrated_camera_rotation_deg,
                )
            diagnostics[name] = {
                "calibration_matches_initial_pose": calibration_ok,
                "frame_calibration_accepted": calibration_ok or frame_calibration_accepted,
                "calibration_mode": "initial_pose" if calibration_ok else (
                    "bounded_per_frame_extrinsics" if frame_calibration_accepted else "rejected"
                ),
                **delta,
            }
            calibration_ok = calibration_ok or frame_calibration_accepted
        else:
            calibration_ok = True
            diagnostics[name] = {
                "calibration_matches_initial_pose": True,
                "frame_calibration_accepted": True,
                "calibration_mode": "initial_pose",
                "translation_m": 0.0,
                "rotation_deg": 0.0,
            }
        policy_view = view
        if occlusion:
            occlusion_center = last_pixels.get(name)
            if occlusion_target_world_m is not None:
                try:
                    u, v, _ = project_world_point(view.calibration, occlusion_target_world_m)
                    occlusion_center = (u, v)
                except ValueError:
                    occlusion_center = None
            policy_view = _occlude_at_last_pixel(view, occlusion_center, settings.occlusion_radius_pixels)
        if calibration_ok:
            prior = None if prior_position_m is None else prior_position_m.copy()
            camera_track = tracker.track(
                policy_view.rgb,
                policy_view.depth_m,
                policy_view.calibration,
                prior_position_world_m=prior,
                initial_scene=state_index == 0 and prior is None,
            )
        else:
            camera_track = tracker._missing(name, "camera_extrinsic_shift_or_calibration_mismatch")
        if camera_track.valid and camera_track.pixel_xy is not None:
            last_pixels[name] = camera_track.pixel_xy
        camera_tracks.append(camera_track)
        views[name] = policy_view

    if guard is None:
        frozen = {name: view.calibration for name, view in views.items()}
        guard = CameraExtrinsicGuard(frozen)
        diagnostics["baseline_frozen"] = True
    estimate = fuse_camera_tracks(
        camera_tracks,
        settings,
        timestamp_s=state_index * control_period_s,
        prior_position_world_m=prior_position_m,
    )
    latency_ms = (time.perf_counter() - started) * 1000.0
    return estimate, camera_tracks, views, guard, diagnostics, latency_ms


def _reference_at_state(
    *,
    renderer: FixedCameraRenderer,
    tracker: RGBDCubeTracker,
    views: Mapping[str, RenderedView],
    truth_position_m: np.ndarray,
    state_index: int,
    settings: VisionSettings,
) -> tuple[dict[str, CameraTrack], dict[str, Any]]:
    if state_index % settings.segmentation_reference_stride != 0:
        return {}, {}
    tracks: dict[str, CameraTrack] = {}
    checks: dict[str, Any] = {}
    for name, view in views.items():
        segmentation = renderer.render_segmentation(name)
        reference = tracker.track_privileged_segmentation(
            segmentation,
            view.depth_m,
            view.calibration,
            renderer.object_geom_id,
        )
        tracks[name] = reference
        if reference.valid and reference.position_world_m is not None:
            checks[name] = {
                "reference_position_world_m_evaluator_only": list(reference.position_world_m),
                "error_cm_evaluator_only": 100.0
                * float(np.linalg.norm(np.asarray(reference.position_world_m) - truth_position_m)),
                "rendered_scene_projection": _camera_scene_projection_check(
                    view.calibration,
                    segmentation,
                    truth_position_m,
                    renderer.object_geom_id,
                    settings.cube_side_m,
                ),
            }
        else:
            checks[name] = {
                "reference_position_world_m_evaluator_only": None,
                "error_cm_evaluator_only": None,
                "rendered_scene_projection": {"passed": False, "reason": "reference_mask_empty"},
            }
    return tracks, checks


def _episode_metrics(
    step_rows: Sequence[Mapping[str, Any]],
    *,
    root_seed: int,
    root_group: str,
    condition: str,
    policy_id: str,
    variant: str,
    study_success: bool,
    true_lifted: bool,
    goal_hold_steps: int,
    controller: ScriptedFetchController | None,
    interventions: int,
    recovery_outcomes: Sequence[str],
    native_success: bool,
    technical_failure: str | None,
    control_period_s: float,
) -> dict[str, Any]:
    valid_rows = [row for row in step_rows if row["track_valid"] and row["tracking_error_cm_evaluator_only"] is not None]
    observed_rows = [row for row in valid_rows if int(row.get("track_prediction_steps", 0)) == 0]
    predicted_rows = [row for row in valid_rows if int(row.get("track_prediction_steps", 0)) > 0]
    occlusion_rows = [row for row in step_rows if row["occlusion_injected_evaluator_only"]]
    occlusion_observed = [row for row in occlusion_rows if row["track_valid"] and int(row.get("track_prediction_steps", 0)) == 0]
    occlusion_predicted = [row for row in occlusion_rows if row["track_valid"] and int(row.get("track_prediction_steps", 0)) > 0]
    segmentation_rows = [
        row
        for row in step_rows
        if row.get("segmentation_reference_error_cm_evaluator_only") is not None
    ]
    sensor_ms = [float(row["sensor_latency_ms"]) for row in step_rows]
    decision_ms = [float(row["policy_decision_latency_ms"]) for row in step_rows]
    errors = [float(row["tracking_error_cm_evaluator_only"]) for row in valid_rows]
    ref_errors = [float(row["segmentation_reference_error_cm_evaluator_only"]) for row in segmentation_rows]
    n_states = len(step_rows)
    fallback_count = sum(bool(row["fallback"]) for row in step_rows)
    return {
        "root_scene_id": f"vision-root-{root_seed}",
        "root_seed": root_seed,
        "root_group": root_group,
        "condition": condition,
        "policy_id": policy_id,
        "scenario_variant": variant,
        "assigned": True,
        "study_success": bool(study_success),
        "true_verified_lift_evaluator_only": bool(true_lifted),
        "final_goal_hold_steps_evaluator_only": int(goal_hold_steps),
        "controller_stage_final_policy_visible": None if controller is None else controller.stage.value,
        "controller_failure_policy_visible": None if controller is None else controller.failure_reason,
        "recovery_interventions": int(interventions),
        "recovery_outcomes_policy_visible": list(recovery_outcomes),
        "native_success_evaluator_only": bool(native_success),
        "n_policy_steps": n_states,
        "n_valid_rgbd_track_steps": len(observed_rows),
        "n_valid_track_estimate_steps": len(valid_rows),
        "n_predicted_track_steps": len(predicted_rows),
        "occlusion_window_steps": len(occlusion_rows),
        "occlusion_measured_track_steps": len(occlusion_observed),
        "occlusion_predicted_track_steps": len(occlusion_predicted),
        "occlusion_abstained_steps": len(occlusion_rows) - len(occlusion_observed) - len(occlusion_predicted),
        "tracking_dropout_rate": None if n_states == 0 else 1.0 - len(observed_rows) / n_states,
        "rgbd_position_error_mean_cm_evaluator_only": None if not errors else float(np.mean(errors)),
        "rgbd_position_error_p95_cm_evaluator_only": None if not errors else float(np.percentile(errors, 95)),
        "n_privileged_segmentation_samples": len(segmentation_rows),
        "segmentation_depth_error_mean_cm_evaluator_only": None if not ref_errors else float(np.mean(ref_errors)),
        "segmentation_depth_error_p95_cm_evaluator_only": None if not ref_errors else float(np.percentile(ref_errors, 95)),
        "sensor_latency_p50_ms": None if not sensor_ms else float(np.percentile(sensor_ms, 50)),
        "sensor_latency_p95_ms": None if not sensor_ms else float(np.percentile(sensor_ms, 95)),
        "sensor_latency_p99_ms": None if not sensor_ms else float(np.percentile(sensor_ms, 99)),
        "decision_latency_p95_ms": None if not decision_ms else float(np.percentile(decision_ms, 95)),
        "control_period_ms": control_period_s * 1000.0,
        "fallback_count": fallback_count,
        "fallback_rate": None if n_states == 0 else fallback_count / n_states,
        "camera_shift_fallback_steps": sum(bool(row["camera_shift_injected_evaluator_only"]) and bool(row["fallback"]) for row in step_rows),
        "occlusion_fallback_steps": sum(bool(row["occlusion_injected_evaluator_only"]) and bool(row["fallback"]) for row in step_rows),
        "technical_failure": technical_failure,
        "censored": bool(technical_failure is None and not step_rows),
    }


def _run_vision_episode(
    *,
    project_root: Path,
    environment_config: Any,
    controller_config: Any,
    settings: VisionSettings,
    output_directory: Path,
    seed: int,
    root_group: str,
    condition: str,
    policy_id: str,
    variant: str,
    save_samples: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    environment = make_environment(environment_config)
    renderer: FixedCameraRenderer | None = None
    step_rows: list[dict[str, Any]] = []
    recovery_outcomes: list[str] = []
    controller: ScriptedFetchController | None = None
    active_recovery: RecoverySkill | None = None
    interventions = 0
    trigger_count = 0
    cooldown_until = 0
    native_success = False
    study_success = False
    truth_lifted = False
    goal_hold_steps = 0
    truth_grasp_relative: np.ndarray | None = None
    technical_failure: str | None = None
    try:
        observation, _ = environment.reset(seed=seed)
        control_period_s = float(environment.unwrapped.dt)
        if not math.isclose(1.0 / control_period_s, settings.frame_rate_hz, rel_tol=0.0, abs_tol=1e-8):
            raise VisionStudyError("Configured perception frame rate differs from the simulator control rate.")
        true_initial_object = np.asarray(observation["achieved_goal"], dtype=np.float64).copy()
        evaluator_goal = np.asarray(observation["desired_goal"], dtype=np.float64).copy()
        goal_threshold = float(environment.unwrapped.distance_threshold)
        table_z, table_calibration = _table_surface_z(environment, settings.table_top_z_m)
        renderer = FixedCameraRenderer(environment, settings)
        tracker = RGBDCubeTracker(settings)
        smooth_history = CausalTrackHistory(
            control_period_s=control_period_s,
            maximum_prediction_steps=settings.maximum_prediction_gap_steps,
            uncertainty_growth_m_per_step=settings.prediction_uncertainty_growth_m_per_step,
            maximum_uncertainty_m=settings.maximum_position_uncertainty_m,
        )
        estimate_history: list[TrackEstimate] = []
        guard: CameraExtrinsicGuard | None = None
        prior_position: np.ndarray | None = None
        last_pixels: dict[str, tuple[float, float] | None] = {
            "external_camera_0": None,
            renderer.secondary_name: None,
        }
        first_calibration: dict[str, CameraCalibration] = {}
        calibration_checks: dict[str, Any] = {}
        camera_profile: dict[str, Any] = {}
        camera_shift_applied = False
        final_native_info: Mapping[str, Any] = {}

        for state_index in range(int(environment_config.max_episode_steps)):
            if variant == "camera_shift" and state_index == settings.camera_shift_state_index and not camera_shift_applied:
                renderer.secondary.lookat[0] += settings.camera_shift_lookat_x_m
                camera_shift_applied = True
            occluded = (
                variant == "occlusion"
                and settings.occlusion_start_state_index <= state_index < settings.occlusion_end_state_index
            )
            estimate_raw, camera_tracks, views, guard, guard_diagnostics, sensor_ms = _capture_sensor_state(
                renderer=renderer,
                settings=settings,
                tracker=tracker,
                guard=guard,
                prior_position_m=prior_position,
                last_pixels=last_pixels,
                state_index=state_index,
                control_period_s=control_period_s,
                occlusion=occluded,
                # The evaluator uses truth only to place a synthetic occluder; masked frames alone reach the tracker.
                occlusion_target_world_m=observation["achieved_goal"] if occluded else None,
            )
            if state_index == 0:
                first_calibration = {name: view.calibration for name, view in views.items()}
                camera_profile = {name: calibration.to_dict() for name, calibration in first_calibration.items()}
                for name, calibration in first_calibration.items():
                    calibration_checks[name] = verify_projection_round_trip(calibration)
                if save_samples:
                    for name, view in views.items():
                        _save_rgb_sample(output_directory / "vision-samples" / f"seed-{seed}-{name}-step-000.png", view.rgb)

            smooth = smooth_history.update(estimate_raw)
            estimate_history.append(smooth)
            estimate = select_delayed_estimate(
                estimate_history,
                state_index,
                settings.sensor_latency_steps,
                settings.maximum_observation_age_steps,
            )
            if estimate.valid and estimate.position_world_m is not None:
                prior_position = np.asarray(estimate.position_world_m, dtype=np.float64)

            # The policy path gets only gripper/finger proprioception, the public goal, and this causal estimate.
            proprioception = extract_public_proprioception(observation, control_period_s)
            policy_started = time.perf_counter()
            action, controller, active_recovery, trigger_count, cooldown_until, state, model_input, decision = _policy_action(
                policy_id=policy_id,
                estimate=estimate,
                proprioception=proprioception,
                controller=controller,
                recovery=active_recovery,
                action_space=environment.action_space,
                controller_config=controller_config,
                goal_threshold_m=goal_threshold,
                settings=settings,
                step_index=state_index,
                remaining_steps=int(environment_config.max_episode_steps) - state_index,
                trigger_count=trigger_count,
                cooldown_until=cooldown_until,
            )
            policy_ms = (time.perf_counter() - policy_started) * 1000.0
            if decision["intervention_started"]:
                interventions += 1
            if active_recovery is not None and active_recovery.done and active_recovery.outcome:
                recovery_outcomes.append(active_recovery.outcome)

            truth_position = np.asarray(observation["achieved_goal"], dtype=np.float64).copy()
            if controller is not None and truth_grasp_relative is None and controller.stage.value in ("lift", "transport", "hold"):
                truth_grasp_relative = truth_position - np.asarray(proprioception.gripper_position_m)

            reference_tracks: dict[str, CameraTrack] = {}
            reference_checks: dict[str, Any] = {}
            reference_started = time.perf_counter()
            if state_index % settings.segmentation_reference_stride == 0:
                reference_tracks, reference_checks = _reference_at_state(
                    renderer=renderer,
                    tracker=tracker,
                    views=views,
                    truth_position_m=truth_position,
                    state_index=state_index,
                    settings=settings,
                )
                if state_index == 0:
                    for name, check in reference_checks.items():
                        calibration_checks[name]["rendered_scene_projection"] = check["rendered_scene_projection"]
            evaluator_latency_ms = (time.perf_counter() - reference_started) * 1000.0

            applied_action = np.asarray(action, dtype=np.float64).copy()
            event_active = (
                condition == "gripper_opening"
                and settings.gripper_open_start_action_index
                <= state_index
                < settings.gripper_open_start_action_index + settings.gripper_open_duration_steps
            )
            if event_active:
                applied_action[3] = settings.gripper_open_applied_action

            next_observation, reward, terminated, truncated, info = environment.step(applied_action.astype(np.float32))
            native_success = bool(info.get("is_success", False))
            next_proprioception = extract_public_proprioception(next_observation, control_period_s)
            next_truth_position = np.asarray(next_observation["achieved_goal"], dtype=np.float64).copy()
            truth_lifted, goal_hold_steps, study_success = _state_success_evaluator(
                object_truth_m=next_truth_position,
                gripper_position_m=np.asarray(next_proprioception.gripper_position_m),
                desired_goal_m=evaluator_goal,
                initial_object_truth_m=true_initial_object,
                truth_grasp_relative_m=truth_grasp_relative,
                prior_true_lifted=truth_lifted,
                previous_hold_steps=goal_hold_steps,
                goal_threshold_m=goal_threshold,
            )

            errors = None
            if estimate.valid and estimate.position_world_m is not None:
                errors = 100.0 * float(np.linalg.norm(np.asarray(estimate.position_world_m) - truth_position))
            segmentation_errors = [
                100.0 * float(np.linalg.norm(np.asarray(track.position_world_m) - truth_position))
                for track in reference_tracks.values()
                if track.valid and track.position_world_m is not None
            ]
            camera_shift_injected = variant == "camera_shift" and state_index >= settings.camera_shift_state_index
            step_rows.append(
                {
                    "root_scene_id": f"vision-root-{seed}",
                    "seed": seed,
                    "root_group": root_group,
                    "condition": condition,
                    "policy_id": policy_id,
                    "scenario_variant": variant,
                    "state_index": state_index,
                    "action_index": state_index,
                    "elapsed_seconds": state_index * control_period_s,
                    "control_period_s": control_period_s,
                    "requested_action": np.asarray(action, dtype=np.float64).tolist(),
                    "applied_action": applied_action.tolist(),
                    "scheduled_gripper_open_evaluator_only": event_active,
                    "track_valid": estimate.valid,
                    "track_prediction_steps": estimate.prediction_steps,
                    "track_reason": estimate.reason,
                    "estimated_object_position_world_m": None if estimate.position_world_m is None else list(estimate.position_world_m),
                    "estimated_object_velocity_world_m_s": list(estimate.velocity_world_m_s),
                    "track_confidence": estimate.confidence,
                    "track_uncertainty_m": _safe_float(estimate.uncertainty_m),
                    "track_timestamp_s": estimate.timestamp_s,
                    "observation_age_steps": max(
                        0,
                        int(round((state_index * control_period_s - estimate.timestamp_s) / control_period_s)),
                    ),
                    "valid_camera_count": estimate.valid_camera_count,
                    "camera_points_xy": dict(estimate.camera_points_xy),
                    "camera_measurements_policy_visible": {
                        track.camera_name: {
                            "valid": track.valid,
                            "reason": track.reason,
                            "position_world_m": None if track.position_world_m is None else list(track.position_world_m),
                            "pixel_xy": None if track.pixel_xy is None else list(track.pixel_xy),
                            "confidence": track.confidence,
                            "uncertainty_m": _safe_float(track.uncertainty_m),
                            "pixel_count": track.pixel_count,
                        }
                        for track in camera_tracks
                    },
                    "camera_guard": guard_diagnostics,
                    "sensor_latency_ms": sensor_ms,
                    "policy_decision_latency_ms": policy_ms,
                    "evaluator_segmentation_latency_ms": evaluator_latency_ms,
                    "policy_decision": decision["decision"],
                    "fallback": bool(decision["fallback"]),
                    "recovery_skill_policy_visible": decision.get("recovery_skill"),
                    "intervention_started_policy_visible": bool(decision["intervention_started"]),
                    "controller_stage_policy_visible": None if controller is None else controller.stage.value,
                    "model_input_schema": "rewind-episode-store-v1:31 public features from hybrid FetchState",
                    "model_input_finite": model_input is not None and bool(np.isfinite(model_input).all()),
                    "occlusion_injected_evaluator_only": occluded,
                    "camera_shift_injected_evaluator_only": camera_shift_injected,
                    "object_position_world_m_evaluator_only": truth_position.tolist(),
                    "tracking_error_cm_evaluator_only": errors,
                    "segmentation_reference_positions_evaluator_only": {
                        name: None if track.position_world_m is None else list(track.position_world_m)
                        for name, track in reference_tracks.items()
                    },
                    "segmentation_reference_error_cm_evaluator_only": None
                    if not segmentation_errors
                    else float(np.mean(segmentation_errors)),
                    "segmentation_reference_checks_evaluator_only": reference_checks,
                    "reward_evaluator_only": float(reward),
                    "native_success_evaluator_only": native_success,
                    "terminated_evaluator_only": bool(terminated),
                    "truncated_evaluator_only": bool(truncated),
                    "true_verified_lift_evaluator_only": truth_lifted,
                    "true_goal_hold_steps_evaluator_only": goal_hold_steps,
                    "study_success_evaluator_only": study_success,
                }
            )
            final_native_info = info
            observation = next_observation
            if terminated or truncated:
                break

        metric = _episode_metrics(
            step_rows,
            root_seed=seed,
            root_group=root_group,
            condition=condition,
            policy_id=policy_id,
            variant=variant,
            study_success=study_success,
            true_lifted=truth_lifted,
            goal_hold_steps=goal_hold_steps,
            controller=controller,
            interventions=interventions,
            recovery_outcomes=recovery_outcomes,
            native_success=native_success,
            technical_failure=technical_failure,
            control_period_s=control_period_s,
        )
        metric["camera_calibration"] = camera_profile
        metric["calibration_checks"] = calibration_checks
        metric["table_calibration"] = table_calibration
        metric["episode_completed"] = bool(step_rows) and technical_failure is None
        metric["environment_end_reason_evaluator_only"] = (
            "terminated" if final_native_info and not step_rows[-1]["truncated_evaluator_only"] and step_rows[-1]["terminated_evaluator_only"]
            else "time_limit" if final_native_info and step_rows[-1]["truncated_evaluator_only"]
            else "step_budget" if len(step_rows) == int(environment_config.max_episode_steps)
            else "incomplete"
        )
        return metric, step_rows, {
            "camera_profile": camera_profile,
            "calibration_checks": calibration_checks,
            "table_calibration": table_calibration,
        }
    except Exception as error:
        technical_failure = f"{type(error).__name__}: {error}"
        control_period_s = float(getattr(environment.unwrapped, "dt", 0.04))
        metric = _episode_metrics(
            step_rows,
            root_seed=seed,
            root_group=root_group,
            condition=condition,
            policy_id=policy_id,
            variant=variant,
            study_success=False,
            true_lifted=truth_lifted,
            goal_hold_steps=goal_hold_steps,
            controller=controller,
            interventions=interventions,
            recovery_outcomes=recovery_outcomes,
            native_success=native_success,
            technical_failure=technical_failure,
            control_period_s=control_period_s,
        )
        return metric, step_rows, {"error": technical_failure}
    finally:
        if renderer is not None:
            renderer.close()
        environment.close()


def _tapnextpp_availability(checkpoint_path: Path | None, project_root: Path) -> dict[str, Any]:
    import importlib.util

    local_checkpoint = None if checkpoint_path is None else Path(checkpoint_path)
    if local_checkpoint is not None and not local_checkpoint.is_absolute():
        local_checkpoint = project_root / local_checkpoint
    checkpoint_exists = local_checkpoint is not None and local_checkpoint.is_file()
    tapnet_available = importlib.util.find_spec("tapnet") is not None
    torchvision_available = importlib.util.find_spec("torchvision") is not None
    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch_version = torch.__version__
    except ImportError:
        device = "unavailable"
        torch_version = None
    if checkpoint_exists and tapnet_available and torchvision_available and device == "cuda":
        reason = "Dependencies and checkpoint exist, but this v2 profile has no verified TAPNext++ adapter execution; not run."
    else:
        missing = []
        if not checkpoint_exists:
            missing.append("local TAPNext++ checkpoint was not supplied or found")
        if not tapnet_available:
            missing.append("tapnet package is not installed")
        if not torchvision_available:
            missing.append("torchvision package is not installed")
        if device != "cuda":
            missing.append("no GPU is available and CPU inference latency has not been measured on this i3 profile")
        reason = "; ".join(missing)
    return {
        "status": "NOT_RUN",
        "actual_tap_run": False,
        "upstream_repository": "https://github.com/google-deepmind/tapnet",
        "upstream_revision": TAPNEXTPP_REVISION,
        "upstream_entrypoint": "tapnet.tapnextpp.votsp2026.model.TAPNextPP",
        "documented_causal_api": "TAPNextPP.from_checkpoint(path, device=..., input_resolution=256 or 512 to match checkpoint); track_frame(frame_bgr, query_points_xy=first_frame_points) then track_frame(frame_bgr, state=prior_state)",
        "frame_preprocessing": "upstream wrapper accepts BGR uint8 frames; current MuJoCo pipeline emits RGB uint8 and would require RGB-to-BGR conversion",
        "query_point_policy": "visually detected RGB-D contour center on the first frame; no simulator-selected query point",
        "tracking_direction": "causal forward only; no future frame access",
        "checkpoint_license": "Apache-2.0",
        "checkpoint_path": None if local_checkpoint is None else str(local_checkpoint),
        "checkpoint_exists": bool(checkpoint_exists),
        "checkpoint_sha256": _sha256_file(local_checkpoint) if checkpoint_exists else None,
        "tapnet_installed": tapnet_available,
        "torchvision_installed": torchvision_available,
        "torch_version": torch_version,
        "device": device,
        "reason_not_run": reason,
        "adapter_complete": False,
    }


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return None if not finite else float(np.percentile(finite, percentile))


def _method_validation_rows(episode_rows: Sequence[Mapping[str, Any]], tap_status: Mapping[str, Any]) -> list[dict[str, Any]]:
    validation = [row for row in episode_rows if row["root_group"] == "validation"]
    methods: list[dict[str, Any]] = []
    for episode in validation:
        steps = episode.get("_steps", [])
        tracks = [row for row in steps if row["track_valid"] and row["tracking_error_cm_evaluator_only"] is not None]
        ref_steps = [row for row in steps if row["segmentation_reference_error_cm_evaluator_only"] is not None]
        errors = [float(row["tracking_error_cm_evaluator_only"]) for row in tracks]
        ref_errors = [float(row["segmentation_reference_error_cm_evaluator_only"]) for row in ref_steps]
        latencies = [float(row["sensor_latency_ms"]) for row in steps]
        methods.append(
            {
                "root_scene_id": episode["root_scene_id"],
                "condition": episode["condition"],
                "policy_id": episode["policy_id"],
                "scenario_variant": episode["scenario_variant"],
                "method": "rgbd_color_contour_plus_depth_size_prior",
                "evidence_role": "causal_policy_observation_and_offline_tracking_measurement",
                "status": "MEASURED",
                "n_samples": len(steps),
                "n_visible": len(tracks),
                "dropout_rate": episode["tracking_dropout_rate"],
                "mean_position_error_cm": None if not errors else float(np.mean(errors)),
                "p95_position_error_cm": _percentile(errors, 95),
                "p95_sensor_latency_ms": _percentile(latencies, 95),
                "study_success": episode["study_success"],
            }
        )
        methods.append(
            {
                "root_scene_id": episode["root_scene_id"],
                "condition": episode["condition"],
                "policy_id": None,
                "scenario_variant": episode["scenario_variant"],
                "method": "mujoco_object_geom_segmentation_plus_depth",
                "evidence_role": "privileged_evaluator_only_upper_reference; never passed to policy",
                "status": "MEASURED" if ref_steps else "NO_REFERENCE_SAMPLES",
                "n_samples": len(ref_steps),
                "n_visible": sum(
                    row["segmentation_reference_positions_evaluator_only"].get("external_camera_0") is not None
                    for row in ref_steps
                ),
                "dropout_rate": None if not ref_steps else 1.0 - sum(
                    row["segmentation_reference_positions_evaluator_only"].get("external_camera_0") is not None
                    for row in ref_steps
                ) / len(ref_steps),
                "mean_position_error_cm": None if not ref_errors else float(np.mean(ref_errors)),
                "p95_position_error_cm": _percentile(ref_errors, 95),
                "p95_sensor_latency_ms": None,
                "study_success": None,
            }
        )
        methods.append(
            {
                "root_scene_id": episode["root_scene_id"],
                "condition": episode["condition"],
                "policy_id": None,
                "scenario_variant": episode["scenario_variant"],
                "method": "privileged_ground_truth",
                "evidence_role": "terminal study-success and offline tracking evaluator only; not a policy",
                "status": "EVALUATOR_ONLY",
                "n_samples": len(steps),
                "n_visible": len(steps),
                "dropout_rate": None,
                "mean_position_error_cm": None,
                "p95_position_error_cm": None,
                "p95_sensor_latency_ms": None,
                "study_success": episode["study_success"],
            }
        )
    methods.append(
        {
            "root_scene_id": None,
            "condition": "validation_development_only",
            "policy_id": None,
            "scenario_variant": "not_run",
            "method": "tapnextpp_causal_point_tracker",
            "evidence_role": "optional learned tracking comparator",
            "status": tap_status["status"],
            "n_samples": 0,
            "n_visible": 0,
            "dropout_rate": None,
            "mean_position_error_cm": None,
            "p95_position_error_cm": None,
            "p95_sensor_latency_ms": None,
            "study_success": None,
            "reason_not_run": tap_status["reason_not_run"],
        }
    )
    return methods


def _episode_tracking_summary(episode: Mapping[str, Any]) -> dict[str, Any]:
    steps = episode.get("_steps", [])
    tracked = [
        row
        for row in steps
        if row["track_valid"] and row["tracking_error_cm_evaluator_only"] is not None
    ]
    observed = [row for row in tracked if int(row.get("track_prediction_steps", 0)) == 0]
    predicted = [row for row in tracked if int(row.get("track_prediction_steps", 0)) > 0]
    occlusion_rows = [row for row in steps if row["occlusion_injected_evaluator_only"]]
    occlusion_observed = [
        row for row in occlusion_rows if row["track_valid"] and int(row.get("track_prediction_steps", 0)) == 0
    ]
    occlusion_predicted = [
        row for row in occlusion_rows if row["track_valid"] and int(row.get("track_prediction_steps", 0)) > 0
    ]
    errors = [float(row["tracking_error_cm_evaluator_only"]) for row in tracked]
    sensor_ms = [float(row["sensor_latency_ms"]) for row in steps]
    observation_ages = [int(row["observation_age_steps"]) for row in steps]
    return {
        "root_scene_id": episode["root_scene_id"],
        "condition": episode["condition"],
        "policy_id": episode["policy_id"],
        "scenario_variant": episode["scenario_variant"],
        "study_success": episode["study_success"],
        "n_policy_steps": len(steps),
        "n_valid_rgbd_steps": len(observed),
        "n_predicted_track_steps": len(predicted),
        "occlusion_window_steps": len(occlusion_rows),
        "occlusion_measured_track_steps": len(occlusion_observed),
        "occlusion_predicted_track_steps": len(occlusion_predicted),
        "occlusion_abstained_steps": len(occlusion_rows) - len(occlusion_observed) - len(occlusion_predicted),
        "dropout_rate": episode["tracking_dropout_rate"],
        "mean_position_error_cm_evaluator_only": None if not errors else float(np.mean(errors)),
        "p95_position_error_cm_evaluator_only": _percentile(errors, 95),
        "p95_sensor_latency_ms": _percentile(sensor_ms, 95),
        "maximum_observation_age_steps": max(observation_ages, default=0),
        "mean_observation_age_steps": None if not observation_ages else float(np.mean(observation_ages)),
        "fallback_count": episode["fallback_count"],
    }


def _paired_outcomes(episode_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    validation = [row for row in episode_rows if row["root_group"] == "validation"]
    by_key = {(row["root_seed"], row["condition"], row["policy_id"]): row for row in validation}
    roots = sorted({int(row["root_seed"]) for row in validation})
    clean_pairs = [
        (by_key.get((seed, "clean", "camera_baseline")), by_key.get((seed, "clean", "camera_reactive")))
        for seed in roots
    ]
    disturbed_pairs = [
        (by_key.get((seed, "gripper_opening", "camera_baseline")), by_key.get((seed, "gripper_opening", "camera_reactive")))
        for seed in roots
    ]
    clean_pairs = [(baseline, reactive) for baseline, reactive in clean_pairs if baseline and reactive]
    disturbed_pairs = [(baseline, reactive) for baseline, reactive in disturbed_pairs if baseline and reactive]
    baseline_failures = [(baseline, reactive) for baseline, reactive in disturbed_pairs if not baseline["study_success"]]
    baseline_successes = [(baseline, reactive) for baseline, reactive in disturbed_pairs if baseline["study_success"]]
    return {
        "root_scene_is_pairing_unit": True,
        "clean_pair_count": len(clean_pairs),
        "clean_baseline_successes": sum(bool(baseline["study_success"]) for baseline, _ in clean_pairs),
        "clean_reactive_successes": sum(bool(reactive["study_success"]) for _, reactive in clean_pairs),
        "clean_harm_rate": None
        if not clean_pairs
        else sum(bool(baseline["study_success"]) and not bool(reactive["study_success"]) for baseline, reactive in clean_pairs)
        / max(1, sum(bool(baseline["study_success"]) for baseline, _ in clean_pairs)),
        "gripper_opening_pair_count": len(disturbed_pairs),
        "disturbed_baseline_successes": sum(bool(baseline["study_success"]) for baseline, _ in disturbed_pairs),
        "disturbed_reactive_successes": sum(bool(reactive["study_success"]) for _, reactive in disturbed_pairs),
        "rescue_count_among_baseline_failures": sum(bool(reactive["study_success"]) for _, reactive in baseline_failures),
        "rescue_denominator_baseline_failures": len(baseline_failures),
        "rescue_rate": None
        if not baseline_failures
        else sum(bool(reactive["study_success"]) for _, reactive in baseline_failures) / len(baseline_failures),
        "harm_count_among_baseline_successes": sum(not bool(reactive["study_success"]) for _, reactive in baseline_successes),
        "harm_denominator_baseline_successes": len(baseline_successes),
        "harm_rate": None
        if not baseline_successes
        else sum(not bool(reactive["study_success"]) for _, reactive in baseline_successes) / len(baseline_successes),
    }


def _write_viewer_case(output_directory: Path, episode: Mapping[str, Any], step_rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    viewer_rows = [
        {
            "state_index": row["state_index"],
            "elapsed_seconds": row["elapsed_seconds"],
            "estimated_object_position_world_m": row["estimated_object_position_world_m"],
            "evaluator_true_object_position_world_m": row["object_position_world_m_evaluator_only"],
            "privileged_segmentation_position_world_m": row["segmentation_reference_positions_evaluator_only"],
            "track_valid": row["track_valid"],
            "uncertainty_m": row["track_uncertainty_m"],
            "fallback": row["fallback"],
            "recovery_skill": row["recovery_skill_policy_visible"],
            "requested_action": row["requested_action"],
        }
        for row in step_rows
    ]
    case = {
        "schema_id": "rewind-vision-v2-viewer-case-v1",
        "simulation_only": True,
        "description": "Causal camera estimates and post-hoc evaluator truth on one real development episode.",
        "root_scene_id": episode["root_scene_id"],
        "root_seed": episode["root_seed"],
        "condition": episode["condition"],
        "policy": episode["policy_id"],
        "physics_and_policy": "MuJoCo RGB-D simulation with hybrid gripper proprioception plus camera-estimated cube state",
        "trajectory_coordinates": "world XYZ metres",
        "estimated_path_label": "RGB-D color/contour estimate; dashed in SVG",
        "truth_path_label": "privileged MuJoCo evaluator only; solid in SVG; never used by the policy",
        "steps": viewer_rows,
    }
    case_path = output_directory / "vision-viewer-case.json"
    _atomic_json(case_path, case)

    valid = [row for row in viewer_rows if row["estimated_object_position_world_m"] is not None]
    truth = [row for row in viewer_rows if row["evaluator_true_object_position_world_m"] is not None]
    all_points = [
        np.asarray(row["estimated_object_position_world_m"], dtype=np.float64)
        for row in valid
    ] + [np.asarray(row["evaluator_true_object_position_world_m"], dtype=np.float64) for row in truth]
    if all_points:
        bounds = np.asarray(all_points)
        x_min, y_min = np.min(bounds[:, :2], axis=0) - 0.02
        x_max, y_max = np.max(bounds[:, :2], axis=0) + 0.02
        width, height, margin = 800, 600, 60
        def transform(point: Sequence[float]) -> tuple[float, float]:
            return (
                margin + (float(point[0]) - x_min) / max(x_max - x_min, 1e-9) * (width - 2 * margin),
                height - margin - (float(point[1]) - y_min) / max(y_max - y_min, 1e-9) * (height - 2 * margin),
            )
        estimate_points = [transform(row["estimated_object_position_world_m"]) for row in valid]
        truth_points = [transform(row["evaluator_true_object_position_world_m"]) for row in truth]
        path_estimate = " ".join(f"{x:.2f},{y:.2f}" for x, y in estimate_points)
        path_truth = " ".join(f"{x:.2f},{y:.2f}" for x, y in truth_points)
    else:
        width, height = 800, 600
        path_estimate = path_truth = ""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="white"/>'
        '<text x="24" y="30" font-size="18">REWIND vision-v2 — estimated vs evaluator trajectory</text>'
        f'<text x="24" y="52" font-size="13">{episode["root_scene_id"]} | {episode["condition"]} | {episode["policy_id"]} | world XY metres</text>'
        f'<polyline points="{path_truth}" fill="none" stroke="#222222" stroke-width="3"/>'
        f'<polyline points="{path_estimate}" fill="none" stroke="#0878c9" stroke-width="3" stroke-dasharray="8 5"/>'
        '<line x1="30" y1="575" x2="70" y2="575" stroke="#222" stroke-width="3"/><text x="78" y="580" font-size="13">evaluator truth (privileged, post-hoc)</text>'
        '<line x1="390" y1="575" x2="430" y2="575" stroke="#0878c9" stroke-width="3" stroke-dasharray="8 5"/><text x="438" y="580" font-size="13">causal RGB-D estimate</text>'
        '</svg>'
    )
    svg_path = output_directory / "estimated-vs-truth.svg"
    svg_path.write_text(svg, encoding="utf-8")
    return {"viewer_case": str(case_path), "trajectory_plot": str(svg_path)}


def _relative_viewer_artifacts(project_root: Path, artifacts: Mapping[str, str]) -> dict[str, str]:
    root = Path(project_root).resolve()
    result: dict[str, str] = {}
    for name, artifact_path in artifacts.items():
        candidate = Path(artifact_path).resolve()
        if root not in candidate.parents:
            raise VisionStudyError(f"Viewer artifact escapes the repository: {artifact_path}.")
        result[name] = str(candidate.relative_to(root))
    return result


def run_vision_study(
    *,
    project_root: Path,
    profile: str = "smoke",
    output_directory: Path | None = None,
    tap_checkpoint: Path | None = None,
) -> Path:
    if profile not in {"smoke", "pilot"}:
        raise ValueError("vision profile must be 'smoke' or 'pilot'.")
    root = Path(project_root).resolve()
    settings = VisionSettings.load()
    if profile == "smoke":
        train_target, validation_target = settings.smoke_train_roots, settings.smoke_validation_roots
    else:
        train_target, validation_target = settings.pilot_train_roots, settings.pilot_validation_roots
    if output_directory is None:
        run_name = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-vision-{uuid.uuid4().hex[:12]}"
        destination = root / "artifacts" / "runs" / run_name
    else:
        destination = Path(output_directory)
        if not destination.is_absolute():
            destination = root / destination
        destination = destination.resolve()
    if root not in destination.parents:
        raise VisionStudyError("Vision-v2 output directory must remain inside this repository.")
    destination.mkdir(parents=True, exist_ok=False)

    config_sha = _sha256_file(CONFIG_PATH)
    split_manifest = _seed_split_manifest(settings, root)
    split_path = destination / "root-split-manifest.json"
    _atomic_json(split_path, split_manifest)
    manifest_path = destination / "run-manifest.json"
    tap_status = _tapnextpp_availability(tap_checkpoint, root)
    manifest: dict[str, Any] = {
        "schema_id": SCHEMA_ID,
        "status": "RUNNING",
        "profile": profile,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": [
            sys.executable,
            "-m",
            "rewind.study.vision",
            "--profile",
            profile,
            "--output",
            str(destination.relative_to(root)),
        ]
        + ([] if tap_checkpoint is None else ["--tap-checkpoint", str(tap_checkpoint)]),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "mujoco": mujoco.__version__,
            "gymnasium": __import__("gymnasium").__version__,
            "platform": platform.platform(),
            "workers": 1,
            "omp_threads": os.environ.get("OMP_NUM_THREADS"),
            "mkl_threads": os.environ.get("MKL_NUM_THREADS"),
            "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        },
        "config_path": str(CONFIG_PATH.relative_to(root)),
        "config_sha256": config_sha,
        "root_split_manifest": str(split_path.relative_to(root)),
        "root_split_checksum_sha256": split_manifest["checksum_sha256"],
        "tapnextpp": tap_status,
        "claims": {
            "simulation_only": True,
            "policy_uses_privileged_object_pose": False,
            "policy_uses_privileged_contact_or_segmentation": False,
            "test_roots_opened": False,
            "official_validation_or_final_evaluation": False,
            "hardware_generalization": False,
        },
    }
    _atomic_json(manifest_path, manifest)
    try:
        environment_config = load_config(root / "configs" / "default.toml")
        controller_config = load_controller_config(root / "configs" / "controller.toml")
        selected, screen_rows = _screen_roots(
            environment_config,
            settings,
            split_manifest,
            train_target,
            validation_target,
        )
        train_roots = selected["train"]
        validation_roots = selected["validation"]
        if set(row["root_scene_id"] for row in train_roots) & set(row["root_scene_id"] for row in validation_roots):
            raise VisionStudyError("Training and development-validation root sets overlap.")
        _atomic_json(
            destination / "seed-screening.json",
            {
                "schema_id": "rewind-vision-v2-seed-screening-v1",
                "filter": "pre-action reset observation: desired_goal_z - achieved_goal_z >= configured 0.10 m",
                "selected_roots_by_group": selected,
                "candidate_attempts": screen_rows,
                "rejected_count": sum(not bool(row["accepted"]) for row in screen_rows),
                "selected_train_count": len(train_roots),
                "selected_validation_count": len(validation_roots),
                "sealed_test_roots_reset": False,
            },
        )
        _write_jsonl(destination / "root-attempts.jsonl", screen_rows)

        run_plan: list[tuple[Mapping[str, Any], str, str, str, bool]] = []
        for root_record in train_roots:
            run_plan.append((root_record, "clean", "camera_baseline", "nominal", False))
        for root_record in validation_roots:
            run_plan.extend(
                [
                    (root_record, "clean", "camera_baseline", "nominal", False),
                    (root_record, "clean", "camera_reactive", "nominal", False),
                    (root_record, "gripper_opening", "camera_baseline", "nominal", False),
                    (root_record, "gripper_opening", "camera_reactive", "nominal", True),
                    (root_record, "clean", "camera_reactive", "occlusion", False),
                    (root_record, "clean", "camera_reactive", "camera_shift", False),
                    (root_record, "clean", "camera_reactive", "sensor_latency_1step", False),
                ]
            )

        internal_episodes: list[dict[str, Any]] = []
        all_steps: list[dict[str, Any]] = []
        calibration_records: list[dict[str, Any]] = []
        for root_record, condition, policy_id, variant, save_samples in run_plan:
            episode_settings = settings
            if variant == "sensor_latency_1step":
                episode_settings = replace(
                    settings,
                    sensor_latency_steps=settings.latency_stress_steps,
                    maximum_observation_age_steps=settings.latency_stress_steps,
                )
            metric, step_rows, calibration = _run_vision_episode(
                project_root=root,
                environment_config=environment_config,
                controller_config=controller_config,
                settings=episode_settings,
                output_directory=destination,
                seed=int(root_record["seed"]),
                root_group=str(root_record["split"]),
                condition=condition,
                policy_id=policy_id,
                variant=variant,
                save_samples=save_samples,
            )
            internal_episodes.append({**metric, "_steps": step_rows})
            for row in step_rows:
                all_steps.append(row)
            calibration_records.append(
                {
                    "root_scene_id": metric["root_scene_id"],
                    "condition": condition,
                    "policy_id": policy_id,
                    "variant": variant,
                    **calibration,
                }
            )

        visible_episodes = [
            {key: value for key, value in episode.items() if key != "_steps"}
            for episode in internal_episodes
        ]
        validation_methods = _method_validation_rows(internal_episodes, tap_status)
        paired = _paired_outcomes(visible_episodes)
        if not validation_methods:
            raise VisionStudyError("The run produced no development-validation method rows.")

        round_trip_checks = [
            check
            for record in calibration_records
            for check in record.get("calibration_checks", {}).values()
        ]
        scene_projection_checks = [
            check.get("rendered_scene_projection", {})
            for record in calibration_records
            for check in record.get("calibration_checks", {}).values()
        ]
        projection_passed = bool(round_trip_checks) and all(bool(check.get("passed")) for check in round_trip_checks)
        scene_projection_passed = bool(scene_projection_checks) and all(bool(check.get("passed")) for check in scene_projection_checks)
        technical_failures = [row for row in visible_episodes if row["technical_failure"]]
        test_roots = [row for row in split_manifest["roots"] if row["split"] == "test_sealed"]
        opened_seeds = {int(row["seed"]) for row in screen_rows}
        if opened_seeds & {int(row["seed"]) for row in test_roots}:
            raise VisionStudyError("A sealed test-assigned root was reset during candidate screening.")

        rgbd_errors = [
            float(row["tracking_error_cm_evaluator_only"])
            for row in all_steps
            if row["root_group"] == "validation"
            and row["track_valid"]
            and row["tracking_error_cm_evaluator_only"] is not None
        ]
        rgbd_samples = [row for row in all_steps if row["root_group"] == "validation"]
        segmentation_errors = [
            float(row["segmentation_reference_error_cm_evaluator_only"])
            for row in rgbd_samples
            if row["segmentation_reference_error_cm_evaluator_only"] is not None
        ]
        sensor_latencies = [float(row["sensor_latency_ms"]) for row in rgbd_samples]
        validation_case_summaries = [
            _episode_tracking_summary(episode)
            for episode in internal_episodes
            if episode["root_group"] == "validation"
        ]
        clean_baseline_summary = next(
            (
                summary
                for summary in validation_case_summaries
                if summary["condition"] == "clean"
                and summary["policy_id"] == "camera_baseline"
                and summary["scenario_variant"] == "nominal"
            ),
            None,
        )
        if clean_baseline_summary is None:
            raise VisionStudyError("The paired clean camera-baseline episode did not produce a validation summary.")
        all_finite_model_inputs = all(
            bool(row["model_input_finite"]) for row in rgbd_samples if row["track_valid"]
        )
        delayed_observation_observed = any(
            episode["scenario_variant"] == "sensor_latency_1step"
            and any(int(step["observation_age_steps"]) >= settings.latency_stress_steps for step in episode["_steps"])
            for episode in internal_episodes
            if episode["root_group"] == "validation"
        )
        stress_rows = [row for row in visible_episodes if row["scenario_variant"] in {"occlusion", "camera_shift"}]
        stress_fallback_count = sum(int(row["fallback_count"]) for row in stress_rows)
        calibration_gate = projection_passed and scene_projection_passed
        regression_checks = {
            "root_split_checksum_present": bool(split_manifest.get("checksum_sha256")),
            "train_validation_roots_disjoint": not bool(
                set(row["root_scene_id"] for row in train_roots) & set(row["root_scene_id"] for row in validation_roots)
            ),
            "test_roots_unopened": not bool(opened_seeds & {int(row["seed"]) for row in test_roots}),
            "independent_project_backproject_checks_passed": projection_passed,
            "rendered_known_scene_projection_checks_passed": scene_projection_passed,
            "model_inputs_finite_when_track_valid": all_finite_model_inputs,
            "real_rgbd_closed_loop_validation_episode": any(
                row["episode_completed"]
                and row["root_group"] == "validation"
                and row["n_valid_rgbd_track_steps"] > 0
                for row in visible_episodes
            ),
            "occlusion_or_camera_shift_fallback_observed": stress_fallback_count > 0,
            "one_step_sensor_latency_injected_and_observed": delayed_observation_observed,
            "paired_validation_rows_present": paired["gripper_opening_pair_count"] > 0,
            "technical_failures": len(technical_failures),
            "tapnextpp_actually_run": False,
        }
        if not calibration_gate:
            raise VisionStudyError("Camera calibration or rendered-scene projection check failed; inspect calibration JSON.")

        method_rows_path = destination / "vision-validation-methods.csv"
        _write_csv(method_rows_path, validation_methods)
        episode_path = destination / "vision-validation-episodes.csv"
        _write_csv(episode_path, visible_episodes)
        step_path = destination / "vision-step-traces.jsonl"
        _write_jsonl(step_path, all_steps)
        calibration_path = destination / "camera-profile-and-calibration.json"
        _atomic_json(
            calibration_path,
            {
                "schema_id": "rewind-vision-v2-camera-profile-v1",
                "render_dimensions_pixels": [settings.width, settings.height],
                "frame_rate_hz": settings.frame_rate_hz,
                "control_period_s": 1.0 / settings.frame_rate_hz,
                "depth_convention": "positive metric camera-axis depth in metres; invalid and >5 m depth excluded",
                "projection_convention": "OpenGL/MuJoCo camera: local +X right, +Y up, camera looks along -Z",
                "pixel_origin": "upper-left, integer pixel centers, principal point ((W-1)/2,(H-1)/2)",
                "camera_and_scene_checks": calibration_records,
                "independent_project_backproject_tests": True,
                "cube_center_prior": {"side_m": settings.cube_side_m, "visible_top_surface_offset_m": -settings.cube_side_m / 2.0},
                "table_plane_calibration": "static table0 geometry, verified against configured 0.40 m; no per-frame object truth",
            },
        )

        viewer_source = next(
            (
                episode
                for episode in internal_episodes
                if episode["root_group"] == "validation"
                and episode["condition"] == "gripper_opening"
                and episode["policy_id"] == "camera_reactive"
            ),
            next((episode for episode in internal_episodes if episode["root_group"] == "validation"), None),
        )
        viewer_artifacts: dict[str, str] = {}
        if viewer_source is not None:
            viewer_artifacts = _write_viewer_case(destination, viewer_source, viewer_source["_steps"])

        report: dict[str, Any] = {
            "schema_id": SCHEMA_ID,
            "status": "PARTIAL",
            "profile": profile,
            "scope": "new development-only Phase 10 vision-v2 pilot; no official or final evaluation",
            "scene_counts": {
                "selected_train_roots": len(train_roots),
                "selected_validation_roots": len(validation_roots),
                "sealed_test_roots_assigned_but_unopened": len(test_roots),
                "candidate_screen_attempts": len(screen_rows),
                "candidate_rejections": sum(not bool(row["accepted"]) for row in screen_rows),
                "policy_episodes": len(visible_episodes),
                "technical_failures": len(technical_failures),
            },
            "observation_contract": {
                "policy_visible": [
                    "gripper xyz position/velocity from documented Fetch proprioception indices 0:3 and 20:23",
                    "finger positions/velocities from indices 9:11 and 23:25",
                    "public desired_goal",
                    "causal RGB-D cube position, finite-difference velocity, confidence, missingness, timestamp, and uncertainty",
                ],
                "not_policy_visible": [
                    "Fetch flat observation indices 3:9 and 11:20 (cube position/relative position/rotation/velocity/angular velocity)",
                    "achieved_goal/object truth, contact, object geom ID/segmentation, disturbance schedule, root IDs, future frames, and evaluator outcomes",
                ],
                "model_input_adapter": "existing 31-feature allowlist generated from hybrid FetchState only; existing truth-trained dynamics/risk checkpoints were not used for decisions",
                "learned_model_retraining": "not performed; perception-noisy model fitting is a follow-up",
                "controller_inputs": "legacy scripted controller and recovery skills receive only a FetchState constructed from gripper proprioception plus RGB-D estimates",
            },
            "camera_baseline": {
                "name": "two-view causal RGB-D dark-color/contour tracker",
                "depth_scale": "MuJoCo metric depth; optical camera-axis depth",
                "center_correction": "visible top surface median with fixed 0.05 m cube-size prior; subtract half side from top z",
                "frame_time_alignment": "state s_t image and public proprioception select action a_t; no future frame read",
                "reported_case": "single clean, nominal camera_baseline episode; not pooled with faults or stress variants",
                "n_policy_steps": clean_baseline_summary["n_policy_steps"],
                "n_valid_steps": clean_baseline_summary["n_valid_rgbd_steps"],
                "p95_sensor_latency_ms": clean_baseline_summary["p95_sensor_latency_ms"],
                "p95_position_error_cm_evaluator_only": clean_baseline_summary["p95_position_error_cm_evaluator_only"],
                "mean_position_error_cm_evaluator_only": clean_baseline_summary["mean_position_error_cm_evaluator_only"],
                "dropout_rate": clean_baseline_summary["dropout_rate"],
                "clean_study_success": clean_baseline_summary["study_success"],
            },
            "rgbd_validation_by_case": validation_case_summaries,
            "all_validation_traces_context_only": {
                "note": "Pooled traces include clean, gripper-opening, occlusion, shifted-camera, and delayed-observation episodes; not a single operating-condition baseline and not independent scene samples.",
                "n_policy_steps": len(rgbd_samples),
                "n_valid_steps": len(rgbd_errors),
                "mean_error_cm_evaluator_only": None if not rgbd_errors else float(np.mean(rgbd_errors)),
                "p95_error_cm_evaluator_only": _percentile(rgbd_errors, 95),
                "dropout_rate": None if not rgbd_samples else 1.0 - len(rgbd_errors) / len(rgbd_samples),
                "p95_sensor_latency_ms": _percentile(sensor_latencies, 95),
            },
            "privileged_segmentation_reference": {
                "label": "simulator geom segmentation + metric depth; evaluator only, never policy input",
                "n_samples": len(segmentation_errors),
                "mean_position_error_cm_evaluator_only": None if not segmentation_errors else float(np.mean(segmentation_errors)),
                "p95_position_error_cm_evaluator_only": _percentile(segmentation_errors, 95),
            },
            "privileged_truth_evaluator": {
                "label": "terminal success and offline tracking metric only; no truth-state policy row",
                "successes_by_policy_and_condition": {
                    f"{row['policy_id']}:{row['condition']}:{row['scenario_variant']}": {
                        "successes": int(row["study_success"]),
                        "episodes": 1,
                        "root_scene_id": row["root_scene_id"],
                    }
                    for row in visible_episodes
                    if row["root_group"] == "validation"
                },
            },
            "tapnextpp_validation_row": tap_status,
            "paired_outcomes": paired,
            "calibration_gate": {
                "passed": calibration_gate,
                "round_trip_check_count": len(round_trip_checks),
                "rendered_scene_projection_check_count": len(scene_projection_checks),
                "round_trip_all_passed": projection_passed,
                "scene_projection_all_passed": scene_projection_passed,
            },
            "robustness_checks": {
                "occlusion_policy": (
                    "synthetic disk is centered on evaluator-projected cube center but only the masked RGB-D frames reach policy; "
                    f"constant-velocity estimates last at most {settings.maximum_prediction_gap_steps} missing control steps "
                    f"with {settings.prediction_uncertainty_growth_m_per_step:.3f} m added uncertainty per step, then abstain"
                ),
                "camera_shift_policy": (
                    "moved the free view by configured 3 cm after state 20; the baseline pose guard records the change, "
                    "and current per-frame calibrated extrinsics are used only within configured translation/rotation bounds"
                ),
                "stress_episode_fallback_steps": stress_fallback_count,
                "missing_or_uncertain_track_action": "zero Cartesian command and bounded gripper hold; controller state does not advance",
                "base_sensor_latency_steps": settings.sensor_latency_steps,
                "injected_latency_stress_steps": settings.latency_stress_steps,
                "latency_stress_summary": next(
                    (summary for summary in validation_case_summaries if summary["scenario_variant"] == "sensor_latency_1step"),
                    None,
                ),
                "control_period_ms": 1000.0 / settings.frame_rate_hz,
            },
            "regression_checks": regression_checks,
            "artifacts": {
                "validation_methods_csv": str(method_rows_path.relative_to(root)),
                "validation_episodes_csv": str(episode_path.relative_to(root)),
                "step_traces_jsonl": str(step_path.relative_to(root)),
                "camera_calibration_json": str(calibration_path.relative_to(root)),
                **_relative_viewer_artifacts(root, viewer_artifacts),
            },
            "limitations": [
                "small development pilot; validation roots are not official calibration or final-test scenes",
                "TAPNext++ was not run and no adapter is claimed complete",
                "the color tracker assumes a dark, upright 5 cm cube and can abstain under occlusion or camera shift",
                "existing learned dynamics/risk checkpoints were trained with privileged state distributions and were not used for online decisions",
                "camera/control timings are local simulation measurements, not hard-real-time or hardware claims",
            ],
        }
        report_path = destination / "vision-v2-report.json"
        _atomic_json(report_path, report)
        _write_csv(destination / "vision-v2-episodes.csv", visible_episodes)

        status = "PARTIAL" if not technical_failures else "PARTIAL_WITH_TECHNICAL_FAILURES"
        manifest.update(
            {
                "status": status,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "root_counts": report["scene_counts"],
                "regression_checks": regression_checks,
                "report": str(report_path.relative_to(root)),
                "test_roots_opened": False,
                "technical_failure_count": len(technical_failures),
                "pilot_only": True,
            }
        )
        _atomic_json(manifest_path, manifest)
        return manifest_path
    except Exception as error:
        manifest.update(
            {
                "status": "FAIL",
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "error": f"{type(error).__name__}: {error}",
                "test_roots_opened": False,
            }
        )
        _atomic_json(manifest_path, manifest)
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the independent Phase 10 vision-v2 development experiment.")
    parser.add_argument("--profile", choices=("smoke", "pilot"), default="smoke")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tap-checkpoint", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    try:
        manifest_path = run_vision_study(
            project_root=root,
            profile=arguments.profile,
            output_directory=arguments.output,
            tap_checkpoint=arguments.tap_checkpoint,
        )
    except Exception as error:
        print(f"REWIND vision-v2: FAIL ({type(error).__name__}: {error})", file=sys.stderr)
        return 1
    print("REWIND vision-v2: PARTIAL (development RGB-D pilot; TAPNext++ not run)")
    print(f"Manifest: {manifest_path.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

