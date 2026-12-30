"""Profile RGB-D rendering and tracker stages on a real MuJoCo scene."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
import platform
from pathlib import Path
import sys
import time
import uuid
from typing import Any, Sequence

import mujoco
import numpy as np

from rewind.config import load_config
from rewind.environment import make_environment
from rewind.study.vision import (
    FixedCameraRenderer,
    RGBDCubeTracker,
    VisionSettings,
    _atomic_json,
    _capture_sensor_state,
)


STAGE_NAMES = (
    "frame_prepare_ms",
    "backprojection_ms",
    "mask_construction_ms",
    "component_labeling_ms",
    "candidate_scoring_ms",
)


def _distribution(values: Sequence[float]) -> dict[str, float | int]:
    samples = np.asarray(values, dtype=np.float64)
    if samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("A profile distribution requires finite timing samples.")
    return {
        "count": int(samples.size),
        "mean_ms": float(np.mean(samples)),
        "p50_ms": float(np.percentile(samples, 50)),
        "p95_ms": float(np.percentile(samples, 95)),
        "p99_ms": float(np.percentile(samples, 99)),
        "max_ms": float(np.max(samples)),
    }


def _measure_render_and_tracker(
    renderer: FixedCameraRenderer,
    tracker: RGBDCubeTracker,
    camera_name: str,
    *,
    samples: int,
    warmup: int,
) -> dict[str, Any]:
    render_times: list[float] = []
    track_times: list[float] = []
    stage_times: dict[str, list[float]] = {name: [] for name in STAGE_NAMES}
    rendered = None

    for index in range(warmup + samples):
        started = time.perf_counter_ns()
        rendered = renderer.render(camera_name)
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        if index >= warmup:
            render_times.append(elapsed_ms)

        timings: dict[str, float] = {}
        started = time.perf_counter_ns()
        tracker.track(
            rendered.rgb,
            rendered.depth_m,
            rendered.calibration,
            prior_position_world_m=None,
            initial_scene=True,
            profile_timings_ms=timings,
        )
        track_elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        if index >= warmup:
            track_times.append(track_elapsed_ms)
            for name in STAGE_NAMES:
                if name in timings:
                    stage_times[name].append(float(timings[name]))

    if rendered is None:
        raise RuntimeError("The render/profile loop produced no camera frame.")
    return {
        "rgbd_render": _distribution(render_times),
        "tracker_total": _distribution(track_times),
        "tracker_stages": {name.removesuffix("_ms"): _distribution(values) for name, values in stage_times.items()},
        "frame_shape": list(rendered.rgb.shape),
        "depth_shape": list(rendered.depth_m.shape),
    }


def run_profile(
    *,
    project_root: Path,
    output_directory: Path | None = None,
    seed: int = 42,
    samples: int = 100,
    warmup: int = 10,
) -> Path:
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 20:
        raise ValueError("samples must be an integer of at least 20 for useful tail percentiles.")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 1:
        raise ValueError("warmup must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    root = Path(project_root).resolve()
    if output_directory is None:
        output = root / "artifacts" / "runs" / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-vision-profile-{uuid.uuid4().hex[:12]}"
    else:
        output = Path(output_directory)
        if not output.is_absolute():
            output = root / output
        output = output.resolve()
    if root not in output.parents:
        raise ValueError("Profile output must remain inside the repository.")
    output.mkdir(parents=True, exist_ok=False)

    settings = VisionSettings.load()
    environment_config = load_config(root / "configs" / "default.toml")
    environment = make_environment(environment_config)
    renderer: FixedCameraRenderer | None = None
    try:
        environment.reset(seed=seed)
        control_period_s = float(environment.unwrapped.dt)
        renderer = FixedCameraRenderer(environment, settings)
        tracker = RGBDCubeTracker(settings)
        camera_results: dict[str, Any] = {}
        for camera_name in ("external_camera_0", renderer.secondary_name):
            camera_result = _measure_render_and_tracker(
                renderer,
                tracker,
                camera_name,
                samples=samples,
                warmup=warmup,
            )
            camera_results[camera_name] = camera_result

        full_cycle_ms: list[float] = []
        last_pixels: dict[str, tuple[float, float] | None] = {
            "external_camera_0": None,
            renderer.secondary_name: None,
        }
        guard = None
        for index in range(warmup + samples):
            _, _, _, guard, _, elapsed_ms = _capture_sensor_state(
                renderer=renderer,
                settings=settings,
                tracker=tracker,
                guard=guard,
                prior_position_m=None,
                last_pixels=last_pixels,
                state_index=0,
                control_period_s=control_period_s,
                occlusion=False,
            )
            if index >= warmup:
                full_cycle_ms.append(float(elapsed_ms))

        report_path = output / "vision-stage-profile.json"
        report = {
            "schema_id": "rewind-vision-stage-profile-v1",
            "status": "PROFILED",
            "profile_kind": "single reset scene; no policy, episode rollout, or reserved evaluation roots",
            "seed": seed,
            "samples_per_view": samples,
            "warmup_per_view": warmup,
            "control_period_ms": control_period_s * 1000.0,
            "image_dimensions_pixels": [settings.width, settings.height],
            "camera_results": camera_results,
            "two_view_sensor_cycle": {
                "description": "actual _capture_sensor_state path: serial RGB-D rendering, tracker, and camera fusion; excludes policy and physics stepping",
                "timing": _distribution(full_cycle_ms),
                "observed_deadline_misses": sum(value > control_period_s * 1000.0 for value in full_cycle_ms),
                "deadline_miss_count_denominator": samples,
            },
            "method_notes": [
                "The renderer distribution is for FixedCameraRenderer.render per view, including calibration update and RGB plus metric-depth renders.",
                "Tracker stage distributions are measured inside the unchanged RGB-D tracker on the exact RGB-D frames returned by that renderer.",
                "Stage percentiles are separate distributions and must not be added to reconstruct a cycle percentile.",
                "The component-label stage receives the production tracker validity mask; no synthetic mask is used.",
                "The timed sensor cycle includes both views and fusion but does not advance physics or call the learned policy.",
            ],
            "runtime": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "mujoco": mujoco.__version__,
                "platform": platform.platform(),
                "processor": platform.processor(),
                "workers": 1,
                "omp_threads": os.environ.get("OMP_NUM_THREADS"),
                "mkl_threads": os.environ.get("MKL_NUM_THREADS"),
                "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            },
            "reserved_roots_opened": 0,
        }
        _atomic_json(report_path, report)
        manifest_path = output / "run-manifest.json"
        _atomic_json(
            manifest_path,
            {
                "schema_id": "rewind-vision-stage-profile-manifest-v1",
                "status": "PROFILED",
                "command": [
                    sys.executable,
                    "-m",
                    "rewind.study.vision_profile",
                    "--seed",
                    str(seed),
                    "--samples",
                    str(samples),
                    "--warmup",
                    str(warmup),
                    "--output",
                    str(output.relative_to(root)),
                ],
                "seed": seed,
                "reserved_roots_opened": 0,
                "report": str(report_path.relative_to(root)),
            },
        )
        return manifest_path
    finally:
        if renderer is not None:
            renderer.close()
        environment.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Profile MuJoCo RGB-D rendering and vision tracker stages.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    try:
        manifest_path = run_profile(
            project_root=root,
            output_directory=arguments.output,
            seed=arguments.seed,
            samples=arguments.samples,
            warmup=arguments.warmup,
        )
    except Exception as error:
        print(f"REWIND vision profile: FAIL ({type(error).__name__}: {error})", file=sys.stderr)
        return 1
    print(f"REWIND vision profile: PROFILED ({manifest_path.relative_to(root)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())