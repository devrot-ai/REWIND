import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import uuid

from rewind import __version__
from rewind.config import EnvironmentConfig, load_config
from rewind.environment import register_robotics_environments, render_rgb_diagnostic, run_smoke

PACKAGE_DISTRIBUTIONS = {
    "gymnasium": "gymnasium",
    "gymnasium-robotics": "gymnasium-robotics",
    "mujoco": "mujoco",
    "numpy": "numpy",
    "pytest": "pytest",
}
REQUIRED_DISTRIBUTIONS = ("gymnasium", "gymnasium-robotics", "mujoco", "numpy")


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for display_name, distribution in PACKAGE_DISTRIBUTIONS.items():
        try:
            versions[display_name] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[display_name] = "not installed"
    return versions


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return project_root() / "configs" / "default.toml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rewind", description="REWIND Phase 00 diagnostics")
    commands = parser.add_subparsers(dest="command", required=True)

    doctor_parser = commands.add_parser("doctor", help="check runtime packages and explicit task registration")
    doctor_parser.add_argument("--config", type=Path, default=default_config_path())

    smoke_parser = commands.add_parser("smoke", help="run ten finite zero-action simulation steps")
    smoke_parser.add_argument("--seed", type=int, default=42)
    smoke_parser.add_argument("--config", type=Path, default=default_config_path())

    rgb_parser = commands.add_parser("rgb", help="optionally test and save one RGB render")
    rgb_parser.add_argument("--seed", type=int, default=42)
    rgb_parser.add_argument("--config", type=Path, default=default_config_path())

    return parser


def print_versions(versions: dict[str, str]) -> None:
    print("Package versions:")
    for name, version in versions.items():
        print(f"  {name}: {version}")


def _check_required_packages(versions: dict[str, str]) -> None:
    missing = [name for name in REQUIRED_DISTRIBUTIONS if versions[name] == "not installed"]
    if missing:
        raise RuntimeError(f"Missing runtime packages: {', '.join(missing)}")


def _doctor(config: EnvironmentConfig, versions: dict[str, str]) -> dict[str, object]:
    _check_required_packages(versions)
    register_robotics_environments()
    import gymnasium as gym

    specification = gym.spec(config.id)
    if specification.id != config.id:
        raise RuntimeError(f"Gymnasium resolved an unexpected task: {specification.id}")

    print("REWIND doctor: PASS")
    print(f"Python: {platform.python_version()} ({platform.python_implementation()})")
    print(f"Platform: {platform.platform()}")
    print_versions(versions)
    print(f"Registered environment: {config.id}")
    print(f"Configured max_episode_steps: {config.max_episode_steps}")
    return {"environment_id": config.id, "registered": True}


def _smoke(config: EnvironmentConfig, seed: int, versions: dict[str, str]) -> dict[str, object]:
    _check_required_packages(versions)
    result = run_smoke(config, seed)
    print("REWIND smoke: PASS")
    print_versions(versions)
    print(f"Environment: {result.environment_id}")
    print(f"Observation keys: {', '.join(result.observation_keys)}")
    print(f"Action shape: {result.action_shape}")
    print(f"Action bounds (actual): low={result.action_low}; high={result.action_high}")
    print(f"Actions taken: {result.actions_taken} zero actions; all observations finite")
    print(f"MuJoCo timestep: {result.physics_timestep_seconds:.6f} seconds")
    print(f"MuJoCo substeps per action: {result.physics_substeps}")
    print(f"Effective control frequency: {result.control_frequency_hz:.3f} Hz")
    print("Rendering: not tested (use `python -m rewind rgb --seed 42` for the optional diagnostic)")
    return {
        "environment_id": result.environment_id,
        "observation_keys": list(result.observation_keys),
        "action_shape": list(result.action_shape),
        "action_low": list(result.action_low),
        "action_high": list(result.action_high),
        "actions_taken": result.actions_taken,
        "physics_timestep_seconds": result.physics_timestep_seconds,
        "physics_substeps": result.physics_substeps,
        "control_frequency_hz": result.control_frequency_hz,
        "observations_finite": True,
        "rendering_tested": False,
    }


def _rgb(
    config: EnvironmentConfig,
    seed: int,
    versions: dict[str, str],
    run_directory: Path,
) -> tuple[dict[str, object], str]:
    _check_required_packages(versions)
    frame = render_rgb_diagnostic(config, seed)
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError('RGB image saving requires the optional extra: pip install -e ".[render]"') from error

    frame_path = run_directory / "rgb-diagnostic.png"
    Image.fromarray(frame).save(frame_path)
    relative_frame = str(frame_path.relative_to(project_root()))
    print("REWIND RGB diagnostic: PASS")
    print_versions(versions)
    print(f"Environment: {config.id}")
    print(f"Frame: {frame.shape[1]}x{frame.shape[0]} RGB uint8")
    print(f"Rendering: tested; saved to {relative_frame}")
    return {"frame_shape": list(frame.shape), "frame_dtype": str(frame.dtype), "rendering_tested": True}, relative_frame


def _write_run_manifest(
    run_directory: Path,
    run_id: str,
    command: list[str],
    config_path: Path,
    config: EnvironmentConfig | None,
    seed: int | None,
    versions: dict[str, str],
    status: str,
    result: dict[str, object] | None,
    error: str | None,
    extra_artifacts: list[str],
) -> Path:
    manifest_path = run_directory / "run.json"
    relative_manifest = str(manifest_path.relative_to(project_root()))
    manifest = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "resolved_config": config.to_dict() if config is not None else None,
        "config_path": str(config_path.resolve()),
        "seed": seed,
        "versions": {
            "rewind": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            **versions,
        },
        "status": status,
        "result": result,
        "error": error,
        "artifact_paths": [relative_manifest, *extra_artifacts],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def main(argv: list[str] | None = None) -> int:
    raw_arguments = list(sys.argv[1:] if argv is None else argv)
    arguments = build_parser().parse_args(raw_arguments)
    root = project_root()
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex}"
    run_directory = root / "artifacts" / "runs" / run_id
    run_directory.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-m", "rewind", *raw_arguments]
    config_path = arguments.config
    config: EnvironmentConfig | None = None
    seed = getattr(arguments, "seed", None)
    versions = package_versions()
    result: dict[str, object] | None = None
    extra_artifacts: list[str] = []
    error_text: str | None = None

    print(f"Run ID: {run_id}")
    try:
        config = load_config(config_path)
        if seed is not None and seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        if arguments.command == "doctor":
            result = _doctor(config, versions)
        elif arguments.command == "smoke":
            result = _smoke(config, seed, versions)
        elif arguments.command == "rgb":
            result, frame_path = _rgb(config, seed, versions, run_directory)
            extra_artifacts.append(frame_path)
    except Exception as error:
        error_text = f"{type(error).__name__}: {error}"
        print(f"REWIND {arguments.command}: FAIL - {error_text}", file=sys.stderr)

    manifest_path = _write_run_manifest(
        run_directory=run_directory,
        run_id=run_id,
        command=command,
        config_path=config_path,
        config=config,
        seed=seed,
        versions=versions,
        status="failed" if error_text else "passed",
        result=result,
        error=error_text,
        extra_artifacts=extra_artifacts,
    )
    print(f"Run manifest: {manifest_path.relative_to(root)}")
    return 1 if error_text else 0