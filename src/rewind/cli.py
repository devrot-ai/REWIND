import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import uuid

from rewind import __version__
from rewind.baseline import BaselineRun, run_baseline, stage_transition_trace
from rewind.config import EnvironmentConfig, load_config
from rewind.control_config import load_controller_config
from rewind.controller import CONTROLLER_VERSION
from rewind.dataset import collect_dataset
from rewind.dynamics import (
    DEFAULT_DATASET,
    DEFAULT_DYNAMICS_CONFIG,
    evaluate_dynamics,
    find_latest_checkpoint,
    load_dynamics_settings,
    train_dynamics,
)
from rewind.risk import (
    DEFAULT_DATASET as DEFAULT_RISK_DATASET,
    DEFAULT_RISK_CONFIG,
    evaluate_risk,
    find_latest_risk_checkpoint,
    load_risk_settings,
    train_risk,
)
from rewind.plan_demo import (
    DEFAULT_DATASET as DEFAULT_PLANNER_DATASET,
    DEFAULT_PLANNER_CONFIG,
    run_plan_demo,
)
from rewind.replay_viewer import (
    DEFAULT_REPLAY_DATASET,
    export_demo_bundle,
    find_latest_planner_run,
)
from rewind.experience_collection import audit_episode_store_with_regeneration, collect_episode_store
from rewind.episode_store import PROFILE_ROOT_COUNTS
from rewind.rescue_demo import DEFAULT_FORCE_LEVELS_N, run_rescue_demo
from rewind.environment import register_robotics_environments, render_rgb_diagnostic, run_smoke
from rewind.replay_check import run_replay_check

PACKAGE_DISTRIBUTIONS = {
    "gymnasium": "gymnasium",
    "gymnasium-robotics": "gymnasium-robotics",
    "mujoco": "mujoco",
    "numpy": "numpy",
    "pytest": "pytest",
    "torch": "torch",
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


def default_controller_config_path() -> Path:
    return project_root() / "configs" / "controller.toml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rewind", description="REWIND simulator diagnostics, replay, and recovery experiments"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    doctor_parser = commands.add_parser("doctor", help="check runtime packages and explicit task registration")
    doctor_parser.add_argument("--config", type=Path, default=default_config_path())

    smoke_parser = commands.add_parser("smoke", help="run ten finite zero-action simulation steps")
    smoke_parser.add_argument("--seed", type=int, default=42)
    smoke_parser.add_argument("--config", type=Path, default=default_config_path())

    rgb_parser = commands.add_parser("rgb", help="optionally test and save one RGB render")
    rgb_parser.add_argument("--seed", type=int, default=42)
    rgb_parser.add_argument("--config", type=Path, default=default_config_path())

    baseline_parser = commands.add_parser(
        "baseline", help="run the deterministic scripted Fetch pick-and-place controller"
    )
    baseline_parser.add_argument("--episodes", type=int, default=20)
    baseline_parser.add_argument("--seed", type=int, default=100)
    baseline_parser.add_argument("--config", type=Path, default=default_config_path())
    baseline_parser.add_argument("--controller-config", type=Path, default=default_controller_config_path())

    dataset_parser = commands.add_parser(
        "collect-dataset", help="collect validated nominal experience from frozen development seeds"
    )
    dataset_parser.add_argument("--episodes", type=int, default=20)
    dataset_parser.add_argument("--config", type=Path, default=default_config_path())
    dataset_parser.add_argument("--controller-config", type=Path, default=default_controller_config_path())
    dataset_parser.add_argument("--output", type=Path, default=project_root() / "artifacts" / "datasets")

    collect_parser = commands.add_parser(
        "collect", help="collect a split-safe, resumable versioned episode store"
    )
    collect_parser.add_argument("--profile", choices=tuple(PROFILE_ROOT_COUNTS), default="smoke")
    collect_parser.add_argument("--config", type=Path, default=default_config_path())
    collect_parser.add_argument("--controller-config", type=Path, default=default_controller_config_path())
    collect_parser.add_argument("--output", type=Path)
    collect_parser.add_argument("--resume", action="store_true")

    audit_parser = commands.add_parser(
        "audit-data", help="validate episode alignment, splits, labels, leakage, and deterministic regeneration"
    )
    audit_parser.add_argument("--dataset", type=Path)
    audit_parser.add_argument("--config", type=Path, default=default_config_path())
    audit_parser.add_argument("--controller-config", type=Path, default=default_controller_config_path())

    dynamics_train_parser = commands.add_parser(
        "train-dynamics", help="train a CPU observation/action-conditioned dynamics model"
    )
    dynamics_train_parser.add_argument("--model", choices=("mlp", "gru"), required=True)
    dynamics_train_parser.add_argument("--profile", choices=("smoke", "research"), default="smoke")
    dynamics_train_parser.add_argument("--dataset", type=Path, default=project_root() / DEFAULT_DATASET)
    dynamics_train_parser.add_argument("--dynamics-config", type=Path, default=DEFAULT_DYNAMICS_CONFIG)
    dynamics_train_parser.add_argument("--config", type=Path, default=default_config_path())
    dynamics_train_parser.add_argument("--seed", type=int)

    dynamics_eval_parser = commands.add_parser(
        "eval-dynamics", help="compare validation rollouts with persistence and constant-velocity baselines"
    )
    dynamics_eval_parser.add_argument("--split", choices=("validation",), default="validation")
    dynamics_eval_parser.add_argument("--model", choices=("mlp", "gru"), default="mlp")
    dynamics_eval_parser.add_argument("--dataset", type=Path, default=project_root() / DEFAULT_DATASET)
    dynamics_eval_parser.add_argument("--checkpoint", type=Path)
    dynamics_eval_parser.add_argument("--dynamics-config", type=Path, default=DEFAULT_DYNAMICS_CONFIG)
    dynamics_eval_parser.add_argument("--config", type=Path, default=default_config_path())

    risk_train_parser = commands.add_parser(
        "train-risk", help="train the Phase 06 loss-of-grasp risk predictors on CPU"
    )
    risk_train_parser.add_argument("--profile", choices=("smoke", "research"), default="smoke")
    risk_train_parser.add_argument("--dataset", type=Path, default=project_root() / DEFAULT_RISK_DATASET)
    risk_train_parser.add_argument("--risk-config", type=Path, default=DEFAULT_RISK_CONFIG)
    risk_train_parser.add_argument("--config", type=Path, default=default_config_path())
    risk_train_parser.add_argument("--seed", type=int)

    risk_eval_parser = commands.add_parser(
        "eval-risk", help="calibrate and evaluate early-warning alarms on root-disjoint validation roots"
    )
    risk_eval_parser.add_argument("--split", choices=("validation",), default="validation")
    risk_eval_parser.add_argument("--dataset", type=Path, default=project_root() / DEFAULT_RISK_DATASET)
    risk_eval_parser.add_argument("--checkpoint", type=Path)
    risk_eval_parser.add_argument("--risk-config", type=Path, default=DEFAULT_RISK_CONFIG)
    risk_eval_parser.add_argument("--config", type=Path, default=default_config_path())

    plan_parser = commands.add_parser(
        "plan-demo", help="compare recovery skills with learned counterfactual dynamics on internal validation roots"
    )
    plan_parser.add_argument("--split", choices=("validation",), default="validation")
    plan_parser.add_argument("--model", choices=("mlp", "gru"), default="mlp")
    plan_parser.add_argument("--risk-model", choices=("logistic", "gru"), default="logistic")
    plan_parser.add_argument("--dataset", type=Path, default=project_root() / DEFAULT_PLANNER_DATASET)
    plan_parser.add_argument("--checkpoint", type=Path)
    plan_parser.add_argument("--risk-checkpoint", type=Path)
    plan_parser.add_argument("--planner-config", type=Path, default=DEFAULT_PLANNER_CONFIG)
    plan_parser.add_argument("--risk-config", type=Path, default=DEFAULT_RISK_CONFIG)
    plan_parser.add_argument("--controller-config", type=Path, default=default_controller_config_path())
    plan_parser.add_argument("--config", type=Path, default=default_config_path())

    benchmark_parser = commands.add_parser(
        "benchmark", help="run the frozen paired Phase 09 study or a development-only smoke profile"
    )
    benchmark_parser.add_argument("--profile", choices=("smoke", "frozen-test"), default="smoke")
    benchmark_parser.add_argument("--protocol", type=Path, default=project_root() / "configs" / "benchmark.toml")
    benchmark_parser.add_argument("--dataset", type=Path)
    benchmark_parser.add_argument("--checkpoint", type=Path)
    benchmark_parser.add_argument("--risk-checkpoint", type=Path)
    benchmark_parser.add_argument("--controller-config", type=Path, default=default_controller_config_path())
    benchmark_parser.add_argument("--confirm-frozen", action="store_true")
    benchmark_parser.add_argument("--config", type=Path, default=default_config_path())

    demo_video_parser = commands.add_parser(
        "export-demo-video", help="export a 30–60 second rendered scripted-baseline development demonstration"
    )
    demo_video_parser.add_argument("--seconds", type=int, choices=range(30, 61), default=30)
    demo_video_parser.add_argument("--controller-config", type=Path, default=default_controller_config_path())
    demo_video_parser.add_argument("--config", type=Path, default=default_config_path())

    report_benchmark_parser = commands.add_parser(
        "report-benchmark", help="recompute benchmark headline metrics directly from raw episode rows"
    )
    report_benchmark_parser.add_argument("--episodes", type=Path, required=True)
    report_benchmark_parser.add_argument("--protocol", type=Path, default=project_root() / "configs" / "benchmark.toml")
    report_benchmark_parser.add_argument("--config", type=Path, default=default_config_path())

    export_demo_parser = commands.add_parser(
        "export-demo", help="export checksummed saved episodes for the local interactive replay viewer"
    )
    export_demo_parser.add_argument("--split", choices=("validation",), default="validation")
    export_demo_parser.add_argument("--dataset", type=Path, default=project_root() / DEFAULT_REPLAY_DATASET)
    export_demo_parser.add_argument("--planner-run", type=Path)
    export_demo_parser.add_argument("--config", type=Path, default=default_config_path())

    replay_parser = commands.add_parser(
        "replay-check", help="verify deterministic mid-episode rewind, replay, and isolated recovery branches"
    )
    replay_parser.add_argument("--episodes", type=int, default=5)
    replay_parser.add_argument("--seed", type=int, default=100)
    replay_parser.add_argument("--config", type=Path, default=default_config_path())
    replay_parser.add_argument("--controller-config", type=Path, default=default_controller_config_path())

    rescue_parser = commands.add_parser(
        "rescue-demo", help="compare fixed-time disturbance branches and scripted recovery skills"
    )
    rescue_parser.add_argument("--seed", type=int, default=100)
    rescue_parser.add_argument("--config", type=Path, default=default_config_path())
    rescue_parser.add_argument("--controller-config", type=Path, default=default_controller_config_path())
    rescue_parser.add_argument(
        "--family", choices=("lateral_force", "gripper_open", "action_delay"), default="lateral_force"
    )
    rescue_parser.add_argument("--force-levels", nargs="+", type=float, default=list(DEFAULT_FORCE_LEVELS_N))
    rescue_parser.add_argument("--duration-steps", type=int, default=3)
    rescue_parser.add_argument("--delay-steps", type=int, default=2)
    rescue_parser.add_argument("--max-search-seeds", type=int, default=20)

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


def _print_episode_trace(run: BaselineRun, episode: dict[str, object], label: str) -> None:
    episode_index = int(episode["episode_index"])
    print(
        f"{label}: episode={episode_index}, seed={episode['seed']}, "
        f"study_success={episode['study_success']}, lifted={episode['has_lifted']}, "
        f"final_hold_steps={episode['final_hold_consecutive_steps']}"
    )
    for row in stage_transition_trace(run, episode_index):
        print(
            f"  step={row['step']} stage={row['stage']} object_z={row['object_z_m']:.3f}m "
            f"goal_error={row['goal_distance_m']:.3f}m lifted={row['has_lifted']}"
        )
    if episode["failure_reason"]:
        print(f"  failure_stage={episode['failure_stage']} reason={episode['failure_reason']}")


def _baseline(
    environment_config: EnvironmentConfig,
    controller_config_path: Path,
    episodes: int,
    seed: int,
    versions: dict[str, str],
    run_directory: Path,
) -> tuple[dict[str, object], list[str]]:
    _check_required_packages(versions)
    controller_config = load_controller_config(controller_config_path)
    run = run_baseline(
        environment_config=environment_config,
        controller_config=controller_config,
        episodes=episodes,
        seed=seed,
        run_directory=run_directory,
    )
    summary = run.summary
    successes = int(summary["development_study_successes"])
    total = int(summary["development_episodes"])
    print(f"REWIND baseline: PASS (completed {total} episodes)")
    print(f"Controller version: {CONTROLLER_VERSION}")
    print(f"Development study success: {successes}/{total} ({successes / total:.1%})")
    print(f"Goal threshold: {summary['goal_threshold_m']:.3f} m; control period: {summary['control_period_s']:.3f} s")
    print(f"Development accepted seeds: {summary['development_seed_ids']}")
    print(f"Untouched evaluation seeds (not run): {summary['evaluation_seed_ids_not_run']}")
    print("Final hold rule: lifted, then within native goal threshold for the final 5 consecutive control steps")

    successful_episode = next((row for row in run.episode_rows if row["study_success"]), None)
    if successful_episode is not None:
        _print_episode_trace(run, successful_episode, "Successful episode trace")
    failed_episode = next((row for row in run.episode_rows if not row["study_success"]), None)
    if failed_episode is not None:
        _print_episode_trace(run, failed_episode, "First failing episode trace")

    paths = [str(path.relative_to(project_root())) for path in run.artifact_paths]
    for label, path in zip(("Episode CSV", "Step trace", "Seed selection"), paths):
        print(f"{label}: {path}")
    result = {
        **summary,
        "controller_config_path": str(controller_config_path.resolve()),
        "artifacts": paths,
    }
    return result, paths


def _replay_check(
    environment_config: EnvironmentConfig,
    controller_config_path: Path,
    episodes: int,
    seed: int,
    versions: dict[str, str],
    run_directory: Path,
) -> tuple[dict[str, object], list[str]]:
    _check_required_packages(versions)
    controller_config = load_controller_config(controller_config_path)
    run = run_replay_check(
        environment_config=environment_config,
        controller_config=controller_config,
        episodes=episodes,
        seed=seed,
        run_directory=run_directory,
    )
    summary = run.summary
    passed = bool(summary["gate_passed"])
    print(f"REWIND replay-check: {'PASS' if passed else 'FAIL'}")
    print(f"Controller version: {CONTROLLER_VERSION}")
    print(f"Fixed development episodes: {summary['development_episodes']} seeds={summary['development_seed_ids']}")
    print(
        f"Snapshots: {summary['checkpoints_captured']} at {summary['checkpoint_stages']}; "
        f"evaluation seeds run: {summary['evaluation_seeds_run']}"
    )
    print(
        f"Replay comparisons: {summary['replay_comparisons_passed']}/{summary['replay_comparisons']} passed "
        f"at absolute tolerance {summary['replay_tolerance_float64']:.1e}"
    )
    print(
        f"Action-prefix fallbacks after exact-state divergence: "
        f"{summary['action_prefix_fallback_comparisons']}; methods={summary['restore_methods_used']}"
    )
    for row in run.replay_rows:
        divergence = row["first_divergence_field"] or "none"
        print(
            f"  seed={row['seed']} checkpoint={row['checkpoint']} method={row['method']} "
            f"restore={row['restore_method']} steps={row['steps_compared']}/{row['steps_requested']} "
            f"max_error={row['maximum_error']:.3g} first_divergence={divergence} "
            f"passed={row['passed']}"
        )
        if row["exact_state_passed"] is False:
            print(
                f"    exact-state restore diverged at step {row['exact_state_first_divergence_step']} "
                f"field={row['exact_state_first_divergence_field']} "
                f"max_error={row['exact_state_maximum_error']:.3g}; verified action-prefix replay used"
            )
    print(
        f"Measured-grasp branches: {summary['branch_start_was_measured_grasp']}; "
        f"max paired state difference={summary['branch_maximum_observation_difference']:.6g}"
    )
    for result in summary["branch_execution_orders"]:
        print(f"  isolation: {result}")
    paths = [str(path.relative_to(project_root())) for path in run.artifact_paths]
    for path in paths:
        print(f"Artifact: {path}")
    return {
        **summary,
        "controller_config_path": str(controller_config_path.resolve()),
        "artifacts": paths,
    }, paths


def _rescue_demo(
    environment_config: EnvironmentConfig,
    controller_config_path: Path,
    seed: int,
    family: str,
    force_levels: list[float],
    duration_steps: int,
    delay_steps: int,
    max_search_seeds: int,
    run_directory: Path,
) -> tuple[dict[str, object], list[str]]:
    _check_required_packages(package_versions())
    controller_config = load_controller_config(controller_config_path)
    run = run_rescue_demo(
        environment_config=environment_config,
        controller_config=controller_config,
        seed=seed,
        run_directory=run_directory,
        family=family,
        force_levels_n=tuple(force_levels),
        duration_steps=duration_steps,
        delay_steps=delay_steps,
        maximum_search_seeds=max_search_seeds,
    )
    summary = run.summary
    print(f"REWIND rescue-demo: {summary['phase_status']}")
    print(
        f"Controller version: {CONTROLLER_VERSION}; evaluated scenarios: "
        f"{', '.join(summary['families_evaluated'])}"
    )
    print(
        f"Clean reference first transport: step {summary['clean_reference']['first_transport_step']}; "
        f"fixed event: action step {summary['event_start_step_1_based']} from state index "
        f"{summary['branch_state_index_zero_based']}"
    )
    event = summary["event_schedule"]
    verified_target = event["force_target_verified_in_sweep"]
    if verified_target["body_id"] is not None:
        print(
            f"Verified force target: body {verified_target['body_name']!r} "
            f"(MuJoCo id {verified_target['body_id']}); physical force units N"
        )
    print(f"No-event control: {summary['no_event_control']}")
    print(f"Strength sweep regimes: {summary['sweep_regime_counts']}")
    print(f"Rescue case: {summary['rescue_case']}")
    print(f"Failed recovery case: {summary['failed_rescue_case']}")
    for label in ("disturbed_baseline", "disturbed_recovery"):
        branch_summary = summary[label]
        print(
            f"{label}: final_hold={branch_summary['final_hold_outcome']} "
            f"goal_error={branch_summary['final_goal_distance_m']:.3f}m "
            f"gripper-object={branch_summary['final_gripper_object_distance_m']:.3f}m "
            f"remaining={branch_summary['remaining_horizon_steps']} steps"
        )
    failed_case = summary["failed_rescue"]
    if failed_case is not None:
        failed_recovery = failed_case["recovery"]
        print(
            f"Failed rescue analysis: event step {failed_case['event_start_step_1_based']} "
            f"from state s[{failed_case['branch_state_index_zero_based']}], "
            f"final_hold={failed_recovery['final_hold_outcome']} "
            f"goal_error={failed_recovery['final_goal_distance_m']:.3f}m "
            f"gripper-object={failed_recovery['final_gripper_object_distance_m']:.3f}m "
            f"remaining={failed_recovery['remaining_horizon_steps']} steps"
        )
    if not summary["rescue_case"]["found"] or not summary["failed_rescue_case"]["found"]:
        print("Required rescue and failed-rescue pair was not found within the bounded development search.")
    paths = [str(path.relative_to(project_root())) for path in run.artifact_paths]
    for path in paths:
        print(f"Artifact: {path}")
    return {
        **summary,
        "controller_config_path": str(controller_config_path.resolve()),
        "artifacts": paths,
    }, paths


def _collect_dataset(
    environment_config: EnvironmentConfig,
    controller_config_path: Path,
    episodes: int,
    output_directory: Path,
    run_id: str,
    versions: dict[str, str],
) -> tuple[dict[str, object], list[str]]:
    _check_required_packages(versions)
    controller_config = load_controller_config(controller_config_path)
    collected = collect_dataset(
        environment_config=environment_config,
        controller_config=controller_config,
        episodes=episodes,
        run_id=run_id,
        output_root=output_directory,
    )
    dataset_directory = Path(collected["dataset_directory"])
    try:
        dataset_path = str(dataset_directory.relative_to(project_root()))
    except ValueError:
        dataset_path = str(dataset_directory)
    artifacts = [f"{dataset_path}\\manifest.json"]
    print(f"REWIND dataset collection: PASS ({collected['trajectory_count']} nominal trajectories)")
    print(f"Development study successes: {collected['study_success_count']}/{collected['trajectory_count']}")
    print(f"Dataset package: {dataset_directory}")
    print("Pair trajectories: 0 (disturbance/recovery collection is not implemented)")
    result = {
        "dataset_id": collected["dataset_id"],
        "dataset_directory": dataset_path,
        "trajectory_count": collected["trajectory_count"],
        "study_success_count": collected["study_success_count"],
        "pair_count": 0,
        "source_commit": collected["source_commit"],
        "artifacts": artifacts,
    }
    return result, artifacts


def _latest_episode_store() -> Path:
    dataset_root = project_root() / "artifacts" / "datasets"
    stores = [path.parent for path in dataset_root.rglob("store.json") if path.is_file()] if dataset_root.exists() else []
    if not stores:
        raise FileNotFoundError(f"No episode store found beneath {dataset_root}; run `python -m rewind collect` first.")
    return max(stores, key=lambda path: path.stat().st_mtime)


def _collect_experience_store(
    environment_config: EnvironmentConfig,
    controller_config_path: Path,
    profile: str,
    output_directory: Path | None,
    resume: bool,
    run_id: str,
    versions: dict[str, str],
) -> tuple[dict[str, object], list[str]]:
    _check_required_packages(versions)
    if resume and output_directory is None:
        raise ValueError("--resume requires --output to identify the existing episode store.")
    controller_config = load_controller_config(controller_config_path)
    if output_directory is None:
        output_directory = project_root() / "artifacts" / "datasets" / f"{run_id}-episode-store-{profile}"
    collected = collect_episode_store(
        environment_config=environment_config,
        controller_config=controller_config,
        profile=profile,
        output_directory=output_directory,
        run_id=run_id,
        resume=resume,
    )
    directory = Path(collected["dataset_directory"])
    audit = collected["audit"]
    summary = collected["summary"]
    print(f"REWIND dataset collection: {'PASS' if audit['gate_passed'] else 'PARTIAL'}")
    print(f"Profile: {profile}; training roots: {summary['completed_clean_roots']}/{summary['target_training_roots']}")
    print(
        f"Episodes: {audit['episode_count']}; paired disturbance branches: {audit['pair_count']}; "
        f"reusable snapshots: {audit['snapshot_count']}; attempted cases: {audit['attempt_count']} "
        f"({audit['attempt_record_count']} JSONL records)"
    )
    print(
        f"Successful clean episodes: {audit['successful_clean_episode_count']}; "
        f"difficult disturbed-baseline failures: {audit['disturbed_baseline_study_failures']}"
    )
    print(f"Loss-of-grasp forecast classes (train): {audit['loss_forecast_count_by_class']}")
    print(f"Forecast counts by event and policy: {audit['loss_forecast_counts_by_event_and_policy']}")
    print(f"Episode counts by event and policy: {audit['episode_counts_by_event_and_policy']}")
    print(f"Study outcomes by event and policy: {audit['study_outcomes_by_event_and_policy']}")
    print(f"Paired recovery outcomes: {audit['paired_recovery_outcome_counts']}")
    print(f"Recovery triggers by skill: {audit['recovery_trigger_counts_by_skill']}")
    print(f"Technical failures: {audit['technical_failure_count']}")
    print(
        f"Pilot resource estimate: {summary['store_bytes']} bytes, {summary['elapsed_seconds']:.1f} CPU seconds; "
        f"200-root estimate {summary['estimated_200_root_bytes']:.0f} bytes / "
        f"{summary['estimated_200_root_cpu_seconds']:.0f} seconds"
    )
    print(f"Episode store: {directory}")
    artifacts = [str(directory / name) for name in ("store.json", "manifest.jsonl", "splits.json", "audit.json")]
    result = {
        "dataset_directory": str(directory),
        "profile": profile,
        "summary": summary,
        "audit": audit,
        "artifacts": artifacts,
    }
    return result, artifacts


def _audit_experience_store(
    dataset_directory: Path | None,
    environment_config: EnvironmentConfig,
    controller_config_path: Path,
    run_id: str,
    versions: dict[str, str],
) -> tuple[dict[str, object], list[str]]:
    _check_required_packages(versions)
    controller_config = load_controller_config(controller_config_path)
    store_directory = _latest_episode_store() if dataset_directory is None else dataset_directory.resolve()
    audit = audit_episode_store_with_regeneration(
        store_directory,
        environment_config,
        controller_config,
        run_id,
    )
    print(f"REWIND data audit: {'PASS' if audit['gate_passed'] else 'FAIL'}")
    print(f"Dataset: {store_directory}")
    print(f"Frozen split checksum: {audit['frozen_split_checksum']}")
    print(f"Root counts by split: {audit['root_counts_by_split']}")
    print(f"Assigned root counts by split: {audit['assigned_root_counts_by_split']}")
    print(f"Trajectory counts by split: {audit['trajectory_counts_by_split']}")
    print(f"Loss-of-grasp events: {audit['loss_of_grasp_event_count']}")
    print(f"Loss forecast censors by reason: {audit['loss_forecast_censor_counts_by_reason']}")
    print(f"Training forecast classes: {audit['loss_forecast_count_by_class']}")
    print(f"Forecast counts by event and policy: {audit['loss_forecast_counts_by_event_and_policy']}")
    print(f"Episode counts by event and policy: {audit['episode_counts_by_event_and_policy']}")
    print(f"Study outcomes by event and policy: {audit['study_outcomes_by_event_and_policy']}")
    print(f"Paired recovery outcomes: {audit['paired_recovery_outcome_counts']}")
    print(f"Recovery triggers by skill: {audit['recovery_trigger_counts_by_skill']}")
    print(f"Technical failures: {audit['technical_failure_count']}")
    print(f"Checks: {audit['checks']}")
    print(f"Deterministic regeneration: {audit['deterministic_regeneration']}")
    try:
        artifacts = [str((store_directory / "audit.json").relative_to(project_root()))]
    except ValueError:
        artifacts = [str(store_directory / "audit.json")]
    return {**audit, "artifacts": artifacts}, artifacts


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
        elif arguments.command == "baseline":
            result, baseline_artifacts = _baseline(
                environment_config=config,
                controller_config_path=arguments.controller_config,
                episodes=arguments.episodes,
                seed=seed,
                versions=versions,
                run_directory=run_directory,
            )
            extra_artifacts.extend(baseline_artifacts)
        elif arguments.command == "collect-dataset":
            result, dataset_artifacts = _collect_dataset(
                environment_config=config,
                controller_config_path=arguments.controller_config,
                episodes=arguments.episodes,
                output_directory=arguments.output,
                run_id=run_id,
                versions=versions,
            )
            extra_artifacts.extend(dataset_artifacts)
        elif arguments.command == "collect":
            result, dataset_artifacts = _collect_experience_store(
                environment_config=config,
                controller_config_path=arguments.controller_config,
                profile=arguments.profile,
                output_directory=arguments.output,
                resume=arguments.resume,
                run_id=run_id,
                versions=versions,
            )
            extra_artifacts.extend(dataset_artifacts)
            if not result["audit"]["gate_passed"]:
                error_text = "Episode-store pilot gate failed; inspect audit.json and technical_failures.jsonl."
        elif arguments.command == "audit-data":
            result, audit_artifacts = _audit_experience_store(
                dataset_directory=arguments.dataset,
                environment_config=config,
                controller_config_path=arguments.controller_config,
                run_id=run_id,
                versions=versions,
            )
            extra_artifacts.extend(audit_artifacts)
            if not result["gate_passed"]:
                error_text = "Episode-store audit gate failed; inspect the reported checks and label prevalence."
        elif arguments.command == "train-dynamics":
            settings = load_dynamics_settings(arguments.dynamics_config)
            checkpoint_path = run_directory / f"dynamics-{arguments.model}.pt"
            result = train_dynamics(
                dataset_directory=arguments.dataset,
                model_type=arguments.model,
                profile=arguments.profile,
                checkpoint_path=checkpoint_path,
                settings=settings,
                seed=arguments.seed,
            )
            training_metrics_path = run_directory / "dynamics-training.json"
            training_metrics_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            extra_artifacts.extend(
                [str(checkpoint_path.relative_to(root)), str(training_metrics_path.relative_to(root))]
            )
            print(
                f"REWIND dynamics training: PASS ({arguments.model}, best epoch {result['best_epoch']}, "
                f"5-step validation position error {result['best_validation_5_step_position_error_m']:.6f} m)"
            )
            print(f"Checkpoint: {checkpoint_path.relative_to(root)}")
        elif arguments.command == "eval-dynamics":
            settings = load_dynamics_settings(arguments.dynamics_config)
            checkpoint_path = arguments.checkpoint or find_latest_checkpoint(arguments.model, root)
            result = evaluate_dynamics(
                dataset_directory=arguments.dataset,
                checkpoint_path=checkpoint_path,
                split=arguments.split,
                output_directory=run_directory,
                settings=settings,
            )
            extra_artifacts.extend(
                [
                    str((run_directory / "dynamics-metrics.json").relative_to(root)),
                    str((run_directory / "failure-rollout.svg").relative_to(root)),
                ]
            )
            print(f"REWIND dynamics evaluation: PASS ({result['window_count']} validation windows)")
            print(f"Validation source: {result['actual_validation_source']}")
            for name, metrics in result["models"].items():
                horizon20 = metrics["by_horizon"]["20"]["all"]
                print(
                    f"  {name}: cube={horizon20['cube_position_error_cm']:.3f} cm, "
                    f"gripper={horizon20['gripper_position_error_cm']:.3f} cm, "
                    f"20-step runtime={metrics['mean_20_step_rollout_runtime_ms']:.3f} ms"
                )
            print(f"Failure plot: {(run_directory / 'failure-rollout.svg').relative_to(root)}")
        elif arguments.command == "train-risk":
            settings = load_risk_settings(arguments.risk_config)
            checkpoint_path = run_directory / "risk-model.pt"
            result = train_risk(
                dataset_directory=arguments.dataset,
                profile=arguments.profile,
                checkpoint_path=checkpoint_path,
                settings=settings,
                seed=arguments.seed,
            )
            training_metrics_path = run_directory / "risk-training.json"
            training_metrics_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            extra_artifacts.extend(
                [str(checkpoint_path.relative_to(root)), str(training_metrics_path.relative_to(root))]
            )
            print(
                f"REWIND risk training: PASS ({result['training_sample_count']} fit windows, "
                f"{result['training_class_counts']['positive']} positive, "
                f"{result['forecast_horizon_steps']} steps/{result['forecast_horizon_seconds']:.3f} s)"
            )
            print(f"Checkpoint: {checkpoint_path.relative_to(root)}")
        elif arguments.command == "eval-risk":
            settings = load_risk_settings(arguments.risk_config)
            checkpoint_path = arguments.checkpoint or find_latest_risk_checkpoint(root)
            result = evaluate_risk(
                dataset_directory=arguments.dataset,
                checkpoint_path=checkpoint_path,
                split=arguments.split,
                output_directory=run_directory,
                settings=settings,
            )
            metrics_path = run_directory / "risk-metrics.json"
            metrics_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            extra_artifacts.extend(
                [
                    str(metrics_path.relative_to(root)),
                    str((run_directory / "risk-reliability.svg").relative_to(root)),
                    str((run_directory / "risk-traces.csv").relative_to(root)),
                ]
            )
            print(
                f"REWIND risk evaluation: {result['status']} ({result['validation_sample_count']} validation windows; "
                f"horizon {result['horizon_seconds']:.3f} s)"
            )
            for name, metrics in result["models"].items():
                print(
                    f"  {name}: PR-AUC={metrics['precision_recall_auc_average_precision']}, "
                    f"Brier={metrics['brier_score']:.5f}, event recall={metrics['event_recall']}, "
                    f"false alarms/100 clean episodes={metrics['false_alarms_per_100_clean_episodes']}"
                )
            print(f"Report: {metrics_path.relative_to(root)}")
            print(f"Reliability plot: {(run_directory / 'risk-reliability.svg').relative_to(root)}")
            print(f"Time-aligned traces: {(run_directory / 'risk-traces.csv').relative_to(root)}")
        elif arguments.command == "plan-demo":
            dynamics_checkpoint_path = arguments.checkpoint or find_latest_checkpoint(arguments.model, root)
            risk_checkpoint_path = arguments.risk_checkpoint or find_latest_risk_checkpoint(root)
            result, planner_artifacts = run_plan_demo(
                dataset_directory=arguments.dataset,
                dynamics_checkpoint_path=dynamics_checkpoint_path,
                risk_checkpoint_path=risk_checkpoint_path,
                split=arguments.split,
                dynamics_model_type=arguments.model,
                risk_model_type=arguments.risk_model,
                environment_config=config,
                controller_config=load_controller_config(arguments.controller_config),
                output_directory=run_directory,
                planner_config_path=arguments.planner_config,
                risk_config_path=arguments.risk_config,
            )
            extra_artifacts.extend(
                str(Path(path).resolve().relative_to(root)) for path in planner_artifacts
            )
            initial_decision = result["initial_decision"]
            print(
                f"REWIND counterfactual planner: {result['status']} "
                f"(root {result['root_scene_id']}, {len(initial_decision['candidates'])} candidates; "
                f"chosen {initial_decision['executed_skill_after_warning_gate']})"
            )
            print(
                f"Planning latency: median={result['timing']['planning_median_ms']:.3f} ms, "
                f"p95={result['timing']['planning_p95_ms']:.3f} ms vs "
                f"{result['timing']['one_control_period_ms']:.3f} ms control period; "
                f"mode={result['timing']['execution_mode']}"
            )
            print(f"Decision ledger: {(run_directory / 'decision-ledger.jsonl').relative_to(root)}")
            print(f"Outcome report: {(run_directory / 'planner-metrics.json').relative_to(root)}")
        elif arguments.command == "benchmark":
            if arguments.profile == "frozen-test" and not arguments.confirm_frozen:
                raise ValueError("frozen-test is sealed; rerun only after protocol freeze with --confirm-frozen.")
            if arguments.profile == "smoke" and arguments.confirm_frozen:
                raise ValueError("--confirm-frozen is only valid with --profile frozen-test.")
            from rewind.benchmark import run_benchmark

            dynamics_checkpoint = arguments.checkpoint
            risk_checkpoint = arguments.risk_checkpoint
            if arguments.profile == "smoke":
                if dynamics_checkpoint is None:
                    try:
                        dynamics_checkpoint = find_latest_checkpoint("mlp", root)
                    except FileNotFoundError:
                        dynamics_checkpoint = None
                if risk_checkpoint is None:
                    try:
                        risk_checkpoint = find_latest_risk_checkpoint(root)
                    except FileNotFoundError:
                        risk_checkpoint = None
            result, benchmark_artifacts = run_benchmark(
                project_root=root,
                environment_config=config,
                controller_config=load_controller_config(arguments.controller_config),
                output_directory=run_directory,
                profile=arguments.profile,
                protocol_path=arguments.protocol,
                confirm_frozen=arguments.confirm_frozen,
                dynamics_checkpoint_path=dynamics_checkpoint,
                risk_checkpoint_path=risk_checkpoint,
                dataset_directory=arguments.dataset,
            )
            extra_artifacts.extend(benchmark_artifacts)
            primary = result["analysis"]["primary_disturbed_D_minus_B"]
            print(
                f"REWIND Phase 09 benchmark: {result['status']} ({arguments.profile}; "
                f"{result['n_assigned_policy_episodes']} policy episodes; "
                f"{result['n_technical_failures']} technical failures)"
            )
            print(f"Disturbed D-B: {primary['estimate_percentage_points']} pp; 95% CI={primary['ci95_percentage_points']}")
            print(f"Report: {(run_directory / 'benchmark-report.json').relative_to(root)}")
            result = {
                "status": result["status"],
                "profile": result["profile"],
                "scenario_count": result["n_scenarios"],
                "policy_episode_count": result["n_assigned_policy_episodes"],
                "technical_failures": result["n_technical_failures"],
                "primary_disturbed_d_minus_b": primary,
                "report_path": str((run_directory / "benchmark-report.json").relative_to(root)),
            }
        elif arguments.command == "export-demo-video":
            from rewind.demo_video import export_development_demo

            gif_path = run_directory / "rewind-development-demo.gif"
            metadata = export_development_demo(
                config=config,
                controller_config=load_controller_config(arguments.controller_config),
                seed_file=root / "configs" / "development_seeds.json",
                output_path=gif_path,
                seconds=arguments.seconds,
            )
            extra_artifacts.extend(
                [
                    str(gif_path.relative_to(root)),
                    str(gif_path.with_suffix(".json").relative_to(root)),
                ]
            )
            result = metadata
            print(
                f"Development-only demo: {metadata['duration_seconds']} s, "
                f"{metadata['frames']} frames, {len(metadata['scenes'])} scenes"
            )
            print(f"GIF: {gif_path.relative_to(root)}")
        elif arguments.command == "report-benchmark":
            from rewind.benchmark import recompute_benchmark_summary

            report = recompute_benchmark_summary(arguments.episodes, arguments.protocol)
            report_path = run_directory / "benchmark-recomputed-report.json"
            report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            extra_artifacts.append(str(report_path.relative_to(root)))
            primary = report["analysis"]["primary_disturbed_D_minus_B"]
            result = {
                "status": "PASS",
                "assigned_rows": report["assigned_rows"],
                "unique_root_scenes": report["unique_root_scenes"],
                "raw_episode_csv_sha256": report["raw_episode_csv_sha256"],
                "primary_disturbed_D_minus_B": primary,
                "report_path": str(report_path.relative_to(root)),
            }
            print(f"Recomputed {report['assigned_rows']} rows across {report['unique_root_scenes']} root scenes.")
            print(f"Disturbed D-B: {primary['estimate_percentage_points']} pp; 95% CI={primary['ci95_percentage_points']}")
            print(f"Recomputed report: {report_path.relative_to(root)}")
        elif arguments.command == "export-demo":
            planner_run = arguments.planner_run or find_latest_planner_run(root)
            result = export_demo_bundle(
                dataset_directory=arguments.dataset,
                output_directory=run_directory,
                split=arguments.split,
                planner_run_directory=planner_run,
            )
            extra_artifacts.extend(
                str((run_directory / artifact).resolve().relative_to(root))
                for artifact in result["artifact_paths"]
            )
            print(
                f"REWIND replay export: {result['status']} ({result['case_count']} cases; "
                f"{result['risk_internal_validation_root_count']} internal validation roots)"
            )
            print(f"Bundle: {(run_directory / 'replay-demo.json').relative_to(root)}")
            print(
                "Viewer: python -m streamlit run src/rewind/viewer_app.py -- --bundle "
                f"{(run_directory / 'replay-demo.json').relative_to(root)}"
            )
            if result["unavailable_categories"]:
                print(f"Unavailable curated categories: {result['unavailable_categories']}")
        elif arguments.command == "replay-check":
            result, replay_artifacts = _replay_check(
                environment_config=config,
                controller_config_path=arguments.controller_config,
                episodes=arguments.episodes,
                seed=seed,
                versions=versions,
                run_directory=run_directory,
            )
            extra_artifacts.extend(replay_artifacts)
            if not result["gate_passed"]:
                error_text = "Replay-check gate failed; see recorded comparison and branch artifacts."
        elif arguments.command == "rescue-demo":
            result, rescue_artifacts = _rescue_demo(
                environment_config=config,
                controller_config_path=arguments.controller_config,
                seed=seed,
                family=arguments.family,
                force_levels=arguments.force_levels,
                duration_steps=arguments.duration_steps,
                delay_steps=arguments.delay_steps,
                max_search_seeds=arguments.max_search_seeds,
                run_directory=run_directory,
            )
            extra_artifacts.extend(rescue_artifacts)
            if result["phase_status"] != "PASS":
                error_text = "Rescue-demo did not find both a measured rescue and a failed rescue in its bounded development search."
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