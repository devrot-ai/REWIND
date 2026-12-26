from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import uuid

import gymnasium as gym
import numpy as np

from rewind import __version__
from rewind.config import EnvironmentConfig
from rewind.control_config import ControllerConfig
from rewind.controller import CONTROLLER_VERSION, ScriptedFetchController
from rewind.environment import assert_finite_observation, make_environment
from rewind.state import FetchState

SCHEMA_ID = "rewind-experience-v1"
FEATURE_SCHEMA_ID = "fetchstate-31-v1"
ACTION_SCHEMA_ID = "fetch-action4-v1"
FEATURE_COUNT = 31
ARRAY_NAMES = {
    "state_features",
    "requested_actions",
    "executed_actions",
    "rewards",
    "terminated",
    "truncated",
}


class DatasetValidationError(ValueError):
    """Raised when a collected trajectory violates the frozen dataset contract."""


def canonical_config_hash(controller_config: ControllerConfig) -> str:
    canonical = json.dumps(
        controller_config.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _source_commit() -> str:
    result = subprocess.run(
        ["git", "-C", str(_project_root()), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    commit = result.stdout.strip()
    if re.fullmatch(r"[0-9a-f]{40,64}", commit) is None:
        raise RuntimeError("Could not resolve a full source commit for the dataset manifest.")
    return commit


def _development_seeds(episodes: int) -> tuple[list[int], dict[str, object]]:
    seed_list_path = _project_root() / "configs" / "development_seeds.json"
    try:
        document = json.loads(seed_list_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read the frozen development seed list: {seed_list_path}") from error
    seeds = document.get("accepted_seed_ids") if isinstance(document, dict) else None
    if not isinstance(seeds, list) or not seeds or any(
        isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds
    ):
        raise RuntimeError(f"Frozen development seed list is malformed: {seed_list_path}")
    if len(set(seeds)) != len(seeds):
        raise RuntimeError(f"Frozen development seed list contains duplicates: {seed_list_path}")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes <= 0:
        raise ValueError("episodes must be a positive integer.")
    if episodes > len(seeds):
        raise ValueError(f"Requested {episodes} episodes, but only {len(seeds)} frozen development seeds exist.")
    source_run_id = document.get("source_run_id")
    if not isinstance(source_run_id, str) or not source_run_id:
        raise RuntimeError(f"Frozen development seed list has no source run ID: {seed_list_path}")
    return seeds[:episodes], {
        "split": "development",
        "seed_list_path": "configs/development_seeds.json",
        "seed_list_source_run_id": source_run_id,
        "seed_ids": seeds[:episodes],
        "evaluation_seed_ids_loaded": False,
    }


def _state_features(state: FetchState) -> np.ndarray:
    values = np.concatenate(
        (
            state.gripper_position,
            state.object_position,
            state.object_relative_position,
            state.gripper_finger_positions,
            state.object_rotation,
            state.object_relative_velocity_m_s,
            state.object_angular_velocity_rad_s,
            state.gripper_velocity_m_s,
            state.gripper_finger_velocity_m_s,
            state.achieved_goal,
            state.desired_goal,
        )
    ).astype(np.float32)
    if values.shape != (FEATURE_COUNT,) or not np.isfinite(values).all():
        raise DatasetValidationError("FetchState did not produce 31 finite canonical features.")
    return values


def _trailing_true(values: list[bool]) -> int:
    count = 0
    for value in reversed(values):
        if not value:
            break
        count += 1
    return count


def _collect_trajectory(
    environment: gym.Env,
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    controller_config_hash: str,
    seed: int,
    run_id: str,
    control_period_s: float,
    goal_threshold_m: float,
    action_low: np.ndarray,
    action_high: np.ndarray,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    observation, _ = environment.reset(seed=seed)
    assert_finite_observation(observation)
    state = FetchState.from_observation(observation, control_period_s)
    goal_lift_m = float(state.desired_goal[2] - state.object_position[2])
    if goal_lift_m < controller_config.minimum_airborne_goal_lift_m:
        raise RuntimeError(f"Frozen development seed {seed} no longer satisfies the airborne-goal threshold.")

    controller = ScriptedFetchController(
        config=controller_config,
        initial_state=state,
        action_space=environment.action_space,
        goal_threshold_m=goal_threshold_m,
    )
    state_features = [_state_features(state)]
    requested_actions: list[np.ndarray] = []
    executed_actions: list[np.ndarray] = []
    rewards: list[float] = []
    terminated_flags: list[bool] = []
    truncated_flags: list[bool] = []
    step_labels: list[dict[str, object]] = []
    goal_in_threshold: list[bool] = []
    native_success_any = False
    native_success_final = False
    terminated = False
    truncated = False
    final_goal_distance_m = float(np.linalg.norm(state.object_position - state.desired_goal))

    for step_index in range(environment_config.max_episode_steps):
        requested_action = np.asarray(controller.act(state), dtype=np.float32)
        if (
            requested_action.shape != (4,)
            or not np.isfinite(requested_action).all()
            or np.any(requested_action < action_low)
            or np.any(requested_action > action_high)
        ):
            raise RuntimeError("Scripted controller returned an invalid action for the environment's action space.")

        controller_stage = controller.stage.value
        executed_action = requested_action.copy()
        next_observation, reward, terminated, truncated, info = environment.step(executed_action)
        assert_finite_observation(next_observation)
        next_state = FetchState.from_observation(next_observation, control_period_s)
        controller.observe(next_state)

        reward_value = float(reward)
        if not np.isfinite(reward_value):
            raise RuntimeError("Environment returned a non-finite reward.")
        final_goal_distance_m = float(np.linalg.norm(next_state.object_position - next_state.desired_goal))
        in_goal_threshold = bool(final_goal_distance_m < goal_threshold_m)
        native_success_final = bool(info.get("is_success", False))
        native_success_any = native_success_any or native_success_final
        state_features.append(_state_features(next_state))
        requested_actions.append(requested_action.copy())
        executed_actions.append(executed_action)
        rewards.append(reward_value)
        terminated_flags.append(bool(terminated))
        truncated_flags.append(bool(truncated))
        goal_in_threshold.append(in_goal_threshold)
        step_labels.append(
            {
                "control_step": step_index + 1,
                "state_index": step_index,
                "controller_stage": controller_stage,
                "recovery_skill": "CONTINUE",
                "recovery_stage": None,
                "event_active": False,
                "event_kind": "none",
                "next_goal_in_threshold": in_goal_threshold,
                "next_has_lifted": bool(controller.has_lifted),
                "next_native_is_success": native_success_final,
                "eventual_study_failure": None,
            }
        )
        state = next_state
        if terminated or truncated:
            break

    complete = bool(terminated or truncated)
    study_success = (
        bool(controller.has_lifted and _trailing_true(goal_in_threshold) >= controller_config.study_hold_steps)
        if complete
        else None
    )
    eventual_study_failure = None if study_success is None else not study_success
    for label in step_labels:
        label["eventual_study_failure"] = eventual_study_failure

    failure_stage = controller.failure_stage
    failure_reason = controller.failure_reason
    if complete and not study_success and failure_reason is None:
        failure_stage = controller.stage.value
        failure_reason = "final_hold_condition_not_met: required consecutive in-threshold final steps were absent"

    trajectory_id = f"trajectory-{seed}-{uuid.uuid4().hex}"
    metadata: dict[str, object] = {
        "schema_id": SCHEMA_ID,
        "trajectory_id": trajectory_id,
        "pair_id": None,
        "branch_role": "nominal",
        "seed": seed,
        "split": "development",
        "run_id": run_id,
        "environment_id": environment_config.id,
        "controller_version": CONTROLLER_VERSION,
        "controller_config_hash": controller_config_hash,
        "origin_state_index": 0,
        "episode_step_count": len(rewards),
        "event": None,
        "valid": complete,
        "invalidation_reason": None if complete else "environment_did_not_terminate_or_truncate_within_max_episode_steps",
        "episode_outcome": {
            "status": "complete" if complete else "incomplete",
            "study_success": study_success,
            "eventual_study_failure": eventual_study_failure,
            "native_is_success_any": native_success_any,
            "native_is_success_final": native_success_final,
            "has_lifted": bool(controller.has_lifted),
            "final_hold_consecutive_steps": _trailing_true(goal_in_threshold),
            "final_goal_distance_m": final_goal_distance_m,
            "failure_stage": failure_stage,
            "failure_reason": failure_reason,
        },
        "step_labels": step_labels,
        "recovery_triggers": [],
        "recovery_handoffs": [],
        "initial_goal_lift_m": goal_lift_m,
    }
    arrays = {
        "state_features": np.asarray(state_features, dtype=np.float32),
        "requested_actions": np.asarray(requested_actions, dtype=np.float32).reshape((-1, 4)),
        "executed_actions": np.asarray(executed_actions, dtype=np.float32).reshape((-1, 4)),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "terminated": np.asarray(terminated_flags, dtype=np.bool_),
        "truncated": np.asarray(truncated_flags, dtype=np.bool_),
    }
    return metadata, arrays


def validate_trajectory(
    metadata: dict[str, object],
    arrays: dict[str, np.ndarray],
    study_thresholds: dict[str, float | int],
    action_low: np.ndarray,
    action_high: np.ndarray,
) -> None:
    if metadata.get("schema_id") != SCHEMA_ID:
        raise DatasetValidationError("Trajectory schema_id does not match rewind-experience-v1.")
    if set(arrays) != ARRAY_NAMES:
        raise DatasetValidationError("Trajectory NPZ has an unexpected array set.")
    step_count = metadata.get("episode_step_count")
    if isinstance(step_count, bool) or not isinstance(step_count, int) or step_count <= 0:
        raise DatasetValidationError("episode_step_count must be a positive integer.")
    expected_shapes = {
        "state_features": (step_count + 1, FEATURE_COUNT),
        "requested_actions": (step_count, 4),
        "executed_actions": (step_count, 4),
        "rewards": (step_count,),
        "terminated": (step_count,),
        "truncated": (step_count,),
    }
    expected_dtypes = {
        "state_features": np.dtype(np.float32),
        "requested_actions": np.dtype(np.float32),
        "executed_actions": np.dtype(np.float32),
        "rewards": np.dtype(np.float32),
        "terminated": np.dtype(np.bool_),
        "truncated": np.dtype(np.bool_),
    }
    for name, array in arrays.items():
        if array.shape != expected_shapes[name] or array.dtype != expected_dtypes[name]:
            raise DatasetValidationError(f"Trajectory array {name} has an invalid shape or dtype.")
        if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
            raise DatasetValidationError(f"Trajectory array {name} contains non-finite values.")
    features = arrays["state_features"]
    if not np.allclose(features[:, 3:6], features[:, 25:28], rtol=0.0, atol=1e-6):
        raise DatasetValidationError("Feature object positions do not match achieved_goal.")
    if not np.allclose(features[:, 6:9], features[:, 3:6] - features[:, 0:3], rtol=0.0, atol=1e-6):
        raise DatasetValidationError("Feature relative object positions are inconsistent.")
    for name in ("requested_actions", "executed_actions"):
        actions = arrays[name]
        if np.any(actions < action_low) or np.any(actions > action_high):
            raise DatasetValidationError(f"Trajectory {name} exceed the manifest action bounds.")
    if np.any(arrays["terminated"][:-1]) or np.any(arrays["truncated"][:-1]):
        raise DatasetValidationError("A trajectory contains transitions after an episode-ending flag.")

    labels = metadata.get("step_labels")
    if not isinstance(labels, list) or len(labels) != step_count:
        raise DatasetValidationError("step_labels must contain exactly one label object per transition.")
    goal_threshold = float(study_thresholds["goal_distance_threshold_m"])
    expected_goal_flags = np.linalg.norm(features[1:, 3:6] - features[1:, 28:31], axis=1) < goal_threshold
    for index, label in enumerate(labels):
        if not isinstance(label, dict):
            raise DatasetValidationError("Every step label must be an object.")
        if label.get("control_step") != index + 1 or label.get("state_index") != index:
            raise DatasetValidationError("Step labels are not aligned to their pre-action state indices.")
        if label.get("next_goal_in_threshold") is not bool(expected_goal_flags[index]):
            raise DatasetValidationError("Step goal labels do not match the recorded next-state features.")
        if label.get("event_kind") != "none" or label.get("event_active") is not False:
            raise DatasetValidationError("This collector only accepts explicitly unperturbed nominal trajectories.")

    valid = metadata.get("valid")
    outcome = metadata.get("episode_outcome")
    if not isinstance(valid, bool) or not isinstance(outcome, dict):
        raise DatasetValidationError("Trajectory validity and episode outcome are malformed.")
    if valid:
        if outcome.get("status") != "complete" or not (arrays["terminated"][-1] or arrays["truncated"][-1]):
            raise DatasetValidationError("A valid trajectory must have a complete, environment-ended episode.")
        success = bool(
            outcome.get("has_lifted")
            and int(outcome.get("final_hold_consecutive_steps", -1)) >= int(study_thresholds["final_hold_count"])
        )
        if outcome.get("study_success") is not success:
            raise DatasetValidationError("Episode study_success does not match the frozen study criterion.")
        if outcome.get("eventual_study_failure") is not (not success):
            raise DatasetValidationError("Episode eventual_study_failure is inconsistent with study_success.")
        final_distance = float(np.linalg.norm(features[-1, 3:6] - features[-1, 28:31]))
        if not np.isclose(float(outcome.get("final_goal_distance_m", np.nan)), final_distance, rtol=0.0, atol=1e-6):
            raise DatasetValidationError("Episode final goal distance does not match the final recorded state.")
        expected_failure = not success
        if any(label.get("eventual_study_failure") is not expected_failure for label in labels):
            raise DatasetValidationError("Transition eventual-failure labels do not match the completed episode.")
    elif (
        outcome.get("status") != "incomplete"
        or metadata.get("invalidation_reason") is None
        or outcome.get("study_success") is not None
        or outcome.get("eventual_study_failure") is not None
        or any(label.get("eventual_study_failure") is not None for label in labels)
    ):
        raise DatasetValidationError("Incomplete trajectories must have explicit invalidation and null target labels.")


def _write_json(path: Path, value: dict[str, object]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def collect_dataset(
    environment_config: EnvironmentConfig,
    controller_config: ControllerConfig,
    episodes: int,
    run_id: str,
    output_root: Path,
) -> dict[str, object]:
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string.")
    seeds, seed_provenance = _development_seeds(episodes)
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    dataset_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex}"
    dataset_directory = output_root / dataset_id
    if dataset_directory.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset package: {dataset_directory}")

    environment = make_environment(environment_config)
    try:
        control_period_s = float(environment.unwrapped.dt)
        goal_threshold_m = float(environment.unwrapped.distance_threshold)
        action_low = np.asarray(environment.action_space.low, dtype=np.float64)
        action_high = np.asarray(environment.action_space.high, dtype=np.float64)
        if (
            action_low.shape != (4,)
            or action_high.shape != (4,)
            or not np.isfinite(action_low).all()
            or not np.isfinite(action_high).all()
            or np.any(action_low > action_high)
        ):
            raise RuntimeError("Collector requires finite, ordered four-dimensional environment action bounds.")
        if not np.isfinite(control_period_s) or control_period_s <= 0:
            raise RuntimeError("Environment control period must be finite and positive.")
        if not np.isfinite(goal_threshold_m) or goal_threshold_m <= 0:
            raise RuntimeError("Environment goal threshold must be finite and positive.")

        config_hash = canonical_config_hash(controller_config)
        thresholds: dict[str, float | int] = {
            "minimum_lift_m": controller_config.minimum_lift_m,
            "maximum_grasp_relative_drift_m": controller_config.maximum_grasp_relative_drift_m,
            "goal_distance_threshold_m": goal_threshold_m,
            "final_hold_count": controller_config.study_hold_steps,
        }
        trajectories: list[tuple[dict[str, object], dict[str, np.ndarray]]] = []
        for seed in seeds:
            trajectory = _collect_trajectory(
                environment=environment,
                environment_config=environment_config,
                controller_config=controller_config,
                controller_config_hash=config_hash,
                seed=seed,
                run_id=run_id,
                control_period_s=control_period_s,
                goal_threshold_m=goal_threshold_m,
                action_low=action_low,
                action_high=action_high,
            )
            validate_trajectory(trajectory[0], trajectory[1], thresholds, action_low, action_high)
            trajectories.append(trajectory)
    finally:
        environment.close()

    manifest: dict[str, object] = {
        "schema_id": SCHEMA_ID,
        "dataset_id": dataset_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run_ids": [run_id],
        "source_commit": _source_commit(),
        "rewind_version": __version__,
        "task_id": environment_config.id,
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "action_schema_id": ACTION_SCHEMA_ID,
        "action_bounds": {"low": action_low.tolist(), "high": action_high.tolist()},
        "control_period_s": control_period_s,
        "max_episode_steps": environment_config.max_episode_steps,
        "study_thresholds": thresholds,
        "controller_version": CONTROLLER_VERSION,
        "controller_config_hash": config_hash,
        "development_data": True,
        "seed_split_provenance": seed_provenance,
        "included_trajectory_count": len(trajectories),
        "included_pair_count": 0,
        "trajectory_ids": [metadata["trajectory_id"] for metadata, _ in trajectories],
        "collection_scope": "nominal scripted-controller episodes; no disturbance or recovery branches",
    }

    with tempfile.TemporaryDirectory(prefix=f".{dataset_id}.", dir=output_root) as temporary_directory:
        staging_directory = Path(temporary_directory)
        (staging_directory / "trajectories").mkdir()
        (staging_directory / "pairs").mkdir()
        _write_json(staging_directory / "manifest.json", manifest)
        for metadata, arrays in trajectories:
            trajectory_id = str(metadata["trajectory_id"])
            _write_json(staging_directory / "trajectories" / f"{trajectory_id}.json", metadata)
            np.savez_compressed(staging_directory / "trajectories" / f"{trajectory_id}.npz", **arrays)
        validate_dataset_package(staging_directory)
        os.replace(staging_directory, dataset_directory)

    return {
        "dataset_id": dataset_id,
        "dataset_directory": dataset_directory,
        "manifest": manifest,
        "trajectory_count": len(trajectories),
        "study_success_count": sum(
            metadata["episode_outcome"]["study_success"] is True for metadata, _ in trajectories
        ),
        "source_commit": manifest["source_commit"],
    }


def validate_dataset_package(dataset_directory: Path) -> None:
    try:
        manifest = json.loads((dataset_directory / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("schema_id") != SCHEMA_ID:
            raise DatasetValidationError("Dataset manifest has an unsupported schema.")
        action_bounds = manifest["action_bounds"]
        action_low = np.asarray(action_bounds["low"], dtype=np.float64)
        action_high = np.asarray(action_bounds["high"], dtype=np.float64)
        thresholds = manifest["study_thresholds"]
        trajectory_ids = manifest["trajectory_ids"]
        if (
            not isinstance(trajectory_ids, list)
            or len(trajectory_ids) != manifest.get("included_trajectory_count")
            or manifest.get("included_pair_count") != 0
        ):
            raise DatasetValidationError("Dataset manifest trajectory or pair counts are inconsistent.")
        if manifest.get("development_data") is not True:
            raise DatasetValidationError("This collector must mark all collected samples as development data.")
        for trajectory_id in trajectory_ids:
            metadata = json.loads(
                (dataset_directory / "trajectories" / f"{trajectory_id}.json").read_text(encoding="utf-8")
            )
            if metadata.get("trajectory_id") != trajectory_id:
                raise DatasetValidationError("Trajectory ID does not match its filename or manifest entry.")
            npz_path = dataset_directory / "trajectories" / f"{trajectory_id}.npz"
            with np.load(npz_path, allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
            validate_trajectory(metadata, arrays, thresholds, action_low, action_high)
    except DatasetValidationError:
        raise
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise DatasetValidationError(f"Dataset package is malformed: {error}") from error