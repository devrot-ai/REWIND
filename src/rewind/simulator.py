from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
from typing import Any, Callable, Mapping

import gymnasium as gym
import mujoco
import numpy as np

from rewind.config import EnvironmentConfig
from rewind.disturbance import DisturbanceExecutor, normalize_schedule
from rewind.environment import make_environment

SNAPSHOT_SCHEMA_VERSION = 1
INTEGRATION_STATE = mujoco.mjtState.mjSTATE_INTEGRATION
FULL_PHYSICS_STATE = mujoco.mjtState.mjSTATE_FULLPHYSICS
MODEL_PARAMETER_FIELDS = ("body_mass", "body_inertia", "geom_friction", "gravity")
AUXILIARY_STATE_FIELDS = (
    "qacc_warmstart",
    "mocap_pos",
    "mocap_quat",
    "ctrl",
    "qfrc_applied",
    "xfrc_applied",
    "eq_active",
    "userdata",
)
WRAPPER_STATE_FIELDS = {
    "TimeLimit": ("_elapsed_steps", "_max_episode_steps"),
    "OrderEnforcing": ("_has_reset", "_disable_render_order_enforcing"),
    "PassiveEnvChecker": (
        "checked_reset",
        "checked_step",
        "checked_render",
        "close_called",
        "checked_data_reuse",
        "_previous_data",
    ),
}
FINGERPRINT_ARRAY_FIELDS = (
    "body_parentid",
    "body_pos",
    "body_quat",
    "body_ipos",
    "body_iquat",
    "body_jntadr",
    "body_jntnum",
    "body_gravcomp",
    "body_sameframe",
    "body_user",
    "geom_bodyid",
    "geom_type",
    "geom_pos",
    "geom_quat",
    "geom_size",
    "geom_contype",
    "geom_conaffinity",
    "geom_condim",
    "geom_solref",
    "geom_solimp",
    "geom_margin",
    "geom_gap",
    "geom_user",
    "jnt_type",
    "jnt_pos",
    "jnt_axis",
    "jnt_qposadr",
    "jnt_dofadr",
    "jnt_range",
    "jnt_limited",
    "jnt_solref",
    "jnt_solimp",
    "jnt_user",
    "qpos0",
    "dof_damping",
    "dof_frictionloss",
    "dof_armature",
    "actuator_trnid",
    "actuator_gear",
    "actuator_ctrlrange",
    "actuator_ctrllimited",
    "actuator_gainprm",
    "actuator_biasprm",
    "actuator_dyntype",
    "actuator_gaintype",
    "actuator_biastype",
    "actuator_dynprm",
    "actuator_user",
    "site_bodyid",
    "site_type",
    "site_pos",
    "site_quat",
    "site_size",
    "site_group",
    "site_user",
    "cam_bodyid",
    "cam_pos",
    "cam_quat",
    "cam_fovy",
    "cam_user",
)
FINGERPRINT_DIMENSIONS = (
    "nq",
    "nv",
    "nu",
    "na",
    "nbody",
    "ngeom",
    "njnt",
    "nsite",
    "ncam",
    "nmocap",
    "neq",
    "ntendon",
)
MODEL_OPTION_FIELDS = (
    "timestep",
    "integrator",
    "cone",
    "jacobian",
    "solver",
    "iterations",
    "noslip_iterations",
    "mpr_iterations",
    "sdf_iterations",
    "tolerance",
    "ls_tolerance",
    "noslip_tolerance",
    "mpr_tolerance",
)


def _encode_json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return {
            "__rewind_type__": "ndarray",
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            "data": value.tolist(),
        }
    if isinstance(value, np.generic):
        return _encode_json_value(value.item())
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Snapshot metadata dictionaries must use string keys.")
        return {key: _encode_json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return {"__rewind_type__": "tuple", "data": [_encode_json_value(item) for item in value]}
    if isinstance(value, list):
        return [_encode_json_value(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and np.isfinite(value):
        return value
    raise TypeError(f"Snapshot metadata contains an unsupported value: {type(value).__name__}.")


def _decode_json_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_decode_json_value(item) for item in value]
    if isinstance(value, dict):
        marker = value.get("__rewind_type__")
        if marker == "tuple":
            if set(value) != {"__rewind_type__", "data"} or not isinstance(value["data"], list):
                raise ValueError("Malformed tuple value in snapshot metadata.")
            return tuple(_decode_json_value(item) for item in value["data"])
        if marker == "ndarray":
            if set(value) != {"__rewind_type__", "dtype", "shape", "data"}:
                raise ValueError("Malformed array value in snapshot metadata.")
            array = np.asarray(value["data"], dtype=np.dtype(value["dtype"]))
            if list(array.shape) != value["shape"]:
                raise ValueError("Snapshot metadata array shape does not match its values.")
            if array.dtype.hasobject or not np.isfinite(array).all():
                raise ValueError("Snapshot metadata contains an unsafe or non-finite array.")
            return array
        if marker is not None:
            raise ValueError("Unknown tagged value in snapshot metadata.")
        return {key: _decode_json_value(item) for key, item in value.items()}
    return value


def _package_versions() -> dict[str, str]:
    names = ("gymnasium", "gymnasium-robotics", "mujoco", "numpy")
    return {name: importlib.metadata.version(name) for name in names}


def _append_array_digest(digest: Any, label: str, value: Any) -> None:
    array = np.ascontiguousarray(value)
    digest.update(label.encode("utf-8"))
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())


def model_fingerprint(model: mujoco.MjModel, environment_id: str) -> str:
    digest = hashlib.sha256()
    digest.update(environment_id.encode("utf-8"))
    digest.update(mujoco.__version__.encode("ascii"))
    for field in FINGERPRINT_DIMENSIONS:
        digest.update(f"{field}={getattr(model, field, None)}".encode("ascii"))
    for field in FINGERPRINT_ARRAY_FIELDS:
        if hasattr(model, field):
            _append_array_digest(digest, field, getattr(model, field))
    for field in MODEL_OPTION_FIELDS:
        if hasattr(model.opt, field):
            digest.update(f"opt.{field}={getattr(model.opt, field)}".encode("utf-8"))
    if hasattr(model, "names"):
        digest.update(bytes(model.names))
    return f"sha256:{digest.hexdigest()}"


def _state_vector(model: mujoco.MjModel, data: mujoco.MjData, signature: mujoco.mjtState) -> np.ndarray:
    size = int(mujoco.mj_stateSize(model, signature))
    result = np.empty(size, dtype=np.float64)
    mujoco.mj_getState(model, data, result, signature)
    return result


def _safe_array(value: Any, label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.hasobject or not np.issubdtype(array.dtype, np.number) and array.dtype != np.bool_:
        raise ValueError(f"Snapshot array {label!r} has an unsupported dtype.")
    if not np.isfinite(array).all():
        raise ValueError(f"Snapshot array {label!r} contains non-finite values.")
    copied = array.copy()
    copied.flags.writeable = False
    return copied


@dataclass(frozen=True)
class SimulatorSnapshot:
    metadata: dict[str, Any]
    arrays: dict[str, np.ndarray]

    def digest(self) -> str:
        digest = hashlib.sha256(json.dumps(_encode_json_value(self.metadata), sort_keys=True).encode("utf-8"))
        for key in sorted(self.arrays):
            _append_array_digest(digest, key, self.arrays[key])
        return digest.hexdigest()

    def save(self, path: Path) -> None:
        if path.suffix.lower() != ".npz":
            raise ValueError("Simulator snapshots must use the .npz extension.")
        metadata_json = json.dumps(_encode_json_value(self.metadata), sort_keys=True, separators=(",", ":"))
        np.savez_compressed(path, metadata=np.asarray(metadata_json), **self.arrays)

    @classmethod
    def load(cls, path: Path) -> "SimulatorSnapshot":
        try:
            with np.load(path, allow_pickle=False) as archive:
                if "metadata" not in archive.files:
                    raise ValueError("Snapshot archive is missing metadata.")
                metadata_array = archive["metadata"]
                if metadata_array.shape != () or metadata_array.dtype.kind not in ("U", "S"):
                    raise ValueError("Snapshot metadata must be a scalar text value.")
                metadata = _decode_json_value(json.loads(str(metadata_array.item())))
                if not isinstance(metadata, dict):
                    raise ValueError("Snapshot metadata root must be a JSON object.")
                arrays = {
                    key: _safe_array(archive[key], key)
                    for key in archive.files
                    if key != "metadata"
                }
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not safely read simulator snapshot {path}: {error}") from error
        return cls(metadata=metadata, arrays=arrays)


class SimulatorAdapter:
    """Captures and forks complete Fetch simulator states at an s[t] action boundary."""

    def __init__(
        self,
        environment: gym.Env,
        environment_config: EnvironmentConfig,
        environment_factory: Callable[[EnvironmentConfig], gym.Env] = make_environment,
    ) -> None:
        self.environment = environment
        self.environment_config = environment_config
        self.environment_factory = environment_factory
        self.simulator = environment.unwrapped
        self.last_restore_method: str | None = None
        if not hasattr(self.simulator, "model") or not hasattr(self.simulator, "data"):
            raise TypeError("SimulatorAdapter requires an initialized MuJoCo environment.")
        self._fingerprint = model_fingerprint(self.simulator.model, environment_config.id)

    def capture(
        self,
        *,
        seed: int,
        last_observation: Mapping[str, Any],
        controller: Any | None = None,
        pending_actions: Any | None = None,
        action_prefix: Any | None = None,
        disturbance_schedule: Any | None = None,
    ) -> SimulatorSnapshot:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("Snapshot seed must be a non-negative integer.")
        if not isinstance(last_observation, Mapping) or set(last_observation) != {
            "observation",
            "achieved_goal",
            "desired_goal",
        }:
            raise ValueError("Snapshot requires the complete Fetch observation mapping.")

        wrapper_states = self._capture_wrappers()
        elapsed_steps = self._elapsed_steps(wrapper_states)
        maximum_steps = self._max_episode_steps(wrapper_states)
        if elapsed_steps < 0 or elapsed_steps > maximum_steps:
            raise RuntimeError("Gymnasium TimeLimit exposes an invalid episode counter.")

        arrays: dict[str, np.ndarray] = {
            "integration_state": _safe_array(
                _state_vector(self.simulator.model, self.simulator.data, INTEGRATION_STATE), "integration_state"
            ),
            "full_physics_state": _safe_array(
                _state_vector(self.simulator.model, self.simulator.data, FULL_PHYSICS_STATE), "full_physics_state"
            ),
            "goal": _safe_array(self.simulator.goal, "goal"),
        }
        for key, value in last_observation.items():
            arrays[f"observation__{key}"] = _safe_array(value, f"observation__{key}")
        for field in MODEL_PARAMETER_FIELDS:
            value = self.simulator.model.opt.gravity if field == "gravity" else getattr(self.simulator.model, field)
            arrays[f"model__{field}"] = _safe_array(value, f"model__{field}")
        for field in AUXILIARY_STATE_FIELDS:
            arrays[f"simulator__{field}"] = _safe_array(
                getattr(self.simulator.data, field), f"simulator__{field}"
            )

        action_space_shape = tuple(int(size) for size in self.environment.action_space.shape)
        if pending_actions is None:
            pending_array = np.empty((0, *action_space_shape), dtype=np.float32)
        else:
            pending_array = np.asarray(pending_actions, dtype=np.float32)
            if pending_array.size == 0:
                pending_array = np.empty((0, *action_space_shape), dtype=np.float32)
            elif pending_array.ndim == 1:
                pending_array = pending_array.reshape(1, -1)
            if pending_array.ndim != 2 or pending_array.shape[1:] != action_space_shape:
                raise ValueError("Pending action queue has an incompatible action shape.")
        arrays["pending_actions"] = _safe_array(pending_array, "pending_actions")
        if action_prefix is None:
            prefix_array = np.empty((0, *action_space_shape), dtype=np.float32)
            if elapsed_steps != 0:
                raise ValueError("A non-reset snapshot requires its complete action prefix for verified fallback.")
        else:
            prefix_array = np.asarray(action_prefix, dtype=np.float32)
            if prefix_array.size == 0:
                prefix_array = np.empty((0, *action_space_shape), dtype=np.float32)
            if prefix_array.ndim != 2 or prefix_array.shape[1:] != action_space_shape:
                raise ValueError("Recorded action prefix has an incompatible action shape.")
            if prefix_array.shape[0] != elapsed_steps:
                raise ValueError("Recorded action prefix length must equal the TimeLimit step counter.")
        arrays["action_prefix"] = _safe_array(prefix_array, "action_prefix")
        normalized_schedule = normalize_schedule(disturbance_schedule)
        if normalized_schedule and normalized_schedule[0].kind == "action_delay":
            if pending_array.shape[0] != normalized_schedule[0].delay_steps:
                raise ValueError("Snapshot pending-action queue must contain the configured action delay.")

        rng = self.simulator.np_random
        action_rng = getattr(self.environment.action_space, "_np_random", None)
        observation_rng = getattr(self.environment.observation_space, "_np_random", None)
        metadata = {
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "environment_id": self.environment_config.id,
            "model_fingerprint": self._fingerprint,
            "versions": {
                "python": platform.python_version(),
                "python_implementation": platform.python_implementation(),
                "platform": platform.platform(),
                "packages": _package_versions(),
                "mujoco_runtime": mujoco.mj_versionString(),
            },
            "seed": seed,
            "step_counter": elapsed_steps,
            "action_prefix_steps": int(prefix_array.shape[0]),
            "remaining_horizon": maximum_steps - elapsed_steps,
            "maximum_episode_steps": maximum_steps,
            "simulator_time_seconds": float(self.simulator.data.time),
            "wrapper_states": wrapper_states,
            "environment_rng": {
                "bit_generator": type(rng.bit_generator).__name__,
                "state": _encode_json_value(rng.bit_generator.state),
            },
            "action_space_rng": self._encode_generator(action_rng),
            "observation_space_rng": self._encode_generator(observation_rng),
            "controller_state": None if controller is None else _encode_json_value(controller.state_dict()),
            "disturbance_schedule": _encode_json_value([event.to_dict() for event in normalized_schedule]),
            "observation_keys": sorted(last_observation),
            "model_parameter_fields": list(MODEL_PARAMETER_FIELDS),
            "state_api": {
                "integration_signature": int(INTEGRATION_STATE),
                "integration_size": int(arrays["integration_state"].size),
                "full_physics_signature": int(FULL_PHYSICS_STATE),
                "full_physics_size": int(arrays["full_physics_state"].size),
                "explicitly_checked_fields": list(AUXILIARY_STATE_FIELDS),
            },
        }
        return SimulatorSnapshot(metadata=metadata, arrays=arrays)

    def restore(self, snapshot: SimulatorSnapshot, method: str = "action_prefix_replay") -> dict[str, np.ndarray]:
        self._validate_snapshot(snapshot)
        if method == "action_prefix_replay":
            observation = self._restore_action_prefix(snapshot)
        elif method == "exact_state":
            observation = self._restore_exact_state(snapshot)
        else:
            raise ValueError(f"Unknown simulator restore method: {method!r}.")
        self.last_restore_method = method
        return observation

    def _restore_exact_state(self, snapshot: SimulatorSnapshot) -> dict[str, np.ndarray]:
        seed = snapshot.metadata["seed"]
        self.environment.reset(seed=seed)

        model = self.simulator.model
        data = self.simulator.data
        self._apply_model_parameters(snapshot)
        self.simulator.goal = snapshot.arrays["goal"].copy()
        mujoco.mj_setState(model, data, snapshot.arrays["full_physics_state"], FULL_PHYSICS_STATE)
        mujoco.mj_setState(model, data, snapshot.arrays["integration_state"], INTEGRATION_STATE)
        self._apply_auxiliary_state(snapshot)
        mujoco.mj_forward(model, data)
        # Forward refreshes derived kinematics; reapply saved integration auxiliaries such as warm-start state.
        mujoco.mj_setState(model, data, snapshot.arrays["full_physics_state"], FULL_PHYSICS_STATE)
        self._apply_auxiliary_state(snapshot)
        restored_integration = _state_vector(model, data, INTEGRATION_STATE)
        restored_full_physics = _state_vector(model, data, FULL_PHYSICS_STATE)
        if not np.array_equal(restored_integration, snapshot.arrays["integration_state"]):
            raise RuntimeError("Restored MuJoCo integration state differs from the captured float64 state.")
        if not np.array_equal(restored_full_physics, snapshot.arrays["full_physics_state"]):
            raise RuntimeError("Restored MuJoCo full-physics state differs from the captured float64 state.")
        self._verify_auxiliary_state(snapshot)
        self._verify_simulator_time(snapshot)

        self.simulator.np_random.bit_generator.state = _decode_json_value(
            snapshot.metadata["environment_rng"]["state"]
        )
        self._restore_space_generator(
            self.environment.action_space, snapshot.metadata["action_space_rng"], "action_space"
        )
        self._restore_space_generator(
            self.environment.observation_space, snapshot.metadata["observation_space_rng"], "observation_space"
        )
        self._restore_wrappers(snapshot.metadata["wrapper_states"])

        refreshed = self.simulator._get_obs()
        expected = {
            key: snapshot.arrays[f"observation__{key}"]
            for key in snapshot.metadata["observation_keys"]
        }
        for key in expected:
            actual_array = np.asarray(refreshed[key])
            if actual_array.shape != expected[key].shape:
                raise RuntimeError(f"Restored observation field {key!r} has an incompatible shape.")
        if not np.array_equal(self.simulator.goal, snapshot.arrays["goal"]):
            raise RuntimeError("Restored environment goal differs from the captured goal.")
        # Preserve the exact s[t] observation; refreshed kinematic caches are used by the next simulator step.
        return {key: value.copy() for key, value in expected.items()}

    def _restore_action_prefix(self, snapshot: SimulatorSnapshot) -> dict[str, np.ndarray]:
        prefix = snapshot.arrays["action_prefix"]
        if prefix.shape[0] != snapshot.metadata["step_counter"]:
            raise ValueError("Action-prefix fallback requires one recorded action per elapsed environment step.")
        schedule = normalize_schedule(_decode_json_value(snapshot.metadata["disturbance_schedule"]))
        observation, _ = self.environment.reset(seed=snapshot.metadata["seed"])
        self._apply_model_parameters(snapshot)
        self.simulator.goal = snapshot.arrays["goal"].copy()
        executor = (
            DisturbanceExecutor(self.simulator, self.environment.action_space, schedule)
            if schedule
            else None
        )
        for offset, action in enumerate(prefix, start=1):
            if executor is None:
                transition = self.environment.step(action)
            else:
                transition, _, _ = executor.step(self.environment, action, offset)
            observation, _, terminated, truncated, _ = transition
            if terminated or truncated:
                raise RuntimeError("Action-prefix replay ended before reaching the saved snapshot boundary.")

        expected = {
            key: snapshot.arrays[f"observation__{key}"]
            for key in snapshot.metadata["observation_keys"]
        }
        mismatch, maximum_error = compare_observations(observation, expected, tolerance=1e-8)
        if mismatch is not None:
            raise RuntimeError(
                f"Action-prefix replay diverged at {mismatch} (maximum observation error {maximum_error:.3g})."
            )
        for field, state in capture_physics_states(self).items():
            expected_state = snapshot.arrays[field]
            if not np.allclose(state, expected_state, rtol=0.0, atol=1e-8):
                maximum_error = self._maximum_error(state, expected_state)
                raise RuntimeError(
                    f"Action-prefix replay diverged at {field} (maximum state error {maximum_error:.3g})."
                )
        self._verify_auxiliary_state(snapshot)
        self._verify_simulator_time(snapshot)
        if self._capture_wrappers() != _encode_json_value(snapshot.metadata["wrapper_states"]):
            raise RuntimeError("Action-prefix replay did not restore the saved Gymnasium wrapper state.")
        actual_rng = _encode_json_value(self.simulator.np_random.bit_generator.state)
        expected_rng = _encode_json_value(
            _decode_json_value(snapshot.metadata["environment_rng"]["state"])
        )
        if actual_rng != expected_rng:
            raise RuntimeError("Action-prefix replay did not restore the saved environment RNG state.")
        if executor is not None and executor.event is not None and executor.event.kind == "action_delay":
            if not np.array_equal(executor.pending_actions, snapshot.arrays["pending_actions"]):
                raise RuntimeError("Action-prefix replay did not restore the saved action-delay queue.")
        self._restore_space_generator(
            self.environment.action_space, snapshot.metadata["action_space_rng"], "action_space"
        )
        self._restore_space_generator(
            self.environment.observation_space, snapshot.metadata["observation_space_rng"], "observation_space"
        )
        for field in MODEL_PARAMETER_FIELDS:
            actual = self.simulator.model.opt.gravity if field == "gravity" else getattr(self.simulator.model, field)
            if not np.array_equal(actual, snapshot.arrays[f"model__{field}"]):
                raise RuntimeError(f"Action-prefix replay did not restore model parameter {field}.")
        return {key: np.asarray(value).copy() for key, value in observation.items()}

    def _apply_model_parameters(self, snapshot: SimulatorSnapshot) -> None:
        model = self.simulator.model
        mass_changed = not np.array_equal(model.body_mass, snapshot.arrays["model__body_mass"])
        inertia_changed = not np.array_equal(model.body_inertia, snapshot.arrays["model__body_inertia"])
        for field in MODEL_PARAMETER_FIELDS:
            target = model.opt.gravity if field == "gravity" else getattr(model, field)
            source = snapshot.arrays[f"model__{field}"]
            if target.shape != source.shape:
                raise ValueError(f"Snapshot model parameter {field} has an incompatible shape.")
            if field == "gravity":
                model.opt.gravity[:] = source
            else:
                target[:] = source
        if mass_changed or inertia_changed:
            mujoco.mj_setConst(model, self.simulator.data)
            model.body_mass[:] = snapshot.arrays["model__body_mass"]
            model.body_inertia[:] = snapshot.arrays["model__body_inertia"]
            model.geom_friction[:] = snapshot.arrays["model__geom_friction"]
            model.opt.gravity[:] = snapshot.arrays["model__gravity"]

    def _apply_auxiliary_state(self, snapshot: SimulatorSnapshot) -> None:
        for field in AUXILIARY_STATE_FIELDS:
            target = getattr(self.simulator.data, field)
            target[:] = snapshot.arrays[f"simulator__{field}"]

    def _verify_auxiliary_state(self, snapshot: SimulatorSnapshot) -> None:
        for field in AUXILIARY_STATE_FIELDS:
            actual = getattr(self.simulator.data, field)
            expected = snapshot.arrays[f"simulator__{field}"]
            if not np.array_equal(actual, expected):
                maximum_error = self._maximum_error(np.asarray(actual), expected)
                raise RuntimeError(
                    f"Restored MuJoCo field {field} differs from the snapshot (maximum error {maximum_error:.3g})."
                )

    def _verify_simulator_time(self, snapshot: SimulatorSnapshot) -> None:
        actual_time = float(self.simulator.data.time)
        expected_time = float(snapshot.metadata["simulator_time_seconds"])
        if abs(actual_time - expected_time) > 1e-8:
            raise RuntimeError(
                f"Restored MuJoCo time differs from the snapshot (actual {actual_time:.12g}, "
                f"expected {expected_time:.12g})."
            )

    def fork(
        self, snapshot: SimulatorSnapshot, restore_method: str = "action_prefix_replay"
    ) -> tuple["SimulatorAdapter", dict[str, np.ndarray]]:
        branch_environment = self.environment_factory(self.environment_config)
        branch = SimulatorAdapter(branch_environment, self.environment_config, self.environment_factory)
        try:
            if restore_method not in ("exact_state", "action_prefix_replay"):
                raise ValueError(f"Unknown simulator restore method: {restore_method!r}.")
            observation = branch.restore(snapshot, method=restore_method)
        except Exception:
            branch.close()
            raise
        return branch, observation

    def close(self) -> None:
        self.environment.close()

    @staticmethod
    def _encode_generator(generator: Any | None) -> dict[str, Any] | None:
        if generator is None:
            return None
        return {
            "bit_generator": type(generator.bit_generator).__name__,
            "state": _encode_json_value(generator.bit_generator.state),
        }

    @staticmethod
    def _restore_space_generator(space: Any, snapshot: dict[str, Any] | None, label: str) -> None:
        if snapshot is None:
            if getattr(space, "_np_random", None) is not None:
                raise ValueError(f"Fresh {label} RNG does not match the saved uninitialized RNG.")
            return
        generator = space.np_random
        if type(generator.bit_generator).__name__ != snapshot["bit_generator"]:
            raise ValueError(f"Saved {label} RNG bit generator is incompatible.")
        generator.bit_generator.state = _decode_json_value(snapshot["state"])

    def _capture_wrappers(self) -> list[dict[str, Any]]:
        states: list[dict[str, Any]] = []
        wrapper: gym.Env = self.environment
        while isinstance(wrapper, gym.Wrapper):
            name = type(wrapper).__name__
            if name not in WRAPPER_STATE_FIELDS:
                raise RuntimeError(f"No snapshot contract is defined for wrapper {type(wrapper).__qualname__}.")
            fields = WRAPPER_STATE_FIELDS[name]
            attributes = {field: _encode_json_value(getattr(wrapper, field, None)) for field in fields}
            states.append(
                {
                    "class": f"{type(wrapper).__module__}.{type(wrapper).__qualname__}",
                    "attributes": attributes,
                }
            )
            wrapper = wrapper.env
        return states

    def _restore_wrappers(self, states: list[dict[str, Any]]) -> None:
        wrapper: gym.Env = self.environment
        index = 0
        while isinstance(wrapper, gym.Wrapper):
            if index >= len(states):
                raise ValueError("Snapshot wrapper chain is shorter than the created environment chain.")
            state = states[index]
            class_name = f"{type(wrapper).__module__}.{type(wrapper).__qualname__}"
            if state.get("class") != class_name:
                raise ValueError("Snapshot wrapper chain is incompatible with the created environment.")
            attributes = state.get("attributes")
            allowed = set(WRAPPER_STATE_FIELDS[type(wrapper).__name__])
            if not isinstance(attributes, dict) or set(attributes) != allowed:
                raise ValueError("Snapshot wrapper attributes do not match the wrapper contract.")
            if type(wrapper).__name__ == "TimeLimit":
                if attributes["_max_episode_steps"] != wrapper._max_episode_steps:
                    raise ValueError("Snapshot TimeLimit horizon is incompatible.")
            for field, value in attributes.items():
                setattr(wrapper, field, _decode_json_value(value))
            wrapper = wrapper.env
            index += 1
        if index != len(states):
            raise ValueError("Snapshot wrapper chain is longer than the created environment chain.")

    @staticmethod
    def _elapsed_steps(wrapper_states: list[dict[str, Any]]) -> int:
        for state in wrapper_states:
            attributes = state["attributes"]
            if "_elapsed_steps" in attributes:
                value = attributes["_elapsed_steps"]
                if isinstance(value, bool) or not isinstance(value, int):
                    raise RuntimeError("Gymnasium TimeLimit has no integer elapsed-step counter.")
                return value
        raise RuntimeError("SimulatorAdapter requires a Gymnasium TimeLimit wrapper.")

    @staticmethod
    def _max_episode_steps(wrapper_states: list[dict[str, Any]]) -> int:
        for state in wrapper_states:
            attributes = state["attributes"]
            if "_max_episode_steps" in attributes:
                value = attributes["_max_episode_steps"]
                if isinstance(value, bool) or not isinstance(value, int):
                    raise RuntimeError("Gymnasium TimeLimit has no integer maximum-step value.")
                return value
        raise RuntimeError("SimulatorAdapter requires a Gymnasium TimeLimit wrapper.")

    def _validate_snapshot(self, snapshot: SimulatorSnapshot) -> None:
        metadata = snapshot.metadata
        if not isinstance(metadata, dict) or metadata.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
            raise ValueError("Snapshot schema version is incompatible.")
        if metadata.get("environment_id") != self.environment_config.id:
            raise ValueError("Snapshot environment ID is incompatible.")
        if metadata.get("model_fingerprint") != self._fingerprint:
            raise ValueError("Snapshot model fingerprint does not match the initialized environment.")
        expected_versions = {
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "packages": _package_versions(),
            "mujoco_runtime": mujoco.mj_versionString(),
        }
        if metadata.get("versions") != expected_versions:
            raise ValueError("Snapshot Python, platform, or dependency versions are incompatible.")
        if metadata.get("model_parameter_fields") != list(MODEL_PARAMETER_FIELDS):
            raise ValueError("Snapshot model-parameter contract is incompatible.")
        seed = metadata.get("seed")
        step_counter = metadata.get("step_counter")
        maximum_steps = metadata.get("maximum_episode_steps")
        remaining_horizon = metadata.get("remaining_horizon")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("Snapshot seed must be a non-negative integer.")
        for field, value in (
            ("step_counter", step_counter),
            ("maximum_episode_steps", maximum_steps),
            ("remaining_horizon", remaining_horizon),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Snapshot {field} must be a non-negative integer.")
        if step_counter > maximum_steps or remaining_horizon != maximum_steps - step_counter:
            raise ValueError("Snapshot elapsed step count and remaining horizon are inconsistent.")
        if not np.isfinite(metadata.get("simulator_time_seconds", np.nan)):
            raise ValueError("Snapshot simulator time must be finite.")
        disturbance_schedule = normalize_schedule(_decode_json_value(metadata.get("disturbance_schedule")))
        required_arrays = {
            "integration_state",
            "full_physics_state",
            "goal",
            "pending_actions",
            "action_prefix",
            *(f"simulator__{field}" for field in AUXILIARY_STATE_FIELDS),
            *(f"model__{field}" for field in MODEL_PARAMETER_FIELDS),
            *(f"observation__{key}" for key in ("observation", "achieved_goal", "desired_goal")),
        }
        if set(snapshot.arrays) != required_arrays:
            raise ValueError("Snapshot contains missing or unexpected arrays.")
        for key, value in snapshot.arrays.items():
            if value.dtype.hasobject or not np.isfinite(value).all():
                raise ValueError(f"Snapshot array {key!r} is unsafe or non-finite.")
        if snapshot.arrays["integration_state"].shape != (
            mujoco.mj_stateSize(self.simulator.model, INTEGRATION_STATE),
        ):
            raise ValueError("Snapshot MuJoCo integration-state size is incompatible.")
        if snapshot.arrays["full_physics_state"].shape != (
            mujoco.mj_stateSize(self.simulator.model, FULL_PHYSICS_STATE),
        ):
            raise ValueError("Snapshot MuJoCo full-physics-state size is incompatible.")
        if metadata.get("observation_keys") != ["achieved_goal", "desired_goal", "observation"]:
            raise ValueError("Snapshot observation layout is incompatible.")
        expected_goal_shape = tuple(snapshot.arrays["observation__desired_goal"].shape)
        if snapshot.arrays["goal"].shape != expected_goal_shape or expected_goal_shape != (3,):
            raise ValueError("Snapshot desired goal has an incompatible shape.")
        for field in MODEL_PARAMETER_FIELDS:
            target = self.simulator.model.opt.gravity if field == "gravity" else getattr(self.simulator.model, field)
            if snapshot.arrays[f"model__{field}"].shape != target.shape:
                raise ValueError(f"Snapshot model parameter {field} has an incompatible shape.")
        for field in AUXILIARY_STATE_FIELDS:
            if snapshot.arrays[f"simulator__{field}"].shape != getattr(self.simulator.data, field).shape:
                raise ValueError(f"Snapshot MuJoCo auxiliary field {field} has an incompatible shape.")
        action_shape = tuple(self.environment.action_space.shape)
        pending = snapshot.arrays["pending_actions"]
        if pending.ndim != 2 or pending.shape[1:] != action_shape:
            raise ValueError("Snapshot pending-action queue has an incompatible shape.")
        if disturbance_schedule and disturbance_schedule[0].kind == "action_delay":
            if pending.shape[0] != disturbance_schedule[0].delay_steps:
                raise ValueError("Snapshot pending-action queue does not match the saved action delay.")
        prefix = snapshot.arrays["action_prefix"]
        if prefix.ndim != 2 or prefix.shape[1:] != action_shape:
            raise ValueError("Snapshot action prefix has an incompatible shape.")
        if prefix.shape[0] != metadata.get("action_prefix_steps") or prefix.shape[0] != metadata.get("step_counter"):
            raise ValueError("Snapshot action-prefix length does not match the recorded step boundary.")

    @staticmethod
    def _maximum_error(left: np.ndarray, right: np.ndarray) -> float:
        if left.shape != right.shape:
            return float("inf")
        if left.size == 0:
            return 0.0
        return float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))


def compare_observations(
    actual: Mapping[str, Any], expected: Mapping[str, Any], tolerance: float = 1e-8
) -> tuple[str | None, float]:
    if set(actual) != set(expected):
        return "observation.keys", float("inf")
    maximum_error = 0.0
    for key in sorted(expected):
        actual_array = np.asarray(actual[key])
        expected_array = np.asarray(expected[key])
        error = SimulatorAdapter._maximum_error(actual_array, expected_array)
        maximum_error = max(maximum_error, error)
        if actual_array.shape != expected_array.shape or error > tolerance:
            return f"observation.{key}", maximum_error
    return None, maximum_error


def capture_physics_states(adapter: SimulatorAdapter) -> dict[str, np.ndarray]:
    model = adapter.simulator.model
    data = adapter.simulator.data
    return {
        "integration_state": _state_vector(model, data, INTEGRATION_STATE),
        "full_physics_state": _state_vector(model, data, FULL_PHYSICS_STATE),
    }