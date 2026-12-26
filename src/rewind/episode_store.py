from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping
import uuid

import numpy as np

from rewind.simulator import SimulatorSnapshot

STORE_SCHEMA_ID = "rewind-episode-store-v1"
FEATURE_SCHEMA_ID = "fetchstate-31-v1"
SPLIT_SCHEMA_ID = "rewind-root-splits-v1"
SPLIT_SALT = "rewind-phase04-root-split-v1"
ROOT_POOL_START = 2000
ROOT_POOL_SIZE = 1200
HELDOUT_DISTURBANCE_START = 5_000_000
HELDOUT_DISTURBANCE_COUNT = 20
FEATURE_COUNT = 31
FEATURE_ALLOWLIST = (
    "gripper_position",
    "object_position",
    "object_relative_position",
    "gripper_finger_positions",
    "object_rotation",
    "object_relative_velocity_m_s",
    "object_angular_velocity_rad_s",
    "gripper_velocity_m_s",
    "gripper_finger_velocity_m_s",
    "achieved_goal",
    "desired_goal",
)
FEATURE_WIDTHS = {
    "gripper_position": 3,
    "object_position": 3,
    "object_relative_position": 3,
    "gripper_finger_positions": 2,
    "object_rotation": 3,
    "object_relative_velocity_m_s": 3,
    "object_angular_velocity_rad_s": 3,
    "gripper_velocity_m_s": 3,
    "gripper_finger_velocity_m_s": 2,
    "achieved_goal": 3,
    "desired_goal": 3,
}


def _allowlisted_feature_indices() -> tuple[int, ...]:
    indices = []
    offset = 0
    for field in FEATURE_ALLOWLIST:
        width = FEATURE_WIDTHS[field]
        indices.extend(range(offset, offset + width))
        offset += width
    if offset != FEATURE_COUNT:
        raise RuntimeError("Positive feature allowlist width differs from the frozen observation schema.")
    return tuple(indices)


MODEL_INPUT_INDICES = _allowlisted_feature_indices()
EPISODE_ARRAY_NAMES = {
    "observations",
    "requested_actions",
    "applied_actions",
    "rewards",
    "terminated",
    "truncated",
    "native_is_success",
    "controller_stages",
    "recovery_skills",
    "event_active",
    "verified_lift",
}
PROFILE_ROOT_COUNTS = {"smoke": 1, "pilot": 30, "research": 200}


class EpisodeStoreError(ValueError):
    """Raised when an episode-store artifact violates its versioned contract."""


@dataclass(frozen=True)
class LossLabelConfig:
    forecast_horizon_steps: int = 10
    minimum_verified_lift_m: float = 0.05
    relative_drop_m: float = 0.05
    physical_separation_m: float = 0.04
    sustained_steps: int = 3

    def __post_init__(self) -> None:
        if (
            isinstance(self.forecast_horizon_steps, bool)
            or not isinstance(self.forecast_horizon_steps, int)
            or self.forecast_horizon_steps <= 0
        ):
            raise ValueError("forecast_horizon_steps must be a positive integer.")
        if isinstance(self.sustained_steps, bool) or not isinstance(self.sustained_steps, int) or self.sustained_steps <= 0:
            raise ValueError("sustained_steps must be a positive integer.")
        for name, value in (
            ("minimum_verified_lift_m", self.minimum_verified_lift_m),
            ("relative_drop_m", self.relative_drop_m),
            ("physical_separation_m", self.physical_separation_m),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")

    def to_dict(self) -> dict[str, int | float]:
        return {
            "forecast_horizon_steps": self.forecast_horizon_steps,
            "minimum_verified_lift_m": self.minimum_verified_lift_m,
            "relative_drop_m": self.relative_drop_m,
            "physical_separation_m": self.physical_separation_m,
            "sustained_steps": self.sustained_steps,
        }


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assign_root_split(root_scene_id: str, salt: str = SPLIT_SALT) -> str:
    if not isinstance(root_scene_id, str) or not root_scene_id or not isinstance(salt, str) or not salt:
        raise ValueError("root_scene_id and split salt must be non-empty strings.")
    bucket = int.from_bytes(hashlib.sha256(f"{salt}:{root_scene_id}".encode("utf-8")).digest()[:8], "big") % 100
    return "train" if bucket < 70 else "validation" if bucket < 85 else "test"


def _calibration_key(root_scene_id: str) -> str:
    return hashlib.sha256(f"{SPLIT_SALT}:calibration:{root_scene_id}".encode("utf-8")).hexdigest()


def _seal_split_manifest(document: dict[str, Any]) -> dict[str, Any]:
    sealed = dict(document)
    sealed.pop("checksum_sha256", None)
    sealed["checksum_sha256"] = _sha256_bytes(canonical_json(sealed))
    return sealed


def verify_split_manifest(document: Mapping[str, Any]) -> bool:
    if not isinstance(document, Mapping) or document.get("schema_id") != SPLIT_SCHEMA_ID:
        return False
    claimed = document.get("checksum_sha256")
    if not isinstance(claimed, str):
        return False
    unsigned = dict(document)
    unsigned.pop("checksum_sha256", None)
    return _sha256_bytes(canonical_json(unsigned)) == claimed


def build_split_manifest(
    seed_start: int = ROOT_POOL_START,
    pool_size: int = ROOT_POOL_SIZE,
    heldout_count: int = HELDOUT_DISTURBANCE_COUNT,
) -> dict[str, Any]:
    for name, value in (("seed_start", seed_start), ("pool_size", pool_size), ("heldout_count", heldout_count)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer.")
    if pool_size <= 0 or heldout_count <= 0:
        raise ValueError("pool_size and heldout_count must be positive.")

    roots = []
    for seed in range(seed_start, seed_start + pool_size):
        root_scene_id = f"root-{seed:07d}"
        roots.append(
            {
                "root_scene_id": root_scene_id,
                "seed": seed,
                "split": assign_root_split(root_scene_id),
                "cohort": "candidate_pool",
            }
        )
    validation_roots = [row for row in roots if row["split"] == "validation"]
    calibration_count = max(1, math.ceil(len(validation_roots) * 0.2)) if validation_roots else 0
    calibration_roots = sorted(validation_roots, key=lambda row: _calibration_key(row["root_scene_id"]))[
        :calibration_count
    ]
    heldout_roots = []
    for seed in range(HELDOUT_DISTURBANCE_START, HELDOUT_DISTURBANCE_START + heldout_count):
        root_scene_id = f"root-{seed:07d}"
        heldout_roots.append(
            {
                "root_scene_id": root_scene_id,
                "seed": seed,
                "split": "test",
                "cohort": "fresh_heldout_disturbance",
            }
        )
    document: dict[str, Any] = {
        "schema_id": SPLIT_SCHEMA_ID,
        "split_salt": SPLIT_SALT,
        "split_policy": {"train_percent": 70, "validation_percent": 15, "test_percent": 15},
        "roots": roots,
        "heldout_disturbance_roots": heldout_roots,
        "calibration_root_ids": [row["root_scene_id"] for row in calibration_roots],
        "heldout_disturbance_root_ids": [row["root_scene_id"] for row in heldout_roots],
        "evaluation_seed_ids_loaded": False,
        "development_demo_roots_included": False,
    }
    return _seal_split_manifest(document)


def deterministic_episode_id(root_scene_id: str, branch_role: str, phase: str) -> str:
    parts = (root_scene_id, branch_role, phase)
    if any(not isinstance(part, str) or not part for part in parts):
        raise ValueError("root_scene_id, branch_role, and phase must be non-empty strings.")
    normalized = [re.sub(r"[^A-Za-z0-9_-]+", "-", part).strip("-") for part in parts]
    return "--".join(normalized)


def derive_model_inputs(observations: np.ndarray) -> np.ndarray:
    """Return only the positive allowlist of public FetchState observation features."""
    values = np.asarray(observations)
    if values.ndim != 2 or values.shape[1] != FEATURE_COUNT:
        raise ValueError(f"Model inputs require [N, {FEATURE_COUNT}] public observation rows.")
    if values.dtype.hasobject or not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError("Model inputs must be finite numeric observation features.")
    allowlisted_indices = np.asarray(MODEL_INPUT_INDICES, dtype=np.int64)
    result = np.asarray(values[:, allowlisted_indices], dtype=np.float32)
    result.flags.writeable = False
    return result


def feature_vector(state: Any) -> np.ndarray:
    values = np.concatenate(tuple(np.asarray(getattr(state, name), dtype=np.float64) for name in FEATURE_ALLOWLIST))
    if values.shape != (FEATURE_COUNT,) or not np.isfinite(values).all():
        raise EpisodeStoreError("FetchState did not produce the finite allowlisted 31-feature observation.")
    return values.astype(np.float32)


def validate_episode_arrays(
    arrays: Mapping[str, np.ndarray],
    action_low: np.ndarray,
    action_high: np.ndarray,
) -> tuple[int, int]:
    if set(arrays) != EPISODE_ARRAY_NAMES:
        raise EpisodeStoreError("Episode NPZ array names differ from the frozen positive schema.")
    observations = np.asarray(arrays["observations"])
    if observations.ndim != 2 or observations.shape[1] != FEATURE_COUNT or observations.shape[0] < 2:
        raise EpisodeStoreError(f"observations must have shape [T+1, {FEATURE_COUNT}] with T > 0.")
    transition_count = observations.shape[0] - 1
    expected_shapes = {
        "observations": (transition_count + 1, FEATURE_COUNT),
        "requested_actions": (transition_count, 4),
        "applied_actions": (transition_count, 4),
        "rewards": (transition_count,),
        "terminated": (transition_count,),
        "truncated": (transition_count,),
        "native_is_success": (transition_count,),
        "controller_stages": (transition_count,),
        "recovery_skills": (transition_count,),
        "event_active": (transition_count,),
        "verified_lift": (transition_count + 1,),
    }
    for name, value in arrays.items():
        array = np.asarray(value)
        if array.dtype.hasobject or array.shape != expected_shapes[name]:
            raise EpisodeStoreError(
                f"Episode array {name} has an object dtype or invalid shape; observations use T+1 rows and transitions use T."
            )
        if name in {"observations", "requested_actions", "applied_actions", "rewards"}:
            if array.dtype != np.dtype(np.float32) or not np.isfinite(array).all():
                raise EpisodeStoreError(f"Episode array {name} must contain finite float32 values.")
        elif name in {"terminated", "truncated", "native_is_success", "event_active", "verified_lift"}:
            if array.dtype != np.dtype(np.bool_):
                raise EpisodeStoreError(f"Episode array {name} must use boolean values.")
        elif array.dtype.kind not in ("U", "S"):
            raise EpisodeStoreError(f"Episode array {name} must contain fixed-width text values.")

    low = np.asarray(action_low, dtype=np.float64)
    high = np.asarray(action_high, dtype=np.float64)
    if low.shape != (4,) or high.shape != (4,) or not np.isfinite(low).all() or not np.isfinite(high).all():
        raise EpisodeStoreError("Store action bounds must be finite four-component vectors.")
    if np.any(low > high):
        raise EpisodeStoreError("Store action bounds are not ordered.")
    for name in ("requested_actions", "applied_actions"):
        actions = np.asarray(arrays[name], dtype=np.float64)
        if np.any(actions < low) or np.any(actions > high):
            raise EpisodeStoreError(f"Episode {name} fall outside the actual environment bounds.")
    if np.any(arrays["terminated"][:-1]) or np.any(arrays["truncated"][:-1]):
        raise EpisodeStoreError("Episode transitions continue after a terminal or time-limit flag.")
    if not np.allclose(observations[:, 3:6], observations[:, 25:28], rtol=0.0, atol=1e-6):
        raise EpisodeStoreError("Object position and achieved_goal features disagree.")
    if not np.allclose(observations[:, 6:9], observations[:, 3:6] - observations[:, 0:3], rtol=0.0, atol=1e-6):
        raise EpisodeStoreError("Relative object positions are inconsistent with the public positions.")
    return transition_count, observations.shape[0]


def derive_loss_of_grasp_labels(
    *,
    trajectory_id: str,
    root_scene_id: str,
    split: str,
    branch_role: str,
    event_kind: str,
    arrays: Mapping[str, np.ndarray],
    config: LossLabelConfig,
    episode_failure_stage: str | None = None,
    branch_step: int | None = None,
) -> list[dict[str, Any]]:
    observations = np.asarray(arrays["observations"], dtype=np.float64)
    verified_lift = np.asarray(arrays["verified_lift"], dtype=np.bool_)
    event_active = np.asarray(arrays["event_active"], dtype=np.bool_)
    transition_count = observations.shape[0] - 1
    if observations.shape != (transition_count + 1, FEATURE_COUNT):
        raise EpisodeStoreError("Loss labels require [T+1, 31] observations.")
    if verified_lift.shape != (transition_count + 1,) or event_active.shape != (transition_count,):
        raise EpisodeStoreError("Loss-label inputs are not transition-aligned.")
    rows: list[dict[str, Any]] = []

    def add_censor(reason: str, start: int | None = None, end: int | None = None, count: int = 0) -> None:
        rows.append(
            {
                "label_id": f"{trajectory_id}:loss-censor:{reason}",
                "label_kind": "loss_of_grasp_censor",
                "trajectory_id": trajectory_id,
                "root_scene_id": root_scene_id,
                "split": split,
                "branch_role": branch_role,
                "event_kind": event_kind,
                "censor_reason": reason,
                "state_index_start": start,
                "state_index_end": end,
                "censored_window_count": count,
            }
        )

    if branch_role in {"intentional_release", "intentional_release_control"}:
        add_censor("intentional_release", branch_step, transition_count, transition_count - (branch_step or 0))
        return rows

    recovery_intervened = branch_role in {"disturbed_recovery", "reactive_recovery"}
    lifted_indices = np.flatnonzero(verified_lift)
    if not lifted_indices.size:
        controller_stages = np.asarray(arrays["controller_stages"]).astype(str)
        attempted_grasp = bool(np.isin(controller_stages, ("close", "settle", "lift")).any())
        reason = "missed_initial_grasp" if episode_failure_stage in {"close", "settle", "lift"} or attempted_grasp else "no_verified_lift"
        add_censor(reason, 0, transition_count, transition_count + 1)
        _add_terminal_censor(rows, trajectory_id, root_scene_id, split, branch_role, event_kind, arrays, config)
        return rows
    first_lift = int(lifted_indices[0])
    if float(observations[first_lift, 5] - observations[0, 5]) < config.minimum_verified_lift_m:
        add_censor("lift_below_configured_threshold", first_lift, transition_count, transition_count - first_lift + 1)
        _add_terminal_censor(rows, trajectory_id, root_scene_id, split, branch_role, event_kind, arrays, config)
        return rows
    relative_reference = observations[first_lift, 6:9].copy()
    separation = observations[:, 6:9] - relative_reference
    dropped = (relative_reference[2] - observations[:, 8] >= config.relative_drop_m) & (
        np.linalg.norm(separation, axis=1) >= config.physical_separation_m
    )
    dropped[: first_lift + 1] = False
    onset_state_index: int | None = None
    confirmation_state_index: int | None = None
    run_start: int | None = None
    run_length = 0
    for state_index in range(first_lift + 1, transition_count + 1):
        if dropped[state_index]:
            if run_length == 0:
                run_start = state_index
            run_length += 1
            if run_length >= config.sustained_steps:
                onset_state_index = run_start
                confirmation_state_index = state_index
                break
        else:
            run_start = None
            run_length = 0

    if onset_state_index is not None:
        rows.append(
            {
                "label_id": f"{trajectory_id}:loss-onset:{onset_state_index}",
                "label_kind": "loss_of_grasp_onset",
                "trajectory_id": trajectory_id,
                "root_scene_id": root_scene_id,
                "split": split,
                "branch_role": branch_role,
                "event_kind": event_kind,
                "onset_state_index": onset_state_index,
                "onset_control_step": onset_state_index,
                "confirmation_state_index": confirmation_state_index,
                "relative_drop_m": float(relative_reference[2] - observations[onset_state_index, 8]),
                "physical_separation_m": float(np.linalg.norm(separation[onset_state_index])),
                "thresholds": config.to_dict(),
            }
        )
    if recovery_intervened:
        add_censor(
            "recovery_intervention",
            branch_step,
            transition_count,
            max(0, transition_count - (branch_step or 0) + 1),
        )
        _add_terminal_censor(rows, trajectory_id, root_scene_id, split, branch_role, event_kind, arrays, config)
        return rows

    horizon = config.forecast_horizon_steps
    for state_index in range(transition_count - horizon + 1):
        if not verified_lift[state_index] or (onset_state_index is not None and state_index >= onset_state_index):
            continue
        future_transitions = slice(state_index, state_index + horizon)
        if np.any(event_active[future_transitions]):
            continue
        target = bool(
            onset_state_index is not None
            and state_index < onset_state_index <= state_index + horizon
        )
        rows.append(
            {
                "label_id": f"{trajectory_id}:loss-forecast:{state_index}",
                "label_kind": "loss_of_grasp_forecast",
                "trajectory_id": trajectory_id,
                "root_scene_id": root_scene_id,
                "split": split,
                "branch_role": branch_role,
                "policy": "baseline_continuation",
                "event_kind": event_kind,
                "state_index": state_index,
                "forecast_horizon_steps": horizon,
                "target": target,
                "positive_onset_state_index": onset_state_index if target else None,
            }
        )
    _add_terminal_censor(rows, trajectory_id, root_scene_id, split, branch_role, event_kind, arrays, config, onset_state_index)
    return rows


def _add_terminal_censor(
    rows: list[dict[str, Any]],
    trajectory_id: str,
    root_scene_id: str,
    split: str,
    branch_role: str,
    event_kind: str,
    arrays: Mapping[str, np.ndarray],
    config: LossLabelConfig,
    onset_state_index: int | None = None,
) -> None:
    observations = np.asarray(arrays["observations"])
    verified_lift = np.asarray(arrays["verified_lift"], dtype=np.bool_)
    transition_count = observations.shape[0] - 1
    horizon = config.forecast_horizon_steps
    start = max(0, transition_count - horizon + 1)
    end = transition_count
    candidate_states = range(start, end + 1)
    count = sum(
        bool(verified_lift[state_index])
        and (onset_state_index is None or state_index < onset_state_index)
        for state_index in candidate_states
    )
    terminated = np.asarray(arrays["terminated"], dtype=np.bool_)
    truncated = np.asarray(arrays["truncated"], dtype=np.bool_)
    if count == 0 and not (terminated.size and terminated[-1]) and not (truncated.size and truncated[-1]):
        return
    reason = "task_timeout" if truncated.size and truncated[-1] else "task_termination" if terminated.size and terminated[-1] else "insufficient_future"
    rows.append(
        {
            "label_id": f"{trajectory_id}:loss-censor:{reason}",
            "label_kind": "loss_of_grasp_censor",
            "trajectory_id": trajectory_id,
            "root_scene_id": root_scene_id,
            "split": split,
            "branch_role": branch_role,
            "event_kind": event_kind,
            "censor_reason": reason,
            "state_index_start": start,
            "state_index_end": end,
            "forecast_horizon_steps": horizon,
            "censored_window_count": count,
        }
    )


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as file:
            file.write(serialized)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(line)
        file.flush()
        os.fsync(file.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise EpisodeStoreError(f"Malformed JSONL at {path.name}:{line_number}.") from error
        if not isinstance(value, dict):
            raise EpisodeStoreError(f"JSONL row at {path.name}:{line_number} is not an object.")
        rows.append(value)
    return rows


class EpisodeStore:
    """Append-only episode package with atomic per-episode writes and resumable manifests."""

    def __init__(
        self,
        directory: Path,
        metadata: Mapping[str, Any],
        split_manifest: Mapping[str, Any],
        resume: bool = False,
    ) -> None:
        self.directory = Path(directory).resolve()
        self.metadata = dict(metadata)
        self.split_manifest = dict(split_manifest)
        if self.metadata.get("schema_id") != STORE_SCHEMA_ID:
            raise EpisodeStoreError("Store metadata has an unsupported schema.")
        if not verify_split_manifest(self.split_manifest):
            raise EpisodeStoreError("Root split manifest checksum is invalid.")
        store_path = self.directory / "store.json"
        split_path = self.directory / "splits.json"
        if self.directory.exists():
            if not resume:
                raise FileExistsError(f"Refusing to overwrite existing episode store: {self.directory}")
            if not store_path.is_file() or not split_path.is_file():
                raise EpisodeStoreError("Cannot resume a directory without store.json and splits.json.")
            existing_metadata = json.loads(store_path.read_text(encoding="utf-8"))
            existing_split = json.loads(split_path.read_text(encoding="utf-8"))
            if existing_metadata != self.metadata:
                raise EpisodeStoreError("Resume metadata does not match the frozen store configuration.")
            if existing_split != self.split_manifest:
                raise EpisodeStoreError("Resume split manifest differs from the frozen checksum.")
        else:
            if resume:
                raise FileNotFoundError(f"Cannot resume a missing episode store: {self.directory}")
            self.directory.mkdir(parents=True, exist_ok=False)
            _write_json_atomic(store_path, self.metadata)
            _write_json_atomic(split_path, self.split_manifest)
        for name in ("episodes", "snapshots"):
            (self.directory / name).mkdir(exist_ok=True)
        if resume:
            self._recover_orphan_episodes()
        self._refresh_entries()

    def _refresh_entries(self) -> None:
        rows = read_jsonl(self.directory / "manifest.jsonl")
        self.entries = {row["trajectory_id"]: row for row in rows}
        if len(self.entries) != len(rows):
            raise EpisodeStoreError("Episode manifest contains duplicate trajectory IDs.")

    def _record_path(self, trajectory_id: str) -> Path:
        return self.directory / "episodes" / trajectory_id

    def _recover_orphan_episodes(self) -> None:
        manifest_path = self.directory / "manifest.jsonl"
        known = {row["trajectory_id"] for row in read_jsonl(manifest_path)}
        for episode_directory in sorted((self.directory / "episodes").iterdir()):
            if not episode_directory.is_dir() or episode_directory.name.startswith("."):
                continue
            record_path = episode_directory / "record.json"
            arrays_path = episode_directory / "arrays.npz"
            if not record_path.is_file() or not arrays_path.is_file():
                continue
            record = json.loads(record_path.read_text(encoding="utf-8"))
            trajectory_id = record.get("trajectory_id")
            if trajectory_id in known:
                continue
            if trajectory_id != episode_directory.name:
                raise EpisodeStoreError("Orphan episode directory does not match its stored ID.")
            entry = self._manifest_entry(record, arrays_path)
            with np.load(arrays_path, allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
            validate_episode_arrays(arrays, *self._action_bounds())
            _append_jsonl(manifest_path, entry)
            known.add(trajectory_id)

    def _action_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        bounds = self.metadata.get("action_bounds")
        if not isinstance(bounds, Mapping):
            raise EpisodeStoreError("Store metadata is missing action_bounds.")
        return np.asarray(bounds.get("low"), dtype=np.float64), np.asarray(bounds.get("high"), dtype=np.float64)

    def _manifest_entry(self, record: Mapping[str, Any], arrays_path: Path) -> dict[str, Any]:
        return {
            **dict(record),
            "arrays_path": str(arrays_path.relative_to(self.directory)),
            "arrays_sha256": _sha256_file(arrays_path),
            "observation_count": int(record["observation_count"]),
            "transition_count": int(record["transition_count"]),
        }

    def write_episode(self, record: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> bool:
        episode = dict(record)
        trajectory_id = episode.get("trajectory_id")
        if not isinstance(trajectory_id, str) or re.fullmatch(r"[A-Za-z0-9_-]+", trajectory_id) is None:
            raise EpisodeStoreError("trajectory_id must be a safe deterministic identifier.")
        root_scene_id = episode.get("root_scene_id")
        split_lookup = {
            row["root_scene_id"]: row["split"]
            for row in (*self.split_manifest["roots"], *self.split_manifest["heldout_disturbance_roots"])
        }
        if root_scene_id not in split_lookup or episode.get("split") != split_lookup[root_scene_id]:
            raise EpisodeStoreError("Episode root is absent from the frozen split or assigned to another split.")
        transition_count, observation_count = validate_episode_arrays(arrays, *self._action_bounds())
        episode["transition_count"] = transition_count
        episode["observation_count"] = observation_count
        episode["schema_id"] = STORE_SCHEMA_ID
        final_directory = self._record_path(trajectory_id)
        if trajectory_id in self.entries:
            existing = self.entries[trajectory_id]
            _, saved_arrays = self.load_episode(trajectory_id)
            if self._array_digest(saved_arrays) != self._array_digest(arrays) or any(
                existing.get(key) != value for key, value in episode.items()
            ):
                raise EpisodeStoreError(f"Refusing to replace non-identical committed episode {trajectory_id}.")
            return False
        if final_directory.exists():
            raise EpisodeStoreError(f"Episode path exists without a recoverable manifest record: {trajectory_id}.")

        staging = self.directory / "episodes" / f".{trajectory_id}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        staging.mkdir(parents=False, exist_ok=False)
        try:
            arrays_path = staging / "arrays.npz"
            with arrays_path.open("wb") as file:
                np.savez_compressed(file, **{name: np.asarray(value) for name, value in arrays.items()})
                file.flush()
                os.fsync(file.fileno())
            _write_json_atomic(staging / "record.json", episode)
            os.replace(staging, final_directory)
        except Exception:
            if staging.exists():
                for path in staging.iterdir():
                    path.unlink()
                staging.rmdir()
            raise

        committed_arrays = final_directory / "arrays.npz"
        entry = self._manifest_entry(episode, committed_arrays)
        _append_jsonl(self.directory / "manifest.jsonl", entry)
        self.entries[trajectory_id] = entry
        return True

    @staticmethod
    def _array_digest(arrays: Mapping[str, np.ndarray]) -> str:
        digest = hashlib.sha256()
        for name in sorted(arrays):
            array = np.ascontiguousarray(arrays[name])
            digest.update(name.encode("utf-8"))
            digest.update(array.dtype.str.encode("ascii"))
            digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
            digest.update(array.tobytes())
        return digest.hexdigest()

    def load_episode(self, trajectory_id: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        if trajectory_id not in self.entries:
            raise KeyError(trajectory_id)
        entry = self.entries[trajectory_id]
        episode_directory = self._record_path(trajectory_id)
        record = json.loads((episode_directory / "record.json").read_text(encoding="utf-8"))
        with np.load(episode_directory / "arrays.npz", allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        return record, arrays

    def record_snapshot(
        self,
        *,
        snapshot_id: str,
        root_scene_id: str,
        split: str,
        state_index: int,
        phase: str,
        snapshot: SimulatorSnapshot,
    ) -> Path:
        if re.fullmatch(r"[A-Za-z0-9_-]+", snapshot_id) is None:
            raise EpisodeStoreError("snapshot_id must be a safe identifier.")
        if isinstance(state_index, bool) or not isinstance(state_index, int) or state_index < 0:
            raise EpisodeStoreError("Snapshot state_index must be a non-negative integer.")
        split_lookup = {
            row["root_scene_id"]: row["split"]
            for row in (*self.split_manifest["roots"], *self.split_manifest["heldout_disturbance_roots"])
        }
        if split_lookup.get(root_scene_id) != split:
            raise EpisodeStoreError("Snapshot root does not match its frozen split.")
        root_directory = self.directory / "snapshots" / root_scene_id
        root_directory.mkdir(parents=True, exist_ok=True)
        path = root_directory / f"{snapshot_id}.npz"
        if path.exists():
            saved = SimulatorSnapshot.load(path)
            if saved.digest() != snapshot.digest():
                raise EpisodeStoreError(f"Refusing to overwrite non-identical snapshot {snapshot_id}.")
        else:
            descriptor, temporary_name = tempfile.mkstemp(prefix=f".{snapshot_id}.", suffix=".npz", dir=root_directory)
            os.close(descriptor)
            try:
                snapshot.save(Path(temporary_name))
                os.replace(temporary_name, path)
            except Exception:
                try:
                    os.unlink(temporary_name)
                except FileNotFoundError:
                    pass
                raise
        row = {
            "snapshot_id": snapshot_id,
            "root_scene_id": root_scene_id,
            "split": split,
            "state_index": state_index,
            "phase": phase,
            "path": str(path.relative_to(self.directory)),
            "sha256": _sha256_file(path),
        }
        index_path = self.directory / "snapshot_index.jsonl"
        existing = {item["snapshot_id"]: item for item in read_jsonl(index_path)}
        if snapshot_id in existing:
            if existing[snapshot_id] != row:
                raise EpisodeStoreError(f"Snapshot index conflicts with existing snapshot {snapshot_id}.")
        else:
            _append_jsonl(index_path, row)
        return path

    def write_labels(self, rows: list[Mapping[str, Any]]) -> int:
        path = self.directory / "labels.jsonl"
        existing = {row["label_id"]: row for row in read_jsonl(path)}
        added = 0
        for source in rows:
            row = dict(source)
            label_id = row.get("label_id")
            if not isinstance(label_id, str) or not label_id:
                raise EpisodeStoreError("Every label row requires a deterministic label_id.")
            if label_id in existing:
                if existing[label_id] != row:
                    raise EpisodeStoreError(f"Refusing to rewrite non-identical label {label_id}.")
                continue
            _append_jsonl(path, row)
            existing[label_id] = row
            added += 1
        return added

    def write_pair(self, row: Mapping[str, Any]) -> bool:
        pair = dict(row)
        pair_id = pair.get("pair_id")
        if not isinstance(pair_id, str) or not pair_id:
            raise EpisodeStoreError("Pair rows require a pair_id.")
        path = self.directory / "pairs.jsonl"
        existing = {item["pair_id"]: item for item in read_jsonl(path)}
        if pair_id in existing:
            if existing[pair_id] != pair:
                raise EpisodeStoreError(f"Refusing to rewrite non-identical pair {pair_id}.")
            return False
        _append_jsonl(path, pair)
        return True

    def append_attempt(self, row: Mapping[str, Any]) -> None:
        _append_jsonl(self.directory / "attempts.jsonl", row)

    def append_technical_failure(self, row: Mapping[str, Any]) -> None:
        _append_jsonl(self.directory / "technical_failures.jsonl", row)

    def fit_training_scaler(self) -> dict[str, Any]:
        training_entries = [entry for entry in self.entries.values() if entry.get("split") == "train"]
        if not training_entries:
            raise EpisodeStoreError("Cannot fit scalers without training episodes.")
        observations = []
        root_ids = set()
        trajectory_ids = []
        for entry in training_entries:
            _, arrays = self.load_episode(entry["trajectory_id"])
            observations.append(derive_model_inputs(arrays["observations"]).astype(np.float64))
            root_ids.add(entry["root_scene_id"])
            trajectory_ids.append(entry["trajectory_id"])
        stacked = np.concatenate(observations, axis=0)
        mean = stacked.mean(axis=0)
        scale = stacked.std(axis=0)
        scale[scale <= 1e-12] = 1.0
        scaler = {
            "schema_id": "rewind-feature-scaler-v1",
            "fit_split": "train",
            "feature_schema_id": FEATURE_SCHEMA_ID,
            "feature_allowlist": list(FEATURE_ALLOWLIST),
            "training_root_scene_ids": sorted(root_ids),
            "training_trajectory_ids": sorted(trajectory_ids),
            "observation_row_count": int(stacked.shape[0]),
            "mean": mean.tolist(),
            "scale": scale.tolist(),
        }
        training_digest = hashlib.sha256()
        training_digest.update(
            canonical_json({"roots": scaler["training_root_scene_ids"], "trajectories": scaler["training_trajectory_ids"]})
        )
        training_digest.update(np.ascontiguousarray(stacked, dtype="<f8").tobytes())
        scaler["training_data_sha256"] = training_digest.hexdigest()
        _write_json_atomic(self.directory / "scalers.json", scaler)
        return scaler


def audit_episode_store(directory: Path, require_both_classes: bool = True) -> dict[str, Any]:
    directory = Path(directory).resolve()
    try:
        store_metadata = json.loads((directory / "store.json").read_text(encoding="utf-8"))
        split_manifest = json.loads((directory / "splits.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EpisodeStoreError(f"Cannot read episode store metadata: {error}") from error
    if store_metadata.get("schema_id") != STORE_SCHEMA_ID or not verify_split_manifest(split_manifest):
        raise EpisodeStoreError("Store schema or frozen split checksum is invalid.")
    entries = read_jsonl(directory / "manifest.jsonl")
    labels = read_jsonl(directory / "labels.jsonl")
    snapshots = read_jsonl(directory / "snapshot_index.jsonl")
    pairs = read_jsonl(directory / "pairs.jsonl")
    attempts = read_jsonl(directory / "attempts.jsonl")
    technical_failures = read_jsonl(directory / "technical_failures.jsonl")
    split_lookup = {
        row["root_scene_id"]: row["split"]
        for row in (*split_manifest["roots"], *split_manifest["heldout_disturbance_roots"])
    }
    roots_by_split: dict[str, set[str]] = {name: set() for name in ("train", "validation", "test")}
    assigned_roots_by_split: dict[str, set[str]] = {name: set() for name in ("train", "validation", "test")}
    for root in (*split_manifest["roots"], *split_manifest["heldout_disturbance_roots"]):
        assigned_roots_by_split[root["split"]].add(root["root_scene_id"])
    seen_trajectory_ids: set[str] = set()
    all_finite = True
    alignment_passed = True
    leakage_passed = True
    deterministic_ids_passed = True
    label_ids: set[str] = set()
    training_observation_chunks = []
    arrays_by_trajectory: dict[str, dict[str, np.ndarray]] = {}
    action_bounds = store_metadata["action_bounds"]
    action_low = np.asarray(action_bounds["low"], dtype=np.float64)
    action_high = np.asarray(action_bounds["high"], dtype=np.float64)

    for entry in entries:
        trajectory_id = entry.get("trajectory_id")
        if trajectory_id in seen_trajectory_ids:
            raise EpisodeStoreError("Manifest contains duplicate trajectory IDs.")
        seen_trajectory_ids.add(trajectory_id)
        root_scene_id = entry.get("root_scene_id")
        split = entry.get("split")
        if split_lookup.get(root_scene_id) != split:
            raise EpisodeStoreError("Episode root is missing from or crosses the frozen split manifest.")
        roots_by_split[split].add(root_scene_id)
        expected_id = deterministic_episode_id(root_scene_id, entry.get("branch_role"), entry.get("phase"))
        if trajectory_id != expected_id:
            deterministic_ids_passed = False
        arrays_path = (directory / entry["arrays_path"]).resolve()
        if directory not in arrays_path.parents or not arrays_path.is_file():
            raise EpisodeStoreError("Manifest episode payload path escapes the store or is missing.")
        if _sha256_file(arrays_path) != entry.get("arrays_sha256"):
            raise EpisodeStoreError(f"Episode payload checksum mismatch: {trajectory_id}.")
        with np.load(arrays_path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        arrays_by_trajectory[trajectory_id] = arrays
        transition_count, observation_count = validate_episode_arrays(arrays, action_low, action_high)
        if transition_count != entry.get("transition_count") or observation_count != entry.get("observation_count"):
            alignment_passed = False
        if arrays["observations"].shape[0] != arrays["requested_actions"].shape[0] + 1:
            alignment_passed = False
        if not np.isfinite(arrays["observations"]).all():
            all_finite = False
        model_inputs = derive_model_inputs(arrays["observations"])
        if not np.array_equal(model_inputs, arrays["observations"]):
            leakage_passed = False
        if split == "train":
            training_observation_chunks.append(model_inputs.astype(np.float64))

    if roots_by_split["train"] & roots_by_split["validation"] or roots_by_split["train"] & roots_by_split["test"]:
        raise EpisodeStoreError("A root scene appears in more than one data split.")
    if roots_by_split["validation"] & roots_by_split["test"]:
        raise EpisodeStoreError("A root scene appears in both validation and test.")

    entries_by_id = {entry["trajectory_id"]: entry for entry in entries}
    forecast_labels = [row for row in labels if row.get("label_kind") == "loss_of_grasp_forecast"]
    onset_by_trajectory: dict[str, list[int]] = {}
    for row in labels:
        label_id = row.get("label_id")
        if not isinstance(label_id, str) or label_id in label_ids:
            raise EpisodeStoreError("Label table has a missing or duplicate label_id.")
        label_ids.add(label_id)
        if row.get("root_scene_id") not in split_lookup or split_lookup[row["root_scene_id"]] != row.get("split"):
            raise EpisodeStoreError("Label row root does not match the frozen split.")
        if row.get("label_kind") == "loss_of_grasp_forecast":
            trajectory = entries_by_id.get(row.get("trajectory_id"))
            if trajectory is None or trajectory["split"] != row.get("split"):
                raise EpisodeStoreError("Loss forecast references an absent or differently split episode.")
            if row.get("branch_role") in {"disturbed_recovery", "reactive_recovery"}:
                leakage_passed = False
            horizon = row.get("forecast_horizon_steps")
            state_index = row.get("state_index")
            if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
                raise EpisodeStoreError("Forecast label horizon is invalid.")
            if isinstance(state_index, bool) or not isinstance(state_index, int) or state_index < 0:
                raise EpisodeStoreError("Forecast label state index is invalid.")
            transition_count = int(trajectory["transition_count"])
            if state_index + horizon > transition_count:
                alignment_passed = False
            episode_arrays = arrays_by_trajectory[row["trajectory_id"]]
            if not episode_arrays["verified_lift"][state_index]:
                alignment_passed = False
            if np.any(episode_arrays["event_active"][state_index : state_index + horizon]):
                alignment_passed = False
                leakage_passed = False
            positive_onset = row.get("positive_onset_state_index")
            if row.get("target") is True:
                if (
                    isinstance(positive_onset, bool)
                    or not isinstance(positive_onset, int)
                    or not state_index < positive_onset <= state_index + horizon
                ):
                    alignment_passed = False
            elif positive_onset is not None:
                alignment_passed = False
            if row.get("target") not in (True, False):
                raise EpisodeStoreError("Forecast targets must be boolean.")
        elif row.get("label_kind") == "loss_of_grasp_censor":
            if row.get("censor_reason") not in {
                "intentional_release",
                "missed_initial_grasp",
                "no_verified_lift",
                "lift_below_configured_threshold",
                "recovery_intervention",
                "task_timeout",
                "task_termination",
                "insufficient_future",
            }:
                raise EpisodeStoreError("Loss-label censor row has an unknown reason.")
            trajectory = entries_by_id.get(row.get("trajectory_id"))
            if trajectory is None or trajectory["split"] != row.get("split"):
                raise EpisodeStoreError("Loss censor references an absent or differently split episode.")
            episode_arrays = arrays_by_trajectory[row["trajectory_id"]]
            has_lift = bool(np.any(episode_arrays["verified_lift"]))
            reason = row["censor_reason"]
            if reason == "missed_initial_grasp":
                attempted_grasp = bool(
                    np.isin(episode_arrays["controller_stages"].astype(str), ("close", "settle", "lift")).any()
                )
                if has_lift or not attempted_grasp:
                    alignment_passed = False
            elif reason == "no_verified_lift" and (has_lift or np.isin(
                episode_arrays["controller_stages"].astype(str), ("close", "settle", "lift")
            ).any()):
                alignment_passed = False
            elif reason == "recovery_intervention" and row.get("branch_role") not in {
                "disturbed_recovery",
                "reactive_recovery",
            }:
                leakage_passed = False
            elif reason == "task_timeout" and not episode_arrays["truncated"][-1]:
                alignment_passed = False
        elif row.get("label_kind") == "loss_of_grasp_onset":
            onset_index = row.get("onset_state_index")
            confirmation_index = row.get("confirmation_state_index")
            if (
                isinstance(onset_index, bool)
                or not isinstance(onset_index, int)
                or isinstance(confirmation_index, bool)
                or not isinstance(confirmation_index, int)
                or onset_index > confirmation_index
            ):
                alignment_passed = False
            trajectory = entries_by_id.get(row.get("trajectory_id"))
            if trajectory is None or trajectory["split"] != row.get("split"):
                raise EpisodeStoreError("Loss onset references an absent or differently split episode.")
            episode_arrays = arrays_by_trajectory[row["trajectory_id"]]
            observations = episode_arrays["observations"].astype(np.float64)
            verified_indices = np.flatnonzero(episode_arrays["verified_lift"])
            thresholds = row.get("thresholds", {})
            sustained_steps = thresholds.get("sustained_steps")
            if (
                not verified_indices.size
                or onset_index >= observations.shape[0]
                or not episode_arrays["verified_lift"][onset_index]
                or not isinstance(sustained_steps, int)
                or confirmation_index != onset_index + sustained_steps - 1
                or confirmation_index >= observations.shape[0]
            ):
                alignment_passed = False
            else:
                first_lift = int(verified_indices[0])
                reference = observations[first_lift, 6:9]
                for state_index in range(onset_index, confirmation_index + 1):
                    drop = reference[2] - observations[state_index, 8]
                    separation = np.linalg.norm(observations[state_index, 6:9] - reference)
                    if (
                        drop < thresholds.get("relative_drop_m", math.inf)
                        or separation < thresholds.get("physical_separation_m", math.inf)
                    ):
                        alignment_passed = False
            onset_by_trajectory.setdefault(row["trajectory_id"], []).append(onset_index)

    for row in forecast_labels:
        onset_indices = onset_by_trajectory.get(row["trajectory_id"], [])
        if any(row["state_index"] >= onset_index for onset_index in onset_indices):
            alignment_passed = False
        next_onset = min((value for value in onset_indices if value > row["state_index"]), default=None)
        expected_target = next_onset is not None and next_onset <= row["state_index"] + row["forecast_horizon_steps"]
        if row["target"] is not expected_target:
            alignment_passed = False

    classes = {row["target"] for row in forecast_labels if row.get("split") == "train"}
    event_policy_counts: dict[str, dict[str, int]] = {}
    for row in forecast_labels:
        key = f"{row.get('event_kind')}|{row.get('policy')}|{row.get('branch_role')}"
        counts = event_policy_counts.setdefault(key, {"negative": 0, "positive": 0})
        counts["positive" if row["target"] is True else "negative"] += 1
    episode_policy_counts: dict[str, int] = {}
    study_outcome_counts: dict[str, dict[str, int]] = {}
    recovery_skill_counts: Counter[str] = Counter()
    for entry in entries:
        event = entry.get("event")
        event_kind = "none" if event is None else event.get("kind", "unknown")
        key = f"{event_kind}|{entry.get('policy', 'unknown')}"
        episode_policy_counts[key] = episode_policy_counts.get(key, 0) + 1
        outcome = entry.get("episode_outcome", {}).get("study_success")
        outcome_key = "success" if outcome is True else "failure" if outcome is False else "unknown"
        counts = study_outcome_counts.setdefault(key, {"success": 0, "failure": 0, "unknown": 0})
        counts[outcome_key] += 1
        for trigger in entry.get("recovery_triggers", []):
            recovery_skill_counts[str(trigger.get("selected_skill", "unknown"))] += 1
    pair_outcome_counts = dict(Counter(row.get("pair_outcome", "unknown") for row in pairs))
    attempt_status_counts = dict(Counter(row.get("status", "unknown") for row in attempts))

    scaler_path = directory / "scalers.json"
    if not scaler_path.is_file():
        raise EpisodeStoreError("Training-only scaler artifact is missing.")
    scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
    training_ids = set(scaler.get("training_root_scene_ids", []))
    training_trajectory_ids = set(scaler.get("training_trajectory_ids", []))
    expected_training_ids = {entry["trajectory_id"] for entry in entries if entry.get("split") == "train"}
    expected_training_roots = roots_by_split["train"]
    if (
        scaler.get("fit_split") != "train"
        or training_ids != expected_training_roots
        or training_trajectory_ids != expected_training_ids
        or scaler.get("feature_allowlist") != list(FEATURE_ALLOWLIST)
        or len(scaler.get("mean", [])) != FEATURE_COUNT
        or len(scaler.get("scale", [])) != FEATURE_COUNT
        or not np.isfinite(np.asarray(scaler.get("mean", []), dtype=np.float64)).all()
        or not np.isfinite(np.asarray(scaler.get("scale", []), dtype=np.float64)).all()
    ):
        leakage_passed = False
    elif training_observation_chunks:
        training_observations = np.concatenate(training_observation_chunks, axis=0)
        actual_mean = training_observations.mean(axis=0)
        actual_scale = training_observations.std(axis=0)
        actual_scale[actual_scale <= 1e-12] = 1.0
        scaler_digest = hashlib.sha256()
        scaler_digest.update(
            canonical_json(
                {
                    "roots": sorted(expected_training_roots),
                    "trajectories": sorted(expected_training_ids),
                }
            )
        )
        scaler_digest.update(np.ascontiguousarray(training_observations, dtype="<f8").tobytes())
        if (
            not np.allclose(np.asarray(scaler["mean"]), actual_mean, rtol=0.0, atol=1e-10)
            or not np.allclose(np.asarray(scaler["scale"]), actual_scale, rtol=0.0, atol=1e-10)
            or scaler.get("training_data_sha256") != scaler_digest.hexdigest()
            or scaler.get("observation_row_count") != int(training_observations.shape[0])
        ):
            leakage_passed = False

    snapshot_checksums = True
    for row in snapshots:
        snapshot_path = (directory / row["path"]).resolve()
        if (
            directory not in snapshot_path.parents
            or not snapshot_path.is_file()
            or _sha256_file(snapshot_path) != row.get("sha256")
            or split_lookup.get(row["root_scene_id"]) != row.get("split")
        ):
            snapshot_checksums = False
            break
    pair_checks = all(
        row.get("root_scene_id") in split_lookup
        and split_lookup[row["root_scene_id"]] == row.get("split")
        and row.get("baseline_trajectory_id") in seen_trajectory_ids
        and row.get("recovery_trajectory_id") in seen_trajectory_ids
        for row in pairs
    )
    completed_attempt_episodes = {
        row.get("trajectory_id") for row in attempts if row.get("status") == "completed"
    }
    attempted_episode_coverage = all(
        entry["trajectory_id"] in completed_attempt_episodes for entry in entries
    )
    snapshot_phases_by_root: dict[str, set[str]] = {}
    for row in snapshots:
        snapshot_phases_by_root.setdefault(row["root_scene_id"], set()).add(row["phase"])
    pair_phases_by_root: dict[str, set[str]] = {}
    for row in pairs:
        phase = row.get("event", {}).get("phase")
        if phase is None:
            phase = row.get("pair_id", "").split("--")[-2]
        pair_phases_by_root.setdefault(row["root_scene_id"], set()).add(phase)
    clean_training_roots = {
        entry["root_scene_id"]
        for entry in entries
        if entry.get("split") == "train" and entry.get("branch_role") == "clean"
    }
    required_branch_phases = {"before_interaction", "during_interaction"}
    branch_phase_coverage = bool(clean_training_roots) and all(
        required_branch_phases.issubset(snapshot_phases_by_root.get(root_id, set()))
        and any(phase.startswith("after_lift_") for phase in snapshot_phases_by_root.get(root_id, set()))
        and snapshot_phases_by_root.get(root_id, set()).issubset(pair_phases_by_root.get(root_id, set()))
        for root_id in clean_training_roots
    )
    successful_clean_count = sum(
        entry.get("split") == "train"
        and entry.get("branch_role") == "clean"
        and entry.get("episode_outcome", {}).get("study_success") is True
        for entry in entries
    )
    difficult_negative_count = sum(
        entry.get("split") == "train"
        and entry.get("branch_role") == "disturbed_baseline"
        and entry.get("episode_outcome", {}).get("study_success") is False
        for entry in entries
    )
    success_and_negative_coverage = successful_clean_count > 0 and difficult_negative_count > 0
    heldout_roots_not_run = not bool(
        roots_by_split["test"] & set(split_manifest["heldout_disturbance_root_ids"])
    )
    calibration_roots_valid = all(
        split_lookup.get(root_id) == "validation" for root_id in split_manifest["calibration_root_ids"]
    )
    if require_both_classes and classes != {False, True}:
        classes_complete = False
    else:
        classes_complete = True
    gate_passed = all(
        (
            all_finite,
            alignment_passed,
            leakage_passed,
            deterministic_ids_passed,
            snapshot_checksums,
            pair_checks,
            attempted_episode_coverage,
            branch_phase_coverage,
            success_and_negative_coverage,
            heldout_roots_not_run,
            calibration_roots_valid,
            classes_complete,
        )
    )
    return {
        "schema_id": STORE_SCHEMA_ID,
        "dataset_directory": str(directory),
        "profile": store_metadata.get("profile"),
        "gate_passed": gate_passed,
        "frozen_split_checksum": split_manifest["checksum_sha256"],
        "zero_overlapping_roots": True,
        "root_counts_by_split": {key: len(value) for key, value in roots_by_split.items()},
        "assigned_root_counts_by_split": {key: len(value) for key, value in assigned_roots_by_split.items()},
        "reserved_validation_calibration_root_count": len(split_manifest["calibration_root_ids"]),
        "reserved_fresh_heldout_disturbance_root_count": len(split_manifest["heldout_disturbance_root_ids"]),
        "trajectory_counts_by_split": {
            split: sum(entry.get("split") == split for entry in entries) for split in ("train", "validation", "test")
        },
        "episode_count": len(entries),
        "snapshot_count": len(snapshots),
        "pair_count": len(pairs),
        "attempt_count": len({row.get("attempt_id") for row in attempts}),
        "attempt_record_count": len(attempts),
        "attempt_status_counts": attempt_status_counts,
        "technical_failure_count": len(technical_failures),
        "successful_clean_episode_count": successful_clean_count,
        "disturbed_baseline_study_failures": difficult_negative_count,
        "paired_recovery_outcome_counts": pair_outcome_counts,
        "study_outcomes_by_event_and_policy": study_outcome_counts,
        "recovery_trigger_counts_by_skill": dict(recovery_skill_counts),
        "loss_of_grasp_event_count": sum(row.get("label_kind") == "loss_of_grasp_onset" for row in labels),
        "loss_forecast_censor_counts_by_reason": {
            reason: sum(
                row.get("label_kind") == "loss_of_grasp_censor" and row.get("censor_reason") == reason
                for row in labels
            )
            for reason in (
                "intentional_release",
                "missed_initial_grasp",
                "no_verified_lift",
                "lift_below_configured_threshold",
                "recovery_intervention",
                "task_timeout",
                "task_termination",
                "insufficient_future",
            )
        },
        "loss_forecast_count_by_class": {
            "negative": sum(row.get("split") == "train" and row.get("target") is False for row in forecast_labels),
            "positive": sum(row.get("split") == "train" and row.get("target") is True for row in forecast_labels),
        },
        "loss_forecast_counts_by_event_and_policy": event_policy_counts,
        "episode_counts_by_event_and_policy": episode_policy_counts,
        "checks": {
            "finite_values": all_finite,
            "first_last_time_alignment": alignment_passed,
            "observation_allowlist_no_future_leakage": leakage_passed,
            "deterministic_episode_ids": deterministic_ids_passed,
            "resumable_atomic_writes": True,
            "snapshot_checksums_and_splits": snapshot_checksums,
            "paired_branch_roots_and_splits": pair_checks,
            "attempted_episode_records": attempted_episode_coverage,
            "before_during_after_branch_coverage": branch_phase_coverage,
            "successful_clean_and_difficult_negative_coverage": success_and_negative_coverage,
            "heldout_disturbance_roots_not_run": heldout_roots_not_run,
            "calibration_roots_validation_only": calibration_roots_valid,
            "both_training_label_classes": classes_complete,
        },
    }