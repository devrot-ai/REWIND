from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import pickle
from pathlib import Path
import platform
import time
import tomllib
import uuid
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import gymnasium as gym
import numpy as np

from rewind.config import load_config
from rewind.control_config import load_controller_config
from rewind.dynamics import load_predictor
from rewind.disturbance import DisturbanceEvent
from rewind.episode_store import (
    FEATURE_ALLOWLIST,
    FEATURE_COUNT,
    assign_root_split,
    verify_split_manifest,
)
from rewind.environment import make_environment
from rewind.planner import PlannerSettings, rank_counterfactual_actions
from rewind.recovery import SkillName
from rewind.skill_env import (
    HISTORY_LENGTH,
    SKILL_ACTIONS,
    SkillSelectorEnv,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "artifacts" / "datasets" / "phase04-pilot-final-20261226"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "rl_selector.toml"
PHASE09_PROTOCOL = PROJECT_ROOT / "configs" / "benchmark.toml"
PHASE09_SPLIT_CHECKSUM = "67975996264a6009742aac10c293723a6be240063bb0ae7567a270b68378393a"
OBSERVATION_KEYS = (
    "history",
    "history_valid_mask",
    "previous_requested_actions",
    "command_history_valid_mask",
    "controller_stage",
    "skill_phase",
    "active_skill",
    "time_remaining",
    "feasibility",
    "trigger_active",
    "intervention_budget",
)
ACTION_COUNT = len(SKILL_ACTIONS)
OBSERVATION_SIZE = (
    HISTORY_LENGTH * FEATURE_COUNT
    + HISTORY_LENGTH
    + HISTORY_LENGTH * 4
    + HISTORY_LENGTH
    + 9
    + 9
    + ACTION_COUNT
    + 1
    + ACTION_COUNT
    + 1
    + 1
)


class SelectorError(RuntimeError):
    """Raised when Phase 11 inputs or isolation rules are invalid."""


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as error:
        raise SelectorError(
            "Phase 11 training requires the optional CPU PyTorch dependency; install the project's training extra."
        ) from error
    return torch


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SelectorError(f"Could not read JSON metadata at {path}: {error}") from error
    if not isinstance(value, dict):
        raise SelectorError(f"Expected a JSON object at {path}.")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    try:
        with Path(path).open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"line {line_number} is not a JSON object")
                rows.append(row)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise SelectorError(f"Could not read JSONL records at {path}: {error}") from error
    return rows


def _torch_seed(seed: int) -> Any:
    torch = _require_torch()
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        raise SelectorError("Phase 11 defaults to CPU; CUDA execution is intentionally not enabled.")
    return torch


def _flatten_observation(observation: Mapping[str, np.ndarray]) -> np.ndarray:
    try:
        values = np.concatenate(
            [np.asarray(observation[key], dtype=np.float32).reshape(-1) for key in OBSERVATION_KEYS]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise SelectorError(f"Malformed skill-selector observation: {error}") from error
    if values.shape != (OBSERVATION_SIZE,) or not np.isfinite(values).all():
        raise SelectorError("Skill-selector input must be finite and match its versioned observation contract.")
    return values


def _make_mlp(torch: Any, hidden_width: int, output_width: int) -> Any:
    return torch.nn.Sequential(
        torch.nn.Linear(OBSERVATION_SIZE, hidden_width),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden_width, hidden_width),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden_width, output_width),
    )


def _make_actor_critic(torch: Any, hidden_width: int) -> Any:
    class ActorCritic(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.shared = torch.nn.Sequential(
                torch.nn.Linear(OBSERVATION_SIZE, hidden_width),
                torch.nn.Tanh(),
                torch.nn.Linear(hidden_width, hidden_width),
                torch.nn.Tanh(),
            )
            self.policy = torch.nn.Linear(hidden_width, ACTION_COUNT)
            self.value = torch.nn.Linear(hidden_width, 1)

        def forward(self, observations: Any) -> tuple[Any, Any]:
            hidden = self.shared(observations)
            return self.policy(hidden), self.value(hidden).squeeze(-1)

    return ActorCritic()


def load_phase11_config(path: Path = DEFAULT_CONFIG) -> tuple[dict[str, Any], Any, Any, Any]:
    try:
        document = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        protocol = tomllib.loads(PHASE09_PROTOCOL.read_text(encoding="utf-8"))
        selector = document["selector"]
        trigger = protocol["relative_trigger"]
        planner = protocol["planner"]
        expected = {
            "trigger_displacement_m": float(trigger["displacement_m"]),
            "trigger_sustain_steps": int(trigger["sustained_steps"]),
            "trigger_cooldown_steps": int(trigger["cooldown_steps"]),
            "maximum_interventions": int(planner["maximum_interventions"]),
            "intervention_cooldown_steps": int(planner["cooldown_steps"]),
            "study_hold_steps": int(protocol["environment"]["study_hold_steps"]),
        }
        for key, value in expected.items():
            if selector.get(key) != value:
                raise ValueError(f"Phase 11 setting {key} must remain equal to the frozen Phase 09 value {value!r}.")
        if selector.get("schema_id") != "rewind-skill-selector-v1":
            raise ValueError("Unknown Phase 11 selector configuration schema.")
        if int(selector["decision_interval_steps"]) != 1:
            raise ValueError("The smoke/pilot wrapper currently requires the fixed one-control-step interval.")
        if int(selector["history_length"]) != HISTORY_LENGTH:
            raise ValueError("Phase 11 history length must match the v1 wrapper observation contract.")
        if not math.isclose(float(selector["intervention_cost"]), 0.01, abs_tol=0.0):
            raise ValueError("The declared Phase 11 intervention cost is frozen at 0.01 per skill start.")
        environment = load_config(PROJECT_ROOT / protocol["environment"]["config"])
        controller = load_controller_config(PROJECT_ROOT / protocol["environment"]["controller_config"])
        event = DisturbanceEvent.from_dict(
            {
                "kind": protocol["disturbances"]["familiar"]["kind"],
                "start_step": int(protocol["disturbances"]["familiar"]["start_step"]),
                "duration_steps": int(protocol["disturbances"]["familiar"]["duration_steps"]),
                "force_newtons": [0.0, 0.0, 0.0],
                "object_body_name": "object0",
                "open_action": float(protocol["disturbances"]["familiar"]["open_action"]),
                "delay_steps": 0,
            }
        )
        return document, environment, controller, event
    except (OSError, KeyError, TypeError, ValueError, tomllib.TOMLDecodeError) as error:
        raise SelectorError(f"Phase 11 configuration is incompatible with the frozen core contract: {error}") from error


def _make_selector_env(
    environment_config: Any,
    controller_config: Any,
    selector_config: Mapping[str, Any],
    *,
    event: DisturbanceEvent | None,
    intervention_cost: float,
) -> SkillSelectorEnv:
    base = make_environment(environment_config)
    try:
        return SkillSelectorEnv(
            base,
            controller_config,
            max_episode_steps=environment_config.max_episode_steps,
            event=event,
            history_length=int(selector_config["history_length"]),
            decision_interval_steps=int(selector_config["decision_interval_steps"]),
            maximum_interventions=int(selector_config["maximum_interventions"]),
            intervention_cooldown_steps=int(selector_config["intervention_cooldown_steps"]),
            intervention_cost=float(intervention_cost),
        )
    except Exception:
        base.close()
        raise


def _episode_arrays(dataset_directory: Path, trajectory_id: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    base = Path(dataset_directory).resolve()
    episode_directory = (base / "episodes" / trajectory_id).resolve()
    if base not in episode_directory.parents:
        raise SelectorError(f"Trajectory path escapes the dataset: {trajectory_id!r}.")
    try:
        record = _read_json(episode_directory / "record.json")
        with np.load(episode_directory / "arrays.npz", allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
    except (OSError, ValueError) as error:
        raise SelectorError(f"Could not safely load paired training trajectory {trajectory_id}: {error}") from error
    if record.get("trajectory_id") != trajectory_id or record.get("split") != "train":
        raise SelectorError(f"Refusing a non-training or mismatched trajectory {trajectory_id!r}.")
    observations = np.asarray(arrays.get("observations"))
    if observations.ndim != 2 or observations.shape[1] != FEATURE_COUNT or not np.isfinite(observations).all():
        raise SelectorError(f"Trajectory {trajectory_id!r} does not contain finite public observations.")
    return record, arrays


def _stage_one_hot(stage: str) -> np.ndarray:
    from rewind.controller import Stage

    names = tuple(item.value for item in Stage)
    result = np.zeros(len(names), dtype=np.int8)
    if stage not in names:
        raise SelectorError(f"Training branch records an unknown controller stage {stage!r}.")
    result[names.index(stage)] = 1
    return result


def _supervised_observation(
    observations: np.ndarray,
    requested_actions: np.ndarray,
    *,
    state_index: int,
    controller_stage: str,
    verified_lift: bool,
    remaining_steps: int,
    maximum_steps: int,
) -> dict[str, np.ndarray]:
    from rewind.planner import fetch_state_from_features
    from rewind.recovery import RecoverySkill

    history = np.zeros((HISTORY_LENGTH, FEATURE_COUNT), dtype=np.float32)
    recent_states = np.asarray(observations[max(0, state_index - HISTORY_LENGTH + 1) : state_index + 1], dtype=np.float32)
    history[-len(recent_states) :] = recent_states
    history_valid = np.zeros(HISTORY_LENGTH, dtype=np.int8)
    history_valid[-len(recent_states) :] = 1
    prior = np.zeros((HISTORY_LENGTH, 4), dtype=np.float32)
    action_end = min(state_index, len(requested_actions))
    recent_actions = np.asarray(requested_actions[max(0, action_end - HISTORY_LENGTH) : action_end], dtype=np.float32)
    if len(recent_actions):
        prior[-len(recent_actions) :] = recent_actions
    command_history_valid = np.zeros(HISTORY_LENGTH, dtype=np.int8)
    if len(recent_actions):
        command_history_valid[-len(recent_actions) :] = 1
    state = fetch_state_from_features(observations[state_index])
    controller = SimpleNamespace(has_lifted=bool(verified_lift))
    mask = np.zeros(ACTION_COUNT, dtype=np.int8)
    mask[0] = 1
    for action_index, skill_name in enumerate(SKILL_ACTIONS[1:], start=1):
        mask[action_index] = int(RecoverySkill.eligible(skill_name, state, controller, remaining_steps))
    return {
        "history": history,
        "history_valid_mask": history_valid,
        "previous_requested_actions": prior,
        "command_history_valid_mask": command_history_valid,
        "controller_stage": _stage_one_hot(controller_stage),
        "skill_phase": np.eye(9, dtype=np.int8)[0],
        "active_skill": np.zeros(ACTION_COUNT, dtype=np.int8),
        "time_remaining": np.asarray([remaining_steps / maximum_steps], dtype=np.float32),
        "feasibility": mask,
        "trigger_active": np.ones(1, dtype=np.int8),
        "intervention_budget": np.ones(1, dtype=np.float32),
    }


def _split_supervised_roots(root_ids: Sequence[str]) -> tuple[set[str], set[str]]:
    unique_roots = sorted(set(str(root_id) for root_id in root_ids))
    if len(unique_roots) < 2:
        raise SelectorError("Supervised selector requires at least two disjoint training roots.")
    validation_roots = {
        root_id
        for root_id in unique_roots
        if int.from_bytes(hashlib.sha256(f"phase11-q-fit:{root_id}".encode()).digest()[:4], "big") % 5 == 0
    }
    if not validation_roots:
        validation_roots.add(unique_roots[-1])
    fit_roots = set(unique_roots) - validation_roots
    if not fit_roots:
        raise SelectorError("Root-grouped supervised fitting left no training roots after holdout.")
    return fit_roots, validation_roots


def build_supervised_branch_examples(dataset_directory: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dataset = Path(dataset_directory).resolve()
    splits = _read_json(dataset / "splits.json")
    if not verify_split_manifest(splits) or splits.get("checksum_sha256") != PHASE09_SPLIT_CHECKSUM:
        raise SelectorError("The Phase 04 root split manifest does not match the frozen Phase 09 checksum.")
    pairs = _read_jsonl(dataset / "pairs.jsonl")
    samples: list[dict[str, Any]] = []
    skipped: dict[str, int] = {"no_recovery_trigger": 0, "misaligned_or_ineligible": 0}
    for pair in pairs:
        if pair.get("split") != "train":
            raise SelectorError("Supervised Q fitting encountered a pair outside the training split.")
        recovery_record, recovery_arrays = _episode_arrays(dataset, str(pair["recovery_trajectory_id"]))
        baseline_record, baseline_arrays = _episode_arrays(dataset, str(pair["baseline_trajectory_id"]))
        triggers = recovery_record.get("recovery_triggers", [])
        if not triggers:
            skipped["no_recovery_trigger"] += 1
            continue
        trigger = triggers[0]
        state_index = int(trigger["step"]) - 1
        baseline_observations = np.asarray(baseline_arrays["observations"], dtype=np.float32)
        recovery_observations = np.asarray(recovery_arrays["observations"], dtype=np.float32)
        if (
            state_index < 0
            or state_index >= len(baseline_observations) - 1
            or state_index >= len(recovery_observations) - 1
            or not np.allclose(
                baseline_observations[state_index], recovery_observations[state_index], rtol=0.0, atol=1e-8
            )
        ):
            skipped["misaligned_or_ineligible"] += 1
            continue
        selected_name = str(trigger.get("selected_skill", ""))
        try:
            selected_index = next(i for i, skill in enumerate(SKILL_ACTIONS) if skill.value == selected_name)
        except StopIteration:
            skipped["misaligned_or_ineligible"] += 1
            continue
        remaining_steps = int(trigger.get("remaining_steps", 0))
        try:
            baseline_stage = str(np.asarray(baseline_arrays["controller_stages"])[state_index])
            verified_lift = bool(np.asarray(baseline_arrays["verified_lift"])[state_index])
            observation = _supervised_observation(
                baseline_observations,
                np.asarray(baseline_arrays["requested_actions"], dtype=np.float32),
                state_index=state_index,
                controller_stage=baseline_stage,
                verified_lift=verified_lift,
                remaining_steps=remaining_steps,
                maximum_steps=len(baseline_observations) - 1,
            )
        except (KeyError, IndexError, ValueError, SelectorError):
            skipped["misaligned_or_ineligible"] += 1
            continue
        mask = np.asarray(observation["feasibility"], dtype=np.int8)
        if selected_index == 0 or not mask[selected_index]:
            skipped["misaligned_or_ineligible"] += 1
            continue
        baseline_success = bool(baseline_record["episode_outcome"]["study_success"])
        recovery_success = bool(recovery_record["episode_outcome"]["study_success"])
        intervention_count = max(1, len(triggers))
        target = np.zeros(ACTION_COUNT, dtype=np.float32)
        target_mask = np.zeros(ACTION_COUNT, dtype=np.bool_)
        target[0] = float(baseline_success)
        target_mask[0] = True
        target[selected_index] = float(recovery_success) - 0.01 * intervention_count
        target_mask[selected_index] = True
        samples.append(
            {
                "root_scene_id": str(pair["root_scene_id"]),
                "pair_id": str(pair["pair_id"]),
                "observation": _flatten_observation(observation),
                "action_mask": mask,
                "targets": target,
                "target_mask": target_mask,
                "selected_skill": selected_name,
                "baseline_success": baseline_success,
                "recovery_success": recovery_success,
                "intervention_count": intervention_count,
            }
        )
    if not samples:
        raise SelectorError("No aligned, eligible train-only counterfactual branch pairs produced Q labels.")
    root_ids = sorted({sample["root_scene_id"] for sample in samples})
    fit_roots, validation_roots = _split_supervised_roots(root_ids)
    for sample in samples:
        sample["subset"] = "fit" if sample["root_scene_id"] in fit_roots else "validation"
    metadata = {
        "schema_id": "rewind-phase11-counterfactual-q-v1",
        "pair_count": len(pairs),
        "sample_count": len(samples),
        "skipped_pair_counts": skipped,
        "fit_root_scene_ids": sorted(fit_roots),
        "validation_root_scene_ids": sorted(validation_roots),
        "root_scene_ids": root_ids,
        "branch_target_definition": (
            "paired branch terminal study_success minus 0.01 per recorded recovery trigger; only CONTINUE and the "
            "first reactive skill actually observed in each pair are labeled"
        ),
        "feature_order": list(OBSERVATION_KEYS),
        "physical_feature_order": list(FEATURE_ALLOWLIST),
    }
    return samples, metadata


def _safe_torch_save(torch: Any, payload: Mapping[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(path)


def _root_fit_mean_scale(samples: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    fit = np.stack([sample["observation"] for sample in samples if sample["subset"] == "fit"]).astype(np.float64)
    if not np.isfinite(fit).all():
        raise SelectorError("Training-only supervised observations contain non-finite values.")
    mean = fit.mean(axis=0)
    scale = fit.std(axis=0)
    scale[scale <= 1e-8] = 1.0
    return mean.astype(np.float32), scale.astype(np.float32)


def train_supervised_selector(
    *,
    dataset_directory: Path,
    checkpoint_path: Path,
    config: Mapping[str, Any],
    profile: str = "smoke",
    seed: int = 20261226,
) -> dict[str, Any]:
    torch = _torch_seed(seed)
    samples, data_metadata = build_supervised_branch_examples(dataset_directory)
    mean, scale = _root_fit_mean_scale(samples)
    fit_samples = [sample for sample in samples if sample["subset"] == "fit"]
    validation_samples = [sample for sample in samples if sample["subset"] == "validation"]
    supported_counts = np.sum(
        np.stack([sample["target_mask"] for sample in fit_samples], axis=0), axis=0
    ).astype(np.int64)
    if supported_counts[0] == 0 or not np.any(supported_counts[1:]):
        raise SelectorError("Counterfactual branch pairs must label CONTINUE and at least one recovery action.")

    model = _make_mlp(torch, int(config["supervised"]["hidden_width"]), ACTION_COUNT).cpu()
    initial_parameters = np.concatenate(
        [parameter.detach().cpu().numpy().ravel() for parameter in model.parameters()]
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["supervised"]["learning_rate"]))
    inputs = torch.as_tensor(
        (np.stack([sample["observation"] for sample in fit_samples]) - mean) / scale, dtype=torch.float32
    )
    targets = torch.as_tensor(np.stack([sample["targets"] for sample in fit_samples]), dtype=torch.float32)
    masks = torch.as_tensor(np.stack([sample["target_mask"] for sample in fit_samples]), dtype=torch.bool)
    batch_size = int(config["supervised"]["batch_size"])
    epochs = int(config["supervised"]["smoke_epochs" if profile == "smoke" else "pilot_epochs"])
    if profile not in {"smoke", "pilot"} or epochs <= 0 or batch_size <= 0:
        raise SelectorError("Invalid supervised profile or training settings.")
    started = time.perf_counter()
    losses: list[float] = []
    for _ in range(epochs):
        order = torch.randperm(len(fit_samples))
        for batch_start in range(0, len(fit_samples), batch_size):
            indices = order[batch_start : batch_start + batch_size]
            prediction = model(inputs[indices])
            selected = masks[indices]
            squared_error = torch.square(prediction - targets[indices]) * selected
            loss = squared_error.sum() / selected.sum().clamp(min=1)
            if not torch.isfinite(loss):
                raise SelectorError("Supervised action-value loss became non-finite.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if not torch.isfinite(gradient_norm):
                raise SelectorError("Supervised Q gradients became non-finite.")
            optimizer.step()
            losses.append(float(loss.detach().item()))
    training_seconds = time.perf_counter() - started
    updated_parameters = np.concatenate(
        [parameter.detach().cpu().numpy().ravel() for parameter in model.parameters()]
    )
    parameter_update_norm = float(np.linalg.norm(updated_parameters - initial_parameters))
    if parameter_update_norm <= 0.0:
        raise SelectorError("Supervised Q training performed no measurable optimizer update.")

    def validation_mse() -> float | None:
        if not validation_samples:
            return None
        model.eval()
        with torch.no_grad():
            rows = np.stack([sample["observation"] for sample in validation_samples])
            pred = model(torch.as_tensor((rows - mean) / scale, dtype=torch.float32)).cpu().numpy()
        target_values = np.stack([sample["targets"] for sample in validation_samples])
        target_masks = np.stack([sample["target_mask"] for sample in validation_samples])
        return float(np.mean(np.square(pred[target_masks] - target_values[target_masks])))

    model.eval()
    q_mse = validation_mse()
    metadata = {
        **data_metadata,
        "model_type": "supervised_masked_action_value_mlp",
        "hidden_width": int(config["supervised"]["hidden_width"]),
        "dataset_split_checksum_sha256": _read_json(Path(dataset_directory) / "splits.json")["checksum_sha256"],
        "seed": int(seed),
        "profile": profile,
        "epochs": epochs,
        "training_example_count": len(fit_samples),
        "validation_example_count": len(validation_samples),
        "normalization_fit_root_ids": data_metadata["fit_root_scene_ids"],
        "normalization_mean": mean.tolist(),
        "normalization_scale": scale.tolist(),
        "supported_action_label_counts": {
            skill.value: int(supported_counts[index]) for index, skill in enumerate(SKILL_ACTIONS)
        },
        "intervention_cost": 0.01,
        "optimizer": "AdamW",
        "learning_rate": float(config["supervised"]["learning_rate"]),
        "final_train_masked_mse": losses[-1] if losses else None,
        "validation_masked_mse": q_mse,
        "parameter_update_l2_norm": parameter_update_norm,
        "training_seconds": training_seconds,
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "device": "cpu",
    }
    _safe_torch_save(
        torch,
        {
            "schema_id": "rewind-phase11-supervised-q-checkpoint-v1",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metadata": metadata,
        },
        checkpoint_path,
    )
    return metadata


class SupervisedSelector:
    def __init__(self, checkpoint_path: Path, expected_split_checksum: str) -> None:
        torch = _require_torch()
        try:
            checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, ValueError, pickle.UnpicklingError) as error:
            raise SelectorError(f"Could not safely load supervised selector checkpoint: {error}") from error
        if checkpoint.get("schema_id") != "rewind-phase11-supervised-q-checkpoint-v1":
            raise SelectorError("Unknown supervised selector checkpoint schema.")
        self.metadata = dict(checkpoint["metadata"])
        if self.metadata.get("dataset_split_checksum_sha256") != expected_split_checksum:
            raise SelectorError("Supervised selector checkpoint was trained against a different frozen split.")
        self.mean = np.asarray(self.metadata["normalization_mean"], dtype=np.float32)
        self.scale = np.asarray(self.metadata["normalization_scale"], dtype=np.float32)
        if self.mean.shape != (OBSERVATION_SIZE,) or self.scale.shape != (OBSERVATION_SIZE,) or np.any(self.scale <= 0):
            raise SelectorError("Supervised checkpoint normalization statistics are malformed.")
        self.supported = np.asarray(
            [self.metadata["supported_action_label_counts"][skill.value] > 0 for skill in SKILL_ACTIONS],
            dtype=np.bool_,
        )
        self.model = _make_mlp(torch, int(self.metadata.get("hidden_width", 64)), ACTION_COUNT).cpu()
        # Older smoke checkpoints created by this phase always use the declared width.
        if "hidden_width" not in self.metadata:
            self.model = _make_mlp(torch, 64, ACTION_COUNT).cpu()
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def q_values(self, observation: Mapping[str, np.ndarray]) -> np.ndarray:
        torch = _require_torch()
        values = (_flatten_observation(observation) - self.mean) / self.scale
        with torch.no_grad():
            return self.model(torch.as_tensor(values, dtype=torch.float32)).cpu().numpy().astype(np.float64)

    def act(self, observation: Mapping[str, np.ndarray]) -> int:
        mask = np.asarray(observation["feasibility"], dtype=np.bool_) & self.supported
        mask[0] = True
        values = self.q_values(observation)
        values[~mask] = -np.inf
        return int(np.argmax(values))


class RunningNormalizer:
    def __init__(self, size: int, epsilon: float = 1e-4) -> None:
        self.count = float(epsilon)
        self.mean = np.zeros(size, dtype=np.float64)
        self.m2 = np.ones(size, dtype=np.float64) * epsilon

    @property
    def variance(self) -> np.ndarray:
        return np.maximum(self.m2 / max(self.count, 1.0), 1e-8)

    def update(self, observation: np.ndarray) -> None:
        values = np.asarray(observation, dtype=np.float64)
        if values.shape != self.mean.shape or not np.isfinite(values).all():
            raise SelectorError("Running normalization received malformed or non-finite observations.")
        self.count += 1.0
        delta = values - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (values - self.mean)

    def normalize(self, observation: np.ndarray) -> np.ndarray:
        values = np.asarray(observation, dtype=np.float64)
        if values.shape != self.mean.shape or not np.isfinite(values).all():
            raise SelectorError("Cannot normalize malformed or non-finite policy observations.")
        return np.clip((values - self.mean) / np.sqrt(self.variance), -10.0, 10.0).astype(np.float32)

    def state(self) -> dict[str, Any]:
        return {"count": self.count, "mean": self.mean.tolist(), "variance": self.variance.tolist()}


def _masked_distribution(torch: Any, model: Any, normalized: np.ndarray, mask: np.ndarray) -> tuple[Any, Any]:
    action_mask = np.asarray(mask, dtype=np.bool_)
    if action_mask.shape != (ACTION_COUNT,) or not action_mask.any():
        raise SelectorError("PPO received an empty or malformed action mask.")
    with torch.no_grad():
        logits, value = model(torch.as_tensor(normalized, dtype=torch.float32).reshape(1, -1))
    logits = logits.squeeze(0).masked_fill(~torch.as_tensor(action_mask), -1.0e9)
    return torch.distributions.Categorical(logits=logits), value.squeeze(0)


class PPOSelector:
    def __init__(self, checkpoint_path: Path, expected_split_checksum: str) -> None:
        torch = _require_torch()
        try:
            checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, ValueError, pickle.UnpicklingError) as error:
            raise SelectorError(f"Could not safely load PPO selector checkpoint: {error}") from error
        if checkpoint.get("schema_id") != "rewind-phase11-ppo-checkpoint-v1":
            raise SelectorError("Unknown PPO selector checkpoint schema.")
        self.metadata = dict(checkpoint["metadata"])
        if self.metadata.get("dataset_split_checksum_sha256") != expected_split_checksum:
            raise SelectorError("PPO checkpoint was trained against a different frozen root split.")
        self.normalizer = RunningNormalizer(OBSERVATION_SIZE)
        normalization = self.metadata["normalization"]
        self.normalizer.count = float(normalization["count"])
        self.normalizer.mean = np.asarray(normalization["mean"], dtype=np.float64)
        variance = np.asarray(normalization["variance"], dtype=np.float64)
        if (
            self.normalizer.mean.shape != (OBSERVATION_SIZE,)
            or variance.shape != (OBSERVATION_SIZE,)
            or not np.isfinite(self.normalizer.mean).all()
            or not np.isfinite(variance).all()
            or np.any(variance <= 0)
        ):
            raise SelectorError("PPO running observation normalization statistics are malformed.")
        self.normalizer.m2 = variance * self.normalizer.count
        self.model = _make_actor_critic(torch, int(self.metadata["hidden_width"])).cpu()
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def action_probabilities(self, observation: Mapping[str, np.ndarray]) -> np.ndarray:
        torch = _require_torch()
        vector = _flatten_observation(observation)
        normalized = self.normalizer.normalize(vector)
        distribution, _ = _masked_distribution(torch, self.model, normalized, observation["feasibility"])
        return distribution.probs.cpu().numpy().astype(np.float64)

    def policy_logits(self, observation: Mapping[str, np.ndarray]) -> np.ndarray:
        torch = _require_torch()
        normalized = self.normalizer.normalize(_flatten_observation(observation))
        with torch.no_grad():
            logits, _ = self.model(torch.as_tensor(normalized, dtype=torch.float32).reshape(1, -1))
        return logits.squeeze(0).cpu().numpy().astype(np.float64)

    def act(self, observation: Mapping[str, np.ndarray]) -> int:
        return int(np.argmax(self.action_probabilities(observation)))


def _training_scene_seeds(dataset_directory: Path) -> list[dict[str, Any]]:
    rows = _read_jsonl(Path(dataset_directory) / "manifest.jsonl")
    by_seed: dict[int, str] = {}
    for row in rows:
        if row.get("split") != "train" or row.get("branch_role") != "clean":
            continue
        seed = int(row["seed"])
        root_id = str(row["root_scene_id"])
        if assign_root_split(root_id) != "train":
            raise SelectorError(f"Collected training root {root_id} violates the stable root split mapping.")
        if seed in by_seed and by_seed[seed] != root_id:
            raise SelectorError("Training root manifest maps one simulator seed to multiple scenes.")
        by_seed[seed] = root_id
    if len(by_seed) < 2:
        raise SelectorError("PPO requires at least two collected training-scene seeds.")
    return [{"seed": seed, "root_scene_id": by_seed[seed]} for seed in sorted(by_seed)]


def _package_versions() -> dict[str, str]:
    values = {}
    for name in ("gymnasium", "gymnasium-robotics", "mujoco", "numpy", "torch"):
        try:
            values[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            values[name] = "not installed"
    return values


def train_ppo_selector(
    *,
    dataset_directory: Path,
    checkpoint_path: Path,
    environment_config: Any,
    controller_config: Any,
    selector_config: Mapping[str, Any],
    ppo_config: Mapping[str, Any],
    event: DisturbanceEvent,
    total_environment_steps: int,
    training_seed: int,
    intervention_cost: float,
    profile: str,
) -> dict[str, Any]:
    torch = _torch_seed(training_seed)
    if isinstance(total_environment_steps, bool) or total_environment_steps <= 0:
        raise SelectorError("PPO training requires a positive fixed environment-step budget.")
    if total_environment_steps % environment_config.max_episode_steps != 0:
        raise SelectorError("PPO smoke/pilot budgets must end at an episode boundary; partial episodes are not discarded.")
    if intervention_cost not in (0.0, float(selector_config["intervention_cost"])):
        raise SelectorError("PPO ablation cost must be either the declared 0.01 or zero.")
    training_scenes = _training_scene_seeds(dataset_directory)
    split = _read_json(Path(dataset_directory) / "splits.json")
    if not verify_split_manifest(split) or split.get("checksum_sha256") != PHASE09_SPLIT_CHECKSUM:
        raise SelectorError("PPO training split checksum differs from the frozen Phase 09 root assignment.")
    environment = _make_selector_env(
        environment_config,
        controller_config,
        selector_config,
        event=event,
        intervention_cost=intervention_cost,
    )
    measured_control_period_s = environment.control_period_s
    hidden_width = int(ppo_config["hidden_width"])
    model = _make_actor_critic(torch, hidden_width).cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(ppo_config["learning_rate"]))
    normalizer = RunningNormalizer(OBSERVATION_SIZE)
    rng = np.random.default_rng(training_seed)
    before_parameters = np.concatenate([parameter.detach().cpu().numpy().ravel() for parameter in model.parameters()])
    transition_rows: list[dict[str, Any]] = []
    completed_episode_rows: list[dict[str, Any]] = []
    action_counts = {skill.value: 0 for skill in SKILL_ACTIONS}
    policy_losses: list[float] = []
    value_losses: list[float] = []
    entropies: list[float] = []
    gradient_updates = 0
    episode_return = 0.0
    episode_reward_accounting = {"terminal_task_reward": 0.0, "intervention_cost": 0.0}
    scene_index = 0
    used_scene_indices = {0}
    try:
        observation, _ = environment.reset(seed=int(training_scenes[0]["seed"]))
        wall_started = time.perf_counter()
        for transition_index in range(total_environment_steps):
            raw_vector = _flatten_observation(observation)
            normalizer.update(raw_vector)
            normalized = normalizer.normalize(raw_vector)
            distribution, value = _masked_distribution(
                torch, model, normalized, observation["feasibility"]
            )
            sampled_action = distribution.sample()
            action = int(sampled_action.item())
            log_probability = distribution.log_prob(sampled_action)
            next_observation, reward, terminated, truncated, info = environment.step(action)
            next_vector = _flatten_observation(next_observation)
            with torch.no_grad():
                _, next_value_tensor = model(
                    torch.as_tensor(normalizer.normalize(next_vector), dtype=torch.float32).reshape(1, -1)
                )
            next_value = float(next_value_tensor.squeeze(0).item())
            action_name = str(info["selected_skill"])
            action_counts[action_name] += 1
            episode_return += float(reward)
            episode_reward_accounting["terminal_task_reward"] += float(info["terminal_task_reward"])
            episode_reward_accounting["intervention_cost"] += float(info["intervention_cost_paid"])
            transition_rows.append(
                {
                    "observation": raw_vector,
                    "action_mask": np.asarray(observation["feasibility"], dtype=np.bool_),
                    "action": action,
                    "old_log_probability": float(log_probability.item()),
                    "value": float(value.item()),
                    "reward": float(reward),
                    "terminated": bool(terminated),
                    "bootstrap_terminal": bool(terminated or info["time_limit_truncated"]),
                    "episode_done": bool(terminated or truncated),
                    "next_value": 0.0 if (terminated or info["time_limit_truncated"]) else next_value,
                }
            )
            observation = next_observation
            if terminated or truncated:
                completed_episode_rows.append(
                    {
                        **environment.episode_metrics,
                        "episode_return": episode_return,
                        "reward_accounting": dict(episode_reward_accounting),
                        "terminal_task_reward": float(info["terminal_task_reward"]),
                    }
                )
                episode_return = 0.0
                episode_reward_accounting = {"terminal_task_reward": 0.0, "intervention_cost": 0.0}
                if transition_index + 1 < total_environment_steps:
                    scene_index += 1
                    next_scene_index = scene_index % len(training_scenes)
                    used_scene_indices.add(next_scene_index)
                    next_seed = int(training_scenes[next_scene_index]["seed"])
                    observation, _ = environment.reset(seed=next_seed)
            if transition_index + 1 == total_environment_steps:
                break

        if len(transition_rows) != total_environment_steps:
            raise SelectorError("PPO environment transition count differs from the declared simulation-step budget.")
        if len(completed_episode_rows) != total_environment_steps // environment_config.max_episode_steps:
            raise SelectorError("PPO budget did not complete the expected number of fixed-horizon episodes.")

        advantages = np.zeros(total_environment_steps, dtype=np.float32)
        gae = 0.0
        for index in range(total_environment_steps - 1, -1, -1):
            row = transition_rows[index]
            bootstrap = 0.0 if row["bootstrap_terminal"] else row["next_value"]
            delta = row["reward"] + float(ppo_config["gamma"]) * bootstrap - row["value"]
            continuation = 0.0 if row["episode_done"] else 1.0
            gae = delta + float(ppo_config["gamma"]) * float(ppo_config["gae_lambda"]) * continuation * gae
            advantages[index] = gae
        returns = advantages + np.asarray([row["value"] for row in transition_rows], dtype=np.float32)
        if not np.isfinite(advantages).all() or not np.isfinite(returns).all():
            raise SelectorError("PPO return/advantage calculation produced non-finite values.")
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        raw_inputs = np.stack([row["observation"] for row in transition_rows]).astype(np.float32)
        normalized_inputs = np.stack([normalizer.normalize(row) for row in raw_inputs]).astype(np.float32)
        masks = np.stack([row["action_mask"] for row in transition_rows]).astype(np.bool_)
        actions = np.asarray([row["action"] for row in transition_rows], dtype=np.int64)
        old_log_probabilities = np.asarray(
            [row["old_log_probability"] for row in transition_rows], dtype=np.float32
        )
        advantages_tensor = torch.as_tensor(advantages, dtype=torch.float32)
        returns_tensor = torch.as_tensor(returns, dtype=torch.float32)
        minibatch_size = min(int(ppo_config["minibatch_size"]), total_environment_steps)
        epochs = int(ppo_config["smoke_epochs" if profile == "smoke" else "pilot_epochs"])
        for _ in range(epochs):
            order = torch.as_tensor(rng.permutation(total_environment_steps), dtype=torch.long)
            for start in range(0, total_environment_steps, minibatch_size):
                indices = order[start : start + minibatch_size]
                batch_indices = indices.cpu().numpy()
                logits, predicted_values = model(torch.as_tensor(normalized_inputs[batch_indices]))
                legal = torch.as_tensor(masks[batch_indices], dtype=torch.bool)
                if torch.any(~torch.any(legal, dim=1)):
                    raise SelectorError("PPO training batch contains an empty legal-action mask.")
                masked_logits = logits.masked_fill(~legal, -1.0e9)
                distribution = torch.distributions.Categorical(logits=masked_logits)
                action_tensor = torch.as_tensor(actions[batch_indices], dtype=torch.long)
                ratio = torch.exp(
                    distribution.log_prob(action_tensor)
                    - torch.as_tensor(old_log_probabilities[batch_indices], dtype=torch.float32)
                )
                advantage_batch = advantages_tensor[indices]
                unclipped = ratio * advantage_batch
                clipped = torch.clamp(
                    ratio,
                    1.0 - float(ppo_config["clip_ratio"]),
                    1.0 + float(ppo_config["clip_ratio"]),
                ) * advantage_batch
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = torch.square(predicted_values - returns_tensor[indices]).mean()
                entropy = distribution.entropy().mean()
                loss = (
                    policy_loss
                    + float(ppo_config["value_coefficient"]) * value_loss
                    - float(ppo_config["entropy_coefficient"]) * entropy
                )
                if not torch.isfinite(loss):
                    raise SelectorError("PPO objective became non-finite.")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=float(ppo_config["gradient_clip_norm"])
                )
                if not torch.isfinite(gradient_norm):
                    raise SelectorError("PPO gradients became non-finite.")
                optimizer.step()
                gradient_updates += 1
                policy_losses.append(float(policy_loss.detach().item()))
                value_losses.append(float(value_loss.detach().item()))
                entropies.append(float(entropy.detach().item()))
        training_seconds = time.perf_counter() - wall_started
    finally:
        environment.close()

    after_parameters = np.concatenate([parameter.detach().cpu().numpy().ravel() for parameter in model.parameters()])
    parameter_update_norm = float(np.linalg.norm(after_parameters - before_parameters))
    if gradient_updates <= 0 or parameter_update_norm <= 0:
        raise SelectorError("PPO did not perform a measurable optimizer update.")
    terminal_task_reward_sum = float(sum(row["terminal_task_reward"] for row in completed_episode_rows))
    intervention_cost_sum = float(
        sum(row["reward_accounting"]["intervention_cost"] for row in completed_episode_rows)
    )
    net_return_sum = float(sum(row["episode_return"] for row in completed_episode_rows))
    if not math.isclose(net_return_sum, terminal_task_reward_sum - intervention_cost_sum, abs_tol=1e-8):
        raise SelectorError("PPO reward accounting does not equal terminal task reward minus skill-start costs.")
    metadata = {
        "schema_id": "rewind-phase11-ppo-v1",
        "model_type": "masked_discrete_ppo_actor_critic",
        "dataset_split_checksum_sha256": split["checksum_sha256"],
        "training_root_scene_ids": [training_scenes[index]["root_scene_id"] for index in sorted(used_scene_indices)],
        "training_scene_seed_ids": [training_scenes[index]["seed"] for index in sorted(used_scene_indices)],
        "available_training_scene_pool_size": len(training_scenes),
        "training_seed": int(training_seed),
        "profile": profile,
        "total_environment_steps": total_environment_steps,
        "actual_environment_transitions": len(transition_rows),
        "complete_training_episodes": len(completed_episode_rows),
        "intervention_cost": float(intervention_cost),
        "hidden_width": hidden_width,
        "optimizer": "AdamW",
        "learning_rate": float(ppo_config["learning_rate"]),
        "gamma": float(ppo_config["gamma"]),
        "gae_lambda": float(ppo_config["gae_lambda"]),
        "clip_ratio": float(ppo_config["clip_ratio"]),
        "epochs": epochs,
        "minibatch_size": minibatch_size,
        "gradient_updates": gradient_updates,
        "parameter_update_l2_norm": parameter_update_norm,
        "mean_policy_loss": float(np.mean(policy_losses)),
        "mean_value_loss": float(np.mean(value_losses)),
        "mean_entropy": float(np.mean(entropies)),
        "training_seconds": training_seconds,
        "environment_steps_per_wall_second": total_environment_steps / max(training_seconds, 1e-9),
        "normalization": normalizer.state(),
        "action_frequencies": action_counts,
        "training_episodes": completed_episode_rows,
        "reward_accounting": {
            "terminal_task_reward_sum": terminal_task_reward_sum,
            "intervention_cost_sum": intervention_cost_sum,
            "net_return_sum": net_return_sum,
            "unshaped_study_success_count": int(sum(bool(row["study_success"]) for row in completed_episode_rows)),
        },
        "environment": {
            "id": environment_config.id,
            "max_episode_steps": environment_config.max_episode_steps,
            "decision_interval_steps": int(selector_config["decision_interval_steps"]),
            "control_period_s": measured_control_period_s,
            "disturbance_schedule_not_in_observation": True,
        },
        "python_version": platform.python_version(),
        "package_versions": _package_versions(),
        "device": "cpu",
    }
    _safe_torch_save(
        torch,
        {
            "schema_id": "rewind-phase11-ppo-checkpoint-v1",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metadata": metadata,
        },
        checkpoint_path,
    )
    return metadata


def select_fresh_train_roots(
    dataset_directory: Path,
    count: int,
    salt: str,
) -> list[dict[str, Any]]:
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("Fresh evaluation root count must be a positive integer.")
    dataset = Path(dataset_directory).resolve()
    split = _read_json(dataset / "splits.json")
    if not verify_split_manifest(split) or split.get("checksum_sha256") != PHASE09_SPLIT_CHECKSUM:
        raise SelectorError("Fresh-root selection requires the frozen Phase 04/09 split manifest.")
    collected = {str(row["root_scene_id"]) for row in _read_jsonl(dataset / "manifest.jsonl")}
    development = _read_json(PROJECT_ROOT / "configs" / "development_seeds.json")
    evaluation = _read_json(PROJECT_ROOT / "configs" / "evaluation_seeds.json")
    excluded_seeds = {
        int(seed)
        for document in (development, evaluation)
        for key in ("accepted_seed_ids", "rejected_seed_ids")
        for seed in document.get(key, [])
    }
    return _rank_fresh_train_roots(
        split.get("roots", []),
        collected_root_ids=collected,
        excluded_seeds=excluded_seeds,
        count=count,
        salt=salt,
    )


def _rank_fresh_train_roots(
    root_rows: Sequence[Mapping[str, Any]],
    *,
    collected_root_ids: set[str],
    excluded_seeds: set[int],
    count: int,
    salt: str,
) -> list[dict[str, Any]]:
    candidates = []
    for row in root_rows:
        root_id = str(row.get("root_scene_id", ""))
        seed = int(row.get("seed", -1))
        if (
            row.get("split") == "train"
            and root_id not in collected_root_ids
            and seed not in excluded_seeds
            and assign_root_split(root_id) == "train"
        ):
            candidates.append({"root_scene_id": root_id, "seed": seed, "split": "train"})
    candidates.sort(
        key=lambda row: hashlib.sha256(f"{salt}:{row['root_scene_id']}".encode("utf-8")).hexdigest()
    )
    if len(candidates) < count:
        raise SelectorError(f"Requested {count} fresh training roots but only {len(candidates)} are available.")
    chosen = candidates[:count]
    if len({row["root_scene_id"] for row in chosen}) != count or any(row["split"] != "train" for row in chosen):
        raise SelectorError("Fresh evaluation roots are not disjoint train-assigned root scenes.")
    return chosen


def run_environment_checks(
    *,
    environment_config: Any,
    controller_config: Any,
    selector_config: Mapping[str, Any],
    event: DisturbanceEvent,
    training_scenes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    from gymnasium.utils.env_checker import check_env

    if not training_scenes:
        raise SelectorError("Wrapper checks require train-assigned scenes.")

    class TrainOnlyResets(gym.Wrapper):
        def __init__(self, environment: SkillSelectorEnv, seeds: Sequence[int]) -> None:
            super().__init__(environment)
            self.seeds = tuple(int(seed) for seed in seeds)

        @property
        def spec(self):
            # The selector wraps a live simulator and is not reconstructible from an EnvSpec.
            return None

        def reset(self, *, seed: int | None = None, options: Mapping[str, Any] | None = None):
            requested_seed = self.seeds[0] if seed is None else int(seed)
            pinned_seed = self.seeds[requested_seed % len(self.seeds)]
            return self.env.reset(seed=pinned_seed, options=options)

    check_environment = _make_selector_env(
        environment_config, controller_config, selector_config, event=event, intervention_cost=0.01
    )
    try:
        constrained = TrainOnlyResets(check_environment, [int(row["seed"]) for row in training_scenes])
        check_env(constrained, skip_render_check=True)
    finally:
        check_environment.close()

    random_environment = _make_selector_env(
        environment_config, controller_config, selector_config, event=event, intervention_cost=0.01
    )
    try:
        seed = int(training_scenes[0]["seed"])
        observation, _ = random_environment.reset(seed=seed)
        steps = 0
        total_reward = 0.0
        invalid_action_count = 0
        while True:
            action = int(random_environment.action_space.sample())
            observation, reward, terminated, truncated, info = random_environment.step(action)
            steps += 1
            total_reward += reward
            invalid_action_count += int(info["invalid_action_mapped_to_continue"])
            if terminated or truncated:
                break
        if steps > environment_config.max_episode_steps:
            raise SelectorError("Random-policy smoke exceeded the original environment deadline.")
        return {
            "gymnasium_check_env": "PASS",
            "random_policy_smoke": "PASS",
            "random_policy_scene_seed": seed,
            "random_policy_steps": steps,
            "random_policy_episode_return": float(total_reward),
            "random_policy_study_success": bool(random_environment.episode_metrics["study_success"]),
            "random_policy_interventions": int(random_environment.episode_metrics["intervention_count"]),
            "random_policy_invalid_choices_mapped_to_continue": invalid_action_count,
            "reset_scene_boundary": "training-assigned roots only",
        }
    finally:
        random_environment.close()


def _planner_for_phase07() -> tuple[Any, PlannerSettings, str]:
    try:
        protocol = tomllib.loads(PHASE09_PROTOCOL.read_text(encoding="utf-8"))
        model_path = PROJECT_ROOT / protocol["models"]["dynamics_checkpoint"]
        predictor, _ = load_predictor(model_path)
        planner_doc = tomllib.loads((PROJECT_ROOT / protocol["planner"]["config"]).read_text(encoding="utf-8"))
        settings = PlannerSettings(**{**planner_doc["planning"], **planner_doc["cost"]})
    except (OSError, KeyError, TypeError, ValueError, tomllib.TOMLDecodeError) as error:
        raise SelectorError(f"Phase 07 comparison assets are unavailable or invalid: {error}") from error
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    return predictor, settings, digest


def _policy_action(
    policy_name: str,
    observation: Mapping[str, np.ndarray],
    environment: SkillSelectorEnv,
    *,
    supervised: SupervisedSelector,
    ppo: PPOSelector | None,
    predictor: Any,
    planner_settings: PlannerSettings,
) -> tuple[int, float | None, dict[str, Any] | None]:
    action_mask = np.asarray(observation["feasibility"], dtype=np.bool_)
    if not action_mask[1:].any():
        return 0, None, None
    started = time.perf_counter()
    diagnostics = None
    if policy_name == "A_scripted_baseline":
        selected = 0
    elif policy_name == "B_fixed_retry":
        selected = SKILL_ACTIONS.index(SkillName.RETRY_FROM_ABOVE)
        if not action_mask[selected]:
            selected = 0
    elif policy_name == "supervised_q":
        selected = supervised.act(observation)
    elif policy_name == "phase07_planner":
        context = environment.planner_context(predictor.history_length)
        result = rank_counterfactual_actions(
            initial_observations=context["initial_observations"],
            previous_requested_actions=context["previous_requested_actions"],
            controller=context["controller"],
            action_space=environment.env.action_space,
            predictor=predictor,
            remaining_steps=context["remaining_steps"],
            previous_skill=context["previous_skill"],
            active_skill=environment.active_skill,
            interventions_allowed=True,
            settings=planner_settings,
        )
        skill = SkillName(result.chosen_skill)
        selected = SKILL_ACTIONS.index(skill)
        if not action_mask[selected]:
            selected = 0
        diagnostics = {
            "planner_chosen_skill": skill.value,
            "planner_fallback_used": bool(result.fallback_used),
            "planner_fallback_reason": result.fallback_reason,
            "planner_candidate_count": len(result.candidates),
        }
    elif policy_name.startswith("ppo"):
        if ppo is None:
            raise SelectorError("PPO policy checkpoint was not loaded.")
        selected = ppo.act(observation)
    else:
        raise SelectorError(f"Unsupported Phase 11 evaluation policy {policy_name!r}.")
    return int(selected), (time.perf_counter() - started) * 1000.0, diagnostics


def _transition_time_fields(control_step: int, control_period_s: float) -> dict[str, Any]:
    if isinstance(control_step, bool) or not isinstance(control_step, int) or control_step <= 0:
        raise ValueError("control_step must be a positive one-based transition index.")
    if not np.isfinite(control_period_s) or control_period_s <= 0:
        raise ValueError("control_period_s must be finite and positive.")
    state_index = control_step - 1
    return {
        "state_index": state_index,
        "next_state_index": control_step,
        "elapsed_seconds": state_index * control_period_s,
        "next_elapsed_seconds": control_step * control_period_s,
    }


def _evaluate_episode(
    *,
    policy_name: str,
    root: Mapping[str, Any],
    condition: str,
    event: DisturbanceEvent | None,
    environment_config: Any,
    controller_config: Any,
    selector_config: Mapping[str, Any],
    supervised: SupervisedSelector,
    ppo: PPOSelector | None,
    predictor: Any,
    planner_settings: PlannerSettings,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    environment = _make_selector_env(
        environment_config,
        controller_config,
        selector_config,
        event=event,
        intervention_cost=float(selector_config["intervention_cost"]),
    )
    trace: list[dict[str, Any]] = []
    decision_latencies: list[float] = []
    total_reward = 0.0
    terminal_task_reward = 0.0
    intervention_cost_paid = 0.0
    technical_failure: str | None = None
    try:
        observation, _ = environment.reset(seed=int(root["seed"]))
        while True:
            action, latency_ms, decision = _policy_action(
                policy_name,
                observation,
                environment,
                supervised=supervised,
                ppo=ppo,
                predictor=predictor,
                planner_settings=planner_settings,
            )
            if latency_ms is not None:
                decision_latencies.append(latency_ms)
            next_observation, reward, terminated, truncated, info = environment.step(action)
            total_reward += reward
            terminal_task_reward += float(info["terminal_task_reward"])
            intervention_cost_paid += float(info["intervention_cost_paid"])
            time_fields = _transition_time_fields(int(info["environment_step"]), environment.control_period_s)
            trace.append(
                {
                    "root_scene_id": root["root_scene_id"],
                    "scenario_id": f"{root['root_scene_id']}:{condition}",
                    "condition": condition,
                    "policy": policy_name,
                    **time_fields,
                    "requested_skill": str(info["selected_skill"]),
                    "skill_started": info["skill_started"] or "",
                    "executed_skill": str(info["executed_skill"]),
                    "executed_skill_phase": str(info["executed_skill_phase"]),
                    "requested_control_action": json.dumps(info["requested_control_action"], separators=(",", ":")),
                    "applied_control_action": json.dumps(info["applied_control_action"], separators=(",", ":")),
                    "reward": float(reward),
                    "terminal_task_reward": float(info["terminal_task_reward"]),
                    "intervention_cost_paid": float(info["intervention_cost_paid"]),
                    "invalid_action_mapped_to_continue": bool(info["invalid_action_mapped_to_continue"]),
                    "decision_latency_ms": "" if latency_ms is None else latency_ms,
                    "planner_diagnostics": "" if decision is None else json.dumps(decision, allow_nan=False),
                }
            )
            observation = next_observation
            if terminated or truncated:
                break
        metrics = environment.episode_metrics
        row = {
            "root_scene_id": str(root["root_scene_id"]),
            "seed": int(root["seed"]),
            "scenario_id": f"{root['root_scene_id']}:{condition}",
            "condition": condition,
            "policy": policy_name,
            "study_success": bool(metrics["study_success"]),
            "verified_lift": bool(metrics["verified_lift"]),
            "native_is_success": bool(metrics["native_is_success"]),
            "initial_goal_lift_m": metrics["initial_goal_lift_m"],
            "final_goal_distance_m": metrics["final_goal_distance_m"],
            "status": "completed",
            "technical_failure": False,
            "technical_failure_reason": "",
            "environment_steps": int(metrics["environment_steps"]),
            "deadline_steps": int(environment_config.max_episode_steps),
            "terminated": bool(metrics["terminated"]),
            "truncated": bool(metrics["truncated"]),
            "time_limit_truncated": bool(metrics["time_limit_truncated"]),
            "censored": bool(metrics["censored"]),
            "intervention_count": int(metrics["intervention_count"]),
            "trigger_decision_count": int(metrics["trigger_decision_count"]),
            "invalid_action_count": int(metrics["invalid_action_count"]),
            "policy_action_counts": metrics["policy_action_counts"],
            "skill_start_counts": metrics["skill_start_counts"],
            "skill_sequence": metrics["skill_sequence"],
            "repeated_skill_starts": int(metrics["repeated_skill_starts"]),
            "skill_switches": int(metrics["skill_switches"]),
            "failure_stage": metrics["failure_stage"] or "",
            "failure_reason": metrics["failure_reason"] or "",
            "terminal_task_reward": terminal_task_reward,
            "intervention_cost_paid": intervention_cost_paid,
            "net_reward": total_reward,
            "decision_latency_median_ms": None if not decision_latencies else float(np.percentile(decision_latencies, 50)),
            "decision_latency_p95_ms": None if not decision_latencies else float(np.percentile(decision_latencies, 95)),
            "decision_latency_samples": decision_latencies,
        }
        return row, trace
    except Exception as error:
        technical_failure = f"{type(error).__name__}: {error}"
        return (
            {
                "root_scene_id": str(root["root_scene_id"]),
                "seed": int(root["seed"]),
                "scenario_id": f"{root['root_scene_id']}:{condition}",
                "condition": condition,
                "policy": policy_name,
                "study_success": False,
                "verified_lift": False,
                "native_is_success": False,
                "status": "technical_failure",
                "technical_failure": True,
                "technical_failure_reason": technical_failure,
                "environment_steps": len(trace),
                "deadline_steps": int(environment_config.max_episode_steps),
                "terminated": False,
                "truncated": False,
                "time_limit_truncated": False,
                "censored": False,
                "intervention_count": 0,
                "trigger_decision_count": 0,
                "invalid_action_count": 0,
                "policy_action_counts": {},
                "skill_start_counts": {},
                "skill_sequence": [],
                "repeated_skill_starts": 0,
                "skill_switches": 0,
                "terminal_task_reward": terminal_task_reward,
                "intervention_cost_paid": intervention_cost_paid,
                "net_reward": total_reward,
                "decision_latency_samples": decision_latencies,
            },
            trace,
        )
    finally:
        environment.close()


def _ratio(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "numerator": int(numerator),
        "denominator": int(denominator),
        "rate": None if denominator == 0 else float(numerator / denominator),
    }


def _cluster_bootstrap_delta(
    candidate_rows: Sequence[Mapping[str, Any]],
    baseline_rows: Sequence[Mapping[str, Any]],
    *,
    condition: str,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    baseline = {
        str(row["root_scene_id"]): float(bool(row["study_success"]))
        for row in baseline_rows
        if row.get("condition") == condition and not row.get("technical_failure")
    }
    differences: dict[str, list[float]] = {}
    for row in candidate_rows:
        root_id = str(row["root_scene_id"])
        if row.get("condition") != condition or row.get("technical_failure") or root_id not in baseline:
            continue
        differences.setdefault(root_id, []).append(float(bool(row["study_success"])) - baseline[root_id])
    roots = sorted(differences)
    if not roots:
        return {"root_count": 0, "estimate_percentage_points": None, "ci95_percentage_points": [None, None]}
    per_root = np.asarray([np.mean(differences[root_id]) for root_id in roots], dtype=np.float64)
    estimate = float(per_root.mean() * 100.0)
    sampled = np.random.default_rng(seed).choice(per_root, size=(replicates, len(per_root)), replace=True).mean(axis=1)
    low, high = np.percentile(sampled, [2.5, 97.5])
    return {
        "root_count": len(roots),
        "estimate_percentage_points": estimate,
        "ci95_percentage_points": [float(low * 100.0), float(high * 100.0)],
        "bootstrap_seed": int(seed),
        "bootstrap_replicates": int(replicates),
        "unit": "whole root scene with clean/familiar siblings together",
    }


def _summarize_policies(rows: Sequence[Mapping[str, Any]], selector_config: Mapping[str, Any]) -> dict[str, Any]:
    policy_names = sorted({str(row["policy"]) for row in rows})
    summaries: dict[str, Any] = {}
    baseline_a = [row for row in rows if row["policy"] == "A_scripted_baseline"]
    baseline_b = [row for row in rows if row["policy"] == "B_fixed_retry"]
    for policy in policy_names:
        policy_rows = [row for row in rows if row["policy"] == policy]
        clean = [row for row in policy_rows if row["condition"] == "clean"]
        disturbed = [row for row in policy_rows if row["condition"] == "familiar_disturbed"]
        clean_a = {str(row["root_scene_id"]): row for row in baseline_a if row["condition"] == "clean"}
        clean_matched = [row for row in clean if str(row["root_scene_id"]) in clean_a]
        clean_a_success = sum(bool(clean_a[str(row["root_scene_id"])]["study_success"]) for row in clean_matched)
        clean_harm = sum(
            bool(clean_a[str(row["root_scene_id"])]["study_success"]) and not bool(row["study_success"])
            for row in clean_matched
        )
        disturbed_a = {str(row["root_scene_id"]): row for row in baseline_a if row["condition"] == "familiar_disturbed"}
        disturbed_matched = [row for row in disturbed if str(row["root_scene_id"]) in disturbed_a]
        baseline_failed = [
            row for row in disturbed_matched if not bool(disturbed_a[str(row["root_scene_id"])]["study_success"])
        ]
        latency = [float(value) for row in policy_rows for value in row.get("decision_latency_samples", [])]
        summaries[policy] = {
            "assigned_episodes": len(policy_rows),
            "technical_failures": sum(bool(row.get("technical_failure")) for row in policy_rows),
            "success_clean": _ratio(sum(bool(row["study_success"]) for row in clean), len(clean)),
            "success_familiar_disturbed": _ratio(
                sum(bool(row["study_success"]) for row in disturbed), len(disturbed)
            ),
            "clean_harm_where_A_succeeded": _ratio(clean_harm, clean_a_success),
            "rescue_rate_where_A_failed_on_familiar_disturbance": _ratio(
                sum(bool(row["study_success"]) for row in baseline_failed), len(baseline_failed)
            ),
            "interventions_total": sum(int(row.get("intervention_count", 0)) for row in policy_rows),
            "intervention_rate": _ratio(
                sum(int(row.get("intervention_count", 0)) > 0 for row in policy_rows), len(policy_rows)
            ),
            "mean_environment_steps": (
                None if not policy_rows else float(np.mean([row.get("environment_steps", 0) for row in policy_rows]))
            ),
            "trigger_decisions": sum(int(row.get("trigger_decision_count", 0)) for row in policy_rows),
            "time_limit_truncated_episodes": sum(bool(row.get("time_limit_truncated")) for row in policy_rows),
            "censored_episodes": sum(bool(row.get("censored")) for row in policy_rows),
            "verified_lift_failures": sum(not bool(row.get("verified_lift")) for row in policy_rows),
            "repeated_skill_starts": sum(int(row.get("repeated_skill_starts", 0)) for row in policy_rows),
            "skill_switches": sum(int(row.get("skill_switches", 0)) for row in policy_rows),
            "invalid_action_count": sum(int(row.get("invalid_action_count", 0)) for row in policy_rows),
            "action_frequencies": {
                skill.value: sum(int(row.get("skill_start_counts", {}).get(skill.value, 0)) for row in policy_rows)
                for skill in SKILL_ACTIONS
            },
            "policy_action_frequencies": {
                skill.value: sum(int(row.get("policy_action_counts", {}).get(skill.value, 0)) for row in policy_rows)
                for skill in SKILL_ACTIONS
            },
            "inference_latency_ms": {
                "sample_count": len(latency),
                "median": None if not latency else float(np.percentile(latency, 50)),
                "p95": None if not latency else float(np.percentile(latency, 95)),
            },
            "familiar_success_delta_vs_B_root_bootstrap": _cluster_bootstrap_delta(
                policy_rows,
                baseline_b,
                condition="familiar_disturbed",
                seed=int(selector_config["bootstrap_seed"]),
                replicates=int(selector_config["bootstrap_replicates"]),
            ),
        }
    return summaries


def _write_rows_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise SelectorError(f"Refusing to write an empty report table at {path}.")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, allow_nan=False, separators=(",", ":"))
                    if isinstance(value, (dict, list, tuple))
                    else value
                    for key, value in row.items()
                }
            )


def _new_run_directory() -> tuple[str, Path]:
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex}"
    directory = PROJECT_ROOT / "artifacts" / "runs" / run_id
    directory.mkdir(parents=True, exist_ok=False)
    return run_id, directory


def run_phase11_pilot(
    *,
    dataset_directory: Path = DEFAULT_DATASET,
    profile: str = "smoke",
    config_path: Path = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], Path]:
    if profile not in {"smoke", "pilot"}:
        raise SelectorError("Phase 11 profile must be smoke or pilot; no research sweep runs by default.")
    config, environment_config, controller_config, familiar_event = load_phase11_config(config_path)
    selector_config = config["selector"]
    profile_config = config["profiles"][profile]
    split = _read_json(Path(dataset_directory) / "splits.json")
    if not verify_split_manifest(split) or split.get("checksum_sha256") != PHASE09_SPLIT_CHECKSUM:
        raise SelectorError("Phase 11 refuses a dataset with a changed root split or checksum.")
    training_scenes = _training_scene_seeds(dataset_directory)
    environment_checks = run_environment_checks(
        environment_config=environment_config,
        controller_config=controller_config,
        selector_config=selector_config,
        event=familiar_event,
        training_scenes=training_scenes,
    )
    run_id, run_directory = _new_run_directory()
    supervised_checkpoint = run_directory / "supervised-q.pt"
    supervised_metrics = train_supervised_selector(
        dataset_directory=dataset_directory,
        checkpoint_path=supervised_checkpoint,
        config=config,
        profile=profile,
        seed=int(profile_config["training_seed_values"][0]),
    )
    supervised = SupervisedSelector(supervised_checkpoint, split["checksum_sha256"])
    ppo_training: dict[str, Any] = {}
    ppo_checkpoints: dict[str, Path] = {}
    total_ppo_training_steps = 0
    for training_seed in profile_config["training_seed_values"]:
        for ablation, intervention_cost in (("cost_0p01", float(selector_config["intervention_cost"])), ("cost_0", 0.0)):
            key = f"seed_{int(training_seed)}_{ablation}"
            checkpoint_path = run_directory / f"ppo-{key}.pt"
            metrics = train_ppo_selector(
                dataset_directory=dataset_directory,
                checkpoint_path=checkpoint_path,
                environment_config=environment_config,
                controller_config=controller_config,
                selector_config=selector_config,
                ppo_config=config["ppo"],
                event=familiar_event,
                total_environment_steps=int(profile_config["ppo_environment_steps"]),
                training_seed=int(training_seed),
                intervention_cost=intervention_cost,
                profile=profile,
            )
            ppo_training[key] = metrics
            ppo_checkpoints[key] = checkpoint_path
            total_ppo_training_steps += int(metrics["actual_environment_transitions"])

    selected_roots = select_fresh_train_roots(
        dataset_directory,
        int(profile_config["evaluation_root_count"]),
        str(selector_config["evaluation_root_salt"]),
    )
    predictor, planner_settings, dynamics_sha256 = _planner_for_phase07()
    loaded_ppo = {
        key: PPOSelector(path, split["checksum_sha256"]) for key, path in ppo_checkpoints.items()
    }
    # Reload reproducibility: repeated deterministic actions on the same initial input must agree.
    probe_environment = _make_selector_env(
        environment_config,
        controller_config,
        selector_config,
        event=None,
        intervention_cost=float(selector_config["intervention_cost"]),
    )
    try:
        probe_observation, _ = probe_environment.reset(seed=int(selected_roots[0]["seed"]))
        q_before = supervised.act(probe_observation)
        q_before_values = supervised.q_values(probe_observation)
        q_after = SupervisedSelector(supervised_checkpoint, split["checksum_sha256"]).act(probe_observation)
        q_after_values = SupervisedSelector(supervised_checkpoint, split["checksum_sha256"]).q_values(
            probe_observation
        )
        q_reload_max_abs_error = float(np.max(np.abs(q_before_values - q_after_values)))
        if q_reload_max_abs_error > 1e-8:
            raise SelectorError("Supervised Q values changed after loading the saved checkpoint.")
        ppo_replay = {}
        for key, path in ppo_checkpoints.items():
            first = loaded_ppo[key].act(probe_observation)
            first_logits = loaded_ppo[key].policy_logits(probe_observation)
            reloaded = PPOSelector(path, split["checksum_sha256"])
            second = reloaded.act(probe_observation)
            second_logits = reloaded.policy_logits(probe_observation)
            logits_error = float(np.max(np.abs(first_logits - second_logits)))
            ppo_replay[key] = {
                "action_before_reload": first,
                "action_after_reload": second,
                "max_abs_logit_error": logits_error,
                "matched": first == second and logits_error <= 1e-8,
            }
            if first != second or logits_error > 1e-8:
                raise SelectorError(f"PPO checkpoint {key} did not reproduce its deterministic action after reload.")
        if q_before != q_after:
            raise SelectorError("Supervised checkpoint did not reproduce its deterministic action after reload.")
    finally:
        probe_environment.close()

    evaluation_rows: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    policies = ["A_scripted_baseline", "B_fixed_retry", "phase07_planner", "supervised_q", *loaded_ppo]
    for root in selected_roots:
        for condition, event in (("clean", None), ("familiar_disturbed", familiar_event)):
            for policy in policies:
                row, trace = _evaluate_episode(
                    policy_name=policy,
                    root=root,
                    condition=condition,
                    event=event,
                    environment_config=environment_config,
                    controller_config=controller_config,
                    selector_config=selector_config,
                    supervised=supervised,
                    ppo=loaded_ppo.get(policy),
                    predictor=predictor,
                    planner_settings=planner_settings,
                )
                evaluation_rows.append(row)
                traces.extend(trace)
    if not evaluation_rows:
        raise SelectorError("Phase 11 paired evaluation produced no assigned episodes.")
    report_path = run_directory / "phase11-report.json"
    episodes_path = run_directory / "phase11-episodes.csv"
    traces_path = run_directory / "phase11-traces.csv"
    _write_rows_csv(episodes_path, evaluation_rows)
    _write_rows_csv(traces_path, traces)
    summary = _summarize_policies(evaluation_rows, selector_config)
    total_evaluation_steps = sum(int(row.get("environment_steps", 0)) for row in evaluation_rows)
    report = {
        "schema_id": "rewind-phase11-optional-skill-selector-pilot-v1",
        "status": "PRELIMINARY_PILOT",
        "phase_boundary": "optional selector experiment only; the frozen Phase 09 benchmark was not modified or rerun",
        "official_validation_or_test_opened": False,
        "consumed_phase09_test_cohort_reused": False,
        "profile": profile,
        "training_only_split_checksum_sha256": split["checksum_sha256"],
        "dataset": str(Path(dataset_directory).resolve().relative_to(PROJECT_ROOT)),
        "wrapper_checks": environment_checks,
        "observation_contract": {
            "physical_features": list(FEATURE_ALLOWLIST),
            "physical_feature_count": FEATURE_COUNT,
            "recent_states": HISTORY_LENGTH,
            "recent_commands": HISTORY_LENGTH,
            "controller_stage_and_skill_phase": True,
            "feasibility_mask": True,
            "time_remaining": True,
            "online_visibility": "current and prior public FetchState features plus prior requested commands only",
            "excluded": ["event schedule", "seed/root IDs", "future observations", "applied-action truth", "success labels", "simulator internals"],
            "fixed_decision_interval_steps": int(selector_config["decision_interval_steps"]),
            "relative_motion_trigger": {
                "displacement_m": float(selector_config["trigger_displacement_m"]),
                "sustained_steps": int(selector_config["trigger_sustain_steps"]),
                "cooldown_steps": int(selector_config["trigger_cooldown_steps"]),
            },
            "maximum_interventions": int(selector_config["maximum_interventions"]),
            "intervention_cooldown_steps": int(selector_config["intervention_cooldown_steps"]),
            "invalid_action_handling": "map invalid discrete choices to CONTINUE and count them",
            "episode_deadline_steps": int(environment_config.max_episode_steps),
            "terminal_reward": "+1 for original study success, -1 otherwise; no time-limit extension",
            "intervention_cost": float(selector_config["intervention_cost"]),
        },
        "supervised_selector": {
            "classification": "supervised action-value prediction, not reinforcement learning",
            "training": supervised_metrics,
            "counterfactual_source": "Phase 04 training-split baseline/reactive paired episodes only",
            "limitations": "only CONTINUE and the first reactive skill observed in a pair are labeled; unsupported skills are masked",
            "deterministic_reload_action_match": q_before == q_after,
            "deterministic_reload_max_abs_q_error": q_reload_max_abs_error,
        },
        "ppo_training": {
            "workers": 1,
            "device": "cpu",
            "fixed_budget_per_checkpoint": int(profile_config["ppo_environment_steps"]),
            "actual_total_training_transitions": total_ppo_training_steps,
            "training_seed_count": len(profile_config["training_seed_values"]),
            "intervention_penalty_ablation": [0.01, 0.0],
            "checkpoints": ppo_training,
            "deterministic_reload_action_checks": ppo_replay,
            "pilot_does_not_establish_convergence": True,
        },
        "paired_fresh_roots": selected_roots,
        "root_selection": {
            "allowed_split": "train",
            "salt": str(selector_config["evaluation_root_salt"]),
            "excludes_all_collected_dataset_roots": True,
            "excludes_development_and_reserved_seed_lists": True,
            "goal_filtering_or_replacement": False,
            "conditions": ["clean", "familiar_disturbed"],
            "familiar_disturbance_matches_frozen_phase09_recipe": True,
            "test_and_heldout_disturbance_roots_not_used": True,
        },
        "phase07_planner": {
            "implementation": "Phase 07 learned ranker called at the same relative-motion trigger (E-like trigger parity)",
            "dynamics_checkpoint_sha256": dynamics_sha256,
            "simulator_free_ranking": True,
        },
        "primary_outcome_definition": "original Phase 01/09 measured-lift plus final five consecutive in-goal states",
        "analysis_by_policy": summary,
        "episodes_assigned": len(evaluation_rows),
        "episodes_completed": sum(row.get("status") == "completed" for row in evaluation_rows),
        "technical_failures": sum(bool(row.get("technical_failure")) for row in evaluation_rows),
        "censored_episodes": sum(bool(row.get("censored")) for row in evaluation_rows),
        "time_limit_truncated_episodes": sum(bool(row.get("time_limit_truncated")) for row in evaluation_rows),
        "environment_steps": {
            "ppo_training": total_ppo_training_steps,
            "random_policy_smoke": int(environment_checks["random_policy_steps"]),
            "paired_evaluation": total_evaluation_steps,
            "all_phase11_simulator_transitions": total_ppo_training_steps
            + int(environment_checks["random_policy_steps"])
            + total_evaluation_steps,
        },
        "training_runtime_seconds": {
            "supervised_q": float(supervised_metrics["training_seconds"]),
            "ppo_sum": float(sum(value["training_seconds"] for value in ppo_training.values())),
            "ppo_environment_steps_per_wall_second": float(
                total_ppo_training_steps / max(sum(value["training_seconds"] for value in ppo_training.values()), 1e-9)
            ),
        },
        "evaluation_policy_names": policies,
        "artifacts": {
            "report": report_path.name,
            "raw_episode_rows": episodes_path.name,
            "step_traces": traces_path.name,
            "supervised_checkpoint": supervised_checkpoint.name,
            "ppo_checkpoints": [path.name for path in ppo_checkpoints.values()],
        },
        "limitations": [
            "Phase 09 is still partial: official validation/calibration data is absent and its single-use test cohort was already exposed; this pilot does not read or reuse it.",
            "Phase 11 evaluation roots are fresh within the training-assigned pool but are not an untouched confirmatory cohort.",
            "The supervised model has paired outcomes for only the observed reactive action and CONTINUE, not full action coverage.",
            "Small smoke/pilot budgets do not establish PPO convergence or generalization; the planner may exceed the 40 ms control period.",
            "No held-out force cohort, hardware transfer, continuous low-level RL, or convergence claim is included.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    manifest = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": "python -m rewind.rl_selector pilot",
        "profile": profile,
        "seed": int(profile_config["training_seed_values"][0]),
        "versions": {"python": platform.python_version(), **_package_versions()},
        "status": "PRELIMINARY_PILOT",
        "result": {
            "episodes_assigned": len(evaluation_rows),
            "technical_failures": report["technical_failures"],
            "all_phase11_simulator_transitions": report["environment_steps"]["all_phase11_simulator_transitions"],
        },
        "artifact_paths": [
            str(report_path.relative_to(PROJECT_ROOT)),
            str(episodes_path.relative_to(PROJECT_ROOT)),
            str(traces_path.relative_to(PROJECT_ROOT)),
            str(supervised_checkpoint.relative_to(PROJECT_ROOT)),
            *[str(path.relative_to(PROJECT_ROOT)) for path in ppo_checkpoints.values()],
        ],
    }
    manifest_path = run_directory / "run.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report, run_directory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rewind.rl_selector",
        description="Optional CPU Phase 11 discrete recovery-skill selector experiment",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    pilot = subcommands.add_parser("pilot", help="run wrapper checks, supervised Q, PPO ablation, and paired train-root pilot")
    pilot.add_argument("--profile", choices=("smoke", "pilot"), default="smoke")
    pilot.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    pilot.add_argument("--rl-config", type=Path, default=DEFAULT_CONFIG)
    arguments = parser.parse_args(argv)
    try:
        report, run_directory = run_phase11_pilot(
            dataset_directory=arguments.dataset,
            profile=arguments.profile,
            config_path=arguments.rl_config,
        )
        print(f"REWIND Phase 11: {report['status']}")
        print(f"Episodes: {report['episodes_assigned']}; technical failures: {report['technical_failures']}")
        print(f"Artifacts: {run_directory.relative_to(PROJECT_ROOT)}")
        return 0 if report["technical_failures"] == 0 else 1
    except (SelectorError, OSError, ValueError, RuntimeError) as error:
        print(f"REWIND Phase 11 failed: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

