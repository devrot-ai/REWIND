"""Fresh-root diagnosis of the learned REWIND planner; never runs Phase 09 test roots."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import tomllib
import uuid
from typing import Any, Mapping, Sequence

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

from rewind.benchmark import (
    Scenario,
    _contact_body_ids,
    _object_finger_contact,
    _run_episode,
    _versions,
    verify_frozen_inputs,
)
from rewind.config import load_config
from rewind.control_config import load_controller_config
from rewind.controller import ScriptedFetchController
from rewind.disturbance import DisturbanceEvent, DisturbanceExecutor
from rewind.dynamics import DynamicsPredictor, load_predictor
from rewind.episode_store import LossLabelConfig, feature_vector, verify_split_manifest
from rewind.environment import make_environment
from rewind.planner import PlannerSettings, eligible_skills, rank_counterfactual_actions
from rewind.planner_evaluator import _study_success
from rewind.recovery import RecoverySkill, SkillName
from rewind.risk import load_risk_predictor
from rewind.simulator import SimulatorAdapter, SimulatorSnapshot
from rewind.state import FetchState


SCHEMA_ID = "rewind-planner-diagnosis-report-v1"
SPLIT_SCHEMA_ID = "rewind-finish02-root-split-v1"
CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "planner-diagnosis-v1.toml"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
POLICY_ORDER = ("A", "B", "C", "D", "E", "D2")
CONDITIONS = ("clean", "familiar_disturbed")
HORIZONS = (1, 5, 10, 20)


class PlannerDiagnosisError(RuntimeError):
    """Raised when diagnosis inputs or replay invariants fail closed."""


def _canonical_sha256(document: Mapping[str, Any]) -> str:
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, document: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, destination)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    serialized = "".join(
        json.dumps(dict(row), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for row in rows
    )
    temporary.write_text(serialized, encoding="utf-8", newline="\n")
    os.replace(temporary, destination)


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return value


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    columns = sorted({str(key) for row in rows for key in row})
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(value) for key, value in row.items()})
    os.replace(temporary, destination)


def _stable_group(seed: int, config: Mapping[str, Any]) -> str:
    digest = hashlib.sha256(f"{config['split_salt']}|{seed}".encode("ascii")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    diagnosis_end = int(config["diagnosis_bucket_percent"])
    validation_end = diagnosis_end + int(config["validation_bucket_percent"])
    if bucket < diagnosis_end:
        return "diagnosis"
    if bucket < validation_end:
        return "validation"
    return "sealed_unopened"


def build_root_split_manifest(config: Mapping[str, Any]) -> dict[str, Any]:
    """Assign every candidate root before any simulator reset or variant generation."""
    start = int(config["candidate_seed_start"])
    count = int(config["candidate_seed_count"])
    diagnosis_percent = int(config["diagnosis_bucket_percent"])
    validation_percent = int(config["validation_bucket_percent"])
    if count <= 0 or diagnosis_percent <= 0 or validation_percent <= 0 or diagnosis_percent + validation_percent >= 100:
        raise PlannerDiagnosisError("Seed-pool size and disjoint split percentages are invalid.")
    assignments = [
        {
            "root_scene_id": f"finish02-root-{seed}",
            "seed": seed,
            "group": _stable_group(seed, config),
        }
        for seed in range(start, start + count)
    ]
    groups = {name: [row["root_scene_id"] for row in assignments if row["group"] == name]
              for name in ("diagnosis", "validation", "sealed_unopened")}
    if set(groups["diagnosis"]) & set(groups["validation"]):
        raise PlannerDiagnosisError("Fresh diagnosis and validation roots overlap.")
    unsigned = {
        "schema_id": SPLIT_SCHEMA_ID,
        "mapping": "sha256(split_salt + '|' + decimal_seed), first 32 bits modulo 100",
        "candidate_seed_start": start,
        "candidate_seed_count": count,
        "split_salt": str(config["split_salt"]),
        "diagnosis_bucket_percent": diagnosis_percent,
        "validation_bucket_percent": validation_percent,
        "assignments": assignments,
        "group_counts": {name: len(ids) for name, ids in groups.items()},
        "groups": groups,
    }
    return {**unsigned, "checksum_sha256": _canonical_sha256(unsigned)}


def _historical_seed_ranges(ledger: Mapping[str, Any]) -> list[dict[str, Any]]:
    historical = ledger["historical"]
    return [
        {"source_field": name, "start_inclusive": int(bounds[0]), "end_exclusive": int(bounds[1])}
        for name, bounds in (
            ("phase01_development_attempt_range", historical["phase01_development_attempt_range"]),
            ("phase01_evaluation_attempt_range", historical["phase01_evaluation_attempt_range"]),
            ("phase04_phase05_phase06_phase07_phase08_phase09_phase11_root_pool", historical["phase04_phase05_phase06_phase07_phase08_phase09_phase11_root_pool"]),
            ("phase04_heldout_disturbance_root_range", historical["phase04_heldout_disturbance_root_range"]),
            ("v2_development_candidate_seed_range", ledger["v2_development"]["candidate_seed_range"]),
            ("v2_final_reserved_disturbance_range", ledger["v2_final_reserved"]["fresh_disturbance_seed_range"]),
        )
    ]


def _assert_fresh_seed_namespace(seed: int, known_ranges: Sequence[Mapping[str, Any]]) -> None:
    conflicts = [
        row for row in known_ranges
        if int(row["start_inclusive"]) <= seed < int(row["end_exclusive"])
    ]
    if conflicts:
        raise PlannerDiagnosisError(
            f"Candidate seed {seed} overlaps historical namespace(s): "
            f"{[row['source_field'] for row in conflicts]}"
        )


def _build_immutable_seed_ledger(
    project_root: Path,
    diagnosis_config: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    root = Path(project_root).resolve()
    paths = (
        root / "configs" / "study-v2-seeds.json",
        root / "configs" / "development_seeds.json",
        root / "configs" / "evaluation_seeds.json",
    )
    documents: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for path in paths:
        if not path.is_file():
            raise PlannerDiagnosisError(f"Seed provenance source is missing: {path}.")
        relative = str(path.relative_to(root)).replace("\\", "/")
        documents[relative] = json.loads(path.read_text(encoding="utf-8"))
        hashes[relative] = _sha256_file(path)
    history = documents["configs/study-v2-seeds.json"]
    if history.get("schema_id") != "rewind-study-v2-seed-ledger-v1":
        raise PlannerDiagnosisError("Unrecognized historical Study-v2 seed ledger schema.")
    for relative in ("configs/development_seeds.json", "configs/evaluation_seeds.json"):
        recipe = documents[relative]
        accepted = {int(seed) for seed in recipe.get("accepted_seed_ids", [])}
        rejected = {int(seed) for seed in recipe.get("rejected_seed_ids", [])}
        if accepted & rejected or len(accepted | rejected) != int(recipe.get("attempted", -1)):
            raise PlannerDiagnosisError(f"Historical seed recipe is internally inconsistent: {relative}.")
        start = int(recipe["start_seed"])
        end = start + int(recipe["attempted"])
        if any(seed < start or seed >= end for seed in accepted | rejected):
            raise PlannerDiagnosisError(f"Historical seed recipe lists an ID outside its attempt range: {relative}.")
    known_ranges = _historical_seed_ranges(history)
    start = int(diagnosis_config["candidate_seed_start"])
    end = start + int(diagnosis_config["candidate_seed_count"])
    overlaps = [
        row["source_field"] for row in known_ranges
        if start < int(row["end_exclusive"]) and int(row["start_inclusive"]) < end
    ]
    if overlaps:
        raise PlannerDiagnosisError(f"Finish 02 seed pool overlaps historical namespaces: {overlaps}.")
    split_manifest = build_root_split_manifest(diagnosis_config)
    split_unsigned = {
        key: value for key, value in split_manifest.items() if key != "checksum_sha256"
    }
    split_unsigned["historical_seed_ledger_sha256"] = hashes["configs/study-v2-seeds.json"]
    split_manifest = {**split_unsigned, "checksum_sha256": _canonical_sha256(split_unsigned)}
    unsigned_ledger = {
        "schema_id": "rewind-finish02-immutable-seed-ledger-v1",
        "historical_sources": {
            relative: {"sha256": hashes[relative], "document": documents[relative]}
            for relative in sorted(documents)
        },
        "historical_namespace_ranges": known_ranges,
        "phase09_exposed_root_rule": history["historical"]["phase09_test_root_exposure"],
        "phase11_additional_train_roots": history["historical"]["phase11_additional_train_roots"],
        "previous_experiment_scope": history["source_note"],
        "finish02_candidate_range": {"start_inclusive": start, "end_exclusive": end},
        "finish02_root_split_manifest": split_manifest,
        "finish02_development_validation_and_sealed_roots_are_grouped_before_reset": True,
        "sealed_roots_simulated": False,
        "overlap_check_passed": True,
    }
    immutable_ledger = {**unsigned_ledger, "checksum_sha256": _canonical_sha256(unsigned_ledger)}
    return split_manifest, immutable_ledger


def _screen_roots(
    *,
    environment_config: Any,
    split_manifest: Mapping[str, Any],
    count_by_group: Mapping[str, int],
    airborne_goal_lift_m: float,
    historical_ranges: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    selected: dict[str, list[dict[str, Any]]] = {name: [] for name in count_by_group}
    screened: list[dict[str, Any]] = []
    assignments = split_manifest["assignments"]
    environment = make_environment(environment_config)
    try:
        dt = float(environment.unwrapped.dt)
        for assignment in assignments:
            group = str(assignment["group"])
            if group not in selected or len(selected[group]) >= int(count_by_group[group]):
                continue
            seed = int(assignment["seed"])
            _assert_fresh_seed_namespace(seed, historical_ranges)
            observation, _ = environment.reset(seed=seed)
            state = FetchState.from_observation(observation, dt)
            lift = float(state.desired_goal[2] - state.object_position[2])
            eligible = lift >= airborne_goal_lift_m
            row = {
                **assignment,
                "pre_action_goal_lift_m": lift,
                "airborne_goal_eligible": bool(eligible),
                "screening_used_only_reset_observation": True,
            }
            screened.append(row)
            if eligible:
                selected[group].append(
                    {
                        **row,
                        "initial_observation_features": feature_vector(state).astype(float).tolist(),
                        "initial_object_position_m": state.object_position.astype(float).tolist(),
                        "desired_goal_position_m": state.desired_goal.astype(float).tolist(),
                    }
                )
        missing = {name: int(count_by_group[name]) - len(selected[name]) for name in selected
                   if len(selected[name]) != int(count_by_group[name])}
        if missing:
            raise PlannerDiagnosisError(
                f"Fresh seed pool did not yield the predeclared eligible root count: {missing}. "
                "Increase the pool before any policy outcomes are inspected."
            )
    finally:
        environment.close()
    return selected, screened


def _load_frozen_inputs(root: Path) -> tuple[Any, Any, Mapping[str, Any], DynamicsPredictor, Any, Mapping[str, Any], PlannerSettings, dict[str, Any]]:
    from rewind.benchmark import _read_toml

    protocol_path = root / "configs" / "benchmark.toml"
    frozen_check = verify_frozen_inputs(root, protocol_path, allow_missing_research_assets=False)
    protocol = _read_toml(protocol_path)
    environment_config = load_config(root / "configs" / "default.toml")
    controller_config = load_controller_config(root / "configs" / "controller.toml")
    dynamics_path = root / str(protocol["models"]["dynamics_checkpoint"])
    risk_path = root / str(protocol["models"]["risk_checkpoint"])
    if _sha256_file(dynamics_path) != protocol["models"]["dynamics_checkpoint_sha256"]:
        raise PlannerDiagnosisError("Pinned dynamics checkpoint hash differs from the frozen protocol.")
    if _sha256_file(risk_path) != protocol["models"]["risk_checkpoint_sha256"]:
        raise PlannerDiagnosisError("Pinned warning checkpoint hash differs from the frozen protocol.")
    predictor, dynamics_checkpoint = load_predictor(dynamics_path)
    risk_checkpoint, risk_networks = load_risk_predictor(risk_path)
    split_path = root / str(protocol["models"]["dataset"]) / "splits.json"
    split_document = json.loads(split_path.read_text(encoding="utf-8"))
    if not verify_split_manifest(split_document):
        raise PlannerDiagnosisError("Pinned training split failed its canonical manifest integrity check.")
    split_sha = str(split_document["checksum_sha256"])
    if split_sha != protocol["models"]["split_checksum_sha256"]:
        raise PlannerDiagnosisError("Pinned training split differs from the frozen checkpoint protocol.")
    if (
        dynamics_checkpoint.get("frozen_split_checksum_sha256") != split_sha
        or risk_checkpoint.get("frozen_split_checksum_sha256") != split_sha
    ):
        raise PlannerDiagnosisError("Loaded checkpoints do not reference the frozen training split.")
    planner_fields = set(PlannerSettings.__dataclass_fields__)
    base_settings = PlannerSettings(**{
        key: value for key, value in protocol["planner"].items() if key in planner_fields
    })
    return (
        environment_config,
        controller_config,
        protocol,
        predictor,
        risk_checkpoint,
        risk_networks,
        base_settings,
        {
            "frozen_input_check": frozen_check,
            "dynamics_checkpoint": str(dynamics_path.relative_to(root)),
            "dynamics_checkpoint_sha256": _sha256_file(dynamics_path),
            "risk_checkpoint": str(risk_path.relative_to(root)),
            "risk_checkpoint_sha256": _sha256_file(risk_path),
            "training_split_sha256": split_sha,
            "dynamics_model": predictor.model_type,
            "risk_models": sorted(risk_networks),
        },
    )


def _disturbance(config: Mapping[str, Any], condition: str) -> DisturbanceEvent | None:
    if condition == "clean":
        return None
    if condition != "familiar_disturbed":
        raise PlannerDiagnosisError(f"Unsupported predeclared scenario condition: {condition}.")
    row = config["disturbance"]
    return DisturbanceEvent(
        kind=str(row["kind"]),
        start_step=int(row["start_step"]),
        duration_steps=int(row["duration_steps"]),
        open_action=float(row["open_action"]),
    )


def _d2_planner_settings(base_settings: PlannerSettings, switching_weight: float) -> tuple[PlannerSettings, list[str]]:
    changed = replace(base_settings, switching_weight=float(switching_weight))
    changed_fields = [
        name for name, value in asdict(base_settings).items() if value != asdict(changed)[name]
    ]
    if changed_fields != ["switching_weight"]:
        raise PlannerDiagnosisError(f"D2 must alter only switching_weight, found changes: {changed_fields}.")
    return changed, changed_fields


def _collect_baseline_trajectory(
    *,
    root: Mapping[str, Any],
    condition: str,
    event: DisturbanceEvent | None,
    environment_config: Any,
    controller_config: Any,
    predictor: DynamicsPredictor,
    planner_settings: PlannerSettings,
    checkpoint_state_indices: Sequence[int],
    hold_steps: int,
    snapshot_paths: Mapping[int, Path],
) -> dict[str, Any]:
    """Record scripted A with full public features and a complete s[t] snapshot."""
    environment = make_environment(environment_config)
    observations: list[np.ndarray] = []
    requested_actions: list[np.ndarray] = []
    applied_actions: list[np.ndarray] = []
    rewards: list[float] = []
    contacts: list[bool] = []
    checkpoints: dict[int, dict[str, Any]] = {}
    try:
        observation, _ = environment.reset(seed=int(root["seed"]))
        simulator = environment.unwrapped
        dt = float(simulator.dt)
        state = FetchState.from_observation(observation, dt)
        controller = ScriptedFetchController(
            controller_config, state, environment.action_space, float(simulator.distance_threshold)
        )
        schedule = () if event is None else (event,)
        executor = DisturbanceExecutor(simulator, environment.action_space, schedule)
        adapter = SimulatorAdapter(environment, environment_config)
        object_id, finger_ids = _contact_body_ids(simulator)
        observations.append(feature_vector(state).copy())
        contacts.append(_object_finger_contact(simulator, object_id, finger_ids))
        action_prefix: list[np.ndarray] = []
        for state_index in range(int(environment_config.max_episode_steps)):
            controller.observe(state)
            if state_index in checkpoint_state_indices:
                snapshot_path = Path(snapshot_paths[state_index])
                snapshot = adapter.capture(
                    seed=int(root["seed"]),
                    last_observation=observation,
                    controller=controller,
                    pending_actions=executor.pending_actions,
                    action_prefix=np.asarray(action_prefix, dtype=np.float32).reshape((-1, 4)),
                    disturbance_schedule=schedule,
                )
                snapshot_path.parent.mkdir(parents=True, exist_ok=True)
                snapshot.save(snapshot_path)
                history = np.asarray(observations[-predictor.history_length :], dtype=np.float32)
                past = np.asarray(
                    requested_actions[-max(0, len(history) - 1) :], dtype=np.float32
                ).reshape((-1, 4))
                checkpoint_eligible = [
                    skill.value
                    for skill in eligible_skills(
                        state,
                        controller,
                        int(environment_config.max_episode_steps) - state_index,
                        interventions_allowed=True,
                    )
                ]
                ranked = rank_counterfactual_actions(
                    initial_observations=history,
                    previous_requested_actions=past,
                    controller=controller,
                    action_space=environment.action_space,
                    predictor=predictor,
                    remaining_steps=int(environment_config.max_episode_steps) - state_index,
                    previous_skill=SkillName.CONTINUE,
                    active_skill=None,
                    candidate_names=tuple(SkillName(name) for name in checkpoint_eligible),
                    interventions_allowed=True,
                    settings=planner_settings,
                )
                checkpoint_rank = {
                    "chosen_skill": ranked.chosen_skill,
                    "fallback_used": ranked.fallback_used,
                    "fallback_reason": ranked.fallback_reason,
                    "ranking_horizon_steps": ranked.ranking_horizon_steps,
                    "candidates": [asdict(candidate) for candidate in ranked.candidates],
                }
                checkpoints[state_index] = {
                    "snapshot": snapshot,
                    "snapshot_path": str(snapshot_path),
                    "eligible_skills": checkpoint_eligible,
                    "rank": checkpoint_rank,
                }
            action = controller.act(state)
            transition, requested, applied = executor.step(environment, action, state_index + 1)
            next_observation, reward, terminated, truncated, _ = transition
            next_state = FetchState.from_observation(next_observation, dt)
            requested_actions.append(np.asarray(requested, dtype=np.float32).copy())
            applied_actions.append(np.asarray(applied, dtype=np.float32).copy())
            rewards.append(float(reward))
            observations.append(feature_vector(next_state).copy())
            contacts.append(_object_finger_contact(simulator, object_id, finger_ids))
            action_prefix.append(np.asarray(requested, dtype=np.float32).copy())
            state, observation = next_state, next_observation
            controller.observe(state)
            if terminated or truncated:
                break
        missing_checkpoints = set(int(index) for index in checkpoint_state_indices) - set(checkpoints)
        if missing_checkpoints:
            raise PlannerDiagnosisError(f"Episode ended before matched snapshot boundaries: {sorted(missing_checkpoints)}.")
        return {
            "root_scene_id": str(root["root_scene_id"]),
            "seed": int(root["seed"]),
            "condition": condition,
            "observations": np.asarray(observations, dtype=np.float32),
            "requested_actions": np.asarray(requested_actions, dtype=np.float32).reshape((-1, 4)),
            "applied_actions": np.asarray(applied_actions, dtype=np.float32).reshape((-1, 4)),
            "rewards": np.asarray(rewards, dtype=np.float32),
            "contact_states": np.asarray(contacts, dtype=np.bool_),
            "study_success": _study_success(
                np.asarray(observations, dtype=np.float32),
                controller.has_lifted,
                hold_steps,
                float(simulator.distance_threshold),
            )[0],
            "controller_has_lifted": bool(controller.has_lifted),
            "checkpoints": checkpoints,
        }
    finally:
        environment.close()


def _verify_snapshot_replay(
    *,
    snapshot: SimulatorSnapshot,
    snapshot_path: Path,
    environment_config: Any,
    expected_features: np.ndarray,
) -> dict[str, Any]:
    environment = make_environment(environment_config)
    try:
        adapter = SimulatorAdapter(environment, environment_config)
        restored = adapter.restore(snapshot, method="action_prefix_replay")
        actual = feature_vector(FetchState.from_observation(restored, float(environment.unwrapped.dt)))
        max_feature_error = float(np.max(np.abs(actual - expected_features)))
        if not np.allclose(actual, expected_features, rtol=0.0, atol=1e-8):
            raise PlannerDiagnosisError("Snapshot action-prefix replay did not recover its public state boundary.")
        state = snapshot.metadata.get("controller_state")
        if not isinstance(state, dict) or state.get("stage") is None:
            raise PlannerDiagnosisError("Snapshot is missing the complete scripted-controller state.")
        return {
            "snapshot_path": str(snapshot_path),
            "snapshot_sha256": _sha256_file(snapshot_path),
            "restore_method": adapter.last_restore_method,
            "public_feature_max_abs_error": max_feature_error,
            "controller_state_restored": True,
            "pending_action_queue_shape": list(snapshot.arrays["pending_actions"].shape),
            "pending_action_queue_sha256": hashlib.sha256(
                np.ascontiguousarray(snapshot.arrays["pending_actions"]).tobytes()
            ).hexdigest(),
            "replay_parity": True,
        }
    finally:
        environment.close()


def _evaluate_candidate_fork(
    *,
    snapshot: SimulatorSnapshot,
    environment_config: Any,
    controller_config: Any,
    skill_name: str,
    hold_steps: int,
    expected_features: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Privileged offline fork. This function is not imported by the online ranker."""
    environment = make_environment(environment_config)
    trace: list[dict[str, Any]] = []
    try:
        adapter = SimulatorAdapter(environment, environment_config)
        observation = adapter.restore(snapshot, method="action_prefix_replay")
        state = FetchState.from_observation(observation, float(environment.unwrapped.dt))
        current_features = feature_vector(state)
        if not np.allclose(current_features, expected_features, rtol=0.0, atol=1e-8):
            raise PlannerDiagnosisError("Candidate fork began from a different snapshot state.")
        controller_state = snapshot.metadata.get("controller_state")
        if not isinstance(controller_state, dict):
            raise PlannerDiagnosisError("Snapshot omitted controller state required for branch evaluation.")
        controller = ScriptedFetchController(
            controller_config,
            state,
            environment.action_space,
            float(environment.unwrapped.distance_threshold),
        )
        controller.load_state_dict(controller_state)
        schedule = snapshot.metadata.get("disturbance_schedule", [])
        executor = DisturbanceExecutor(
            environment.unwrapped,
            environment.action_space,
            schedule,
            pending_actions=snapshot.arrays["pending_actions"],
        )
        action_prefix = snapshot.arrays["action_prefix"]
        # Study success is computed from full public positions; start with the actual checkpoint state.
        public_history = [expected_features.astype(np.float32).copy()]
        object_id, finger_ids = _contact_body_ids(environment.unwrapped)
        start_index = int(snapshot.metadata["step_counter"])
        maximum_steps = int(snapshot.metadata["maximum_episode_steps"])
        deadline = maximum_steps
        active_skill = None
        if skill_name != SkillName.CONTINUE.value:
            active_skill = RecoverySkill(
                SkillName(skill_name),
                controller,
                environment.action_space,
                state.object_relative_position,
                state,
            )
        skill_timeout_steps = 0 if active_skill is None else int(active_skill.timeout_steps)
        for control_step in range(start_index + 1, deadline + 1):
            state_index = control_step - 1
            remaining = deadline - state_index
            controller.observe(state)
            if active_skill is not None and not active_skill.done:
                requested_action = active_skill.act(state, remaining)
                executed_skill = active_skill.name.value
                executed_stage = active_skill.stage
            else:
                requested_action = controller.act(state)
                executed_skill = SkillName.CONTINUE.value
                executed_stage = controller.stage.value
            transition, requested, applied = executor.step(environment, requested_action, control_step)
            next_observation, reward, terminated, truncated, _ = transition
            next_state = FetchState.from_observation(next_observation, float(environment.unwrapped.dt))
            next_features = feature_vector(next_state)
            public_history.append(next_features.copy())
            trace.append(
                {
                    "state_index": control_step,
                    "time_seconds": float(control_step * environment.unwrapped.dt),
                    "skill": skill_name,
                    "executed_skill": executed_skill,
                    "executed_stage": executed_stage,
                    "controller_stage": controller.stage.value,
                    "requested_action": np.asarray(requested).astype(float).tolist(),
                    "applied_action": np.asarray(applied).astype(float).tolist(),
                    "gripper_position_m": next_features[0:3].astype(float).tolist(),
                    "cube_position_m": next_features[3:6].astype(float).tolist(),
                    "contact_evaluator_only": _object_finger_contact(
                        environment.unwrapped, object_id, finger_ids
                    ),
                    "reward": float(reward),
                }
            )
            state = next_state
            controller.observe(state)
            if active_skill is not None:
                active_skill.observe(state)
            if terminated or truncated:
                break
        success, final_hold_steps = _study_success(
            public_history,
            controller.has_lifted,
            hold_steps,
            float(environment.unwrapped.distance_threshold),
        )
        outcome = {
            "skill": skill_name,
            "study_success": bool(success),
            "final_hold_steps": int(final_hold_steps),
            "verified_lift_after_branch": bool(controller.has_lifted),
            "steps_from_checkpoint": len(trace),
            "deadline_absolute_step": deadline,
            "checkpoint_absolute_step": start_index,
            "skill_timeout_steps": skill_timeout_steps,
            "handoff_policy": "selected skill runs until done or its own configured timeout, then scripted baseline continues to the shared deadline",
            "restore_method": adapter.last_restore_method,
            "replay_parity": True,
            "action_prefix_length": int(action_prefix.shape[0]),
            "pending_action_queue_shape": list(snapshot.arrays["pending_actions"].shape),
        }
        return outcome, trace
    finally:
        environment.close()


def _loss_onset_from_trace(
    trace: Sequence[Mapping[str, Any]],
    initial_object_z_m: float,
    config: LossLabelConfig,
    minimum_lift_m: float,
    maximum_grasp_relative_drift_m: float,
) -> dict[str, Any]:
    ordered = sorted(trace, key=lambda row: int(row["state_index"]))
    lift_action = next(
        (index for index, row in enumerate(ordered) if str(row.get("executed_stage")) == "lift"),
        None,
    )
    if lift_action is None or lift_action == 0:
        return {"verified_lift_state_index": None, "loss_onset_state_index": None, "loss_confirmation_state_index": None}
    reference_row = ordered[lift_action - 1]
    reference = np.asarray(
        [reference_row["cube_x_m"] - reference_row["gripper_x_m"],
         reference_row["cube_y_m"] - reference_row["gripper_y_m"],
         reference_row["cube_z_m"] - reference_row["gripper_z_m"]],
        dtype=np.float64,
    )
    verified_lift_index: int | None = None
    # The first LIFT action was selected from the preceding state; only its next
    # observation can establish the verified-lift predicate.
    for row in ordered[lift_action:]:
        index = int(row["state_index"])
        relative = np.asarray(
            [row["cube_x_m"] - row["gripper_x_m"],
             row["cube_y_m"] - row["gripper_y_m"],
             row["cube_z_m"] - row["gripper_z_m"]],
            dtype=np.float64,
        )
        lift = float(row["cube_z_m"]) - float(initial_object_z_m)
        drift = float(np.linalg.norm(relative - reference))
        if lift >= minimum_lift_m and drift <= maximum_grasp_relative_drift_m:
            verified_lift_index = index
            break
    if verified_lift_index is None:
        return {"verified_lift_state_index": None, "loss_onset_state_index": None, "loss_confirmation_state_index": None}
    run_start: int | None = None
    run_length = 0
    for row in ordered:
        index = int(row["state_index"])
        if index <= verified_lift_index:
            continue
        relative = np.asarray(
            [row["cube_x_m"] - row["gripper_x_m"],
             row["cube_y_m"] - row["gripper_y_m"],
             row["cube_z_m"] - row["gripper_z_m"]],
            dtype=np.float64,
        )
        dropped = (
            reference[2] - relative[2] >= config.relative_drop_m
            and float(np.linalg.norm(relative - reference)) >= config.physical_separation_m
        )
        if dropped:
            if run_length == 0:
                run_start = index
            run_length += 1
            if run_length >= config.sustained_steps:
                return {
                    "verified_lift_state_index": verified_lift_index,
                    "loss_onset_state_index": run_start,
                    "loss_confirmation_state_index": index,
                    "loss_thresholds": config.to_dict(),
                }
        else:
            run_start = None
            run_length = 0
    return {
        "verified_lift_state_index": verified_lift_index,
        "loss_onset_state_index": None,
        "loss_confirmation_state_index": None,
        "loss_thresholds": config.to_dict(),
    }


def _trigger_summary(trace: Sequence[Mapping[str, Any]], policy: str, onset_index: int | None, deadline: int) -> dict[str, Any]:
    state_index: int | None = None
    trigger_kind = "none"
    for row in trace:
        if policy in {"C", "D", "D2"} and bool(row.get("warning_active")):
            state_index = int(row["state_index"]) - 1
            trigger_kind = "learned_warning_active"
            break
        if policy in {"B", "E"} and str(row.get("executed_skill")) != SkillName.CONTINUE.value:
            state_index = int(row["state_index"]) - 1
            trigger_kind = "reactive_skill_started"
            break
    return {
        "policy": policy,
        "first_trigger_state_index": state_index,
        "trigger_kind": trigger_kind,
        "trigger_relative_to_physical_loss_steps": None if state_index is None or onset_index is None else state_index - onset_index,
        "remaining_steps_at_first_trigger": None if state_index is None else max(0, deadline - state_index),
        "physical_loss_onset_state_index": onset_index,
    }


def _decision_execution_mismatches(trace: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    mismatches = []
    for row in trace:
        if not row.get("decision"):
            continue
        decision = json.loads(str(row["decision"]))
        selected = str(decision.get("proposed_skill"))
        executed = str(row.get("executed_skill"))
        if selected != executed:
            mismatches.append(
                {
                    "decision_state_index": int(row["state_index"]) - 1,
                    "selected_skill": selected,
                    "executed_skill": executed,
                }
            )
    return mismatches


def _intervention_diagnostics(
    *,
    row: Mapping[str, Any],
    trace: Sequence[Mapping[str, Any]],
    policy: str,
    settings: PlannerSettings,
    deadline: int,
) -> dict[str, Any]:
    decisions: list[dict[str, Any]] = []
    starts: list[dict[str, Any]] = []
    handoffs: list[int] = []
    prior_skill = SkillName.CONTINUE.value
    prior_stage: str | None = None
    fallback_decisions = 0
    for item in trace:
        if item.get("decision"):
            decision = json.loads(str(item["decision"]))
            decision_state = int(item["state_index"]) - 1
            decisions.append(
                {
                    "state_index": decision_state,
                    "remaining_steps": max(0, deadline - decision_state),
                    "proposed_skill": decision.get("proposed_skill"),
                    "fallback_used": bool(decision.get("fallback_used", False)),
                    "fallback_reason": decision.get("fallback_reason"),
                    "candidate_cost_terms": decision.get("candidates", []),
                    "eligible_skills": [candidate.get("skill") for candidate in decision.get("candidates", [])],
                    "ranking_horizon_steps": decision.get("ranking_horizon_steps"),
                    "configured_commitment_steps": settings.skill_commitment_steps,
                    "configured_cooldown_steps": settings.cooldown_steps,
                    "configured_replan_interval_steps": settings.replan_interval_steps,
                }
            )
            fallback_decisions += int(bool(decision.get("fallback_used", False)))
        current = str(item.get("executed_skill", SkillName.CONTINUE.value))
        action_state = int(item["state_index"]) - 1
        if current != SkillName.CONTINUE.value and prior_skill == SkillName.CONTINUE.value:
            starts.append(
                {
                    "state_index": action_state,
                    "skill": current,
                    "minimum_commitment_target_state_index": min(deadline, action_state + settings.skill_commitment_steps),
                    "commitment_is_not_forced_handoff": True,
                    "triggering_decision": next(
                        (decision for decision in reversed(decisions) if decision["state_index"] <= action_state), None
                    ),
                }
            )
        elif (
            current != SkillName.CONTINUE.value
            and current == prior_skill
            and str(item.get("executed_stage")) == "settle"
            and prior_stage != "settle"
        ):
            starts.append(
                {
                    "state_index": action_state,
                    "skill": current,
                    "restart_detected_from_stage_reset": True,
                    "minimum_commitment_target_state_index": min(deadline, action_state + settings.skill_commitment_steps),
                    "commitment_is_not_forced_handoff": True,
                    "triggering_decision": next(
                        (decision for decision in reversed(decisions) if decision["state_index"] <= action_state), None
                    ),
                }
            )
        elif current == SkillName.CONTINUE.value and prior_skill != SkillName.CONTINUE.value:
            handoffs.append(action_state)
        prior_skill = current
        prior_stage = str(item.get("executed_stage"))
    learned_decisions = len(decisions) - fallback_decisions
    execution_mismatches = _decision_execution_mismatches(trace)
    reported_interventions = int(row.get("intervention_count", len(starts)))
    repeated_retries = (
        max(0, reported_interventions - 1)
        if policy in {"B", "C"}
        else max(0, sum(start["skill"] == SkillName.RETRY_FROM_ABOVE.value for start in starts) - 1)
    )
    return {
        "policy": policy,
        "first_trigger": _trigger_summary(
            trace,
            policy,
            row.get("physical_loss_onset_state_index"),
            deadline,
        ),
        "intervention_starts": starts,
        "handoff_state_indices": handoffs,
        "decision_count": len(decisions),
        "fallback_decision_count": fallback_decisions,
        "learned_decision_count": learned_decisions,
        "fallback_share": None if not decisions else fallback_decisions / len(decisions),
        "replan_count": len(decisions),
        "reported_intervention_count": reported_interventions,
        "repeated_retry_count": repeated_retries,
        "decision_execution_mismatches": execution_mismatches,
        "decision_execution_mismatch_count": len(execution_mismatches),
        "configured_cooldown_steps": settings.cooldown_steps,
        "configured_replan_interval_steps": settings.replan_interval_steps,
        "configured_skill_commitment_steps": settings.skill_commitment_steps,
        "completion": {
            "study_success": row.get("study_success"),
            "verified_lift": row.get("verified_lift"),
            "steps": row.get("steps"),
            "deadline_steps": row.get("deadline_steps"),
            "censored": row.get("censored"),
            "technical_failure": row.get("technical_failure"),
        },
        "decisions": decisions,
    }


def _first_divergence(left: Sequence[Mapping[str, Any]], right: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def action_vector(row: Mapping[str, Any]) -> np.ndarray:
        value = row["requested_action"]
        return np.asarray(json.loads(value) if isinstance(value, str) else value, dtype=np.float64)

    def position_vector(row: Mapping[str, Any]) -> np.ndarray:
        if "gripper_position_m" in row:
            return np.asarray(list(row["gripper_position_m"]) + list(row["cube_position_m"]), dtype=np.float64)
        return np.asarray(
            [row["gripper_x_m"], row["gripper_y_m"], row["gripper_z_m"],
             row["cube_x_m"], row["cube_y_m"], row["cube_z_m"]],
            dtype=np.float64,
        )

    left_by_step = {int(row["state_index"]): row for row in left}
    right_by_step = {int(row["state_index"]): row for row in right}
    for state_index in sorted(set(left_by_step) & set(right_by_step)):
        a = left_by_step[state_index]
        b = right_by_step[state_index]
        action_a = action_vector(a)
        action_b = action_vector(b)
        action_error = float(np.max(np.abs(action_a - action_b)))
        position_a = position_vector(a)
        position_b = position_vector(b)
        position_error = float(np.max(np.abs(position_a - position_b)))
        if action_error > 1e-8 or position_error > 1e-8:
            return {
                "action_issued_at_state_index": state_index - 1,
                "next_observation_state_index": state_index,
                "requested_action_max_abs_difference": action_error,
                "position_max_abs_difference_m": position_error,
                "left_executed_skill": a.get("executed_skill"),
                "right_executed_skill": b.get("executed_skill"),
            }
    return {"divergence_found": False, "shared_trace_steps": len(set(left_by_step) & set(right_by_step))}


def _fixed_skill_replay_parity(
    *,
    actual_row: Mapping[str, Any],
    actual_trace: Sequence[Mapping[str, Any]],
    branch_outcome: Mapping[str, Any],
    branch_trace: Sequence[Mapping[str, Any]],
    checkpoint_state_index: int,
    stop_before_state_index: int | None = None,
) -> dict[str, Any]:
    """Require a fork to reproduce B when it starts from B's exact fixed-skill trigger."""
    actual_by_state = {
        int(row["state_index"]): row
        for row in actual_trace
        if int(row["state_index"]) > checkpoint_state_index
        and (stop_before_state_index is None or int(row["state_index"]) < stop_before_state_index)
    }
    branch_by_state = {
        int(row["state_index"]): row
        for row in branch_trace
        if stop_before_state_index is None or int(row["state_index"]) < stop_before_state_index
    }
    shared = sorted(set(actual_by_state) & set(branch_by_state))
    first_mismatch: dict[str, Any] | None = None
    maximum_action_error = 0.0
    maximum_position_error = 0.0
    for state_index in shared:
        actual = actual_by_state[state_index]
        branch = branch_by_state[state_index]
        actual_action = np.asarray(json.loads(str(actual["requested_action"])), dtype=np.float64)
        branch_action = np.asarray(branch["requested_action"], dtype=np.float64)
        action_error = float(np.max(np.abs(actual_action - branch_action)))
        actual_position = np.asarray(
            [actual["gripper_x_m"], actual["gripper_y_m"], actual["gripper_z_m"],
             actual["cube_x_m"], actual["cube_y_m"], actual["cube_z_m"]],
            dtype=np.float64,
        )
        branch_position = np.asarray(branch["gripper_position_m"] + branch["cube_position_m"], dtype=np.float64)
        position_error = float(np.max(np.abs(actual_position - branch_position)))
        maximum_action_error = max(maximum_action_error, action_error)
        maximum_position_error = max(maximum_position_error, position_error)
        if first_mismatch is None and (action_error > 1e-8 or position_error > 1e-8):
            first_mismatch = {
                "action_issued_at_state_index": state_index - 1,
                "next_observation_state_index": state_index,
                "requested_action_max_abs_difference": action_error,
                "position_max_abs_difference_m": position_error,
                "actual_B_executed_skill": actual.get("executed_skill"),
                "fork_executed_skill": branch.get("executed_skill"),
            }
    actual_states = sorted(actual_by_state)
    branch_states = sorted(branch_by_state)
    aligned_states = actual_states == branch_states
    full_outcome_comparable = stop_before_state_index is None
    outcome_match = (
        bool(actual_row.get("study_success")) == bool(branch_outcome.get("study_success"))
        if full_outcome_comparable else None
    )
    return {
        "checkpoint_state_index": int(checkpoint_state_index),
        "actual_B_skill_start_state_index": int(checkpoint_state_index),
        "first_divergent_next_observation_state_index": stop_before_state_index,
        "first_divergent_action_state_index": None if stop_before_state_index is None else stop_before_state_index - 1,
        "B_restarts_before_baseline_handoff": stop_before_state_index is not None,
        "full_episode_outcome_comparable": full_outcome_comparable,
        "shared_step_count": len(shared),
        "compared_B_trace_steps": len(actual_states),
        "compared_fork_trace_steps": len(branch_states),
        "B_full_trace_steps": len(actual_trace),
        "fork_full_trace_steps": len(branch_trace),
        "all_step_indices_aligned": aligned_states,
        "max_requested_action_abs_error": maximum_action_error,
        "max_gripper_cube_position_abs_error_m": maximum_position_error,
        "first_mismatch": first_mismatch,
        "actual_B_study_success": bool(actual_row.get("study_success")),
        "fork_study_success": bool(branch_outcome.get("study_success")),
        "study_outcome_matches": outcome_match,
        "fixed_skill_fork_matches_B_until_next_intervention": (
            aligned_states and first_mismatch is None and outcome_match is not False
        ),
    }


def _multistep_model_errors(
    *,
    trajectory: Mapping[str, Any],
    predictor: DynamicsPredictor,
    cohort: str,
    max_windows: int,
) -> list[dict[str, Any]]:
    observations = np.asarray(trajectory["observations"], dtype=np.float32)
    actions = np.asarray(trajectory["requested_actions"], dtype=np.float32)
    contacts = np.asarray(trajectory["contact_states"], dtype=np.bool_)
    max_horizon = max(HORIZONS)
    last_start = len(actions) - max_horizon
    if last_start < 0:
        return []
    start_indices = np.unique(
        np.linspace(0, last_start, min(int(max_windows), last_start + 1), dtype=np.int64)
    )
    rows: list[dict[str, Any]] = []
    for start in start_indices:
        history_start = max(0, int(start) - predictor.history_length + 1)
        initial = observations[history_start : int(start) + 1]
        past = actions[history_start : int(start)]
        forecast_actions = actions[int(start) : int(start) + max_horizon]
        rollout = predictor.rollout(initial, past, forecast_actions)
        for horizon in HORIZONS:
            cube_error = float(np.linalg.norm(rollout[horizon, 3:6] - observations[int(start) + horizon, 3:6]) * 100.0)
            gripper_error = float(np.linalg.norm(rollout[horizon, 0:3] - observations[int(start) + horizon, 0:3]) * 100.0)
            any_contact = bool(np.any(contacts[int(start) + 1 : int(start) + horizon + 1]))
            rows.append(
                {
                    "root_scene_id": trajectory["root_scene_id"],
                    "cohort": cohort,
                    "condition": trajectory["condition"],
                    "start_state_index": int(start),
                    "horizon_steps": horizon,
                    "cube_position_error_cm": cube_error,
                    "gripper_position_error_cm": gripper_error,
                    "contact_phase": "contact" if any_contact else "free_motion",
                    "contact_definition": "evaluator-only object0-to-finger contact in any transition through target horizon",
                    "future_requested_actions_supplied_for_scoring_only": True,
                    "future_applied_actions_used_as_model_input": False,
                    "disturbance_schedule_used_as_model_input": False,
                }
            )
    return rows


def _ratio(successes: int, total: int) -> dict[str, Any]:
    return {"successes": int(successes), "episodes": int(total), "rate": None if total == 0 else successes / total}


def _policy_summary(rows: Sequence[Mapping[str, Any]], diagnostics: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for cohort in ("diagnosis", "validation"):
        output[cohort] = {}
        for condition in CONDITIONS:
            output[cohort][condition] = {}
            for policy in POLICY_ORDER:
                assigned = [row for row in rows if row.get("cohort") == cohort and row.get("condition") == condition and row.get("policy") == policy]
                complete = [row for row in assigned if not row.get("technical_failure") and row.get("study_success") is not None]
                diag = [item for item in diagnostics if item["cohort"] == cohort and item["condition"] == condition and item["policy"] == policy]
                decisions = sum(int(item["decision_count"]) for item in diag)
                fallbacks = sum(int(item["fallback_decision_count"]) for item in diag)
                learned_decision_episodes = [item for item in diag if int(item["learned_decision_count"]) > 0]
                learned_successes = sum(
                    bool(item["completion"]["study_success"]) for item in learned_decision_episodes
                )
                planner_latencies = [float(value) for row in complete for value in row.get("planner_latency_ms", [])]
                clean_baseline_success_roots = {
                    str(row["root_scene_id"])
                    for row in rows
                    if row.get("cohort") == cohort
                    and row.get("condition") == "clean"
                    and row.get("policy") == "A"
                    and row.get("study_success") is True
                }
                avoidable = [
                    row for row in assigned
                    if row.get("condition") == "clean"
                    and str(row["root_scene_id"]) in clean_baseline_success_roots
                    and int(row.get("intervention_count", 0)) > 0
                ]
                avoidable_intervention_summary = (
                    {
                        "episodes": len(avoidable),
                        "baseline_success_roots": len(clean_baseline_success_roots),
                        "rate": None if not clean_baseline_success_roots else len(avoidable) / len(clean_baseline_success_roots),
                    }
                    if condition == "clean"
                    else {"not_applicable": "avoidable-intervention rate is defined on clean episodes only"}
                )
                output[cohort][condition][policy] = {
                    "success_all_assigned": _ratio(sum(bool(row["study_success"]) for row in complete), len(assigned)),
                    "technical_failures": sum(bool(row.get("technical_failure")) for row in assigned),
                    "censored": sum(bool(row.get("censored")) for row in assigned),
                    "interventions_total": sum(int(row.get("intervention_count", 0)) for row in complete),
                    "episodes_with_intervention": sum(int(int(row.get("intervention_count", 0)) > 0) for row in complete),
                    "avoidable_interventions_on_clean_A_successes": avoidable_intervention_summary,
                    "replans": decisions,
                    "fallback_decisions": fallbacks,
                    "fallback_share": None if decisions == 0 else fallbacks / decisions,
                    "episodes_with_actual_learned_decision": len(learned_decision_episodes),
                    "success_among_episodes_with_actual_learned_decision": _ratio(learned_successes, len(learned_decision_episodes)),
                    "planner_latency_p95_ms": None if not planner_latencies else float(np.percentile(planner_latencies, 95)),
                }
    return output


def _paired_comparisons(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    comparisons = {
        "C_minus_B_warning_effect_fixed_skill": ("C", "B"),
        "D_minus_E_warning_effect_learned_selection": ("D", "E"),
        "D_minus_C_selection_effect_learned_warning": ("D", "C"),
        "E_minus_B_selection_effect_reactive_trigger": ("E", "B"),
        "D2_minus_D_validation_switching_ablation": ("D2", "D"),
    }
    output: dict[str, Any] = {}
    for label, (first, second) in comparisons.items():
        output[label] = {}
        for cohort in ("diagnosis", "validation"):
            output[label][cohort] = {}
            for condition in CONDITIONS:
                matched: dict[str, dict[str, Mapping[str, Any]]] = {}
                for row in rows:
                    if row.get("cohort") == cohort and row.get("condition") == condition:
                        matched.setdefault(str(row["root_scene_id"]), {})[str(row["policy"])] = row
                pairs = [arms for arms in matched.values() if first in arms and second in arms and not arms[first].get("technical_failure") and not arms[second].get("technical_failure")]
                differences = [int(bool(pair[first]["study_success"])) - int(bool(pair[second]["study_success"])) for pair in pairs]
                output[label][cohort][condition] = {
                    "first_policy": first,
                    "second_policy": second,
                    "paired_root_count": len(pairs),
                    "first_successes": sum(bool(pair[first]["study_success"]) for pair in pairs),
                    "second_successes": sum(bool(pair[second]["study_success"]) for pair in pairs),
                    "paired_difference_percentage_points": None if not differences else float(np.mean(differences) * 100.0),
                    "per_root_success_difference": [
                        {"root_scene_id": root, "difference": int(bool(pair[first]["study_success"])) - int(bool(pair[second]["study_success"]))}
                        for root, pair in sorted(matched.items()) if first in pair and second in pair
                    ],
                }
    return output


def _ranking_metrics(outcomes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str, int], list[Mapping[str, Any]]] = {}
    for row in outcomes:
        groups.setdefault(
            (str(row["root_scene_id"]), str(row["condition"]), int(row.get("checkpoint_state_index", -1))), []
        ).append(row)
    pair_scores: list[float] = []
    regrets: list[float] = []
    top_accuracies: list[float] = []
    no_viable = 0
    decisions = 0
    for group in groups.values():
        score_by_skill = {str(row["skill"]): row for row in group if row.get("predicted_cost") is not None}
        if not score_by_skill:
            continue
        decisions += 1
        successful = [int(bool(row["study_success"])) for row in group]
        best_utility = max(successful, default=0)
        no_viable += int(best_utility == 0)
        ordered = sorted(score_by_skill.values(), key=lambda row: (float(row["predicted_cost"]), str(row["skill"])))
        chosen = ordered[0]
        regrets.append(float(best_utility - int(bool(chosen["study_success"]))))
        best_cost = float(ordered[0]["predicted_cost"])
        tied_top = [row for row in ordered if math.isclose(float(row["predicted_cost"]), best_cost, rel_tol=0.0, abs_tol=1e-9)]
        top_accuracies.append(float(max(int(bool(row["study_success"])) for row in tied_top) == best_utility))
        for index, left in enumerate(ordered):
            for right in ordered[index + 1 :]:
                cost_diff = float(left["predicted_cost"]) - float(right["predicted_cost"])
                utility_diff = int(bool(left["study_success"])) - int(bool(right["study_success"]))
                if abs(cost_diff) <= 1e-9 or utility_diff == 0:
                    pair_scores.append(0.5)
                else:
                    pair_scores.append(float((cost_diff < 0 and utility_diff > 0) or (cost_diff > 0 and utility_diff < 0)))
    return {
        "matched_checkpoint_count": decisions,
        "pairwise_ranking_accuracy_tie_aware": None if not pair_scores else float(np.mean(pair_scores)),
        "pairwise_comparison_count": len(pair_scores),
        "top_choice_accuracy_tie_aware": None if not top_accuracies else float(np.mean(top_accuracies)),
        "top_choice_regret_study_success": None if not regrets else float(np.mean(regrets)),
        "no_viable_candidate_checkpoints": no_viable,
        "outcome_utility": "binary study success from privileged, equal-deadline offline forks; not a deployable policy probability",
    }


def _failure_classification(
    *,
    baseline_row: Mapping[str, Any],
    reactive_row: Mapping[str, Any],
    learned_row: Mapping[str, Any],
    baseline_trace: Sequence[Mapping[str, Any]],
    reactive_trace: Sequence[Mapping[str, Any]],
    learned_trace: Sequence[Mapping[str, Any]],
    onset: Mapping[str, Any],
    fork_rows: Sequence[Mapping[str, Any]],
    fork_trace_by_key: Mapping[tuple[str, str, str, int, str], Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    onset_index = onset.get("loss_onset_state_index")
    b_trigger = _trigger_summary(reactive_trace, "B", onset_index, int(reactive_row["deadline_steps"]))
    d_trigger = _trigger_summary(learned_trace, "D", onset_index, int(learned_row["deadline_steps"]))
    divergent = _first_divergence(reactive_trace, learned_trace)
    all_forks = [
        row for row in fork_rows
        if row["root_scene_id"] == reactive_row["root_scene_id"]
        and row["condition"] == reactive_row["condition"]
    ]
    warning_index = d_trigger["first_trigger_state_index"]
    selected_checkpoint = None
    selected_forks: list[Mapping[str, Any]] = []
    if all_forks:
        checkpoints = sorted({int(row["checkpoint_state_index"]) for row in all_forks})
        selected_checkpoint = min(
            checkpoints,
            key=lambda index: (abs(index - warning_index) if warning_index is not None else index, index),
        )
        selected_forks = [row for row in all_forks if int(row["checkpoint_state_index"]) == selected_checkpoint]
    successful_forks = [row for row in selected_forks if row.get("study_success")]
    ranking = next((row for row in selected_forks if row.get("is_predicted_top_choice")), None)
    actual_choice = next(
        (
            row for row in selected_forks
            if row.get("online_D_proposed_skill") is not None
            and row["skill"] == row["online_D_proposed_skill"]
        ),
        None,
    )
    b_skill_checkpoint = b_trigger["first_trigger_state_index"]
    b_fixed_skill_fork = next(
        (
            row for row in all_forks
            if b_skill_checkpoint is not None
            and int(row["checkpoint_state_index"]) == int(b_skill_checkpoint)
            and row["skill"] == SkillName.RETRY_FROM_ABOVE.value
        ),
        None,
    )
    b_fixed_skill_divergence = None
    if b_fixed_skill_fork is not None:
        b_fixed_skill_divergence = _first_divergence(
            reactive_trace,
            fork_trace_by_key.get(
                (
                    str(reactive_row["cohort"]),
                    str(reactive_row["root_scene_id"]),
                    str(reactive_row["condition"]),
                    int(b_skill_checkpoint),
                    SkillName.RETRY_FROM_ABOVE.value,
                ),
                [],
            ),
        )
    signals = {
        "warning_timing": "not_assessable" if onset_index is None else (
            "D_warning_absent_or_after_onset" if d_trigger["first_trigger_state_index"] is None or d_trigger["first_trigger_state_index"] >= onset_index else "D_warning_precedes_measured_onset"
        ),
        "matched_checkpoint_viable_skill_count": len(successful_forks),
        "matched_checkpoint_state_index": selected_checkpoint,
        "predicted_top_fork_success": None if ranking is None else bool(ranking["study_success"]),
        "online_D_proposed_skill_at_checkpoint": None if actual_choice is None else actual_choice["online_D_proposed_skill"],
        "online_D_selected_skill_fork_success": None if actual_choice is None else bool(actual_choice["study_success"]),
        "B_fixed_skill_fork_at_B_trigger_state_index": b_skill_checkpoint,
        "B_fixed_skill_fork_success_at_its_trigger_state": (
            None if b_fixed_skill_fork is None else bool(b_fixed_skill_fork["study_success"])
        ),
        "B_intervention_count": int(reactive_row.get("intervention_count", 0)),
        "B_repeated_retry_count": max(0, int(reactive_row.get("intervention_count", 0)) - 1),
        "B_first_skill_fork_divergence": b_fixed_skill_divergence,
        "all_eligible_forks_failed": bool(selected_forks) and not successful_forks,
        "first_policy_divergence": divergent,
        "execution_mismatch_count": len(_decision_execution_mismatches(learned_trace)),
        "simulator_restore_parity_failures": 0,
    }
    hypotheses: list[str] = []
    if signals["warning_timing"] == "D_warning_absent_or_after_onset":
        hypotheses.append("warning_timing_or_recall")
    if ranking is not None and not ranking["study_success"] and successful_forks:
        hypotheses.append("counterfactual_ranking_regret_at_matched_checkpoint")
    if actual_choice is not None and not actual_choice["study_success"] and successful_forks:
        hypotheses.append("online_selected_skill_failed_while_another_equal_commitment_fork_succeeded")
    if signals["all_eligible_forks_failed"]:
        if signals["B_fixed_skill_fork_success_at_its_trigger_state"] is True:
            delta = (
                None if b_skill_checkpoint is None or warning_index is None
                else int(b_skill_checkpoint) - int(warning_index)
            )
            if delta is not None and delta > 0:
                hypotheses.append(
                    f"D_checkpoint_had_no_viable_skill_while_B_fixed_skill_fork_succeeded_{delta}_steps_later"
                )
            else:
                hypotheses.append("D_checkpoint_had_no_viable_skill_while_B_fixed_skill_fork_succeeded_at_another_checkpoint")
        else:
            hypotheses.append("no_viable_candidate_at_matched_checkpoint")
    if (
        bool(reactive_row.get("study_success"))
        and signals["B_repeated_retry_count"] > 0
        and signals["B_fixed_skill_fork_success_at_its_trigger_state"] is False
        and b_fixed_skill_divergence is not None
        and b_fixed_skill_divergence.get("divergence_found", True)
    ):
        hypotheses.append(
            "B_required_a_repeated_retry_after_its_first_fixed_skill_fork_failed; D_did_not_reproduce_that_retry_sequence"
        )
    if not hypotheses:
        hypotheses.append("unresolved_by_this_pilot; inspect model-drift metrics and online decision trace")
    return {
        "root_scene_id": reactive_row["root_scene_id"],
        "seed": reactive_row["seed"],
        "condition": reactive_row["condition"],
        "B_success": bool(reactive_row["study_success"]),
        "D_success": bool(learned_row["study_success"]),
        "A_success": bool(baseline_row["study_success"]),
        "loss_onset": dict(onset),
        "B_first_trigger": b_trigger,
        "D_first_trigger": d_trigger,
        "classification_hypotheses_not_causal_proof": hypotheses,
        "diagnostic_signals": signals,
    }


def _summarize_model_errors(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for condition in CONDITIONS:
        output[condition] = {}
        for horizon in HORIZONS:
            output[condition][str(horizon)] = {}
            for phase in ("contact", "free_motion"):
                subset = [row for row in rows if row["condition"] == condition and int(row["horizon_steps"]) == horizon and row["contact_phase"] == phase]
                output[condition][str(horizon)][phase] = {
                    "window_count": len(subset),
                    "cube_position_error_cm_mean": None if not subset else float(np.mean([row["cube_position_error_cm"] for row in subset])),
                    "gripper_position_error_cm_mean": None if not subset else float(np.mean([row["gripper_position_error_cm"] for row in subset])),
                }
    return output


def _episode_key(row: Mapping[str, Any]) -> tuple[str, str, str]:
    return str(row["cohort"]), str(row["root_scene_id"]), str(row["condition"])


def _run_planner_diagnosis(
    *,
    project_root: Path,
    profile: str,
    output_directory: Path | None = None,
    config_path: Path = CONFIG_PATH,
) -> Path:
    root = Path(project_root).resolve()
    config_file = Path(config_path).resolve()
    if root not in config_file.parents or not config_file.is_file():
        raise PlannerDiagnosisError("Diagnosis config must be an existing file inside the repository.")
    try:
        diagnosis_document = tomllib.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise PlannerDiagnosisError(f"Could not load v1 diagnosis config: {error}") from error
    if profile not in diagnosis_document["profiles"]:
        raise PlannerDiagnosisError(f"Unknown diagnosis profile {profile!r}.")
    diagnosis_config = diagnosis_document["diagnosis"]
    profile_config = diagnosis_document["profiles"][profile]
    split_manifest, immutable_seed_ledger = _build_immutable_seed_ledger(root, diagnosis_config)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex
    if output_directory is None:
        output = root / "artifacts" / "runs" / f"finish02-planner-diagnosis-{run_id}"
    else:
        output = Path(output_directory)
        if not output.is_absolute():
            output = root / output
        output = output.resolve()
    if root not in output.parents or output.exists():
        raise PlannerDiagnosisError("Output must be a new directory inside this repository; refusing overwrite/outside paths.")
    output.mkdir(parents=True, exist_ok=False)
    (output / "snapshots").mkdir()
    (output / "baseline-trajectories").mkdir()
    _write_json(output / "root-split-manifest.json", split_manifest)
    _write_json(output / "seed-ledger.json", immutable_seed_ledger)
    started = datetime.now(timezone.utc).isoformat()
    elapsed_start = time.perf_counter()
    run_manifest: dict[str, Any] = {
        "schema_id": "rewind-planner-diagnosis-run-v1",
        "run_id": run_id,
        "status": "RUNNING",
        "started_at_utc": started,
        "profile": profile,
        "config_path": str(config_file.relative_to(root)),
        "config_sha256": _sha256_file(config_file),
        "root_split_manifest": str((output / "root-split-manifest.json").relative_to(root)),
        "root_split_checksum_sha256": split_manifest["checksum_sha256"],
        "historical_seed_ledger_checksum_sha256": immutable_seed_ledger["checksum_sha256"],
        "historical_source_hashes": {
            path: entry["sha256"] for path, entry in immutable_seed_ledger["historical_sources"].items()
        },
        "historical_seed_ledger_sha256": immutable_seed_ledger["historical_sources"]["configs/study-v2-seeds.json"]["sha256"],
        "seed_ledger_path": str((output / "seed-ledger.json").relative_to(root)),
        "seed_ledger_checksum_sha256": immutable_seed_ledger["checksum_sha256"],
        "frozen_test_command_run": False,
        "sealed_new_roots_reset_or_simulated": False,
    }
    _write_json(output / "run-manifest.json", run_manifest)
    try:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except RuntimeError as error:
        raise PlannerDiagnosisError(f"Could not enforce the single-worker CPU profile: {error}") from error
    loaded = _load_frozen_inputs(root)
    (
        environment_config,
        controller_config,
        protocol,
        predictor,
        risk_checkpoint,
        risk_networks,
        base_settings,
        model_provenance,
    ) = loaded
    d2_weight = float(diagnosis_document["d2"]["switching_weight"])
    d2_settings, changed_settings = _d2_planner_settings(base_settings, d2_weight)
    requested_roots = {
        "diagnosis": int(profile_config["diagnosis_roots"]),
        "validation": int(profile_config["validation_roots"]),
    }
    selected_roots, screened = _screen_roots(
        environment_config=environment_config,
        split_manifest=split_manifest,
        count_by_group=requested_roots,
        airborne_goal_lift_m=float(diagnosis_config["airborne_goal_lift_m"]),
        historical_ranges=immutable_seed_ledger["historical_namespace_ranges"],
    )
    _write_json(
        output / "seed-screening.json",
        {
            "criteria": "pre-action desired_goal.z - object_position.z >= configured airborne_goal_lift_m",
            "configured_minimum_lift_m": diagnosis_config["airborne_goal_lift_m"],
            "selected_roots_by_group": selected_roots,
            "screened_candidates": screened,
            "screened_count": len(screened),
            "accepted_count": sum(bool(row["airborne_goal_eligible"]) for row in screened),
            "rejected_count": sum(not bool(row["airborne_goal_eligible"]) for row in screened),
            "sealed_unopened_root_count": split_manifest["group_counts"]["sealed_unopened"],
            "sealed_unopened_root_ids": split_manifest["groups"]["sealed_unopened"],
        },
    )
    deadline = int(environment_config.max_episode_steps)
    checkpoint_indices = tuple(int(index) for index in diagnosis_config["checkpoint_state_indices"])
    if not checkpoint_indices or len(set(checkpoint_indices)) != len(checkpoint_indices):
        raise PlannerDiagnosisError("Matched checkpoint indices must be a non-empty unique sequence.")
    if any(index <= 0 or index >= deadline for index in checkpoint_indices):
        raise PlannerDiagnosisError("Every matched checkpoint must fall strictly inside the task deadline.")

    baseline_trajectories: dict[tuple[str, str], dict[str, Any]] = {}
    snapshot_index: list[dict[str, Any]] = []
    fork_rows: list[dict[str, Any]] = []
    fork_trace_rows: list[dict[str, Any]] = []
    fork_trace_by_key: dict[tuple[str, str, str, int, str], list[dict[str, Any]]] = {}
    parity_checks: list[dict[str, Any]] = []
    for cohort, roots in selected_roots.items():
        for selected_root in roots:
            root_id = str(selected_root["root_scene_id"])
            common_prefix: np.ndarray | None = None
            for condition in CONDITIONS:
                event = _disturbance(diagnosis_document, condition)
                snapshot_paths = {
                    index: output / "snapshots" / f"{root_id}-{condition}-state{index}.npz"
                    for index in checkpoint_indices
                }
                baseline = _collect_baseline_trajectory(
                    root=selected_root,
                    condition=condition,
                    event=event,
                    environment_config=environment_config,
                    controller_config=controller_config,
                    predictor=predictor,
                    planner_settings=base_settings,
                    checkpoint_state_indices=checkpoint_indices,
                    hold_steps=int(protocol["environment"]["study_hold_steps"]),
                    snapshot_paths=snapshot_paths,
                )
                baseline_trajectories[(root_id, condition)] = baseline
                trajectory_path = output / "baseline-trajectories" / f"{root_id}-{condition}.npz"
                np.savez_compressed(
                    trajectory_path,
                    observations=baseline["observations"],
                    requested_actions=baseline["requested_actions"],
                    applied_actions=baseline["applied_actions"],
                    rewards=baseline["rewards"],
                    contact_states=baseline["contact_states"],
                )
                earliest_checkpoint = min(checkpoint_indices)
                prefix = baseline["observations"][: earliest_checkpoint + 1]
                if common_prefix is not None and not np.array_equal(common_prefix, prefix):
                    raise PlannerDiagnosisError("Clean and disturbed variants diverged before their scheduled event.")
                common_prefix = prefix.copy()
                for checkpoint_index in checkpoint_indices:
                    checkpoint = baseline["checkpoints"][checkpoint_index]
                    snapshot = checkpoint["snapshot"]
                    snapshot_path = Path(checkpoint["snapshot_path"])
                    parity = _verify_snapshot_replay(
                        snapshot=snapshot,
                        snapshot_path=snapshot_path,
                        environment_config=environment_config,
                        expected_features=baseline["observations"][checkpoint_index],
                    )
                    parity.update(
                        {
                            "root_scene_id": root_id,
                            "cohort": cohort,
                            "condition": condition,
                            "state_index": checkpoint_index,
                        }
                    )
                    parity_checks.append(parity)
                    snapshot_index.append(
                        {
                            "root_scene_id": root_id,
                            "seed": selected_root["seed"],
                            "cohort": cohort,
                            "condition": condition,
                            "state_index": checkpoint_index,
                            "snapshot_path": str(snapshot_path.relative_to(root)),
                            "snapshot_sha256": parity["snapshot_sha256"],
                            "controller_state_included": True,
                            "pending_action_queue_shape": parity["pending_action_queue_shape"],
                            "disturbance_schedule": [] if event is None else [event.to_dict()],
                        }
                    )
                    outcomes_for_checkpoint: list[dict[str, Any]] = []
                    rank = checkpoint["rank"]
                    scores = {
                        str(candidate["skill"]): float(candidate["selection_horizon_cost"])
                        for candidate in rank["candidates"]
                    }
                    for skill in checkpoint["eligible_skills"]:
                        result, branch_trace = _evaluate_candidate_fork(
                            snapshot=snapshot,
                            environment_config=environment_config,
                            controller_config=controller_config,
                            skill_name=skill,
                            hold_steps=int(protocol["environment"]["study_hold_steps"]),
                            expected_features=baseline["observations"][checkpoint_index],
                        )
                        result.update(
                            {
                                "root_scene_id": root_id,
                                "seed": selected_root["seed"],
                                "cohort": cohort,
                                "condition": condition,
                                "checkpoint_state_index": checkpoint_index,
                                "rank_chosen_skill": rank["chosen_skill"],
                                "branch_type": "privileged_offline_evaluator_only",
                                "predicted_cost": scores.get(skill),
                                "is_predicted_top_choice": (
                                    not rank["fallback_used"] and skill == rank["chosen_skill"]
                                ),
                                "predicted_cost_terms": next(
                                    (candidate["selection_horizon_terms"] for candidate in rank["candidates"] if candidate["skill"] == skill),
                                    None,
                                ),
                            }
                        )
                        outcomes_for_checkpoint.append(result)
                        fork_rows.append(result)
                        fork_key = (cohort, root_id, condition, checkpoint_index, skill)
                        fork_trace_by_key[fork_key] = branch_trace
                        fork_trace_rows.extend(
                            {
                                "root_scene_id": root_id,
                                "cohort": cohort,
                                "condition": condition,
                                "checkpoint_state_index": checkpoint_index,
                                **row,
                            }
                            for row in branch_trace
                        )
    _write_jsonl(output / "snapshot-index.jsonl", snapshot_index)

    policy_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    episode_diagnostics: list[dict[str, Any]] = []
    decision_ledger: list[dict[str, Any]] = []
    for cohort, roots in selected_roots.items():
        policies = ("A", "B", "C", "D", "E") if cohort == "diagnosis" else POLICY_ORDER
        for selected_root in roots:
            for condition in CONDITIONS:
                event = _disturbance(diagnosis_document, condition)
                scenario = Scenario(
                    root_scene_id=str(selected_root["root_scene_id"]),
                    seed=int(selected_root["seed"]),
                    cohort=cohort,
                    condition=condition,
                    event=event,
                )
                for policy in policies:
                    settings = d2_settings if policy == "D2" else base_settings
                    benchmark_policy = "D" if policy == "D2" else policy
                    try:
                        row, trace = _run_episode(
                            scenario=scenario,
                            policy=benchmark_policy,
                            environment_config=environment_config,
                            controller_config=controller_config,
                            protocol=protocol,
                            predictor=predictor,
                            risk_checkpoint=risk_checkpoint,
                            risk_networks=risk_networks,
                            planner_settings=settings,
                        )
                        row["policy"] = policy
                        row["cohort"] = cohort
                        row["diagnosis_config_id"] = diagnosis_document["diagnosis"]["schema_id"]
                        for step_row in trace:
                            step_row["policy"] = policy
                            step_row["cohort"] = cohort
                        policy_rows.append(row)
                        trace_rows.extend(trace)
                    except Exception as error:
                        row = {
                            "scenario_id": scenario.scenario_id,
                            "root_scene_id": scenario.root_scene_id,
                            "seed": scenario.seed,
                            "cohort": cohort,
                            "condition": condition,
                            "policy": policy,
                            "study_success": None,
                            "technical_failure": True,
                            "technical_failure_reason": f"{type(error).__name__}: {error}",
                            "censored": False,
                            "intervention_count": 0,
                            "planner_decision_count": 0,
                            "fallback_count": 0,
                            "planner_latency_ms": [],
                        }
                        policy_rows.append(row)

    # Derive measured onset from the independently recorded scripted-A trace, never from policy outcomes.
    trace_by_episode: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for step in trace_rows:
        trace_by_episode.setdefault((str(step["cohort"]), str(step["root_scene_id"]), str(step["condition"]), str(step["policy"])), []).append(step)
    onset_by_episode: dict[tuple[str, str, str], dict[str, Any]] = {}
    root_lookup = {
        (cohort, str(item["root_scene_id"])): item
        for cohort, items in selected_roots.items()
        for item in items
    }
    for cohort, roots in selected_roots.items():
        for item in roots:
            root_id = str(item["root_scene_id"])
            key = (cohort, root_id, "familiar_disturbed")
            baseline_trace = trace_by_episode.get((cohort, root_id, "familiar_disturbed", "A"), [])
            onset_by_episode[key] = _loss_onset_from_trace(
                baseline_trace,
                float(item["initial_object_position_m"][2]),
                LossLabelConfig(),
                minimum_lift_m=float(controller_config.minimum_lift_m),
                maximum_grasp_relative_drift_m=float(controller_config.maximum_grasp_relative_drift_m),
            )
    for row in policy_rows:
        key = _episode_key(row)
        trace = trace_by_episode.get((*key, str(row["policy"])), [])
        onset = onset_by_episode.get((key[0], key[1], key[2]), {}) if key[2] == "familiar_disturbed" else {}
        row["physical_loss_onset_state_index"] = onset.get("loss_onset_state_index")
        row["measured_verified_lift_state_index"] = onset.get("verified_lift_state_index")
        settings = d2_settings if row["policy"] == "D2" else base_settings
        diagnostic = _intervention_diagnostics(
            row=row,
            trace=trace,
            policy=str(row["policy"]),
            settings=settings,
            deadline=deadline,
        )
        diagnostic.update({"cohort": key[0], "root_scene_id": key[1], "condition": key[2], "seed": row["seed"]})
        episode_diagnostics.append(diagnostic)
        for decision in diagnostic["decisions"]:
            decision_ledger.append(
                {
                    "cohort": key[0],
                    "root_scene_id": key[1],
                    "seed": row["seed"],
                    "condition": key[2],
                    "policy": row["policy"],
                    "physical_loss_onset_state_index": onset.get("loss_onset_state_index"),
                    **decision,
                }
            )
    policy_row_lookup = {_episode_key(row) + (str(row["policy"]),): row for row in policy_rows}
    diagnostics_lookup = {
        (item["cohort"], item["root_scene_id"], item["condition"], item["policy"]): item
        for item in episode_diagnostics
    }
    fixed_skill_replay_checks: list[dict[str, Any]] = []
    for (cohort, root_id, condition, policy), diagnostic in diagnostics_lookup.items():
        if policy != "B" or condition != "familiar_disturbed":
            continue
        starts = diagnostic["intervention_starts"]
        if not starts:
            fixed_skill_replay_checks.append(
                {
                    "cohort": cohort,
                    "root_scene_id": root_id,
                    "status": "not_applicable_no_B_intervention",
                }
            )
            continue
        start_state = int(starts[0]["state_index"])
        if start_state not in checkpoint_indices:
            fixed_skill_replay_checks.append(
                {
                    "cohort": cohort,
                    "root_scene_id": root_id,
                    "status": "not_matched_checkpoint",
                    "B_skill_start_state_index": start_state,
                    "available_checkpoint_state_indices": list(checkpoint_indices),
                }
            )
            continue
        branch_key = (cohort, root_id, condition, start_state, SkillName.RETRY_FROM_ABOVE.value)
        outcome = next(
            (
                fork for fork in fork_rows
                if fork["cohort"] == cohort
                and fork["root_scene_id"] == root_id
                and fork["condition"] == condition
                and int(fork["checkpoint_state_index"]) == start_state
                and fork["skill"] == SkillName.RETRY_FROM_ABOVE.value
            ),
            None,
        )
        if outcome is None:
            fixed_skill_replay_checks.append(
                {
                    "cohort": cohort,
                    "root_scene_id": root_id,
                    "status": "missing_eligible_fixed_skill_fork",
                    "B_skill_start_state_index": start_state,
                }
            )
            continue
        actual_b_trace = trace_by_episode.get((cohort, root_id, condition, "B"), [])
        branch_trace = fork_trace_by_key[branch_key]
        repeated_intervention_count = int(policy_row_lookup[(cohort, root_id, condition, "B")].get("intervention_count", 1))
        repeated_retry_divergence = _first_divergence(actual_b_trace, branch_trace) if repeated_intervention_count > 1 else None
        stop_before = None
        if (
            repeated_retry_divergence is not None
            and repeated_retry_divergence.get("divergence_found", True)
            and repeated_retry_divergence.get("left_executed_skill") != SkillName.CONTINUE.value
            and repeated_retry_divergence.get("right_executed_skill") == SkillName.CONTINUE.value
        ):
            stop_before = int(repeated_retry_divergence["next_observation_state_index"])
        check = _fixed_skill_replay_parity(
            actual_row=policy_row_lookup[(cohort, root_id, condition, "B")],
            actual_trace=actual_b_trace,
            branch_outcome=outcome,
            branch_trace=branch_trace,
            checkpoint_state_index=start_state,
            stop_before_state_index=stop_before,
        )
        check["B_episode_intervention_count"] = repeated_intervention_count
        check["first_B_vs_fork_divergence"] = repeated_retry_divergence
        check["repeated_retry_confirmed_by_benchmark_intervention_count"] = repeated_intervention_count > 1
        check.update(
            {
                "cohort": cohort,
                "root_scene_id": root_id,
                "status": "passed" if check["fixed_skill_fork_matches_B_until_next_intervention"] else "failed",
            }
        )
        fixed_skill_replay_checks.append(check)
    online_d_decisions = {
        (row["cohort"], row["root_scene_id"], row["condition"], row["state_index"]): row
        for row in decision_ledger
        if row["policy"] == "D"
    }
    for fork in fork_rows:
        decision = online_d_decisions.get(
            (
                fork["cohort"],
                fork["root_scene_id"],
                fork["condition"],
                int(fork["checkpoint_state_index"]),
            )
        )
        fork["online_D_decision_at_exact_checkpoint"] = decision is not None
        fork["online_D_proposed_skill"] = None if decision is None else decision["proposed_skill"]
        fork["online_D_fallback_used"] = None if decision is None else decision["fallback_used"]
        fork["online_D_rank_matches_baseline_snapshot_rank"] = (
            None if decision is None else decision["proposed_skill"] == fork["rank_chosen_skill"]
        )
    _write_csv(output / "policy-episodes.csv", policy_rows)
    _write_csv(output / "policy-step-traces.csv", trace_rows)
    _write_jsonl(output / "episode-diagnostics.jsonl", episode_diagnostics)
    _write_jsonl(output / "decision-ledger.jsonl", decision_ledger)
    _write_jsonl(output / "privileged-branch-outcomes.jsonl", fork_rows)
    _write_csv(output / "privileged-branch-traces.csv", fork_trace_rows)

    # Model-drift metrics use real public histories and recorded future requests only for offline scoring.
    model_error_rows: list[dict[str, Any]] = []
    for (root_id, condition), trajectory in baseline_trajectories.items():
        cohort = next(cohort for cohort, roots in selected_roots.items() if any(item["root_scene_id"] == root_id for item in roots))
        model_error_rows.extend(
            _multistep_model_errors(
                trajectory=trajectory,
                predictor=predictor,
                cohort=cohort,
                max_windows=int(profile_config["max_rollout_windows_per_episode"]),
            )
        )
    _write_csv(output / "multistep-model-errors.csv", model_error_rows)

    summary = _policy_summary(policy_rows, episode_diagnostics)
    comparisons = _paired_comparisons(policy_rows)
    failure_table: list[dict[str, Any]] = []
    row_lookup = {_episode_key(row) + (str(row["policy"]),): row for row in policy_rows}
    for cohort, roots in selected_roots.items():
        for item in roots:
            root_id = str(item["root_scene_id"])
            condition = "familiar_disturbed"
            b = row_lookup.get((cohort, root_id, condition, "B"))
            d = row_lookup.get((cohort, root_id, condition, "D"))
            a = row_lookup.get((cohort, root_id, condition, "A"))
            if not all((a, b, d)) or bool(b["study_success"]) is not True or bool(d["study_success"]) is not False:
                continue
            failure_table.append(
                _failure_classification(
                    baseline_row=a,
                    reactive_row=b,
                    learned_row=d,
                    baseline_trace=trace_by_episode.get((cohort, root_id, condition, "A"), []),
                    reactive_trace=trace_by_episode.get((cohort, root_id, condition, "B"), []),
                    learned_trace=trace_by_episode.get((cohort, root_id, condition, "D"), []),
                    onset=onset_by_episode.get((cohort, root_id, condition), {}),
                    fork_rows=fork_rows,
                    fork_trace_by_key=fork_trace_by_key,
                )
            )
    paired_root_conditions: list[dict[str, Any]] = []
    for cohort, roots in selected_roots.items():
        for item in roots:
            root_id = str(item["root_scene_id"])
            for condition in CONDITIONS:
                arm_rows = {
                    policy: row_lookup.get((cohort, root_id, condition, policy))
                    for policy in POLICY_ORDER
                }
                if not any(arm_rows.values()):
                    continue
                b_trace = trace_by_episode.get((cohort, root_id, condition, "B"), [])
                d_trace = trace_by_episode.get((cohort, root_id, condition, "D"), [])
                paired_root_conditions.append(
                    {
                        "cohort": cohort,
                        "root_scene_id": root_id,
                        "seed": item["seed"],
                        "condition": condition,
                        "study_success_by_policy": {
                            policy: None if row is None else row.get("study_success")
                            for policy, row in arm_rows.items()
                        },
                        "interventions_by_policy": {
                            policy: None if row is None else row.get("intervention_count")
                            for policy, row in arm_rows.items()
                        },
                        "first_B_D_divergence": _first_divergence(b_trace, d_trace) if b_trace and d_trace else None,
                        "physical_loss_onset_state_index": onset_by_episode.get((cohort, root_id, condition), {}).get("loss_onset_state_index"),
                    }
                )
    _write_json(output / "paired-failure-table.json", {
        "schema_id": "rewind-planner-paired-failure-table-v1",
        "case_definition": "matched fresh root and event where B succeeds and D fails",
        "cases": failure_table,
        "case_count": len(failure_table),
        "all_paired_root_condition_outcomes": paired_root_conditions,
        "all_paired_root_condition_count": len(paired_root_conditions),
    })

    # Select a replayable example deterministically: a B-win/D-loss first, else the first actual B/D divergence.
    representative: dict[str, Any] | None = None
    candidate_pairs: list[tuple[str, str, str, bool]] = []
    for cohort, roots in selected_roots.items():
        for item in roots:
            root_id = str(item["root_scene_id"])
            b = row_lookup.get((cohort, root_id, "familiar_disturbed", "B"))
            d = row_lookup.get((cohort, root_id, "familiar_disturbed", "D"))
            if b and d:
                candidate_pairs.append((cohort, root_id, "familiar_disturbed", bool(b.get("study_success") and not d.get("study_success"))))
    candidate_pairs.sort(key=lambda item: (not item[3], item[0], item[1]))
    for cohort, root_id, condition, b_wins in candidate_pairs:
        b_trace = trace_by_episode.get((cohort, root_id, condition, "B"), [])
        d_trace = trace_by_episode.get((cohort, root_id, condition, "D"), [])
        divergence = _first_divergence(b_trace, d_trace)
        if divergence.get("divergence_found", True):
            representative = {
                "cohort": cohort,
                "root_scene_id": root_id,
                "seed": root_lookup[(cohort, root_id)]["seed"],
                "condition": condition,
                "B_wins_D_loses": b_wins,
                "first_divergence": divergence,
                "B_trace_file": "policy-step-traces.csv",
                "D_trace_file": "policy-step-traces.csv",
                "replay_command_template": "python -m rewind.study.planner_diagnosis --profile pilot --output artifacts/runs/<new-finish02-replay-run>",
                "replay_uses_fresh_diagnosis_seeds_and_not_phase09_test_roots": True,
            }
            break
    if representative is not None:
        _write_json(output / "representative-divergence.json", representative)
    else:
        _write_json(output / "representative-divergence.json", {
            "divergence_found": False,
            "compared_pairs": len(candidate_pairs),
            "evidence": "No requested-action or gripper/cube-position divergence was observed in the shared steps for any paired fresh B/D trajectory.",
        })

    validation_ablation: dict[str, Any] = {}
    for condition in CONDITIONS:
        validation_ablation[condition] = {
            policy: summary["validation"][condition][policy]
            for policy in ("A", "B", "C", "D", "E", "D2")
        }
    _write_json(output / "validation-ablation-table.json", {
        "schema_id": "rewind-planner-validation-ablation-v1",
        "split": "new, root-disjoint validation group from the Finish 02 seed ledger; not official Phase 09 validation/test",
        "D2_policy_id": diagnosis_document["d2"]["policy_id"],
        "D2_single_change": diagnosis_document["d2"]["change_description"],
        "D2_changed_settings": changed_settings,
        "rows_by_condition_and_policy": validation_ablation,
        "paired_comparisons": {
            "D2_minus_D": comparisons["D2_minus_D_validation_switching_ablation"]["validation"],
        },
    })

    fork_metrics = {
        "all_development_roots": _ranking_metrics(fork_rows),
        "diagnosis": _ranking_metrics([row for row in fork_rows if row["cohort"] == "diagnosis"]),
        "validation": _ranking_metrics([row for row in fork_rows if row["cohort"] == "validation"]),
    }
    fixed_skill_comparable = [
        item for item in fixed_skill_replay_checks
        if item["status"] in {"passed", "failed"}
    ]
    fixed_skill_parity_passed = (
        bool(fixed_skill_comparable)
        and all(item.get("fixed_skill_fork_matches_B_until_next_intervention") for item in fixed_skill_comparable)
        and not any(item["status"] in {"missing_eligible_fixed_skill_fork", "not_matched_checkpoint"} for item in fixed_skill_replay_checks)
    )
    report = {
        "schema_id": SCHEMA_ID,
        "status": "PARTIAL_DEVELOPMENT_DIAGNOSIS",
        "profile": profile,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": diagnosis_config["seed"],
        "root_split_checksum_sha256": split_manifest["checksum_sha256"],
        "model_provenance": model_provenance,
        "environment_versions": {"python": platform.python_version(), **_versions()},
        "policy_arms": {
            "A": "scripted baseline",
            "B": "reactive displacement trigger + fixed RETRY_FROM_ABOVE skill",
            "C": "learned warning + same fixed skill as B",
            "D": "learned warning + learned cost ranking",
            "E": "reactive trigger + learned cost ranking",
            "D2": "validation-only ablation of D with increased switching penalty; a model-ranked decision remains learned, no relabeling as B",
        },
        "fresh_root_counts": {
            "diagnosis": len(selected_roots["diagnosis"]),
            "validation": len(selected_roots["validation"]),
            "sealed_unopened": split_manifest["group_counts"]["sealed_unopened"],
            "sealed_unopened_simulated": 0,
        },
        "seed_provenance": {
            "immutable_ledger_path": "seed-ledger.json",
            "immutable_ledger_checksum_sha256": immutable_seed_ledger["checksum_sha256"],
            "historical_namespace_overlap_check_passed": immutable_seed_ledger["overlap_check_passed"],
            "historical_phase09_exposure_rule": immutable_seed_ledger["phase09_exposed_root_rule"],
            "phase11_additional_train_roots": immutable_seed_ledger["phase11_additional_train_roots"],
            "finish02_pool_start_end_exclusive": [
                immutable_seed_ledger["finish02_candidate_range"]["start_inclusive"],
                immutable_seed_ledger["finish02_candidate_range"]["end_exclusive"],
            ],
        },
        "airborne_goal_eligibility": {
            "threshold_m": float(diagnosis_config["airborne_goal_lift_m"]),
            "condition_checked_at_pre_action_reset_only": True,
            "screened_candidates": len(screened),
            "accepted": sum(bool(row["airborne_goal_eligible"]) for row in screened),
            "rejected": sum(not bool(row["airborne_goal_eligible"]) for row in screened),
        },
        "scenario_schedule": {
            "clean": None,
            "familiar_disturbed": _disturbance(diagnosis_document, "familiar_disturbed").to_dict(),
            "same_seed_schedule_and_deadline_for_all_arms": True,
            "max_episode_steps": deadline,
            "study_hold_steps": int(protocol["environment"]["study_hold_steps"]),
            "checkpoint_state_indices": list(checkpoint_indices),
            "checkpoint_selection_note": "State 24 is pre-event; 26/28 bracket early learned triggers and 29 matches B's first fixed-skill action in the separate plumbing smoke. These are exploratory development checkpoints, not confirmatory inference.",
            "checkpoint_handoff_policy_all_candidates": "run skill until done or configured timeout, then hand off to scripted baseline; shared 100-step deadline",
        },
        "historical_phase09_facts_preserved": {
            "familiar_gripper_opening_B_rescued": "17/20",
            "familiar_gripper_opening_C_rescued": "15/20",
            "familiar_gripper_opening_D_rescued": "11/20",
            "familiar_gripper_opening_E_rescued": "14/20",
            "D_started_skills": 36,
            "B_started_skills": 23,
            "interpretation": "These consumed historical pilot facts motivate fresh diagnosis but do not establish timing or switching as causal.",
        },
        "paired_policy_summary": summary,
        "paired_effects": comparisons,
        "paired_B_wins_D_loses": failure_table,
        "representative_divergence": representative,
        "matched_checkpoint_privileged_forks": {
            "branch_count": len(fork_rows),
            "snapshot_replay_checks": len(parity_checks),
            "all_replay_checks_passed": all(bool(row["replay_parity"]) for row in parity_checks),
            "ranking_metrics": fork_metrics,
            "B_fixed_skill_replay_checks": fixed_skill_replay_checks,
            "B_fixed_skill_replay_check_count": len(fixed_skill_comparable),
            "all_matched_B_fixed_skill_replays_passed": fixed_skill_parity_passed,
            "evaluator_information_boundary": "Fork outcomes use MuJoCo only after the simulator-free candidate rank is recorded; outcomes never enter online actions.",
        },
        "snapshot_parity_checks": parity_checks,
        "multi_step_model_error_cm": _summarize_model_errors(model_error_rows),
        "multi_step_error_disclosure": {
            "real_observations_used_only_for_each_initial_history": True,
            "future_requested_commands_supplied_for_offline_scoring": True,
            "future_applied_commands_or_fault_schedule_used_as_model_input": False,
            "contact_labels": "Privileged evaluator-only contact flags; contact is any contact in the forecast interval.",
        },
        "failure_mode_separation": {
            "warning_timing": "first risk-warning active state relative to the A-only measured loss onset; no warning is a miss",
            "bad_ranking": "tie-aware predicted ranking regret versus independent equal-deadline forks at the matched state",
            "no_viable_skill": "all eligible candidate forks fail at that checkpoint",
            "model_drift": "reported multi-step cube/gripper error by contact phase and horizon; not inferred from labels",
            "execution_bug": "detected through restore parity and selected-versus-executed decision consistency",
            "causality_claim": False,
        },
        "technical_failures": sum(bool(row.get("technical_failure")) for row in policy_rows),
        "censored_episode_count": sum(bool(row.get("censored")) for row in policy_rows),
        "elapsed_wall_seconds": time.perf_counter() - elapsed_start,
        "artifacts": {
            "policy_episodes": "policy-episodes.csv",
            "policy_step_traces": "policy-step-traces.csv",
            "decision_ledger": "decision-ledger.jsonl",
            "episode_diagnostics": "episode-diagnostics.jsonl",
            "root_split_manifest": "root-split-manifest.json",
            "immutable_seed_ledger": "seed-ledger.json",
            "seed_screening": "seed-screening.json",
            "snapshots": "snapshots/",
            "snapshot_index": "snapshot-index.jsonl",
            "privileged_branch_outcomes": "privileged-branch-outcomes.jsonl",
            "privileged_branch_traces": "privileged-branch-traces.csv",
            "fixed_skill_replay_checks": "planner-diagnosis-report.json#matched_checkpoint_privileged_forks.B_fixed_skill_replay_checks",
            "multistep_model_errors": "multistep-model-errors.csv",
            "paired_failure_table": "paired-failure-table.json",
            "representative_divergence": "representative-divergence.json",
            "validation_ablation_table": "validation-ablation-table.json",
        },
        "recommendation": {
            "version": "rewind-policy-recommendation-v1",
            "decision": "Retain B as the reactive safety/reference option; keep D selectable for research but do not promote it to default; treat D2 as an unconfirmed single-setting ablation.",
            "why": "This fresh pilot is small, and a matched snapshot is not a full-policy causal estimate. The learned path remains dependent on warning timing, imperfect short-horizon dynamics, and offline-only ranking latency.",
            "next_evidence": "Repeat on a larger preassigned fresh development validation cohort and freeze a new untouched confirmatory split before any claim; do not reuse Phase 09 test roots.",
        },
        "claims": {
            "historical_phase09_test_rerun": False,
            "official_phase09_test_or_reserved_evaluation_roots_opened": False,
            "new_sealed_roots_simulated": False,
            "d2_is_reinforcement_learning": False,
            "privileged_branch_outcomes_used_by_policy": False,
            "development_pilot_only": True,
        },
    }
    _write_json(output / "planner-diagnosis-report.json", report)
    run_manifest.update(
        {
            "status": (
                "PASS_DIAGNOSIS_PILOT"
                if report["technical_failures"] == 0
                and report["matched_checkpoint_privileged_forks"]["all_replay_checks_passed"]
                and fixed_skill_parity_passed
                else "BLOCKED_BRANCH_PARITY_OR_TECHNICAL_FAILURE"
            ),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "report_path": str((output / "planner-diagnosis-report.json").relative_to(root)),
            "report_sha256": _sha256_file(output / "planner-diagnosis-report.json"),
            "technical_failures": report["technical_failures"],
            "policy_episode_count": len(policy_rows),
            "privileged_fork_count": len(fork_rows),
            "root_count_diagnosis": len(selected_roots["diagnosis"]),
            "root_count_validation": len(selected_roots["validation"]),
            "sealed_new_roots_opened": False,
        }
    )
    _write_json(output / "run-manifest.json", run_manifest)
    if report["technical_failures"]:
        raise PlannerDiagnosisError(f"{report['technical_failures']} policy episodes had technical failures; inspect {output}.")
    if not fixed_skill_parity_passed:
        raise PlannerDiagnosisError(
            "The matched B fixed-skill replay invariant did not pass; do not interpret branch ranking. "
            f"Inspect {output / 'planner-diagnosis-report.json'}."
        )
    return output


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Diagnose REWIND learned-planner failures on a fresh, root-disjoint development seed ledger."
    )
    parser.add_argument("--profile", choices=("smoke", "pilot"), default="pilot")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _build_parser().parse_args(argv)
    try:
        output = _run_planner_diagnosis(
            project_root=PROJECT_ROOT,
            profile=arguments.profile,
            output_directory=arguments.output,
            config_path=arguments.config,
        )
    except Exception as error:
        print(f"REWIND planner diagnosis: FAIL ({type(error).__name__}: {error})", file=sys.stderr)
        return 1
    print("REWIND planner diagnosis: PASS_DIAGNOSIS_PILOT (development evidence only)")
    print(f"Report: {output / 'planner-diagnosis-report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())