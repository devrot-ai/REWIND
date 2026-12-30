"""Development-only force screening and freeze support for Phase 09 v2."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
from pathlib import Path
import sys
import tomllib
from typing import Any, Mapping, Sequence

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

from rewind.benchmark import Scenario, _run_episode
from rewind.config import load_config
from rewind.control_config import load_controller_config
from rewind.controller import CONTROLLER_VERSION
from rewind.disturbance import DisturbanceEvent
from rewind.dynamics import load_predictor
from rewind.episode_store import FEATURE_ALLOWLIST, FEATURE_SCHEMA_ID, FEATURE_WIDTHS, verify_split_manifest
from rewind.environment import make_environment
from rewind.planner import PlannerSettings
from rewind.risk import RISK_HISTORY_WIDTH, RISK_INPUT_ORDER, RiskSettings, _make_risk_network
from rewind.state import FetchState


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "benchmark-v2.toml"
DEFAULT_FREEZE = PROJECT_ROOT / "configs" / "benchmark-v2-freeze.json"
SCREEN_SCHEMA_ID = "rewind-phase09-v2-strength-screen-v1"
FREEZE_SCHEMA_ID = "rewind-phase09-v2-freeze-v1"
PHASE04_SPLIT_CHECKSUM = "67975996264a6009742aac10c293723a6be240063bb0ae7567a270b68378393a"
TARGET_SUCCESS_RATES = (Fraction(4, 5), Fraction(1, 2), Fraction(1, 5))


class BenchmarkV2Error(RuntimeError):
    """Raised when v2 provenance or development-screen boundaries are invalid."""


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seal(document: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(document)
    result.pop("checksum_sha256", None)
    result["checksum_sha256"] = hashlib.sha256(_canonical_json(result)).hexdigest()
    return result


def _verify_seal(document: Mapping[str, Any]) -> bool:
    claimed = document.get("checksum_sha256")
    if not isinstance(claimed, str):
        return False
    unsigned = dict(document)
    unsigned.pop("checksum_sha256", None)
    return hashlib.sha256(_canonical_json(unsigned)).hexdigest() == claimed


def _write_json_atomic(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BenchmarkV2Error(f"Cannot load JSON input {path}: {error}") from error
    if not isinstance(value, dict):
        raise BenchmarkV2Error(f"Expected a JSON object in {path}.")
    return value


def _resolve(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if root.resolve() not in path.parents:
        raise BenchmarkV2Error(f"Protocol path escapes the repository: {relative}.")
    return path


def _load_config(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as file:
            value = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise BenchmarkV2Error(f"Cannot load v2 config {path}: {error}") from error
    required = {"protocol", "environment", "models", "warning", "planner", "relative_trigger", "scenario", "strength_screen"}
    if not isinstance(value, dict) or set(value) != required:
        raise BenchmarkV2Error("The v2 config sections differ from the frozen schema.")
    return value


def _success_fraction(value: Any) -> Fraction:
    try:
        number = Fraction(str(value))
    except (ValueError, ZeroDivisionError) as error:
        raise BenchmarkV2Error("Target rates must be finite values in [0, 1].") from error
    if number < 0 or number > 1:
        raise BenchmarkV2Error("Target rates must be finite values in [0, 1].")
    return number


def select_force_strengths(
    successes_by_strength: Mapping[float, Sequence[bool]],
    targets: Sequence[float] = (0.8, 0.5, 0.2),
) -> dict[str, Any]:
    """Select three distinct strengths by exact target deviation and stable low-force ties."""
    if len(targets) != 3:
        raise BenchmarkV2Error("Exactly three target success rates are required.")
    target_fractions = tuple(_success_fraction(value) for value in targets)
    if len(set(target_fractions)) != 3:
        raise BenchmarkV2Error("Target success rates must be distinct.")
    normalized: dict[float, tuple[bool, ...]] = {}
    for raw_strength, raw_outcomes in successes_by_strength.items():
        strength = float(raw_strength)
        outcomes = tuple(raw_outcomes)
        if not math.isfinite(strength) or strength <= 0 or strength > 25.0:
            raise BenchmarkV2Error("Screen strengths must be in (0, 25] N.")
        if not outcomes or any(not isinstance(value, (bool, np.bool_)) for value in outcomes):
            raise BenchmarkV2Error("Each strength needs non-empty, completed Boolean B outcomes.")
        normalized[strength] = tuple(bool(value) for value in outcomes)
    strengths = tuple(sorted(normalized))
    if len(strengths) < 3:
        raise BenchmarkV2Error("At least three distinct screened strengths are required.")
    denominators = {len(normalized[strength]) for strength in strengths}
    if len(denominators) != 1:
        raise BenchmarkV2Error("Strength rates require the same eligible-root denominator.")
    denominator = denominators.pop()
    rates = {strength: sum(normalized[strength]) / denominator for strength in strengths}
    exact_rates = {strength: Fraction(sum(normalized[strength]), denominator) for strength in strengths}
    assignments = itertools.permutations(strengths, 3)
    ranked: list[tuple[Fraction, tuple[float, ...], tuple[float, ...]]] = []
    for assignment in assignments:
        deviation = sum(abs(exact_rates[strength] - target) for strength, target in zip(assignment, target_fractions))
        ranked.append((deviation, tuple(sorted(assignment)), assignment))
    deviation, _, selected = min(ranked)
    return {
        "target_rates": [float(value) for value in target_fractions],
        "selected_by_target_order_newtons": list(selected),
        "selected_force_levels_newtons": sorted(selected),
        "rate_by_strength": {format(strength, ".12g"): rates[strength] for strength in strengths},
        "absolute_rate_deviation": float(deviation),
        "tie_break": "minimum total absolute deviation; then lexicographically lowest selected-strength set; then assignment in target order",
        "eligible_root_denominator": denominator,
    }


def _historically_accessed_roots(manifest: Mapping[str, Any]) -> set[str]:
    if manifest.get("schema_id") != "rewind-study-v2-manifest-v1" or not _verify_seal(manifest):
        raise BenchmarkV2Error("Existing Study-v2 manifest failed its schema or checksum check.")
    accessed: set[str] = set()
    for row in manifest.get("screening", []):
        if isinstance(row, Mapping) and isinstance(row.get("root_scene_id"), str):
            accessed.add(str(row["root_scene_id"]))
    for field in ("root_collection_status", "root_collection_results"):
        value = manifest.get(field, {})
        if isinstance(value, Mapping):
            accessed.update(str(root_id) for root_id in value)
    selected = manifest.get("selected_root_ids", {})
    if isinstance(selected, Mapping):
        for values in selected.values():
            if isinstance(values, list):
                accessed.update(str(root_id) for root_id in values)
    return accessed


def select_development_screen_roots(
    split_manifest: Mapping[str, Any],
    prior_study_manifest: Mapping[str, Any],
    root_count: int,
    excluded_root_ids: Sequence[str] = (),
) -> tuple[list[dict[str, Any]], list[str]]:
    """Take a fixed numeric-order block from v2 train roots never screened or collected before."""
    if not verify_split_manifest(split_manifest):
        raise BenchmarkV2Error("Development split checksum is invalid.")
    if split_manifest.get("study_schema_id") != "rewind-study-v2-root-splits-v1":
        raise BenchmarkV2Error("Strength screening requires the separate Study-v2 root namespace.")
    if isinstance(root_count, bool) or not isinstance(root_count, int) or root_count <= 0:
        raise BenchmarkV2Error("Development screen root count must be a positive integer.")
    accessed = _historically_accessed_roots(prior_study_manifest) | {str(value) for value in excluded_root_ids}
    candidates = [
        dict(row)
        for row in split_manifest.get("roots", [])
        if isinstance(row, Mapping)
        and row.get("split") == "train"
        and row.get("cohort") == "study_v2_candidate"
        and isinstance(row.get("root_scene_id"), str)
        and row["root_scene_id"] not in accessed
    ]
    candidates.sort(key=lambda row: (int(row["seed"]), str(row["root_scene_id"])))
    if len(candidates) < root_count:
        raise BenchmarkV2Error(f"Only {len(candidates)} unused v2 training roots remain; {root_count} were requested.")
    selected = candidates[:root_count]
    if any(row["split"] != "train" for row in selected) or len({row["root_scene_id"] for row in selected}) != root_count:
        raise BenchmarkV2Error("Development strength-screen roots are not a unique train-only block.")
    return selected, sorted(accessed)


def _prior_screen_exclusions(root: Path, paths: Sequence[str]) -> tuple[set[str], dict[str, str]]:
    excluded: set[str] = set()
    hashes: dict[str, str] = {}
    for relative in paths:
        path = _resolve(root, str(relative))
        report = _read_json(path)
        if report.get("schema_id") != SCREEN_SCHEMA_ID:
            raise BenchmarkV2Error(f"Prior strength-screen report has an unsupported schema: {relative}.")
        screened_roots = report.get("screened_root_ids")
        if not isinstance(screened_roots, list) or any(not isinstance(value, str) for value in screened_roots):
            raise BenchmarkV2Error(f"Prior strength-screen report has malformed root provenance: {relative}.")
        if report.get("rows_path") and report.get("rows_sha256"):
            rows_path = _resolve(root, str(report["rows_path"]))
            if _sha256_file(rows_path) != report["rows_sha256"]:
                raise BenchmarkV2Error(f"Prior strength-screen raw rows changed: {relative}.")
        excluded.update(screened_roots)
        hashes[str(path.relative_to(root))] = _sha256_file(path)
    return excluded, hashes


def _phase04_test_roots(root: Path, config: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    split_path = _resolve(root, config["models"]["phase04_split_manifest"])
    split = _read_json(split_path)
    if not verify_split_manifest(split) or split.get("checksum_sha256") != PHASE04_SPLIT_CHECKSUM:
        raise BenchmarkV2Error("Phase 04 split failed the v2-pinned internal checksum.")
    rows = [
        dict(row)
        for row in split.get("roots", [])
        if isinstance(row, Mapping) and row.get("cohort") == "candidate_pool" and row.get("split") == "test"
    ]
    heldout_ids = set(split.get("heldout_disturbance_root_ids", []))
    evaluation_path = _resolve(root, config["models"]["evaluation_seed_manifest"])
    evaluation_ids = set(_read_json(evaluation_path).get("accepted_seed_ids", []))
    all_root_rows = [row for row in split.get("roots", []) if isinstance(row, Mapping)]
    all_root_ids = [str(row.get("root_scene_id")) for row in all_root_rows]
    all_root_seeds = [int(row["seed"]) for row in all_root_rows]
    if len(all_root_ids) != len(set(all_root_ids)) or len(all_root_seeds) != len(set(all_root_seeds)):
        raise BenchmarkV2Error("Phase 04 split contains overlapping root IDs or seeds across assigned groups.")
    root_ids = [str(row.get("root_scene_id")) for row in rows]
    seeds = [int(row["seed"]) for row in rows]
    if len(rows) != 184 or len(set(root_ids)) != 184 or len(set(seeds)) != 184:
        raise BenchmarkV2Error(f"Expected exactly 184 unique candidate_pool test roots; found {len(rows)}.")
    if set(root_ids) & heldout_ids or set(seeds) & evaluation_ids:
        raise BenchmarkV2Error("Phase 04 test allowlist overlaps a consumed held-out or reserved evaluation root.")
    if len(heldout_ids) != 20:
        raise BenchmarkV2Error("The consumed Phase 09 held-out disturbance group is not exactly 20 roots.")
    return split, sorted(rows, key=lambda row: (int(row["seed"]), str(row["root_scene_id"])))


def _validate_frozen_test_root_partition(
    frozen_split: Mapping[str, Any],
    split: Mapping[str, Any],
    test_roots: Sequence[Mapping[str, Any]],
    evaluation_seed_ids: Sequence[int],
) -> None:
    root_ids = [str(row["root_scene_id"]) for row in test_roots]
    root_seeds = [int(row["seed"]) for row in test_roots]
    consumed_ids = sorted(str(value) for value in split.get("heldout_disturbance_root_ids", []))
    reserved_ids = sorted(int(value) for value in evaluation_seed_ids)
    if (
        frozen_split.get("path") is None
        or frozen_split.get("internal_checksum_sha256") != split.get("checksum_sha256")
        or frozen_split.get("file_sha256") is None
        or frozen_split.get("candidate_pool_test_root_count") != 184
        or frozen_split.get("candidate_pool_test_root_ids") != root_ids
        or frozen_split.get("candidate_pool_test_root_ids_sha256") != hashlib.sha256(_canonical_json(root_ids)).hexdigest()
        or frozen_split.get("consumed_phase09_heldout_root_ids_excluded") != consumed_ids
        or frozen_split.get("reserved_evaluation_seed_ids_excluded") != reserved_ids
        or frozen_split.get("test_root_resets") != 0
        or set(root_ids) & set(consumed_ids)
        or set(root_seeds) & set(reserved_ids)
    ):
        raise BenchmarkV2Error("Frozen test allowlist is not exactly the unused Phase 04 candidate_pool test partition.")


def _runtime_versions() -> dict[str, str]:
    return {
        package: importlib.metadata.version(package)
        for package in ("gymnasium", "gymnasium-robotics", "mujoco", "numpy", "torch")
    }


def _report_mappings(value: Any) -> list[Mapping[str, Any]]:
    result: list[Mapping[str, Any]] = []
    if isinstance(value, Mapping):
        result.append(value)
        for child in value.values():
            result.extend(_report_mappings(child))
    elif isinstance(value, list):
        for child in value:
            result.extend(_report_mappings(child))
    return result


def _validate_selected_model_report(report: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    models = config["models"]
    dynamics_document = report.get("dynamics")
    risk_document = report.get("risk")
    if not isinstance(dynamics_document, Mapping) or not isinstance(risk_document, Mapping):
        raise BenchmarkV2Error("Calibration-selection report is missing model-family records.")
    dynamics_selected = dynamics_document.get("selected_on_calibration")
    risk_selected = risk_document.get("selected_on_calibration")
    if not isinstance(dynamics_selected, Mapping) or not isinstance(risk_selected, Mapping):
        raise BenchmarkV2Error("Calibration-selection report is missing selected model records.")
    if (
        dynamics_selected.get("model_type") != models["dynamics_model"]
        or int(dynamics_selected.get("seed", -1)) != int(models["dynamics_seed"])
        or risk_selected.get("model_type") != config["warning"]["model"]
        or int(risk_selected.get("seed", -1)) != int(models["risk_seed"])
    ):
        raise BenchmarkV2Error("Selected architectures/seeds differ from the calibration-only model report.")
    threshold_document = risk_selected.get("threshold")
    selected_threshold = threshold_document.get("selected_threshold") if isinstance(threshold_document, Mapping) else None
    if selected_threshold is None or not math.isfinite(float(selected_threshold)) or not math.isclose(
        float(selected_threshold), float(config["warning"]["threshold"]), rel_tol=0.0, abs_tol=1e-12
    ):
        raise BenchmarkV2Error("Frozen warning threshold differs from the calibration-only selection report.")
    entries = _report_mappings(report)
    for model_key, model_type, seed_key, expected_hash in (
        ("dynamics_checkpoint", models["dynamics_model"], "dynamics_seed", models["dynamics_checkpoint_sha256"]),
        ("risk_checkpoint", config["warning"]["model"], "risk_seed", models["risk_checkpoint_sha256"]),
    ):
        checkpoint_name = Path(models[model_key]).name
        seed = int(models[seed_key])
        matches = [
            entry
            for entry in entries
            if entry.get("model_type") == model_type
            and int(entry.get("seed", -1)) == seed
            and entry.get("checkpoint_path") == checkpoint_name
            and entry.get("checkpoint_sha256") == expected_hash
        ]
        if not matches:
            raise BenchmarkV2Error(f"Calibration-selected {model_key} is not bound to its report/checkpoint hash.")


def _adapt_risk_replicate_checkpoint(
    checkpoint: Mapping[str, Any],
    *,
    split_checksum: str,
    expected_seed: int,
    expected_temperature: float,
) -> tuple[dict[str, Any], RiskSettings]:
    observation_width = sum(int(FEATURE_WIDTHS[name]) for name in FEATURE_ALLOWLIST)
    if (
        checkpoint.get("schema_id") != "rewind-risk-model-replicate-v1"
        or checkpoint.get("feature_schema_id") != FEATURE_SCHEMA_ID
        or checkpoint.get("feature_order") != list(FEATURE_ALLOWLIST)
        or checkpoint.get("input_order") != RISK_INPUT_ORDER
        or int(checkpoint.get("risk_history_width", -1)) != RISK_HISTORY_WIDTH
        or checkpoint.get("model_type") != "gru"
        or int(checkpoint.get("training_seed", -1)) != expected_seed
        or checkpoint.get("frozen_split_checksum_sha256") != split_checksum
    ):
        raise BenchmarkV2Error("Finish 06 risk checkpoint schema, feature, seed, or split contract is unsupported.")
    for key in (
        "future_actions_or_observations_used_as_inputs",
        "disturbance_metadata_used_as_input",
        "controller_information_used_as_input",
        "simulator_state_used_as_input",
        "official_test_roots_loaded",
    ):
        if checkpoint.get(key) is not False:
            raise BenchmarkV2Error(f"Finish 06 risk checkpoint violates its declared input boundary: {key}.")
    settings_document = checkpoint.get("risk_settings")
    scaler = checkpoint.get("scaler")
    temperature_document = checkpoint.get("temperature_calibration")
    if not isinstance(settings_document, Mapping) or not isinstance(scaler, Mapping) or not isinstance(temperature_document, Mapping):
        raise BenchmarkV2Error("Finish 06 risk checkpoint is missing settings, scaler, or calibration metadata.")
    try:
        settings = RiskSettings(**dict(settings_document))
        temperature = float(temperature_document["temperature"])
        means = np.asarray(scaler["observation_mean"], dtype=np.float64)
        scales = np.asarray(scaler["observation_scale"], dtype=np.float64)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise BenchmarkV2Error(f"Finish 06 risk checkpoint metadata is malformed: {error}") from error
    if (
        means.shape != (observation_width,)
        or scales.shape != (observation_width,)
        or not np.isfinite(means).all()
        or not np.isfinite(scales).all()
        or np.any(scales <= 0)
        or not math.isfinite(temperature)
        or temperature <= 0
        or not math.isclose(temperature, expected_temperature, rel_tol=0.0, abs_tol=1e-12)
        or settings.history_length != int(settings_document["history_length"])
        or settings.gru_hidden_size <= 0
    ):
        raise BenchmarkV2Error("Finish 06 risk checkpoint scaler or calibration temperature is invalid.")
    if not isinstance(checkpoint.get("state_dict"), Mapping):
        raise BenchmarkV2Error("Finish 06 risk checkpoint has no GRU state dictionary.")
    adapted = {
        "model_settings": {"history_length": settings.history_length, "gru_hidden_size": settings.gru_hidden_size},
        "scaler": dict(scaler),
        "calibration": {"gru": {"temperature": temperature}},
        "frozen_split_checksum_sha256": split_checksum,
        "source_schema_id": checkpoint["schema_id"],
        "training_seed": int(checkpoint["training_seed"]),
        "training_root_scene_ids": list(checkpoint.get("training_root_scene_ids", [])),
        "calibration_root_scene_ids": list(checkpoint.get("calibration_root_scene_ids", [])),
    }
    return adapted, settings


def _load_risk_replicate_checkpoint(
    path: Path,
    *,
    split_manifest: Mapping[str, Any],
    calibration_root_ids: set[str],
    expected_seed: int,
    expected_temperature: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from rewind.dynamics import _require_torch

    torch = _require_torch()
    try:
        raw_checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise BenchmarkV2Error(f"Cannot safely load Finish 06 risk checkpoint: {error}") from error
    if not isinstance(raw_checkpoint, Mapping):
        raise BenchmarkV2Error("Finish 06 risk checkpoint is not a mapping.")
    adapted, settings = _adapt_risk_replicate_checkpoint(
        raw_checkpoint,
        split_checksum=str(split_manifest["checksum_sha256"]),
        expected_seed=expected_seed,
        expected_temperature=expected_temperature,
    )
    phase04_train_ids = {
        str(row["root_scene_id"])
        for row in split_manifest.get("roots", [])
        if isinstance(row, Mapping) and row.get("split") == "train" and row.get("cohort") == "candidate_pool"
    }
    training_ids = set(adapted["training_root_scene_ids"])
    calibration_ids = set(adapted["calibration_root_scene_ids"])
    scaler_ids = set(str(value) for value in adapted["scaler"].get("fit_root_scene_ids", []))
    if (
        not training_ids
        or not calibration_ids
        or training_ids & calibration_ids
        or not training_ids.issubset(phase04_train_ids)
        or not calibration_ids.issubset(calibration_root_ids)
        or scaler_ids != training_ids
    ):
        raise BenchmarkV2Error("Finish 06 risk training/scaler roots must be Phase 04 train-only and calibration roots must match the frozen calibration group.")
    try:
        network = _make_risk_network("gru", settings).cpu()
        network.load_state_dict(raw_checkpoint["state_dict"])
        network.eval()
        torch.set_num_threads(1)
    except (RuntimeError, ValueError) as error:
        raise BenchmarkV2Error(f"Finish 06 GRU state dictionary does not load into the shared risk primitive: {error}") from error
    return adapted, {"gru": network}


def _protocol_from_config(config: Mapping[str, Any]) -> dict[str, Any]:
    environment = dict(config["environment"])
    return {
        "environment": {
            "expected_control_period_s": float(environment["expected_control_period_s"]),
            "action_bounds": list(environment["action_bounds"]),
            "study_hold_steps": int(environment["study_hold_steps"]),
        },
        "warning": dict(config["warning"]),
        "relative_trigger": dict(config["relative_trigger"]),
        "planner": dict(config["planner"]),
    }


def _validate_protocol_contract(config: Mapping[str, Any]) -> None:
    environment = config["environment"]
    warning = config["warning"]
    planner = config["planner"]
    trigger = config["relative_trigger"]
    scenario = config["scenario"]
    if (
        environment.get("task_id") != "FetchPickAndPlace-v4"
        or int(environment.get("max_episode_steps", -1)) != 100
        or not math.isclose(float(environment.get("expected_control_period_s", -1.0)), 0.04, rel_tol=0.0, abs_tol=1e-12)
        or environment.get("action_bounds") != [-1.0, 1.0]
        or int(environment.get("study_hold_steps", -1)) != 5
        or environment.get("controller_version") != CONTROLLER_VERSION
    ):
        raise BenchmarkV2Error("V2 task/controller contract must retain its frozen deadline, action, period, and hold rule.")
    if (
        warning.get("model") != "gru"
        or not math.isclose(float(warning.get("threshold", -1.0)), 0.9975677141887671, rel_tol=0.0, abs_tol=1e-12)
        or float(warning.get("temperature", -1.0)) != 1.0
        or int(warning.get("minimum_dwell_steps", -1)) != 2
        or float(warning.get("release_threshold_ratio", -1.0)) != 0.5
        or int(warning.get("cooldown_steps", -1)) != 10
    ):
        raise BenchmarkV2Error("V2 warning model or calibration settings differ from the frozen selection.")
    planner_expected = {
        "short_horizon_steps": 10,
        "selection_horizon_steps": 30,
        "replan_interval_steps": 10,
        "skill_commitment_steps": 10,
        "maximum_interventions": 2,
        "cooldown_steps": 10,
        "maximum_input_z": 12.0,
        "support_weight": 8.0,
        "goal_weight": 1.0,
        "effort_weight": 0.15,
        "switching_weight": 0.25,
        "uncertainty_weight": 0.5,
    }
    if dict(planner) != planner_expected:
        raise BenchmarkV2Error("V2 planner horizons or cost weights differ from the protocol freeze.")
    if (
        float(trigger.get("displacement_m", -1.0)) != 0.025
        or int(trigger.get("sustained_steps", -1)) != 3
        or int(trigger.get("cooldown_steps", -1)) != 15
        or trigger.get("only_after_verified_lift") is not True
        or scenario.get("disturbance_kind") != "lateral_force"
        or int(scenario.get("disturbance_start_step_one_based", -1)) != 25
        or int(scenario.get("disturbance_duration_steps", -1)) != 3
        or scenario.get("force_axis_newtons") != [1.0, 0.0, 0.0]
        or [float(value) for value in scenario.get("candidate_force_levels_newtons", [])] != [0.5, 2.0, 5.0, 10.0, 20.0]
    ):
        raise BenchmarkV2Error("V2 relative trigger or force-scenario contract differs from the frozen design.")
    selected = [float(value) for value in scenario.get("selected_force_levels_newtons", [])]
    if len(selected) != 3 or len(set(selected)) != 3 or any(value not in [0.5, 2.0, 5.0, 10.0, 20.0] for value in selected):
        raise BenchmarkV2Error("V2 must freeze exactly three distinct strengths from the five screened candidates.")
    if config["protocol"].get("primary_outcome") != "study_success" or config["protocol"].get("primary_contrast") != "D minus B in percentage points, equally weighting the three force-strength strata":
        raise BenchmarkV2Error("V2 primary outcome or contrast differs from the protocol plan.")
    if int(config["protocol"].get("bootstrap_replicates", -1)) != 10000 or int(config["protocol"].get("bootstrap_seed", -1)) != 20261229:
        raise BenchmarkV2Error("V2 root-bootstrap repetitions or seed differ from the frozen plan.")


def _verify_model_inputs(
    root: Path,
    config: Mapping[str, Any],
    split_manifest: Mapping[str, Any],
    calibration_root_ids: set[str],
) -> tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]]:
    models = config["models"]
    dynamics_path = _resolve(root, models["dynamics_checkpoint"])
    risk_path = _resolve(root, models["risk_checkpoint"])
    report_path = _resolve(root, models["model_report"])
    if _sha256_file(dynamics_path) != models["dynamics_checkpoint_sha256"]:
        raise BenchmarkV2Error("Selected dynamics checkpoint is missing or has the wrong SHA-256.")
    if _sha256_file(risk_path) != models["risk_checkpoint_sha256"]:
        raise BenchmarkV2Error("Selected warning checkpoint is missing or has the wrong SHA-256.")
    report = _read_json(report_path)
    _validate_selected_model_report(report, config)
    predictor, dynamics_checkpoint = load_predictor(dynamics_path)
    risk_checkpoint, risk_networks = _load_risk_replicate_checkpoint(
        risk_path,
        split_manifest=split_manifest,
        calibration_root_ids=calibration_root_ids,
        expected_seed=int(models["risk_seed"]),
        expected_temperature=float(config["warning"]["temperature"]),
    )
    dynamics_partition = dynamics_checkpoint.get("internal_root_partition")
    if not isinstance(dynamics_partition, Mapping):
        raise BenchmarkV2Error("Selected dynamics checkpoint is missing its train/calibration root partition.")
    dynamics_train = set(str(value) for value in dynamics_partition.get("training_root_scene_ids", []))
    dynamics_calibration = set(str(value) for value in dynamics_partition.get("calibration_root_scene_ids", []))
    dynamics_scaler_roots = set(str(value) for value in dynamics_checkpoint.get("scaler", {}).get("training_root_scene_ids", []))
    dynamics_partition_checksum = hashlib.sha256(_canonical_json({
        "training": sorted(dynamics_train),
        "calibration": sorted(dynamics_calibration),
    })).hexdigest()
    phase04_train_ids = {
        str(row["root_scene_id"])
        for row in split_manifest.get("roots", [])
        if isinstance(row, Mapping) and row.get("split") == "train" and row.get("cohort") == "candidate_pool"
    }
    if (
        int(dynamics_checkpoint.get("seed", -1)) != int(models["dynamics_seed"])
        or not dynamics_train
        or not dynamics_calibration
        or dynamics_train & dynamics_calibration
        or not dynamics_train.issubset(phase04_train_ids)
        or not dynamics_calibration.issubset(calibration_root_ids)
        or dynamics_scaler_roots != dynamics_train
        or dynamics_partition.get("checksum_sha256") != dynamics_partition_checksum
    ):
        raise BenchmarkV2Error("Selected dynamics train/calibration/scaler roots violate the frozen assignments.")
    if (
        predictor.model_type != "mlp"
        or dynamics_checkpoint.get("frozen_split_checksum_sha256") != split_manifest.get("checksum_sha256")
        or risk_checkpoint.get("frozen_split_checksum_sha256") != split_manifest.get("checksum_sha256")
        or "gru" not in risk_networks
    ):
        raise BenchmarkV2Error("Selected models do not match the frozen Phase 04 split or model architecture.")
    return predictor, risk_checkpoint, risk_networks, {
        "report": report,
        "report_sha256": _sha256_file(report_path),
        "dynamics_checkpoint_sha256": models["dynamics_checkpoint_sha256"],
        "risk_checkpoint_sha256": models["risk_checkpoint_sha256"],
        "dynamics_checkpoint_path": str(models["dynamics_checkpoint"]),
        "risk_checkpoint_path": str(models["risk_checkpoint"]),
    }


def run_strength_screen(
    *,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG,
    output_directory: Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    config_path = Path(config_path).resolve()
    config = _load_config(config_path)
    _validate_protocol_contract(config)
    if config["protocol"].get("protocol_id") != "rewind-phase09-controlled-benchmark-v2":
        raise BenchmarkV2Error("Unexpected v2 protocol identifier.")
    configured_output = _resolve(root, config["strength_screen"]["output_directory"])
    if _resolve(root, "configs/benchmark-v2-freeze.json").exists() or configured_output.exists():
        raise BenchmarkV2Error("The v2 strength-screen block is already used or frozen; do not rerun it.")
    output = Path(output_directory or _resolve(root, config["strength_screen"]["output_directory"]))
    if not output.is_absolute():
        output = root / output
    output = output.resolve()
    if root not in output.parents:
        raise BenchmarkV2Error("Strength-screen output must remain beneath the repository root.")
    if (output / "strength-screen-report.json").exists():
        raise BenchmarkV2Error("This development screen already has a report; choose a fresh output directory.")
    output.mkdir(parents=True, exist_ok=True)

    phase04_split, test_roots = _phase04_test_roots(root, config)
    development_split_path = _resolve(root, config["strength_screen"]["development_split_manifest"])
    development_history_path = _resolve(root, config["strength_screen"]["prior_study_manifest"])
    development_split = _read_json(development_split_path)
    development_history = _read_json(development_history_path)
    if development_split.get("checksum_sha256") != config["strength_screen"]["development_split_checksum_sha256"]:
        raise BenchmarkV2Error("Study-v2 development split differs from its reviewed internal checksum.")
    if development_history.get("checksum_sha256") != config["strength_screen"]["prior_study_manifest_checksum_sha256"]:
        raise BenchmarkV2Error("Prior Study-v2 manifest differs from its reviewed checksum.")
    prior_screen_paths = [str(value) for value in config["strength_screen"].get("prior_screen_report_paths", [])]
    prior_screen_roots, prior_screen_hashes = _prior_screen_exclusions(root, prior_screen_paths)
    screen_roots, previously_accessed = select_development_screen_roots(
        development_split,
        development_history,
        int(config["strength_screen"]["root_count"]),
        prior_screen_roots,
    )
    phase04_root_ids = {str(row["root_scene_id"]) for row in phase04_split.get("roots", [])}
    phase04_root_ids.update(str(value) for value in phase04_split.get("heldout_disturbance_root_ids", []))
    if any(str(row["root_scene_id"]) in phase04_root_ids for row in screen_roots):
        raise BenchmarkV2Error("Development screen overlaps the legacy Phase 04 root namespace.")

    calibration_manifest_path = _resolve(root, config["models"]["validation_calibration_manifest"])
    calibration_manifest = _read_json(calibration_manifest_path)
    if (
        not _verify_seal(calibration_manifest)
        or calibration_manifest.get("checksum_sha256") != config["models"]["validation_calibration_manifest_checksum_sha256"]
        or calibration_manifest.get("split_manifest_sha256") != phase04_split.get("checksum_sha256")
    ):
        raise BenchmarkV2Error("Phase 04 validation/calibration manifest failed its checksum or split binding.")
    calibration_rows = calibration_manifest.get("root_groups", {}).get("calibration")
    if not isinstance(calibration_rows, list) or not calibration_rows:
        raise BenchmarkV2Error("Phase 04 validation/calibration manifest has no calibration root group.")
    calibration_root_ids = {str(value) for value in calibration_rows}

    environment_config = load_config(_resolve(root, config["environment"]["config"]))
    controller_config = load_controller_config(_resolve(root, config["environment"]["controller_config"]))
    if environment_config.id != config["environment"]["task_id"]:
        raise BenchmarkV2Error("Runtime environment ID differs from the v2 protocol.")
    if int(environment_config.max_episode_steps) != int(config["environment"]["max_episode_steps"]):
        raise BenchmarkV2Error("Runtime episode deadline differs from the v2 protocol.")
    if CONTROLLER_VERSION != config["environment"]["controller_version"]:
        raise BenchmarkV2Error("Scripted controller implementation differs from the v2 protocol.")
    versions = _runtime_versions()
    for package, expected in config["protocol"]["versions"].items():
        if versions.get(package) != expected:
            raise BenchmarkV2Error(f"Dependency mismatch for {package}: expected {expected}, got {versions.get(package)}.")

    predictor, risk_checkpoint, risk_networks, model_provenance = _verify_model_inputs(
        root, config, phase04_split, calibration_root_ids
    )
    planner_settings = PlannerSettings(**dict(config["planner"]))
    protocol = _protocol_from_config(config)
    eligibility: list[dict[str, Any]] = []
    environment = make_environment(environment_config)
    try:
        dt = float(environment.unwrapped.dt)
        if not math.isclose(dt, float(config["environment"]["expected_control_period_s"]), abs_tol=1e-9):
            raise BenchmarkV2Error("Measured control period differs from the v2 protocol.")
        for root_row in screen_roots:
            root_id = str(root_row["root_scene_id"])
            seed = int(root_row["seed"])
            try:
                observation, _ = environment.reset(seed=seed)
                state = FetchState.from_observation(observation, dt)
                lift = float(state.desired_goal[2] - state.object_position[2])
                eligible = bool(math.isfinite(lift) and lift >= controller_config.minimum_airborne_goal_lift_m)
                eligibility.append({
                    "root_scene_id": root_id,
                    "seed": seed,
                    "outer_split": "train",
                    "eligible": eligible,
                    "initial_goal_lift_m": lift,
                    "rejection_reason": None if eligible else "goal_below_airborne_threshold",
                })
            except Exception as error:
                eligibility.append({
                    "root_scene_id": root_id,
                    "seed": seed,
                    "outer_split": "train",
                    "eligible": False,
                    "initial_goal_lift_m": None,
                    "rejection_reason": "technical_screen_failure",
                    "technical_error": f"{type(error).__name__}: {error}",
                })
    finally:
        environment.close()

    eligible_roots = [row for row in eligibility if row["eligible"]]
    forces = [float(value) for value in config["scenario"]["candidate_force_levels_newtons"]]
    if len(forces) != 5 or len(set(forces)) != 5 or any(not 0 < value <= 25.0 for value in forces):
        raise BenchmarkV2Error("The development screen requires five distinct force levels within 25 N.")
    if [float(value) for value in config["scenario"]["force_axis_newtons"]] != [1.0, 0.0, 0.0]:
        raise BenchmarkV2Error("The v2 lateral-force convention is fixed to positive x.")
    csv_path = output / "strength-screen-episodes.csv"
    traces_path = output / "strength-screen-traces.jsonl"
    csv_fields = (
        "root_scene_id", "seed", "force_newtons", "condition", "study_success", "status", "steps",
        "initial_goal_lift_m", "intervention_count", "prediction_failures", "censored", "technical_failure",
        "decision_latency_p95_ms", "model_errors_json", "technical_error",
    )
    episode_rows: list[dict[str, Any]] = []
    trace_records: list[dict[str, Any]] = []
    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
        writer.writeheader()
        with traces_path.open("w", encoding="utf-8", newline="\n") as trace_file:
            for eligible_root in eligible_roots:
                for force in sorted(forces):
                    root_id = str(eligible_root["root_scene_id"])
                    seed = int(eligible_root["seed"])
                    event = DisturbanceEvent(
                        kind="lateral_force",
                        start_step=int(config["scenario"]["disturbance_start_step_one_based"]),
                        duration_steps=int(config["scenario"]["disturbance_duration_steps"]),
                        force_newtons=(force, 0.0, 0.0),
                    )
                    scenario = Scenario(root_id, seed, f"force_{format(force, '.12g')}N", "v2_strength_screen", event)
                    try:
                        result, trace = _run_episode(
                            scenario=scenario,
                            policy="B",
                            environment_config=environment_config,
                            controller_config=controller_config,
                            protocol=protocol,
                            predictor=predictor,
                            risk_checkpoint=risk_checkpoint,
                            risk_networks=risk_networks,
                            planner_settings=planner_settings,
                        )
                        row = {
                            "root_scene_id": root_id,
                            "seed": seed,
                            "force_newtons": force,
                            "condition": scenario.condition,
                            "study_success": bool(result["study_success"]),
                            "status": result["status"],
                            "steps": int(result["steps"]),
                            "initial_goal_lift_m": float(result["initial_goal_lift_m"]),
                            "intervention_count": int(result["intervention_count"]),
                            "prediction_failures": int(result["prediction_failures"]),
                            "censored": bool(result["censored"]),
                            "technical_failure": bool(result["technical_failure"]),
                            "decision_latency_p95_ms": "" if not result["decision_latency_ms"] else float(np.percentile(result["decision_latency_ms"], 95)),
                            "model_errors_json": json.dumps(result["model_errors"], sort_keys=True, separators=(",", ":")),
                            "technical_error": "",
                        }
                        trace_records.append({"scenario_id": scenario.scenario_id, "policy": "B", "trace": trace})
                    except Exception as error:
                        row = {
                            "root_scene_id": root_id,
                            "seed": seed,
                            "force_newtons": force,
                            "condition": scenario.condition,
                            "study_success": False,
                            "status": "technical_failure",
                            "steps": 0,
                            "initial_goal_lift_m": float(eligible_root["initial_goal_lift_m"]),
                            "intervention_count": 0,
                            "prediction_failures": 0,
                            "censored": False,
                            "technical_failure": True,
                            "decision_latency_p95_ms": "",
                            "model_errors_json": "{}",
                            "technical_error": f"{type(error).__name__}: {error}",
                        }
                    episode_rows.append(row)
                    writer.writerow(row)
                    csv_file.flush()
                    if trace_records and trace_records[-1]["scenario_id"] == scenario.scenario_id:
                        trace_file.write(json.dumps(trace_records[-1], sort_keys=True, allow_nan=False) + "\n")
                        trace_file.flush()

    outcomes: dict[float, list[bool]] = {force: [] for force in sorted(forces)}
    for row in episode_rows:
        if row["status"] == "completed" and not row["technical_failure"] and not row["censored"]:
            outcomes[float(row["force_newtons"])].append(bool(row["study_success"]))
    technical_failures = sum(bool(row["technical_failure"]) for row in episode_rows) + sum(
        row["rejection_reason"] == "technical_screen_failure" for row in eligibility
    )
    expected_episodes = len(eligible_roots) * len(forces)
    complete_screen = (
        technical_failures == 0
        and len(episode_rows) == expected_episodes
        and all(len(outcomes[force]) == len(eligible_roots) for force in forces)
        and all(not row["censored"] for row in episode_rows)
    )
    selection = select_force_strengths(outcomes) if complete_screen and eligible_roots else None
    report = {
        "schema_id": SCREEN_SCHEMA_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE" if complete_screen and selection is not None else "INCOMPLETE",
        "policy_used_for_selection": "B",
        "other_policy_outcomes_used": False,
        "calibration_validation_or_test_outcomes_used": False,
        "test_root_resets": 0,
        "final_test_roots_opened": False,
        "strength_candidates_newtons": sorted(forces),
        "targets_in_assignment_order": [0.8, 0.5, 0.2],
        "screening_rule": "fixed numeric-order block of unused Study-v2 train roots; initial pre-action airborne-goal eligibility once per root; B only on all five strengths; no replacement",
        "screened_root_ids": [str(row["root_scene_id"]) for row in screen_roots],
        "eligible_root_ids": [str(row["root_scene_id"]) for row in eligible_roots],
        "eligibility_rows": eligibility,
        "previously_accessed_v2_roots_excluded": previously_accessed,
        "previous_screen_report_paths": prior_screen_paths,
        "previous_screen_report_sha256": prior_screen_hashes,
        "previously_attempted_screen_roots_excluded": sorted(prior_screen_roots),
        "assigned_candidate_root_count": len(screen_roots),
        "eligible_root_count": len(eligible_roots),
        "rejected_root_count": sum(not row["eligible"] for row in eligibility),
        "episode_rows": len(episode_rows),
        "technical_failures": technical_failures,
        "censored_episodes": sum(bool(row["censored"]) for row in episode_rows),
        "success_counts_by_strength": {
            format(force, ".12g"): {"successes": sum(outcomes[force]), "denominator": len(outcomes[force]), "rate": None if not outcomes[force] else sum(outcomes[force]) / len(outcomes[force])}
            for force in sorted(forces)
        },
        "selection": selection,
        "rows_path": str(csv_path.relative_to(root)),
        "traces_path": str(traces_path.relative_to(root)),
        "rows_sha256": _sha256_file(csv_path),
        "traces_sha256": _sha256_file(traces_path),
        "input_sha256": {
            str(config_path.relative_to(root)): _sha256_file(config_path),
            str(_resolve(root, config["models"]["phase04_split_manifest"]).relative_to(root)): _sha256_file(_resolve(root, config["models"]["phase04_split_manifest"])),
            str(calibration_manifest_path.relative_to(root)): _sha256_file(calibration_manifest_path),
            str(development_split_path.relative_to(root)): _sha256_file(development_split_path),
            str(development_history_path.relative_to(root)): _sha256_file(development_history_path),
            **prior_screen_hashes,
        },
        "phase04_split_checksum_sha256": phase04_split["checksum_sha256"],
        "development_split_checksum_sha256": development_split["checksum_sha256"],
        "phase04_test_allowlist_root_count": len(test_roots),
        "model_provenance": {key: value for key, value in model_provenance.items() if key != "report"},
        "versions": versions,
    }
    _write_json_atomic(output / "strength-screen-report.json", report)
    if selection is None:
        raise BenchmarkV2Error("Strength screen is incomplete; no force levels were selected or frozen.")
    return report


def freeze_protocol(
    *,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG,
    screen_report_path: Path,
    freeze_path: Path = DEFAULT_FREEZE,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    config_path = Path(config_path).resolve()
    report_path = Path(screen_report_path)
    if not report_path.is_absolute():
        report_path = root / report_path
    report_path = report_path.resolve()
    freeze_path = Path(freeze_path)
    if not freeze_path.is_absolute():
        freeze_path = root / freeze_path
    freeze_path = freeze_path.resolve()
    if root not in report_path.parents or root not in freeze_path.parents:
        raise BenchmarkV2Error("Freeze inputs and output must remain beneath the repository root.")
    if freeze_path.exists():
        raise BenchmarkV2Error("A v2 freeze manifest already exists; refusing to overwrite it.")
    config = _load_config(config_path)
    _validate_protocol_contract(config)
    report = _read_json(report_path)
    if report.get("schema_id") != SCREEN_SCHEMA_ID or report.get("status") != "COMPLETE":
        raise BenchmarkV2Error("Only a complete B-only development screen can freeze the protocol.")
    rows_path = _resolve(root, report["rows_path"])
    if _sha256_file(rows_path) != report.get("rows_sha256"):
        raise BenchmarkV2Error("Raw strength-screen rows changed after selection.")
    if report.get("test_root_resets") != 0 or report.get("final_test_roots_opened") is not False:
        raise BenchmarkV2Error("Strength-screen provenance indicates test access.")
    if report.get("other_policy_outcomes_used") is not False or report.get("calibration_validation_or_test_outcomes_used") is not False:
        raise BenchmarkV2Error("Strength-screen selection used forbidden outcomes.")
    split, test_roots = _phase04_test_roots(root, config)
    _, raw_successes = _read_screen_rows(root, report, config)
    selection = select_force_strengths(raw_successes)
    if report.get("selection") != selection:
        raise BenchmarkV2Error("Strength selection does not independently recompute from raw B-only rows.")
    expected_selected = [float(value) for value in config["scenario"].get("selected_force_levels_newtons", [])]
    if expected_selected != selection["selected_force_levels_newtons"]:
        raise BenchmarkV2Error("Config selected force levels do not match the independently recomputed screen.")
    if report.get("phase04_split_checksum_sha256") != split.get("checksum_sha256"):
        raise BenchmarkV2Error("Screen and frozen test allowlist use different Phase 04 split manifests.")

    input_paths = [
        config_path,
        _resolve(root, config["models"]["phase04_split_manifest"]),
        _resolve(root, config["models"]["evaluation_seed_manifest"]),
        _resolve(root, config["models"]["validation_calibration_manifest"]),
        _resolve(root, config["models"]["model_report"]),
        _resolve(root, config["models"]["dynamics_checkpoint"]),
        _resolve(root, config["models"]["risk_checkpoint"]),
        _resolve(root, config["strength_screen"]["development_split_manifest"]),
        _resolve(root, config["strength_screen"]["prior_study_manifest"]),
        *[
            _resolve(root, relative)
            for relative in (
                "configs/default.toml", "configs/controller.toml", "configs/planner.toml",
                "configs/dynamics.toml", "configs/risk.toml", "configs/study-v2.toml",
                "configs/study-v2-seeds.json", "requirements-lock-win-py311-release.txt",
                "src/rewind/benchmark.py", "src/rewind/controller.py", "src/rewind/recovery.py",
                "src/rewind/disturbance.py", "src/rewind/environment.py", "src/rewind/state.py",
                "src/rewind/dynamics.py", "src/rewind/risk.py", "src/rewind/planner.py",
            )
        ],
    ]
    input_hashes = {str(path.relative_to(root)): _sha256_file(path) for path in input_paths}
    root_ids = [str(row["root_scene_id"]) for row in test_roots]
    consumed_ids = sorted(str(value) for value in split.get("heldout_disturbance_root_ids", []))
    document = _seal({
        "schema_id": FREEZE_SCHEMA_ID,
        "protocol_id": config["protocol"]["protocol_id"],
        "status": "FROZEN_AWAITING_EXPLICIT_TEST_APPROVAL",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_config_path": str(config_path.relative_to(root)),
        "protocol_config_sha256": _sha256_file(config_path),
        "input_sha256": input_hashes,
        "versions": _runtime_versions(),
        "models": {
            "dynamics_model": config["models"]["dynamics_model"],
            "dynamics_checkpoint": config["models"]["dynamics_checkpoint"],
            "dynamics_checkpoint_sha256": config["models"]["dynamics_checkpoint_sha256"],
            "warning_model": config["warning"]["model"],
            "warning_checkpoint": config["models"]["risk_checkpoint"],
            "warning_checkpoint_sha256": config["models"]["risk_checkpoint_sha256"],
            "model_report": config["models"]["model_report"],
            "model_report_sha256": _sha256_file(_resolve(root, config["models"]["model_report"])),
        },
        "phase04_split": {
            "path": config["models"]["phase04_split_manifest"],
            "file_sha256": _sha256_file(_resolve(root, config["models"]["phase04_split_manifest"])),
            "internal_checksum_sha256": split["checksum_sha256"],
            "validation_calibration_manifest_path": config["models"]["validation_calibration_manifest"],
            "validation_calibration_manifest_file_sha256": _sha256_file(_resolve(root, config["models"]["validation_calibration_manifest"])),
            "validation_calibration_manifest_internal_checksum_sha256": config["models"]["validation_calibration_manifest_checksum_sha256"],
            "calibration_root_ids": sorted(str(value) for value in _read_json(_resolve(root, config["models"]["validation_calibration_manifest"])).get("root_groups", {}).get("calibration", [])),
            "candidate_pool_test_root_count": len(root_ids),
            "candidate_pool_test_root_ids": root_ids,
            "candidate_pool_test_root_ids_sha256": hashlib.sha256(_canonical_json(root_ids)).hexdigest(),
            "consumed_phase09_heldout_root_ids_excluded": consumed_ids,
            "reserved_evaluation_seed_ids_excluded": sorted(int(value) for value in _read_json(_resolve(root, config["models"]["evaluation_seed_manifest"])).get("accepted_seed_ids", [])),
            "test_root_resets": 0,
        },
        "development_strength_screen": {
            "report_path": str(report_path.relative_to(root)),
            "report_sha256": _sha256_file(report_path),
            "rows_path": report["rows_path"],
            "rows_sha256": report["rows_sha256"],
            "traces_path": report["traces_path"],
            "traces_sha256": report["traces_sha256"],
            "development_split_path": config["strength_screen"]["development_split_manifest"],
            "development_split_file_sha256": _sha256_file(_resolve(root, config["strength_screen"]["development_split_manifest"])),
            "development_split_internal_checksum_sha256": report["development_split_checksum_sha256"],
            "candidate_root_ids": report["screened_root_ids"],
            "eligible_root_ids": report["eligible_root_ids"],
            "eligibility_rows": report["eligibility_rows"],
            "policy": "B",
            "success_counts_by_strength": report["success_counts_by_strength"],
            "selection": selection,
            "selection_uses_calibration_validation_or_test_outcomes": False,
        },
        "scenario": {
            "clean_control_plus_force_levels_newtons": selection["selected_force_levels_newtons"],
            "disturbance_kind": "lateral_force",
            "start_step_one_based": int(config["scenario"]["disturbance_start_step_one_based"]),
            "duration_steps": int(config["scenario"]["disturbance_duration_steps"]),
            "positive_x_convention": True,
            "maximum_force_newtons": 25.0,
        },
        "primary_outcome": config["protocol"]["primary_outcome"],
        "primary_contrast": config["protocol"]["primary_contrast"],
        "bootstrap": {
            "unit": "whole root scene, keeping every arm and force sibling together",
            "replicates": int(config["protocol"]["bootstrap_replicates"]),
            "seed": int(config["protocol"]["bootstrap_seed"]),
            "force_strata_equal_weight": True,
        },
        "sample_size_rationale": config["protocol"]["sample_size_rationale"],
        "final_test_roots_opened": False,
        "explicit_user_approval_for_test_pending": True,
    })
    _write_json_atomic(freeze_path, document)
    return document


def _read_screen_rows(root: Path, report: Mapping[str, Any], config: Mapping[str, Any]) -> tuple[list[dict[str, str]], dict[float, list[bool]]]:
    rows_path = _resolve(root, str(report["rows_path"]))
    if _sha256_file(rows_path) != report.get("rows_sha256"):
        raise BenchmarkV2Error("Strength-screen CSV does not match the recorded checksum.")
    expected_roots = set(str(value) for value in report.get("eligible_root_ids", []))
    forces = [float(value) for value in config["scenario"]["candidate_force_levels_newtons"]]
    successes: dict[float, list[bool]] = {force: [] for force in forces}
    seen: set[tuple[str, float]] = set()
    rows: list[dict[str, str]] = []
    with rows_path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            try:
                root_id = str(row["root_scene_id"])
                force = float(row["force_newtons"])
            except (KeyError, ValueError) as error:
                raise BenchmarkV2Error(f"Strength-screen CSV has a malformed row: {error}") from error
            key = (root_id, force)
            if root_id not in expected_roots or force not in successes or key in seen:
                raise BenchmarkV2Error("Strength-screen CSV contains an unexpected or duplicate root/force pair.")
            if row.get("status") != "completed" or row.get("technical_failure") != "False" or row.get("censored") != "False":
                raise BenchmarkV2Error("Strength-screen CSV contains an incomplete, technical, or censored row.")
            if row.get("study_success") not in {"True", "False"}:
                raise BenchmarkV2Error("Strength-screen CSV contains an invalid study-success value.")
            seen.add(key)
            successes[force].append(row["study_success"] == "True")
            rows.append(row)
    expected_pairs = {(root_id, force) for root_id in expected_roots for force in forces}
    if seen != expected_pairs:
        raise BenchmarkV2Error("Strength-screen CSV does not contain exactly one B episode per eligible root and force.")
    expected_counts = {
        format(force, ".12g"): {
            "successes": sum(successes[force]),
            "denominator": len(successes[force]),
            "rate": None if not successes[force] else sum(successes[force]) / len(successes[force]),
        }
        for force in forces
    }
    if (
        report.get("eligible_root_count") != len(expected_roots)
        or report.get("episode_rows") != len(rows)
        or report.get("technical_failures") != 0
        or report.get("censored_episodes") != 0
        or report.get("success_counts_by_strength") != expected_counts
    ):
        raise BenchmarkV2Error("Strength-screen denominators or success counts do not reconcile with raw CSV rows.")
    if report.get("policy_used_for_selection") != "B" or report.get("other_policy_outcomes_used") is not False:
        raise BenchmarkV2Error("Strength-screen provenance does not prove that B alone selected force levels.")
    selection = select_force_strengths(successes)
    if report.get("selection") != selection:
        raise BenchmarkV2Error("Strength-screen selection does not recompute from its raw CSV.")
    return rows, successes


def _one_shot_marker_path(root: Path, freeze: Mapping[str, Any]) -> Path:
    allowlist_hash = str(freeze.get("phase04_split", {}).get("candidate_pool_test_root_ids_sha256", ""))
    if len(allowlist_hash) != 64:
        raise BenchmarkV2Error("Frozen test root allowlist has no valid one-shot identity.")
    return root / "artifacts" / "runs" / f"phase09-v2-test-once-{allowlist_hash}.json"


def _verify_input_hashes(root: Path, hashes: Mapping[str, Any]) -> None:
    for relative, expected in hashes.items():
        path = _resolve(root, str(relative))
        if not isinstance(expected, str) or _sha256_file(path) != expected:
            raise BenchmarkV2Error(f"Frozen input is missing or changed: {relative}.")


def validate_frozen_protocol(
    *,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG,
    freeze_path: Path = DEFAULT_FREEZE,
    require_implementation: bool = True,
    allow_used_cohort: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    root = Path(project_root).resolve()
    config_path = Path(config_path).resolve()
    freeze_path = Path(freeze_path)
    if not freeze_path.is_absolute():
        freeze_path = root / freeze_path
    freeze_path = freeze_path.resolve()
    if root not in freeze_path.parents or root not in config_path.parents:
        raise BenchmarkV2Error("Frozen config and manifest must remain beneath the repository root.")
    freeze = _read_json(freeze_path)
    if (
        freeze.get("schema_id") != FREEZE_SCHEMA_ID
        or not _verify_seal(freeze)
        or freeze.get("status") != "FROZEN_AWAITING_EXPLICIT_TEST_APPROVAL"
        or freeze.get("final_test_roots_opened") is not False
        or freeze.get("explicit_user_approval_for_test_pending") is not True
    ):
        raise BenchmarkV2Error("V2 freeze is malformed, already run, or not awaiting explicit test approval.")
    if freeze.get("versions") != _runtime_versions():
        raise BenchmarkV2Error("Runtime dependency versions differ from the v2 freeze.")
    if (
        freeze.get("protocol_config_path") != str(config_path.relative_to(root))
        or freeze.get("protocol_config_sha256") != _sha256_file(config_path)
    ):
        raise BenchmarkV2Error("V2 config differs from the frozen protocol.")
    input_hashes = freeze.get("input_sha256")
    if not isinstance(input_hashes, Mapping):
        raise BenchmarkV2Error("V2 freeze has no input hash map.")
    _verify_input_hashes(root, input_hashes)
    implementation_hashes = freeze.get("implementation_sha256", {})
    if require_implementation:
        if not isinstance(implementation_hashes, Mapping):
            raise BenchmarkV2Error("V2 freeze is missing its implementation hash map.")
        _verify_input_hashes(root, implementation_hashes)
        required_implementation_paths = {
            "src/rewind/study/benchmark_v2.py",
            "src/rewind/episode_store.py",
            "src/rewind/config.py",
            "src/rewind/control_config.py",
        }
        if not required_implementation_paths.issubset(implementation_hashes):
            raise BenchmarkV2Error("V2 freeze is not bound to the runner and its split/config validation helpers.")

    config = _load_config(config_path)
    _validate_protocol_contract(config)
    split, test_roots = _phase04_test_roots(root, config)
    frozen_split = freeze.get("phase04_split", {})
    evaluation_seed_ids = _read_json(_resolve(root, config["models"]["evaluation_seed_manifest"])).get("accepted_seed_ids", [])
    _validate_frozen_test_root_partition(frozen_split, split, test_roots, evaluation_seed_ids)
    if frozen_split.get("path") != config["models"]["phase04_split_manifest"]:
        raise BenchmarkV2Error("Frozen Phase 04 split path differs from the v2 config.")
    if frozen_split.get("file_sha256") != _sha256_file(_resolve(root, config["models"]["phase04_split_manifest"])):
        raise BenchmarkV2Error("Frozen Phase 04 split file bytes changed.")
    frozen_models = freeze.get("models", {})
    if (
        frozen_models.get("dynamics_checkpoint") != config["models"]["dynamics_checkpoint"]
        or frozen_models.get("dynamics_checkpoint_sha256") != config["models"]["dynamics_checkpoint_sha256"]
        or frozen_models.get("dynamics_model") != config["models"]["dynamics_model"]
        or frozen_models.get("warning_checkpoint") != config["models"]["risk_checkpoint"]
        or frozen_models.get("warning_checkpoint_sha256") != config["models"]["risk_checkpoint_sha256"]
        or frozen_models.get("warning_model") != config["warning"]["model"]
        or frozen_models.get("model_report") != config["models"]["model_report"]
        or frozen_models.get("model_report_sha256") != _sha256_file(_resolve(root, config["models"]["model_report"]))
        or freeze.get("scenario", {}).get("disturbance_kind") != config["scenario"]["disturbance_kind"]
        or freeze.get("scenario", {}).get("start_step_one_based") != config["scenario"]["disturbance_start_step_one_based"]
        or freeze.get("scenario", {}).get("duration_steps") != config["scenario"]["disturbance_duration_steps"]
    ):
        raise BenchmarkV2Error("Frozen model or scenario settings differ from the v2 config.")
    execution_contract = freeze.get("execution_contract")
    expected_execution_contract = {
        "environment": dict(config["environment"]),
        "warning": dict(config["warning"]),
        "planner": dict(config["planner"]),
        "relative_trigger": dict(config["relative_trigger"]),
    }
    if require_implementation and execution_contract != expected_execution_contract:
        raise BenchmarkV2Error("Explicit frozen warning/planner/controller settings do not match the v2 config.")
    screen_document = freeze.get("development_strength_screen", {})
    screen_path = _resolve(root, str(screen_document.get("report_path", "")))
    if _sha256_file(screen_path) != screen_document.get("report_sha256"):
        raise BenchmarkV2Error("Frozen strength-screen report changed.")
    screen_report = _read_json(screen_path)
    if screen_report.get("schema_id") != SCREEN_SCHEMA_ID or screen_report.get("status") != "COMPLETE":
        raise BenchmarkV2Error("Frozen strength screen is not complete.")
    screen_rows, screen_successes = _read_screen_rows(root, screen_report, config)
    if require_implementation:
        screen_trace_path = _resolve(root, str(screen_document.get("traces_path", "")))
        if (
            screen_document.get("traces_path") != screen_report.get("traces_path")
            or screen_document.get("traces_sha256") != screen_report.get("traces_sha256")
            or _sha256_file(screen_trace_path) != screen_document.get("traces_sha256")
        ):
            raise BenchmarkV2Error("Frozen development decision traces changed or do not match the screen report.")
    selected = select_force_strengths(screen_successes)
    if (
        selected.get("selected_force_levels_newtons") != config["scenario"].get("selected_force_levels_newtons")
        or selected.get("selected_force_levels_newtons") != freeze.get("scenario", {}).get("clean_control_plus_force_levels_newtons")
        or screen_document.get("selection") != selected
        or screen_document.get("candidate_root_ids") != screen_report.get("screened_root_ids")
        or screen_document.get("eligible_root_ids") != screen_report.get("eligible_root_ids")
        or screen_report.get("phase04_test_allowlist_root_count") != 184
        or screen_report.get("test_root_resets") != 0
        or screen_report.get("final_test_roots_opened") is not False
    ):
        raise BenchmarkV2Error("Frozen force selection or its development-only provenance does not reconcile.")
    calibration_path = _resolve(root, config["models"]["validation_calibration_manifest"])
    calibration_manifest = _read_json(calibration_path)
    if (
        not _verify_seal(calibration_manifest)
        or calibration_manifest.get("checksum_sha256") != config["models"]["validation_calibration_manifest_checksum_sha256"]
        or calibration_manifest.get("split_manifest_sha256") != split.get("checksum_sha256")
        or frozen_split.get("validation_calibration_manifest_file_sha256") != _sha256_file(calibration_path)
        or frozen_split.get("validation_calibration_manifest_internal_checksum_sha256") != calibration_manifest.get("checksum_sha256")
        or frozen_split.get("calibration_root_ids") != sorted(str(value) for value in calibration_manifest.get("root_groups", {}).get("calibration", []))
    ):
        raise BenchmarkV2Error("Frozen calibration manifest or root assignment no longer matches the v2 freeze.")
    if _one_shot_marker_path(root, freeze).exists() and not allow_used_cohort:
        raise BenchmarkV2Error("The frozen v2 test cohort already has a durable one-shot marker.")
    return freeze, config, split, test_roots


def bind_implementation_hashes(
    *,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG,
    freeze_path: Path = DEFAULT_FREEZE,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    freeze_file = Path(freeze_path)
    if not freeze_file.is_absolute():
        freeze_file = root / freeze_file
    freeze_file = freeze_file.resolve()
    freeze, config, _, _ = validate_frozen_protocol(
        project_root=root,
        config_path=config_path,
        freeze_path=freeze_file,
        require_implementation=False,
    )
    if _one_shot_marker_path(root, freeze).exists():
        raise BenchmarkV2Error("Cannot bind runner code after the one-shot test marker exists.")
    updated = dict(freeze)
    updated.pop("checksum_sha256", None)
    screen_document = dict(updated["development_strength_screen"])
    screen_report = _read_json(_resolve(root, str(screen_document["report_path"])))
    screen_document["traces_path"] = screen_report["traces_path"]
    screen_document["traces_sha256"] = screen_report["traces_sha256"]
    updated["development_strength_screen"] = screen_document
    updated["execution_contract"] = {
        "environment": dict(config["environment"]),
        "warning": dict(config["warning"]),
        "planner": dict(config["planner"]),
        "relative_trigger": dict(config["relative_trigger"]),
    }
    implementation_paths = (
        "src/rewind/study/benchmark_v2.py",
        "src/rewind/episode_store.py",
        "src/rewind/config.py",
        "src/rewind/control_config.py",
    )
    updated["implementation_sha256"] = {
        relative: _sha256_file(_resolve(root, relative)) for relative in implementation_paths
    }
    updated = _seal(updated)
    _write_json_atomic(freeze_file, updated)
    return updated


def _reserve_one_shot_marker(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise BenchmarkV2Error("The frozen test cohort is one-shot and its marker already exists.") from error
    try:
        payload = json.dumps(document, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
        os.write(descriptor, payload)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise BenchmarkV2Error(f"Malformed JSONL at {path}:{line_number}: {error}") from error
            if not isinstance(value, dict):
                raise BenchmarkV2Error(f"Expected a JSON object at {path}:{line_number}.")
            rows.append(value)
    return rows


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def _bool_field(row: Mapping[str, Any], key: str) -> bool:
    value = row.get(key)
    if isinstance(value, bool):
        return value
    if value == "True":
        return True
    if value == "False":
        return False
    raise BenchmarkV2Error(f"Raw episode row has invalid Boolean field {key!r}.")


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    numeric = np.asarray(list(values), dtype=np.float64)
    if numeric.size == 0:
        return None
    if not np.isfinite(numeric).all() or np.any(numeric < 0):
        raise BenchmarkV2Error("Raw latency values must be finite and non-negative.")
    return float(np.percentile(numeric, percentile))


def recompute_test_report(
    assignments: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    freeze: Mapping[str, Any],
    *,
    run_status: str = "COMPLETE",
    eligibility_rows: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Recompute outcomes, denominators, contrasts, and root bootstrap from assignment and raw CSV rows."""
    assignment_by_key: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for assignment in assignments:
        key = (str(assignment["root_scene_id"]), str(assignment["policy"]), str(assignment["condition"]))
        if key in assignment_by_key:
            raise BenchmarkV2Error("Assignment ledger contains a duplicate root/policy/condition.")
        assignment_by_key[key] = assignment
    row_by_key: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for row in rows:
        key = (str(row["root_scene_id"]), str(row["policy"]), str(row["condition"]))
        if key not in assignment_by_key or key in row_by_key:
            raise BenchmarkV2Error("Raw episode rows contain an unassigned or duplicate episode.")
        row_by_key[key] = row

    policies = ["A", "B", "C", "D", "E"]
    conditions = sorted({str(item["condition"]) for item in assignments}, key=lambda value: (value != "clean", value))
    strengths = [float(value) for value in freeze.get("scenario", {}).get("clean_control_plus_force_levels_newtons", [])]
    strata_conditions = [f"force_{format(value, '.12g')}N" for value in strengths]
    eligible_root_ids = sorted({str(item["root_scene_id"]) for item in assignments})
    eligible_by_id = {str(row["root_scene_id"]): row for row in eligibility_rows if row.get("eligible") is True}
    eligibility_root_ids = [str(row["root_scene_id"]) for row in eligibility_rows]
    allowed_root_ids = set(str(value) for value in freeze.get("phase04_split", {}).get("candidate_pool_test_root_ids", []))
    if len(eligibility_root_ids) != len(set(eligibility_root_ids)):
        raise BenchmarkV2Error("Root eligibility ledger contains duplicate root IDs.")
    if allowed_root_ids and any(root_id not in allowed_root_ids for root_id in eligibility_root_ids):
        raise BenchmarkV2Error("Root eligibility ledger contains a root outside the frozen test allowlist.")
    if assignments and set(eligible_by_id) != set(eligible_root_ids):
        raise BenchmarkV2Error("Episode assignments do not use exactly the roots accepted by pre-action eligibility.")
    if len(eligible_by_id) != sum(row.get("eligible") is True for row in eligibility_rows):
        raise BenchmarkV2Error("Root eligibility ledger contains duplicate eligible root IDs.")
    if run_status in {"COMPLETE", "COMPLETE_NO_ELIGIBLE_ROOTS"} and allowed_root_ids and set(eligibility_root_ids) != allowed_root_ids:
        raise BenchmarkV2Error("Completed root eligibility ledger does not cover the full frozen 184-root allowlist.")
    for root_id, eligible in eligible_by_id.items():
        root_assignments = [assignment for assignment in assignments if str(assignment["root_scene_id"]) == root_id]
        if any(int(assignment["seed"]) != int(eligible["seed"]) for assignment in root_assignments):
            raise BenchmarkV2Error("Episode assignment seed differs from the shared root-level eligibility record.")
        keys = {(str(assignment["policy"]), str(assignment["condition"])) for assignment in root_assignments}
        expected_keys = {(policy, condition) for policy in policies for condition in ["clean", *strata_conditions]}
        if root_assignments and keys != expected_keys:
            raise BenchmarkV2Error("A root is missing or duplicating a matched arm/condition assignment.")
    all_attempted = run_status == "COMPLETE" and bool(assignment_by_key) and len(row_by_key) == len(assignment_by_key)

    def row_counts(selected_assignments: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        selected_rows = [
            row_by_key[(str(item["root_scene_id"]), str(item["policy"]), str(item["condition"]))]
            for item in selected_assignments
            if (str(item["root_scene_id"]), str(item["policy"]), str(item["condition"])) in row_by_key
        ]
        tech = sum(_bool_field(row, "technical_failure") for row in selected_rows)
        censored = sum(_bool_field(row, "censored") for row in selected_rows)
        completed = sum(
            str(row.get("status")) == "completed"
            and not _bool_field(row, "technical_failure")
            and not _bool_field(row, "censored")
            for row in selected_rows
        )
        successes = sum(
            _bool_field(row, "study_success")
            and not _bool_field(row, "technical_failure")
            and not _bool_field(row, "censored")
            for row in selected_rows
        )
        return {
            "assigned": len(selected_assignments),
            "attempted": len(selected_rows),
            "completed": int(completed),
            "successful": int(successes),
            "technical": int(tech),
            "censored": int(censored),
            "unattempted": len(selected_assignments) - len(selected_rows),
            "study_success_rate": None if not selected_assignments else successes / len(selected_assignments),
        }

    overall_counts = row_counts(assignments)
    by_arm_condition: dict[str, Any] = {}
    by_strength: dict[str, Any] = {}
    latency_by_policy: dict[str, dict[str, list[float]]] = {
        policy: {"decision": [], "risk": [], "planner": []} for policy in policies
    }
    intervention_totals = {policy: 0 for policy in policies}
    prediction_failure_totals = {policy: 0 for policy in policies}
    for policy in policies:
        for condition in conditions:
            selected = [item for item in assignments if item["policy"] == policy and item["condition"] == condition]
            summary = row_counts(selected)
            selected_rows = [
                row_by_key[(str(item["root_scene_id"]), policy, condition)]
                for item in selected
                if (str(item["root_scene_id"]), policy, condition) in row_by_key
            ]
            summary["interventions"] = sum(int(row.get("intervention_count", 0)) for row in selected_rows)
            summary["prediction_failures"] = sum(int(row.get("prediction_failures", 0)) for row in selected_rows)
            by_arm_condition[f"{policy}:{condition}"] = summary
            if condition != "clean":
                by_strength.setdefault(condition, {})[policy] = summary
            intervention_totals[policy] += summary["interventions"]
            prediction_failure_totals[policy] += summary["prediction_failures"]
            for row in selected_rows:
                for field, column in (
                    ("decision", "decision_latency_ms_json"),
                    ("risk", "risk_model_inference_ms_json"),
                    ("planner", "planner_latency_ms_json"),
                ):
                    try:
                        values = json.loads(str(row.get(column, "[]")))
                    except json.JSONDecodeError as error:
                        raise BenchmarkV2Error(f"Invalid raw latency JSON in {column}.") from error
                    latency_by_policy[policy][field].extend(float(value) for value in values)

    primary: dict[str, Any] = {
        "contrast": "D minus B",
        "unit": "percentage points",
        "force_strata_equal_weight": True,
        "estimate_percentage_points": None,
        "ci95_percentage_points": [None, None],
        "by_strength": {},
        "clean_secondary": {"estimate_percentage_points": None, "ci95_percentage_points": [None, None]},
        "root_count": len(eligible_root_ids),
        "computed_only_when_all_assignments_attempted": True,
    }
    rescue_harm: dict[str, Any] = {}
    for condition in conditions:
        baseline_success_by_root: dict[str, bool] = {}
        for root_id in eligible_root_ids:
            key = (root_id, "A", condition)
            if key in row_by_key:
                row = row_by_key[key]
                baseline_success_by_root[root_id] = (
                    _bool_field(row, "study_success")
                    and not _bool_field(row, "technical_failure")
                    and not _bool_field(row, "censored")
                )
        failed_roots = [root_id for root_id, success in baseline_success_by_root.items() if not success]
        successful_roots = [root_id for root_id, success in baseline_success_by_root.items() if success]
        rescue_harm[condition] = {}
        for policy in policies[1:]:
            policy_success = {
                root_id: (
                    _bool_field(row_by_key[(root_id, policy, condition)], "study_success")
                    and not _bool_field(row_by_key[(root_id, policy, condition)], "technical_failure")
                    and not _bool_field(row_by_key[(root_id, policy, condition)], "censored")
                )
                for root_id in eligible_root_ids
                if (root_id, policy, condition) in row_by_key
            }
            rescued = sum(policy_success.get(root_id, False) for root_id in failed_roots)
            harmed = sum(not policy_success.get(root_id, False) for root_id in successful_roots if root_id in policy_success)
            rescue_harm[condition][policy] = {
                "A_failed_rescue": {"successes": rescued, "denominator": len(failed_roots), "rate": None if not failed_roots else rescued / len(failed_roots)},
                "A_succeeded_harm": {"failures": harmed, "denominator": len(successful_roots), "rate": None if not successful_roots else harmed / len(successful_roots)},
            }

    if all_attempted and eligible_root_ids and all(condition in conditions for condition in strata_conditions):
        root_count = len(eligible_root_ids)
        delta_matrix = np.zeros((root_count, len(strata_conditions)), dtype=np.float64)
        clean_delta = np.zeros(root_count, dtype=np.float64)
        for root_index, root_id in enumerate(eligible_root_ids):
            clean_delta[root_index] = float(
                _bool_field(row_by_key[(root_id, "D", "clean")], "study_success")
                - _bool_field(row_by_key[(root_id, "B", "clean")], "study_success")
            )
            for strength_index, condition in enumerate(strata_conditions):
                delta_matrix[root_index, strength_index] = float(
                    _bool_field(row_by_key[(root_id, "D", condition)], "study_success")
                    - _bool_field(row_by_key[(root_id, "B", condition)], "study_success")
                )
        stratum_estimates = delta_matrix.mean(axis=0) * 100.0
        primary_estimate = float(stratum_estimates.mean())
        bootstrap = freeze["bootstrap"]
        rng = np.random.default_rng(int(bootstrap["seed"]))
        indexes = rng.integers(0, root_count, size=(int(bootstrap["replicates"]), root_count))
        bootstrap_strata = delta_matrix[indexes, :].mean(axis=1) * 100.0
        bootstrap_primary = bootstrap_strata.mean(axis=1)
        low, high = np.percentile(bootstrap_primary, [2.5, 97.5])
        clean_bootstrap = clean_delta[indexes].mean(axis=1) * 100.0
        clean_low, clean_high = np.percentile(clean_bootstrap, [2.5, 97.5])
        primary.update({
            "estimate_percentage_points": primary_estimate,
            "ci95_percentage_points": [float(low), float(high)],
            "bootstrap_replicates": int(bootstrap["replicates"]),
            "bootstrap_seed": int(bootstrap["seed"]),
            "by_strength": {
                condition: {
                    "D_successes": sum(_bool_field(row_by_key[(root_id, "D", condition)], "study_success") for root_id in eligible_root_ids),
                    "B_successes": sum(_bool_field(row_by_key[(root_id, "B", condition)], "study_success") for root_id in eligible_root_ids),
                    "denominator_each": root_count,
                    "estimate_percentage_points": float(stratum_estimates[index]),
                }
                for index, condition in enumerate(strata_conditions)
            },
            "clean_secondary": {
                "D_successes": sum(_bool_field(row_by_key[(root_id, "D", "clean")], "study_success") for root_id in eligible_root_ids),
                "B_successes": sum(_bool_field(row_by_key[(root_id, "B", "clean")], "study_success") for root_id in eligible_root_ids),
                "denominator_each": root_count,
                "estimate_percentage_points": float(clean_delta.mean() * 100.0),
                "ci95_percentage_points": [float(clean_low), float(clean_high)],
            },
        })

    latencies = {
        policy: {
            "decision_samples": len(values["decision"]),
            "decision_p95_ms": _percentile(values["decision"], 95),
            "risk_samples": len(values["risk"]),
            "risk_p95_ms": _percentile(values["risk"], 95),
            "planner_samples": len(values["planner"]),
            "planner_p95_ms": _percentile(values["planner"], 95),
        }
        for policy, values in latency_by_policy.items()
    }
    report_status = (
        "COMPLETE" if all_attempted
        else "COMPLETE_NO_ELIGIBLE_ROOTS" if run_status == "COMPLETE_NO_ELIGIBLE_ROOTS" and not assignments and not rows
        else "INCOMPLETE"
    )
    root_eligibility = {
        "assigned_test_roots": len(eligibility_rows),
        "eligible_roots": sum(row.get("eligible") is True for row in eligibility_rows),
        "ineligible_roots": sum(row.get("eligible") is False and row.get("rejection_reason") != "technical_screen_failure" for row in eligibility_rows),
        "technical_screen_failures": sum(row.get("rejection_reason") == "technical_screen_failure" for row in eligibility_rows),
        "eligible_root_ids": sorted(eligible_by_id),
        "test_root_resets_recorded": len(eligibility_rows),
    }
    return {
        "schema_id": "rewind-phase09-v2-test-report-v1",
        "status": report_status,
        "run_status": run_status,
        "assigned_episode_count": len(assignments),
        "attempted_episode_count": len(rows),
        "eligible_root_count": len(eligible_root_ids),
        "root_eligibility": root_eligibility,
        "outcome_counts": overall_counts,
        "counts_by_arm_condition": by_arm_condition,
        "counts_by_force_strength": by_strength,
        "interventions_by_policy": intervention_totals,
        "prediction_failures_by_policy": prediction_failure_totals,
        "latency_by_policy": latencies,
        "A_failed_rescue_and_A_succeeded_harm": rescue_harm,
        "primary": primary,
        "raw_row_recomputation": True,
    }


def run_frozen_test(
    *,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG,
    freeze_path: Path = DEFAULT_FREEZE,
    output_directory: Path,
    confirmed: bool,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    if not confirmed:
        raise BenchmarkV2Error("Test execution requires --confirm-v2-frozen-protocol after explicit user approval.")
    output = Path(output_directory)
    if not output.is_absolute():
        output = root / output
    output = output.resolve()
    if root not in output.parents or output.exists():
        raise BenchmarkV2Error("Test output must be a new directory beneath the repository root.")
    freeze, config, split, test_roots = validate_frozen_protocol(
        project_root=root,
        config_path=config_path,
        freeze_path=freeze_path,
        require_implementation=True,
    )
    predictor, risk_checkpoint, risk_networks, model_provenance = _verify_model_inputs(
        root,
        config,
        split,
        set(str(value) for value in freeze["phase04_split"]["calibration_root_ids"]),
    )
    for package, expected in config["protocol"]["versions"].items():
        if _runtime_versions().get(package) != expected:
            raise BenchmarkV2Error(f"Dependency mismatch for {package}: expected {expected}.")
    marker = _one_shot_marker_path(root, freeze)
    _reserve_one_shot_marker(marker, {
        "schema_id": "rewind-phase09-v2-one-shot-marker-v1",
        "status": "STARTED",
        "protocol_freeze_checksum_sha256": freeze["checksum_sha256"],
        "test_root_allowlist_sha256": freeze["phase04_split"]["candidate_pool_test_root_ids_sha256"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_directory": str(output.relative_to(root)),
        "final_test_roots_opened": False,
    })

    output.mkdir(parents=True, exist_ok=False)
    eligibility_path = output / "root-eligibility.jsonl"
    assignments_path = output / "assigned-episodes.jsonl"
    csv_path = output / "episodes.csv"
    traces_path = output / "decision-traces.jsonl"
    run_manifest_path = output / "run-manifest.json"
    run_manifest: dict[str, Any] = {
        "schema_id": "rewind-phase09-v2-test-run-v1",
        "status": "RUNNING_ELIGIBILITY",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_freeze_path": str(Path(freeze_path).relative_to(root) if Path(freeze_path).is_absolute() else Path(freeze_path)),
        "protocol_freeze_checksum_sha256": freeze["checksum_sha256"],
        "one_shot_marker_path": str(marker.relative_to(root)),
        "planned_test_root_count": len(test_roots),
        "unique_test_root_reset_attempt_count": 0,
        "opened_test_root_ids": [],
        "eligible_root_ids": [],
        "ineligible_root_ids": [],
        "assigned_episode_count": 0,
        "attempted_episode_count": 0,
        "model_provenance": {key: value for key, value in model_provenance.items() if key != "report"},
        "versions": _runtime_versions(),
        "final_test_roots_opened": False,
    }
    _write_json_atomic(run_manifest_path, _seal(run_manifest))

    controller_config = load_controller_config(_resolve(root, config["environment"]["controller_config"]))
    environment_config = load_config(_resolve(root, config["environment"]["config"]))
    eligibility_rows: list[dict[str, Any]] = []
    environment = make_environment(environment_config)
    try:
        measured_dt = float(environment.unwrapped.dt)
        if not math.isclose(measured_dt, float(config["environment"]["expected_control_period_s"]), abs_tol=1e-9):
            raise BenchmarkV2Error("Measured test control period differs from the frozen protocol.")
        for root_row in test_roots:
            root_id = str(root_row["root_scene_id"])
            seed = int(root_row["seed"])
            run_manifest["unique_test_root_reset_attempt_count"] += 1
            run_manifest["opened_test_root_ids"].append(root_id)
            _write_json_atomic(run_manifest_path, _seal(run_manifest))
            try:
                observation, _ = environment.reset(seed=seed)
                state = FetchState.from_observation(observation, measured_dt)
                initial_goal_lift_m = float(state.desired_goal[2] - state.object_position[2])
                eligible = math.isfinite(initial_goal_lift_m) and initial_goal_lift_m >= controller_config.minimum_airborne_goal_lift_m
                row = {
                    "root_scene_id": root_id,
                    "seed": seed,
                    "eligible": bool(eligible),
                    "initial_goal_lift_m": initial_goal_lift_m,
                    "rejection_reason": None if eligible else "goal_below_airborne_threshold",
                    "technical_error": None,
                }
            except Exception as error:
                row = {
                    "root_scene_id": root_id,
                    "seed": seed,
                    "eligible": False,
                    "initial_goal_lift_m": None,
                    "rejection_reason": "technical_screen_failure",
                    "technical_error": f"{type(error).__name__}: {error}",
                }
            eligibility_rows.append(row)
            _append_jsonl(eligibility_path, row)
            if row["eligible"]:
                run_manifest["eligible_root_ids"].append(root_id)
            else:
                run_manifest["ineligible_root_ids"].append(root_id)
            _write_json_atomic(run_manifest_path, _seal(run_manifest))
    finally:
        environment.close()

    if [row["root_scene_id"] for row in eligibility_rows] != [str(row["root_scene_id"]) for row in test_roots]:
        raise BenchmarkV2Error("Root eligibility ledger does not match the frozen test allowlist.")
    eligible_rows = [row for row in eligibility_rows if row["eligible"]]
    conditions: list[tuple[str, float | None]] = [("clean", None)] + [
        (f"force_{format(float(force), '.12g')}N", float(force))
        for force in freeze["scenario"]["clean_control_plus_force_levels_newtons"]
    ]
    assignments: list[dict[str, Any]] = []
    for eligible in eligible_rows:
        for condition, force in conditions:
            for policy in ("A", "B", "C", "D", "E"):
                root_id = str(eligible["root_scene_id"])
                event_metadata = None if force is None else {
                    "kind": "lateral_force",
                    "start_step_one_based": int(freeze["scenario"]["start_step_one_based"]),
                    "duration_steps": int(freeze["scenario"]["duration_steps"]),
                    "force_vector_newtons": [force, 0.0, 0.0],
                }
                assignment_id = hashlib.sha256(f"{root_id}|{policy}|{condition}".encode("utf-8")).hexdigest()[:20]
                assignments.append({
                    "assignment_id": assignment_id,
                    "root_scene_id": root_id,
                    "seed": int(eligible["seed"]),
                    "policy": policy,
                    "condition": condition,
                    "force_newtons": force,
                    "disturbance": event_metadata,
                })
    with assignments_path.open("w", encoding="utf-8", newline="\n") as file:
        for assignment in assignments:
            file.write(json.dumps(assignment, sort_keys=True, allow_nan=False) + "\n")
        file.flush()
        os.fsync(file.fileno())
    run_manifest["status"] = "RUNNING_EPISODES"
    run_manifest["assigned_episode_count"] = len(assignments)
    _write_json_atomic(run_manifest_path, _seal(run_manifest))

    csv_fields = (
        "assignment_id", "scenario_id", "root_scene_id", "seed", "policy", "condition", "force_newtons",
        "assigned", "attempted", "status", "study_success", "native_is_success", "verified_lift", "censored",
        "technical_failure", "steps", "deadline_steps", "control_period_s", "initial_goal_lift_m",
        "final_goal_distance_m", "final_in_goal_hold_steps", "intervention_count", "warning_active_state_count",
        "planner_decision_count", "fallback_count", "prediction_failures", "model_errors_json",
        "risk_model_inference_ms_json", "planner_latency_ms_json", "decision_latency_ms_json", "technical_error",
    )
    protocol = _protocol_from_config(config)
    rows: list[dict[str, Any]] = []
    with csv_path.open("w", encoding="utf-8", newline="") as csv_file, traces_path.open("w", encoding="utf-8", newline="\n") as trace_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
        writer.writeheader()
        csv_file.flush()
        for assignment in assignments:
            event = None
            disturbance = assignment["disturbance"]
            if disturbance is not None:
                event = DisturbanceEvent(
                    kind="lateral_force",
                    start_step=int(disturbance["start_step_one_based"]),
                    duration_steps=int(disturbance["duration_steps"]),
                    force_newtons=tuple(float(value) for value in disturbance["force_vector_newtons"]),
                )
            scenario = Scenario(
                str(assignment["root_scene_id"]),
                int(assignment["seed"]),
                str(assignment["condition"]),
                "phase09_v2_frozen_test",
                event,
            )
            try:
                result, trace = _run_episode(
                    scenario=scenario,
                    policy=str(assignment["policy"]),
                    environment_config=environment_config,
                    controller_config=controller_config,
                    protocol=protocol,
                    predictor=predictor,
                    risk_checkpoint=risk_checkpoint,
                    risk_networks=risk_networks,
                    planner_settings=PlannerSettings(**dict(config["planner"])),
                )
                row = {
                    **{key: assignment[key] for key in ("assignment_id", "root_scene_id", "seed", "policy", "condition", "force_newtons")},
                    "scenario_id": result["scenario_id"],
                    "assigned": True,
                    "attempted": True,
                    "status": result["status"],
                    "study_success": bool(result["study_success"]),
                    "native_is_success": bool(result["native_is_success"]),
                    "verified_lift": bool(result["verified_lift"]),
                    "censored": bool(result["censored"]),
                    "technical_failure": bool(result["technical_failure"]),
                    "steps": int(result["steps"]),
                    "deadline_steps": int(result["deadline_steps"]),
                    "control_period_s": float(result["control_period_s"]),
                    "initial_goal_lift_m": float(result["initial_goal_lift_m"]),
                    "final_goal_distance_m": float(result["final_goal_distance_m"]),
                    "final_in_goal_hold_steps": int(result["final_in_goal_hold_steps"]),
                    "intervention_count": int(result["intervention_count"]),
                    "warning_active_state_count": int(result["warning_active_state_count"]),
                    "planner_decision_count": int(result["planner_decision_count"]),
                    "fallback_count": int(result["fallback_count"]),
                    "prediction_failures": int(result["prediction_failures"]),
                    "model_errors_json": json.dumps(result["model_errors"], sort_keys=True, separators=(",", ":"), allow_nan=False),
                    "risk_model_inference_ms_json": json.dumps(result["risk_model_inference_ms"], separators=(",", ":"), allow_nan=False),
                    "planner_latency_ms_json": json.dumps(result["planner_latency_ms"], separators=(",", ":"), allow_nan=False),
                    "decision_latency_ms_json": json.dumps(result["decision_latency_ms"], separators=(",", ":"), allow_nan=False),
                    "technical_error": "",
                }
                trace_record = {
                    "assignment_id": assignment["assignment_id"],
                    "scenario_id": scenario.scenario_id,
                    "root_scene_id": scenario.root_scene_id,
                    "policy": assignment["policy"],
                    "condition": assignment["condition"],
                    "trace": trace,
                }
                trace_file.write(json.dumps(trace_record, sort_keys=True, allow_nan=False) + "\n")
                trace_file.flush()
            except Exception as error:
                row = {
                    **{key: assignment[key] for key in ("assignment_id", "root_scene_id", "seed", "policy", "condition", "force_newtons")},
                    "scenario_id": scenario.scenario_id,
                    "assigned": True,
                    "attempted": True,
                    "status": "technical_failure",
                    "study_success": False,
                    "native_is_success": False,
                    "verified_lift": False,
                    "censored": False,
                    "technical_failure": True,
                    "steps": 0,
                    "deadline_steps": int(environment_config.max_episode_steps),
                    "control_period_s": float(config["environment"]["expected_control_period_s"]),
                    "initial_goal_lift_m": "",
                    "final_goal_distance_m": "",
                    "final_in_goal_hold_steps": 0,
                    "intervention_count": 0,
                    "warning_active_state_count": 0,
                    "planner_decision_count": 0,
                    "fallback_count": 0,
                    "prediction_failures": 0,
                    "model_errors_json": "{}",
                    "risk_model_inference_ms_json": "[]",
                    "planner_latency_ms_json": "[]",
                    "decision_latency_ms_json": "[]",
                    "technical_error": f"{type(error).__name__}: {error}",
                }
                trace_file.write(json.dumps({
                    "assignment_id": assignment["assignment_id"],
                    "scenario_id": scenario.scenario_id,
                    "root_scene_id": scenario.root_scene_id,
                    "policy": assignment["policy"],
                    "condition": assignment["condition"],
                    "technical_failure": True,
                    "trace": [],
                }, sort_keys=True, allow_nan=False) + "\n")
                trace_file.flush()
            rows.append(row)
            writer.writerow({key: row.get(key, "") for key in csv_fields})
            csv_file.flush()
            os.fsync(csv_file.fileno())
            run_manifest["attempted_episode_count"] = len(rows)
            _write_json_atomic(run_manifest_path, _seal(run_manifest))

    episode_run_status = "COMPLETE" if assignments else "COMPLETE_NO_ELIGIBLE_ROOTS"
    recomputed = recompute_test_report(assignments, rows, freeze, run_status=episode_run_status, eligibility_rows=eligibility_rows)
    _write_json_atomic(output / "benchmark-v2-report.json", _seal(recomputed))
    artifacts = {
        "root-eligibility.jsonl": _sha256_file(eligibility_path),
        "assigned-episodes.jsonl": _sha256_file(assignments_path),
        "episodes.csv": _sha256_file(csv_path),
        "decision-traces.jsonl": _sha256_file(traces_path),
        "benchmark-v2-report.json": _sha256_file(output / "benchmark-v2-report.json"),
    }
    run_manifest["status"] = "COMPLETE" if len(rows) == len(assignments) else "INCOMPLETE"
    if not assignments and run_manifest["status"] == "COMPLETE":
        run_manifest["status"] = "COMPLETE_NO_ELIGIBLE_ROOTS"
    run_manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    run_manifest["artifact_sha256"] = artifacts
    run_manifest["final_test_roots_opened"] = bool(run_manifest["opened_test_root_ids"])
    _write_json_atomic(run_manifest_path, _seal(run_manifest))
    _write_json_atomic(marker, {
        "schema_id": "rewind-phase09-v2-one-shot-marker-v1",
        "status": run_manifest["status"],
        "protocol_freeze_checksum_sha256": freeze["checksum_sha256"],
        "test_root_allowlist_sha256": freeze["phase04_split"]["candidate_pool_test_root_ids_sha256"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_directory": str(output.relative_to(root)),
        "final_test_roots_opened": bool(run_manifest["opened_test_root_ids"]),
    })
    return recomputed


def audit_test_run(
    *,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG,
    freeze_path: Path = DEFAULT_FREEZE,
    run_directory: Path,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    run_dir = Path(run_directory)
    if not run_dir.is_absolute():
        run_dir = root / run_dir
    run_dir = run_dir.resolve()
    if root not in run_dir.parents:
        raise BenchmarkV2Error("Test run audit path must remain beneath the repository root.")
    freeze, _, _, _ = validate_frozen_protocol(
        project_root=root,
        config_path=config_path,
        freeze_path=freeze_path,
        require_implementation=True,
        allow_used_cohort=True,
    )
    marker_path = _one_shot_marker_path(root, freeze)
    if not marker_path.exists():
        raise BenchmarkV2Error("Cannot audit a v2 test run without the durable one-shot marker.")
    marker = _read_json(marker_path)
    if marker.get("protocol_freeze_checksum_sha256") != freeze["checksum_sha256"]:
        raise BenchmarkV2Error("One-shot marker is bound to another v2 protocol freeze.")
    manifest_path = run_dir / "run-manifest.json"
    run_manifest = _read_json(manifest_path)
    if run_manifest.get("schema_id") != "rewind-phase09-v2-test-run-v1" or run_manifest.get("protocol_freeze_checksum_sha256") != freeze["checksum_sha256"]:
        raise BenchmarkV2Error("Run manifest is malformed or bound to another protocol freeze.")
    if not _verify_seal(run_manifest):
        raise BenchmarkV2Error("Run manifest checksum is invalid.")
    artifacts = run_manifest.get("artifact_sha256", {})
    if isinstance(artifacts, Mapping):
        _verify_input_hashes(run_dir, artifacts)
    assignments = _read_jsonl(run_dir / "assigned-episodes.jsonl")
    eligibility_rows = _read_jsonl(run_dir / "root-eligibility.jsonl")
    csv_path = run_dir / "episodes.csv"
    raw_rows: list[dict[str, str]] = []
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as file:
            raw_rows = list(csv.DictReader(file))
    report = recompute_test_report(
        assignments,
        raw_rows,
        freeze,
        run_status=str(run_manifest.get("status", "INCOMPLETE")),
        eligibility_rows=eligibility_rows,
    )
    report["independently_recomputed_from_raw_rows"] = True
    report["run_manifest_sha256"] = _sha256_file(manifest_path)
    report["episode_csv_sha256"] = _sha256_file(csv_path) if csv_path.exists() else None
    recomputed_path = run_dir / "independent-recomputed-report.json"
    _write_json_atomic(recomputed_path, _seal(report))
    saved_report_path = run_dir / "benchmark-v2-report.json"
    if saved_report_path.exists():
        saved_report = _read_json(saved_report_path)
        saved_unsigned = dict(saved_report)
        saved_unsigned.pop("checksum_sha256", None)
        recomputed_unsigned = dict(recompute_test_report(
            assignments,
            raw_rows,
            freeze,
            run_status=str(run_manifest.get("status", "INCOMPLETE")),
            eligibility_rows=eligibility_rows,
        ))
        if not _verify_seal(saved_report) or _canonical_json(saved_unsigned) != _canonical_json(recomputed_unsigned):
            raise BenchmarkV2Error("Saved v2 report does not match independent raw-row recomputation.")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 09 v2 protocol, paired runner, and raw-data audit.")
    commands = parser.add_subparsers(dest="command", required=True)
    screen = commands.add_parser("screen-strengths", help="Screen the five force candidates on unused train roots with policy B only.")
    screen.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    screen.add_argument("--output", type=Path)
    freeze = commands.add_parser("freeze-protocol", help="Independently recompute the screen and write the v2 freeze manifest.")
    freeze.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    freeze.add_argument("--screen-report", type=Path, required=True)
    freeze.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    bind = commands.add_parser("bind-implementation", help="Bind the finished v2 runner source hash into the pre-test freeze.")
    bind.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    bind.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    validate = commands.add_parser("validate-freeze", help="Validate frozen inputs without resetting any simulator root.")
    validate.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    validate.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    test = commands.add_parser("run-test", help="Run the one-shot test only after explicit protocol approval.")
    test.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    test.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    test.add_argument("--output", type=Path, required=True)
    test.add_argument("--confirm-v2-frozen-protocol", action="store_true")
    audit = commands.add_parser("audit-test", help="Recompute a completed or interrupted test report from raw files.")
    audit.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    audit.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    audit.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "screen-strengths":
            report = run_strength_screen(config_path=args.config, output_directory=args.output)
            print(json.dumps({
                "status": report["status"],
                "eligible_roots": report["eligible_root_count"],
                "screened_roots": report["assigned_candidate_root_count"],
                "success_counts_by_strength": report["success_counts_by_strength"],
                "selection": report["selection"],
                "report": str((args.output or _resolve(PROJECT_ROOT, _load_config(args.config)["strength_screen"]["output_directory"])) / "strength-screen-report.json"),
            }, indent=2, sort_keys=True))
        elif args.command == "freeze-protocol":
            document = freeze_protocol(config_path=args.config, screen_report_path=args.screen_report, freeze_path=args.freeze)
            print(json.dumps({"status": document["status"], "selected_force_levels_newtons": document["scenario"]["clean_control_plus_force_levels_newtons"], "freeze": str(args.freeze)}, indent=2, sort_keys=True))
        elif args.command == "bind-implementation":
            document = bind_implementation_hashes(config_path=args.config, freeze_path=args.freeze)
            print(json.dumps({"status": document["status"], "checksum_sha256": document["checksum_sha256"], "implementation_sha256": document["implementation_sha256"]}, indent=2, sort_keys=True))
        elif args.command == "validate-freeze":
            freeze_document, _, _, roots = validate_frozen_protocol(config_path=args.config, freeze_path=args.freeze)
            print(json.dumps({"status": freeze_document["status"], "test_roots": len(roots), "test_root_resets": 0, "checksum_sha256": freeze_document["checksum_sha256"]}, indent=2, sort_keys=True))
        elif args.command == "run-test":
            report = run_frozen_test(
                config_path=args.config,
                freeze_path=args.freeze,
                output_directory=args.output,
                confirmed=args.confirm_v2_frozen_protocol,
            )
            print(json.dumps({"status": report["status"], "assigned_episode_count": report["assigned_episode_count"], "primary": report["primary"]}, indent=2, sort_keys=True))
        else:
            report = audit_test_run(config_path=args.config, freeze_path=args.freeze, run_directory=args.run_dir)
            print(json.dumps({"status": report["status"], "assigned_episode_count": report["assigned_episode_count"], "attempted_episode_count": report["attempted_episode_count"], "primary": report["primary"]}, indent=2, sort_keys=True))
        return 0
    except (BenchmarkV2Error, ValueError, OSError, TypeError, KeyError) as error:
        print(f"rewind benchmark-v2: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())