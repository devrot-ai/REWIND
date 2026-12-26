from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import tomllib
from typing import Any, Mapping

import numpy as np

REPLAY_DEMO_SCHEMA_ID = "rewind-interactive-replay-v1"
STORE_SCHEMA_ID = "rewind-episode-store-v1"
FEATURE_SCHEMA_ID = "fetchstate-31-v1"
SPLIT_SCHEMA_ID = "rewind-root-splits-v1"
DEFAULT_REPLAY_DATASET = Path("artifacts/datasets/phase04-pilot-final-20261226")
DEFAULT_RISK_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "risk.toml"
EPISODE_FIELDS = (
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
)


class ReplayViewerError(ValueError):
    """Raised when saved replay data violate the viewer's safe, aligned schema."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def recompute_cache_key(snapshot_sha256: str, action: Any, horizon_steps: int, model_sha256: str) -> str:
    """Stable key for separately computed checkpoint/action/model results."""
    if not snapshot_sha256 or not model_sha256:
        raise ReplayViewerError("A recompute cache key requires snapshot and model SHA-256 values.")
    if isinstance(horizon_steps, bool) or not isinstance(horizon_steps, int) or horizon_steps <= 0:
        raise ReplayViewerError("Recompute horizon must be a positive integer.")
    action_values = np.asarray(action, dtype=np.float64)
    if action_values.shape != (4,) or not np.isfinite(action_values).all():
        raise ReplayViewerError("A recompute action must contain four finite values.")
    canonical = json.dumps(
        {
            "snapshot_sha256": snapshot_sha256,
            "action": action_values.tolist(),
            "horizon_steps": horizon_steps,
            "model_sha256": model_sha256,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReplayViewerError(f"Cannot read JSON artifact {path}: {error}") from error
    if not isinstance(value, dict):
        raise ReplayViewerError(f"Expected a JSON object in {path}.")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ReplayViewerError(f"Cannot read JSONL artifact {path}: {error}") from error
    rows = []
    for line_number, line in enumerate(lines, start=1):
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise ReplayViewerError(f"Malformed JSONL at {path.name}:{line_number}.") from error
        if not isinstance(value, dict):
            raise ReplayViewerError(f"JSONL row at {path.name}:{line_number} is not an object.")
        rows.append(value)
    return rows


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _verify_split_manifest(document: Mapping[str, Any]) -> bool:
    if not isinstance(document, Mapping) or document.get("schema_id") != SPLIT_SCHEMA_ID:
        return False
    claimed = document.get("checksum_sha256")
    if not isinstance(claimed, str):
        return False
    unsigned = dict(document)
    unsigned.pop("checksum_sha256", None)
    return _canonical_sha256(unsigned) == claimed


def _internal_validation_partition(root_scene_ids: list[str]) -> dict[str, Any]:
    roots = sorted(set(str(root) for root in root_scene_ids))
    if len(roots) < 5:
        raise ReplayViewerError("At least five collected training roots are required for the replay gallery partition.")
    try:
        with DEFAULT_RISK_CONFIG.open("rb") as stream:
            training = tomllib.load(stream)["training"]
        training_fraction = float(training["training_fraction"])
        calibration_fraction = float(training["calibration_fraction"])
    except (OSError, KeyError, TypeError, ValueError, tomllib.TOMLDecodeError) as error:
        raise ReplayViewerError(f"Cannot load the frozen Phase 06 root-partition settings: {error}") from error
    if not 0 < training_fraction < 1 or not 0 < calibration_fraction < 1 or training_fraction + calibration_fraction >= 1:
        raise ReplayViewerError("Phase 06 root-partition fractions are invalid.")
    ranked = sorted(
        roots,
        key=lambda root: hashlib.sha256(f"rewind-phase06-risk-v1:{root}".encode("utf-8")).hexdigest(),
    )
    training_count = max(1, int(math.floor(len(roots) * training_fraction)))
    calibration_count = max(1, int(math.ceil(len(roots) * calibration_fraction)))
    if training_count + calibration_count >= len(roots):
        raise ReplayViewerError("Phase 06 root partition leaves no internal validation roots.")
    partition = {
        "schema_id": "rewind-phase06-risk-train-root-partition-v1",
        "selection_rule": "SHA-256 rank within collected Phase 04 training roots; fixed fractions are frozen in risk.toml",
        "training_fraction": training_fraction,
        "calibration_fraction": calibration_fraction,
        "validation_fraction": 1.0 - training_fraction - calibration_fraction,
        "training_root_scene_ids": sorted(ranked[:training_count]),
        "calibration_root_scene_ids": sorted(ranked[training_count : training_count + calibration_count]),
        "validation_root_scene_ids": sorted(ranked[training_count + calibration_count :]),
        "source_split": "Phase 04 training roots only; assigned validation/test cohorts are not loaded",
    }
    partition["checksum_sha256"] = _canonical_sha256(partition)
    return partition


def _resolve_child(root: Path, relative_path: str) -> Path:
    candidate = (root / relative_path).resolve()
    if candidate != root.resolve() and root.resolve() not in candidate.parents:
        raise ReplayViewerError(f"Replay artifact path escapes the bundle directory: {relative_path!r}.")
    return candidate


def load_bundle_branch(bundle_path: Path, branch: Mapping[str, Any]) -> dict[str, np.ndarray]:
    bundle_path = Path(bundle_path).resolve()
    arrays_path = _resolve_child(bundle_path.parent, str(branch.get("arrays_file", "")))
    if not arrays_path.is_file() or sha256_file(arrays_path) != branch.get("arrays_sha256"):
        raise ReplayViewerError(f"Missing or corrupted exported branch arrays: {branch.get('arrays_file')}.")
    try:
        with np.load(arrays_path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
    except (OSError, ValueError) as error:
        raise ReplayViewerError(f"Cannot load exported branch arrays: {error}") from error
    _validate_episode_arrays(arrays, str(branch.get("trajectory_id", "unknown")))
    return arrays


def _load_episode_arrays(dataset_directory: Path, entry: Mapping[str, Any]) -> dict[str, np.ndarray]:
    arrays_path = _resolve_child(dataset_directory, str(entry.get("arrays_path", "")))
    if not arrays_path.is_file():
        raise ReplayViewerError(f"Missing trajectory arrays for {entry.get('trajectory_id')}.")
    if sha256_file(arrays_path) != entry.get("arrays_sha256"):
        raise ReplayViewerError(f"Trajectory checksum mismatch for {entry.get('trajectory_id')}.")
    try:
        with np.load(arrays_path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files if name in EPISODE_FIELDS}
    except (OSError, ValueError) as error:
        raise ReplayViewerError(f"Cannot load safe episode arrays for {entry.get('trajectory_id')}: {error}") from error
    _validate_episode_arrays(arrays, str(entry.get("trajectory_id", "unknown")))
    return arrays


def _validate_episode_arrays(arrays: Mapping[str, np.ndarray], name: str) -> None:
    observations = np.asarray(arrays.get("observations", np.empty((0, 31))))
    if observations.ndim != 2 or observations.shape[1:] != (31,) or observations.shape[0] < 1:
        raise ReplayViewerError(f"{name} must contain at least one 31-feature observation state.")
    if observations.dtype.hasobject or not np.issubdtype(observations.dtype, np.number) or not np.isfinite(observations).all():
        raise ReplayViewerError(f"{name} contains non-finite observations.")
    transitions = observations.shape[0] - 1
    actions = np.asarray(arrays.get("requested_actions", np.empty((0, 4))))
    if (
        actions.shape != (transitions, 4)
        or actions.dtype.hasobject
        or not np.issubdtype(actions.dtype, np.number)
        or not np.isfinite(actions).all()
    ):
        raise ReplayViewerError(f"{name} violates T+1 observation / T action alignment.")
    for field in ("applied_actions",):
        if field in arrays:
            value = np.asarray(arrays[field])
            if (
                value.shape != (transitions, 4)
                or value.dtype.hasobject
                or not np.issubdtype(value.dtype, np.number)
                or not np.isfinite(value).all()
            ):
                raise ReplayViewerError(f"{name} has malformed {field} alignment or values.")
    if "rewards" in arrays:
        rewards = np.asarray(arrays["rewards"])
        if (
            rewards.dtype.hasobject
            or not np.issubdtype(rewards.dtype, np.number)
            or not np.isfinite(rewards).all()
        ):
            raise ReplayViewerError(f"{name} contains non-finite rewards.")
    for field in (
        "rewards",
        "terminated",
        "truncated",
        "native_is_success",
        "controller_stages",
        "recovery_skills",
        "event_active",
    ):
        if field in arrays and np.asarray(arrays[field]).shape != (transitions,):
            raise ReplayViewerError(f"{name} has malformed transition field {field!r}.")
    if "verified_lift" in arrays and np.asarray(arrays["verified_lift"]).shape != (observations.shape[0],):
        raise ReplayViewerError(f"{name} has malformed state-aligned verified_lift values.")


def _pilot_benchmark(entries: list[dict[str, Any]], pairs: list[dict[str, Any]]) -> dict[str, Any]:
    train_entries = [row for row in entries if row.get("split") == "train"]
    clean = [row for row in train_entries if row.get("branch_role") == "clean"]
    baseline_pairs = [row for row in pairs if row.get("split") == "train"]
    clean_successes = sum((row.get("episode_outcome") or {}).get("study_success") is True for row in clean)
    baseline_successes = sum(row.get("baseline_study_success") is True for row in baseline_pairs)
    recovery_successes = sum(row.get("recovery_study_success") is True for row in baseline_pairs)
    return {
        "title": "Phase 04 training-pilot aggregate; not a final benchmark",
        "dataset_split": "train",
        "is_final_benchmark": False,
        "official_validation_or_test_loaded": False,
        "clean_baseline": {"successes": int(clean_successes), "episodes": len(clean)},
        "disturbed_baseline": {"successes": int(baseline_successes), "episodes": len(baseline_pairs)},
        "reactive_recovery": {"successes": int(recovery_successes), "episodes": len(baseline_pairs)},
        "paired_outcomes": dict(sorted(Counter(str(row.get("pair_outcome", "unknown")) for row in baseline_pairs).items())),
    }


def _candidate_categories(pair: Mapping[str, Any], recovery_record: Mapping[str, Any]) -> set[str]:
    baseline_success = pair.get("baseline_study_success") is True
    recovery_success = pair.get("recovery_study_success") is True
    triggers = recovery_record.get("recovery_triggers") or []
    categories: set[str] = set()
    if not baseline_success and recovery_success:
        categories.add("rescue")
    if baseline_success and not recovery_success:
        categories.add("harmful_intervention")
    if baseline_success and recovery_success and triggers:
        categories.add("unnecessary_intervention")
    if not baseline_success and not recovery_success:
        categories.add("missed_recovery")
    return categories


def _case_markers(
    record: Mapping[str, Any],
    pair: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    loss_onsets: Mapping[str, int],
) -> dict[str, int | None]:
    observations = np.asarray(arrays["observations"])
    outcome = record.get("episode_outcome") or {}
    hold_steps = int(outcome.get("final_hold_consecutive_steps") or 0)
    return {
        "disturbance_state_index": (
            int((pair.get("event") or {}).get("event_start_step_1_based", 1)) - 1
            if pair.get("event")
            else None
        ),
        "first_reactive_warning_state_index": (
            int(min((record.get("recovery_triggers") or []), key=lambda row: int(row.get("step", 0))).get("step"))
            if record.get("recovery_triggers")
            else None
        ),
        "branch_state_index": int(pair.get("branch_step", record.get("branch_step") or 0)),
        "loss_onset_state_index": loss_onsets.get(str(record.get("trajectory_id"))),
        "successful_hold_state_index": (
            max(0, observations.shape[0] - hold_steps) if outcome.get("study_success") is True and hold_steps else None
        ),
    }


def _case_payload(
    category: str,
    pair: Mapping[str, Any],
    entries_by_id: Mapping[str, dict[str, Any]],
    labels: list[dict[str, Any]],
    dataset_directory: Path,
    output_directory: Path,
    selection_source: str,
) -> dict[str, Any]:
    baseline_id = str(pair.get("baseline_trajectory_id", ""))
    recovery_id = str(pair.get("recovery_trajectory_id", ""))
    baseline_entry = entries_by_id.get(baseline_id)
    recovery_entry = entries_by_id.get(recovery_id)
    if baseline_entry is None or recovery_entry is None:
        raise ReplayViewerError(f"Paired records are missing for {pair.get('pair_id')}.")
    if baseline_entry.get("root_scene_id") != recovery_entry.get("root_scene_id"):
        raise ReplayViewerError(f"Paired branches do not share a root scene: {pair.get('pair_id')}.")
    if pair.get("root_scene_id") != baseline_entry.get("root_scene_id"):
        raise ReplayViewerError(f"Pair metadata disagrees with its stored root scene: {pair.get('pair_id')}.")
    if baseline_entry.get("branch_step") != recovery_entry.get("branch_step"):
        raise ReplayViewerError(f"Paired branches do not share a checkpoint: {pair.get('pair_id')}.")
    if baseline_entry.get("event") != recovery_entry.get("event"):
        raise ReplayViewerError(f"Paired branches do not share a disturbance schedule: {pair.get('pair_id')}.")

    label_onsets = {
        str(row.get("trajectory_id")): int(row["onset_state_index"])
        for row in labels
        if row.get("label_kind") == "loss_of_grasp_onset"
        and row.get("split") == "train"
        and row.get("root_scene_id") == pair.get("root_scene_id")
    }
    branch_data: dict[str, Any] = {}
    first_trigger: dict[str, Any] | None = None
    baseline_arrays = _load_episode_arrays(dataset_directory, baseline_entry)
    recovery_arrays = _load_episode_arrays(dataset_directory, recovery_entry)
    branch_step = int(pair.get("branch_step", 0))
    if not np.array_equal(
        np.asarray(baseline_arrays["observations"][: branch_step + 1]),
        np.asarray(recovery_arrays["observations"][: branch_step + 1]),
    ):
        raise ReplayViewerError(f"Paired histories diverge before their saved branch point: {pair.get('pair_id')}.")
    for side, entry in (("baseline", baseline_entry), ("recovery", recovery_entry)):
        arrays = baseline_arrays if side == "baseline" else recovery_arrays
        pair_digest = hashlib.sha256(str(pair["pair_id"]).encode("utf-8")).hexdigest()[:16]
        relative_name = Path("episodes") / f"{pair_digest}--{side}.npz"
        target_path = output_directory / relative_name
        target_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target_path, **arrays)
        branch_data[side] = {
            "trajectory_id": entry["trajectory_id"],
            "parent_trajectory_id": entry.get("parent_trajectory_id"),
            "policy": entry.get("policy"),
            "controller_version": entry.get("controller_version"),
            "arrays_file": str(relative_name).replace("\\", "/"),
            "arrays_sha256": sha256_file(target_path),
            "study_outcome": entry.get("episode_outcome") or {},
            "branch_step": entry.get("branch_step"),
            "markers": _case_markers(entry, pair, arrays, label_onsets),
            "model_version": None,
            "prediction_state": "not_recorded",
        }
        if side == "recovery" and entry.get("recovery_triggers"):
            first_trigger = min(entry["recovery_triggers"], key=lambda row: int(row.get("step", 0)))

    chosen_skill = str(first_trigger.get("selected_skill")) if first_trigger else "No recovery trigger recorded"
    if first_trigger:
        reason = (
            "Reactive policy trigger at step "
            f"{first_trigger.get('step')}: relative displacement "
            f"{float(first_trigger.get('relative_displacement_m', 0.0)):.3f} m over "
            f"{first_trigger.get('sustained_steps')} sustained observations."
        )
    else:
        reason = "No reactive recovery trigger was recorded in the saved alternative."
    outcome = str(pair.get("pair_outcome", "unknown"))
    title_by_category = {
        "rescue": "Rescue: baseline fails, reactive recovery succeeds",
        "harmful_intervention": "Harmful intervention: baseline succeeds, recovery fails",
        "unnecessary_intervention": "Unnecessary intervention: both paired outcomes succeed",
        "missed_recovery": "Missed recovery: both paired outcomes fail",
    }
    return {
        "case_id": str(category),
        "title": title_by_category[category],
        "selection_source": selection_source,
        "pair_id": pair.get("pair_id"),
        "root_scene_id": pair.get("root_scene_id"),
        "seed": pair.get("seed"),
        "split": pair.get("split"),
        "disturbance": pair.get("event"),
        "branch_state_index": int(pair.get("branch_step", 0)),
        "controller_version": baseline_entry.get("controller_version"),
        "model_version": None,
        "model_note": "No learned planner ranked this historical Phase 04 paired branch.",
        "available_alternatives": ["reactive recovery"],
        "eligible_skills": None,
        "predicted_costs": None,
        "selected_skill": chosen_skill,
        "selection_reason": reason,
        "pair_outcome": outcome,
        "baseline_study_success": bool(pair.get("baseline_study_success")),
        "recovery_study_success": bool(pair.get("recovery_study_success")),
        "branches": branch_data,
    }


def _load_planner_probe(planner_run_directory: Path | None, training_roots: set[str]) -> dict[str, Any] | None:
    if planner_run_directory is None:
        return None
    metrics_path = Path(planner_run_directory).resolve() / "planner-metrics.json"
    metrics = _read_json(metrics_path)
    if metrics.get("schema_id") != "rewind-counterfactual-plan-v1":
        raise ReplayViewerError("The optional planner run has an incompatible report schema.")
    root_id = str(metrics.get("root_scene_id", ""))
    if root_id not in training_roots:
        raise ReplayViewerError("The planner probe is not from the collected training-root cohort.")
    if metrics.get("official_validation_roots_loaded") is not False or metrics.get("official_test_roots_loaded") is not False:
        raise ReplayViewerError("The viewer refuses planner evidence that reports official held-out data access.")
    decision = metrics.get("initial_decision") or {}
    return {
        "root_scene_id": root_id,
        "seed": int(root_id.split("-")[-1]),
        "state_index": int(metrics.get("decision_state_index", 0)),
        "snapshot_phase": metrics.get("controller_snapshot_phase"),
        "controller_version": "phase01-scripted-v1.1",
        "dynamics_model_version": f"rewind-dynamics-v1 / {metrics.get('dynamics_model_type')}",
        "risk_model_version": f"rewind-risk-v1 / {metrics.get('risk_model_type')}",
        "warning_score": metrics.get("risk_forecast_score"),
        "warning_threshold": metrics.get("risk_alarm_threshold"),
        "warning_active": decision.get("warning_active"),
        "eligible_candidates": [
            {
                **candidate,
                "actual_outcome": next(
                    (
                        outcome
                        for outcome in metrics.get("privileged_candidate_outcomes", [])
                        if outcome.get("skill") == candidate.get("skill")
                    ),
                    None,
                ),
                "trajectory_state": "not_saved",
            }
            for candidate in decision.get("candidates", [])
        ],
        "chosen_by_cost": decision.get("chosen_skill_by_cost"),
        "executed_after_warning_gate": decision.get("executed_skill_after_warning_gate"),
        "selection_reason": (
            "The recorded cost minimum was "
            f"{decision.get('chosen_skill_by_cost')}; warning-active was {decision.get('warning_active')}, "
            "so the warning gate selected the recorded action."
        ),
        "actual_chosen_outcome": decision.get("cost_ranking_selected_action_outcome"),
        "candidate_set_best": metrics.get("candidate_set_best_outcome"),
        "execution_mode": (metrics.get("timing") or {}).get("execution_mode"),
        "limitation": "One privileged snapshot; outcomes are a one-decision reference, not policy performance.",
    }


def find_latest_planner_run(project_root: Path) -> Path | None:
    runs_directory = Path(project_root) / "artifacts" / "runs"
    candidates = sorted(runs_directory.glob("*/planner-metrics.json"), key=lambda path: path.parent.name, reverse=True)
    for metrics_path in candidates:
        try:
            metrics = _read_json(metrics_path)
        except ReplayViewerError:
            continue
        if metrics.get("schema_id") == "rewind-counterfactual-plan-v1":
            return metrics_path.parent
    return None


def export_demo_bundle(
    dataset_directory: Path,
    output_directory: Path,
    *,
    split: str = "validation",
    planner_run_directory: Path | None = None,
) -> dict[str, Any]:
    if split != "validation":
        raise ReplayViewerError("The replay viewer currently exports only the internal validation gallery.")
    dataset_directory = Path(dataset_directory).resolve()
    output_directory = Path(output_directory).resolve()
    store = _read_json(dataset_directory / "store.json")
    split_manifest = _read_json(dataset_directory / "splits.json")
    if store.get("schema_id") != STORE_SCHEMA_ID or store.get("feature_schema_id") != FEATURE_SCHEMA_ID:
        raise ReplayViewerError("The viewer requires the versioned rewind-episode-store-v1 data format.")
    if not _verify_split_manifest(split_manifest):
        raise ReplayViewerError("Frozen Phase 04 root split checksum verification failed.")
    if store.get("official_evaluation_seed_ids_loaded") is not False or split_manifest.get("evaluation_seed_ids_loaded") is not False:
        raise ReplayViewerError("The viewer refuses a dataset that loaded reserved evaluation seeds.")
    entries = _read_jsonl(dataset_directory / "manifest.jsonl")
    pairs = _read_jsonl(dataset_directory / "pairs.jsonl")
    labels = _read_jsonl(dataset_directory / "labels.jsonl")
    entries_by_id = {str(row.get("trajectory_id")): dict(row) for row in entries}
    if len(entries_by_id) != len(entries):
        raise ReplayViewerError("Episode manifest contains duplicate trajectory IDs.")
    training_roots = {
        str(row.get("root_scene_id")) for row in entries if row.get("split") == "train" and row.get("root_scene_id")
    }
    if not training_roots:
        raise ReplayViewerError("The Phase 04 store contains no collected training roots for a replay gallery.")
    risk_partition = _internal_validation_partition(sorted(training_roots))
    internal_validation_roots = set(risk_partition["validation_root_scene_ids"])
    validation_pairs = [
        row
        for row in pairs
        if row.get("split") == "train"
        and row.get("root_scene_id") in internal_validation_roots
        and row.get("baseline_trajectory_id") in entries_by_id
        and row.get("recovery_trajectory_id") in entries_by_id
    ]
    all_training_pairs = [
        row
        for row in pairs
        if row.get("split") == "train"
        and row.get("root_scene_id") in training_roots
        and row.get("baseline_trajectory_id") in entries_by_id
        and row.get("recovery_trajectory_id") in entries_by_id
    ]
    categories = (
        "rescue",
        "harmful_intervention",
        "unnecessary_intervention",
        "missed_recovery",
    )
    chosen: list[tuple[str, dict[str, Any], str]] = []
    used_roots: set[str] = set()
    for category in categories:
        pool = [(row, "risk_internal_validation") for row in validation_pairs]
        pool.extend((row, "curated_training_pilot_fallback") for row in all_training_pairs if row not in validation_pairs)
        selected = None
        for pair, source in pool:
            recovery_record = entries_by_id[str(pair["recovery_trajectory_id"])]
            if category in _candidate_categories(pair, recovery_record) and str(pair["root_scene_id"]) not in used_roots:
                selected = (category, dict(pair), source)
                break
        if selected is None:
            for pair, source in pool:
                recovery_record = entries_by_id[str(pair["recovery_trajectory_id"])]
                if category in _candidate_categories(pair, recovery_record):
                    selected = (category, dict(pair), source)
                    break
        if selected is not None:
            chosen.append(selected)
            used_roots.add(str(selected[1]["root_scene_id"]))

    # The bundle contains public episode arrays and descriptive provenance; no snapshots or simulator state.
    cases = [
        _case_payload(category, pair, entries_by_id, labels, dataset_directory, output_directory, source)
        for category, pair, source in chosen
    ]
    planner_probe = _load_planner_probe(planner_run_directory, training_roots)
    benchmark = _pilot_benchmark(entries, pairs)
    result = {
        "schema_id": REPLAY_DEMO_SCHEMA_ID,
        "requested_split": split,
        "actual_example_source": "risk internal validation roots where available; explicitly tagged training-pilot fallback otherwise",
        "internal_validation_root_ids": sorted(internal_validation_roots),
        "internal_validation_partition_checksum": risk_partition["checksum_sha256"],
        "frozen_phase04_split_checksum": split_manifest["checksum_sha256"],
        "dataset_store_id": store.get("store_id"),
        "control_period_s": float(store["control_period_s"]),
        "task_id": store.get("task_id"),
        "render_mode": "plot_only",
        "render_note": "No matching camera frames are stored. Plot real XYZ observations in metres; do not project predictions over video.",
        "selection_method": "One distinct root per outcome category when possible; prefer the deterministic Phase 06 internal validation roots, then clearly tag curated training-pilot fallbacks.",
        "model_versions": {
            "dynamics": planner_probe.get("dynamics_model_version") if planner_probe else None,
            "risk": planner_probe.get("risk_model_version") if planner_probe else None,
            "phase04_controller": store.get("controller_version"),
        },
        "cases": cases,
        "unavailable_categories": [category for category in categories if category not in {case["case_id"] for case in cases}],
        "planner_probe": planner_probe,
        "benchmark_results": benchmark,
        "evaluation_boundary": {
            "official_validation_roots_loaded": False,
            "official_test_roots_loaded": False,
            "reserved_evaluation_seeds_loaded": False,
            "curated_examples_are_benchmark_metrics": False,
        },
        "recompute": {
            "status": "unavailable_for_arbitrary_checkpoints",
            "pending": False,
            "cache_key_fields": ["snapshot_sha256", "action", "horizon_steps", "model_sha256"],
            "note": "Create a Phase 02 replay artifact outside the viewer, then export it; UI callbacks never run simulation or models.",
        },
    }
    bundle_path = output_directory / "replay-demo.json"
    output_directory.mkdir(parents=True, exist_ok=True)
    bundle_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    validate_demo_bundle(bundle_path)
    artifact_paths = ["replay-demo.json"]
    artifact_paths.extend(
        str(branch["arrays_file"])
        for case in cases
        for branch in case["branches"].values()
    )
    return {
        "schema_id": REPLAY_DEMO_SCHEMA_ID,
        "status": "PASS" if not result["unavailable_categories"] else "PARTIAL",
        "case_count": len(cases),
        "case_ids": [case["case_id"] for case in cases],
        "unavailable_categories": result["unavailable_categories"],
        "risk_internal_validation_root_count": len(internal_validation_roots),
        "planner_probe_included": planner_probe is not None,
        "bundle_path": str(bundle_path),
        "artifact_paths": artifact_paths,
        "render_mode": result["render_mode"],
        "official_validation_roots_loaded": False,
        "official_test_roots_loaded": False,
        "reserved_evaluation_seeds_loaded": False,
    }


def validate_demo_bundle(bundle_path: Path) -> dict[str, Any]:
    bundle_path = Path(bundle_path).resolve()
    bundle = _read_json(bundle_path)
    if bundle.get("schema_id") != REPLAY_DEMO_SCHEMA_ID:
        raise ReplayViewerError("Replay bundle schema_id is missing or unsupported.")
    period = bundle.get("control_period_s")
    if isinstance(period, bool) or not isinstance(period, (int, float)) or not np.isfinite(period) or period <= 0:
        raise ReplayViewerError("Replay bundle control_period_s must be a positive finite number.")
    if not isinstance(bundle.get("cases"), list):
        raise ReplayViewerError("Replay bundle cases must be a list.")
    case_ids: set[str] = set()
    for case in bundle["cases"]:
        if not isinstance(case, dict) or not case.get("case_id"):
            raise ReplayViewerError("Replay bundle contains a malformed case entry.")
        case_id = str(case["case_id"])
        if case_id in case_ids:
            raise ReplayViewerError(f"Replay bundle contains duplicate case ID {case_id!r}.")
        case_ids.add(case_id)
        branches = case.get("branches")
        if not isinstance(branches, dict) or "baseline" not in branches or "recovery" not in branches:
            raise ReplayViewerError(f"Replay case {case_id!r} must include baseline and recovery branches.")
        for side, branch in branches.items():
            if not isinstance(branch, dict):
                raise ReplayViewerError(f"Replay case {case_id!r} has malformed {side!r} branch metadata.")
            array_path = _resolve_child(bundle_path.parent, str(branch.get("arrays_file", "")))
            if not array_path.is_file() or sha256_file(array_path) != branch.get("arrays_sha256"):
                raise ReplayViewerError(f"Replay case {case_id!r} has missing or corrupted {side!r} arrays.")
            load_bundle_branch(bundle_path, branch)
    return bundle


def branch_state_at(arrays: Mapping[str, np.ndarray], state_index: int) -> np.ndarray | None:
    observations = np.asarray(arrays.get("observations", np.empty((0, 31))))
    if observations.ndim != 2 or observations.shape[1:] != (31,) or observations.shape[0] < 1:
        raise ReplayViewerError("Cannot select a state from an empty or malformed observation array.")
    if isinstance(state_index, bool) or not isinstance(state_index, int) or state_index < 0:
        raise ReplayViewerError("State index must be a non-negative integer.")
    if state_index >= observations.shape[0]:
        return None
    return observations[state_index].copy()
