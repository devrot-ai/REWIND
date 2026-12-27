"""Development-only study smoke runner, separate from the frozen Phase 09 test."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import uuid
from typing import Any, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


class StudySmokeError(RuntimeError):
    """Raised when reviewed development-smoke inputs or execution gates fail."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_reviewed_inputs(project_root: Path, manifest_path: Path | None = None) -> dict[str, Any]:
    root = Path(project_root).resolve()
    path = (Path(manifest_path) if manifest_path is not None else root / "configs" / "dev-smoke-v2.json").resolve()
    if root not in path.parents:
        raise StudySmokeError("Development-smoke manifest must be inside the project root.")
    try:
        manifest_bytes = path.read_bytes()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise StudySmokeError(f"Missing or malformed development-smoke manifest: {path}.") from error
    if manifest.get("schema_id") != "rewind-development-smoke-v2":
        raise StudySmokeError("Unexpected development-smoke manifest schema.")
    expected_hashes = manifest.get("reviewed_inputs_sha256")
    if not isinstance(expected_hashes, dict) or not expected_hashes:
        raise StudySmokeError("Development-smoke manifest has no reviewed input checksums.")

    actual_hashes: dict[str, str] = {}
    for relative_path, expected in expected_hashes.items():
        candidate = (root / relative_path).resolve()
        if root not in candidate.parents:
            raise StudySmokeError(f"Reviewed input escapes the project root: {relative_path}.")
        if not candidate.is_file():
            raise StudySmokeError(f"Reviewed input is missing: {relative_path}.")
        actual = _sha256(candidate)
        if actual != expected:
            raise StudySmokeError(
                f"Reviewed input checksum mismatch: {relative_path}; expected {expected}, got {actual}."
            )
        actual_hashes[relative_path] = actual
    return {
        "schema_id": manifest["schema_id"],
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "sha256": actual_hashes,
    }


def _write_json(path: Path, document: dict[str, Any]) -> None:
    path.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def run_development_smoke(project_root: Path, dataset_directory: Path) -> Path:
    root = Path(project_root).resolve()
    reviewed = verify_reviewed_inputs(root)
    dataset = Path(dataset_directory)
    if not dataset.is_absolute():
        dataset = root / dataset
    dataset = dataset.resolve()
    if root not in dataset.parents or not (dataset / "splits.json").is_file():
        raise StudySmokeError("A split-manifest dataset inside the project is required.")

    from rewind.config import load_config
    from rewind.control_config import load_controller_config
    from rewind.dynamics import find_latest_checkpoint
    from rewind.risk import find_latest_risk_checkpoint

    dynamics_checkpoint = find_latest_checkpoint("mlp", root)
    risk_checkpoint = find_latest_risk_checkpoint(root)
    try:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except RuntimeError as error:
        raise StudySmokeError(f"Could not enforce the single-thread CPU smoke profile: {error}.") from error

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex
    output = root / "artifacts" / "runs" / run_id
    output.mkdir(parents=True, exist_ok=False)
    manifest_path = output / "dev-smoke-manifest.json"
    started_at = datetime.now(timezone.utc).isoformat()
    manifest: dict[str, Any] = {
        "schema_id": "rewind-windows-development-smoke-v2",
        "status": "RUNNING",
        "run_id": run_id,
        "started_at": started_at,
        "profile": "development_smoke",
        "reviewed_inputs": reviewed,
        "inputs": {
            "dataset": str(dataset.relative_to(root)),
            "dataset_split_sha256": _sha256(dataset / "splits.json"),
            "dynamics_checkpoint": str(dynamics_checkpoint.relative_to(root)),
            "dynamics_checkpoint_sha256": _sha256(dynamics_checkpoint),
            "risk_checkpoint": str(risk_checkpoint.relative_to(root)),
            "risk_checkpoint_sha256": _sha256(risk_checkpoint),
        },
        "historical_diagnostic": {
            "actions_run_id": "51957612052",
            "job_id": "160643408190",
            "observed_failure": "Historical Windows job failed in verify_frozen_inputs after CRLF conversion of configs/benchmark.toml.",
            "this_smoke_verifies_the_phase09_study": False,
        },
        "claims": {
            "development_software_smoke_only": True,
            "frozen_test_cohort_opened": False,
            "phase09_study_success_claim": False,
            "generalization_claim": False,
        },
    }
    _write_json(manifest_path, manifest)

    try:
        from rewind.benchmark import run_benchmark

        report, artifacts = run_benchmark(
            project_root=root,
            environment_config=load_config(root / "configs" / "default.toml"),
            controller_config=load_controller_config(root / "configs" / "controller.toml"),
            output_directory=output,
            profile="smoke",
            protocol_path=root / "configs" / "benchmark.toml",
            dynamics_checkpoint_path=dynamics_checkpoint,
            risk_checkpoint_path=risk_checkpoint,
            dataset_directory=dataset,
        )
        manifest["status"] = "PASS" if report["n_technical_failures"] == 0 else "FAIL"
        manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
        manifest["benchmark_report"] = str((output / "benchmark-report.json").relative_to(root))
        manifest["benchmark_artifacts"] = artifacts
        manifest["smoke_counts"] = {
            "scenarios": report["n_scenarios"],
            "assigned_policy_episodes": report["n_assigned_policy_episodes"],
            "technical_failures": report["n_technical_failures"],
            "censored": report["n_censored"],
        }
        _write_json(manifest_path, manifest)
        if manifest["status"] != "PASS":
            raise StudySmokeError("Development benchmark smoke had technical failures; inspect its report and manifest.")
    except Exception as error:
        if manifest["status"] == "RUNNING":
            manifest["status"] = "FAIL"
            manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
            manifest["error"] = f"{type(error).__name__}: {error}"
            _write_json(manifest_path, manifest)
        raise

    return manifest_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a separate, development-only REWIND software smoke.")
    commands = parser.add_subparsers(dest="command", required=True)
    smoke = commands.add_parser("smoke", help="run the paired benchmark smoke on development scenes")
    smoke.add_argument("--dataset", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    try:
        manifest_path = run_development_smoke(root, arguments.dataset)
    except Exception as error:
        print(f"REWIND development smoke: FAIL ({type(error).__name__}: {error})", file=sys.stderr)
        return 1
    print("REWIND development smoke: PASS (software smoke only; not Phase 09 study verification)")
    print(f"Manifest: {manifest_path.relative_to(root)}")
    return 0