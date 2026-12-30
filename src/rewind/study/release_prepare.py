"""Prepare documented demo, replay, and local release-review assets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping, Sequence
import zipfile

from rewind.config import load_config
from rewind.control_config import load_controller_config
from rewind.demo_video import export_development_demo
from rewind.replay_viewer import validate_demo_bundle


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BENCHMARK_RUN = Path("artifacts/runs/20261226T123607-be4d4f76253e480ab03e41dad42e715c")
DEFAULT_REPLAY_BUNDLE = Path("artifacts/runs/20261226T110427-c02a53088ae24b72b2d0fccc1da9f3dc/replay-demo.json")
DEFAULT_DATASET = Path("artifacts/datasets/phase04-pilot-final-20261226")
DEFAULT_MODEL_RUN = Path("artifacts/runs/finish06-model-replicates-executed-20261229")


class ReleasePreparationError(RuntimeError):
    """Raised when local release-review assets cannot be validated."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(root: Path, relative: str | Path) -> Path:
    path = (root / relative).resolve()
    if root.resolve() not in path.parents:
        raise ReleasePreparationError(f"Asset path escapes the repository: {relative}.")
    return path


def _walk_mappings(value: Any) -> list[Mapping[str, Any]]:
    found: list[Mapping[str, Any]] = []
    if isinstance(value, Mapping):
        found.append(value)
        for child in value.values():
            found.extend(_walk_mappings(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(_walk_mappings(child))
    return found


def generate_demo(*, project_root: Path = PROJECT_ROOT, seconds: int = 30) -> dict[str, Any]:
    root = Path(project_root).resolve()
    output = root / "docs" / "assets" / "rewind-development-demo.gif"
    return export_development_demo(
        config=load_config(root / "configs" / "default.toml"),
        controller_config=load_controller_config(root / "configs" / "controller.toml"),
        seed_file=root / "configs" / "development_seeds.json",
        output_path=output,
        seconds=seconds,
    )


def regenerate_failure_gallery(
    *,
    project_root: Path = PROJECT_ROOT,
    benchmark_run: Path = DEFAULT_BENCHMARK_RUN,
) -> dict[str, Any]:
    from rewind.benchmark import _write_failure_gallery

    root = Path(project_root).resolve()
    run = Path(benchmark_run)
    if not run.is_absolute():
        run = root / run
    run = run.resolve()
    episodes_path = run / "benchmark-episodes.csv"
    traces_path = run / "benchmark-traces.csv"
    if root not in run.parents or not episodes_path.is_file() or not traces_path.is_file():
        raise ReleasePreparationError("Historical raw episode/trace CSVs are missing; no simulator will be rerun.")
    with episodes_path.open("r", encoding="utf-8", newline="") as file:
        rows: list[dict[str, Any]] = list(csv.DictReader(file))
    for row in rows:
        if row.get("study_success") in {"True", "False"}:
            row["study_success"] = row["study_success"] == "True"
    traces: dict[str, list[dict[str, Any]]] = {}
    with traces_path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            traces.setdefault(f"{row['scenario_id']}|{row['policy']}", []).append(row)
    output = root / "docs" / "assets" / "failure-gallery-phase09-v1.svg"
    output.parent.mkdir(parents=True, exist_ok=True)
    return _write_failure_gallery(output, rows, traces)


def package_replay_sample(
    *,
    project_root: Path = PROJECT_ROOT,
    source_bundle: Path = DEFAULT_REPLAY_BUNDLE,
    output_path: Path = Path("examples/replay-sample.zip"),
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    source = Path(source_bundle)
    if not source.is_absolute():
        source = root / source
    source = source.resolve()
    output = Path(output_path)
    if not output.is_absolute():
        output = root / output
    output = output.resolve()
    if root not in source.parents or root not in output.parents:
        raise ReleasePreparationError("Replay sample source and destination must remain in the repository.")
    validate_demo_bundle(source)
    document = json.loads(source.read_text(encoding="utf-8"))
    files = {"replay-demo.json": source}
    for case in document["cases"]:
        for branch in case["branches"].values():
            relative = str(branch["arrays_file"]).replace("\\", "/")
            path = (source.parent / relative).resolve()
            if source.parent.resolve() not in path.parents or sha256_file(path) != branch["arrays_sha256"]:
                raise ReleasePreparationError(f"Replay branch array failed its source checksum: {relative}.")
            files[relative] = path
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for archive_name, path in sorted(files.items()):
            archive.write(path, archive_name)
    return {
        "artifact": str(output.relative_to(root)),
        "sha256": sha256_file(output),
        "bytes": output.stat().st_size,
        "case_count": len(document["cases"]),
        "array_count": len(files) - 1,
        "source_bundle_sha256": sha256_file(source),
    }


def _checkpoint_records(model_report: Mapping[str, Any]) -> dict[str, str]:
    records: dict[str, str] = {}
    for entry in _walk_mappings(model_report):
        checkpoint_path = entry.get("checkpoint_path")
        checkpoint_hash = entry.get("checkpoint_sha256")
        if isinstance(checkpoint_path, str) and checkpoint_path.endswith(".pt") and isinstance(checkpoint_hash, str):
            name = Path(checkpoint_path).name
            previous = records.get(name)
            if previous is not None and previous != checkpoint_hash:
                raise ReleasePreparationError(f"Model report contains conflicting hashes for {name}.")
            records[name] = checkpoint_hash
    if not records:
        raise ReleasePreparationError("Model replicate report contains no checkpoint records.")
    return dict(sorted(records.items()))


def package_review_assets(
    *,
    project_root: Path = PROJECT_ROOT,
    dataset_directory: Path = DEFAULT_DATASET,
    model_run_directory: Path = DEFAULT_MODEL_RUN,
    output_directory: Path = Path("artifacts/releases/rewind-phase09-v2-review"),
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    dataset = Path(dataset_directory)
    model_run = Path(model_run_directory)
    output = Path(output_directory)
    if not dataset.is_absolute():
        dataset = root / dataset
    if not model_run.is_absolute():
        model_run = root / model_run
    if not output.is_absolute():
        output = root / output
    dataset = dataset.resolve()
    model_run = model_run.resolve()
    output = output.resolve()
    if any(root not in path.parents for path in (dataset, model_run, output)):
        raise ReleasePreparationError("Release-review paths must remain beneath the repository root.")
    report_path = model_run / "model-replicates-report.json"
    if not dataset.is_dir() or not report_path.is_file():
        raise ReleasePreparationError("Local Phase 04 dataset or Finish 06 model report is missing.")
    model_report = json.loads(report_path.read_text(encoding="utf-8"))
    checkpoints = _checkpoint_records(model_report)
    output.mkdir(parents=True, exist_ok=True)
    assets: list[dict[str, Any]] = []
    dataset_archive = output / "rewind-phase04-pilot-final-20261226.zip"
    with zipfile.ZipFile(dataset_archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(dataset.rglob("*")):
            if path.is_file():
                archive.write(path, f"phase04-pilot-final-20261226/{path.relative_to(dataset).as_posix()}")
    assets.append({
        "name": dataset_archive.name,
        "sha256": sha256_file(dataset_archive),
        "bytes": dataset_archive.stat().st_size,
        "contents": "complete collected Phase 04 store; contains split IDs but no Phase 04 test trajectories",
    })
    for name, expected_hash in checkpoints.items():
        source = model_run / name
        if not source.is_file() or sha256_file(source) != expected_hash:
            raise ReleasePreparationError(f"Model checkpoint missing or report hash mismatch: {name}.")
        destination = output / name
        shutil.copyfile(source, destination)
        assets.append({
            "name": destination.name,
            "sha256": sha256_file(destination),
            "bytes": destination.stat().st_size,
            "contents": "Finish 06 replicate checkpoint; source hash verified against the model report",
        })
    report_copy = output / "model-replicates-report.json"
    shutil.copyfile(report_path, report_copy)
    assets.append({
        "name": report_copy.name,
        "sha256": sha256_file(report_copy),
        "bytes": report_copy.stat().st_size,
        "contents": "model selection/calibration provenance and checkpoint hashes",
    })
    manifest = {
        "schema_id": "rewind-release-review-assets-v1",
        "status": "PREPARED_FOR_USER_REVIEW_NOT_UPLOADED",
        "license_scope_note": "First-party source MIT is confirmed; dataset/checkpoint release scope remains for user review.",
        "assets": assets,
    }
    manifest_path = output / "release-assets.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    checksum_path = output / "SHA256SUMS.txt"
    checksum_path.write_text("".join(f"{asset['sha256']}  {asset['name']}\n" for asset in assets), encoding="utf-8")
    return {**manifest, "manifest_path": str(manifest_path.relative_to(root)), "checksums_path": str(checksum_path.relative_to(root))}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate documented REWIND demo and review-only release assets.")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="regenerate the development-only demo GIF under docs/assets")
    demo.add_argument("--seconds", type=int, default=30)
    gallery = commands.add_parser("failure-gallery", help="regenerate the historical gallery from existing raw CSVs")
    gallery.add_argument("--benchmark-run", type=Path, default=DEFAULT_BENCHMARK_RUN)
    replay = commands.add_parser("replay-sample", help="package the four-case precomputed viewer sample")
    replay.add_argument("--source-bundle", type=Path, default=DEFAULT_REPLAY_BUNDLE)
    replay.add_argument("--output", type=Path, default=Path("examples/replay-sample.zip"))
    assets = commands.add_parser("review-assets", help="prepare local checkpoint/dataset assets and SHA-256 list; never uploads")
    assets.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    assets.add_argument("--model-run", type=Path, default=DEFAULT_MODEL_RUN)
    assets.add_argument("--output", type=Path, default=Path("artifacts/releases/rewind-phase09-v2-review"))
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            result = generate_demo(seconds=args.seconds)
        elif args.command == "failure-gallery":
            result = regenerate_failure_gallery(benchmark_run=args.benchmark_run)
        elif args.command == "replay-sample":
            result = package_replay_sample(source_bundle=args.source_bundle, output_path=args.output)
        else:
            result = package_review_assets(dataset_directory=args.dataset, model_run_directory=args.model_run, output_directory=args.output)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, ReleasePreparationError) as error:
        print(f"rewind release preparation: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())