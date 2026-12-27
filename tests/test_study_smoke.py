import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from rewind.benchmark import BenchmarkError, verify_frozen_inputs
from rewind.study import StudySmokeError, verify_reviewed_inputs


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OPTIONAL_RESEARCH_ASSETS = {
    "artifacts/datasets/phase04-pilot-final-20261226/splits.json",
    "artifacts/runs/20261226T101139-64778611d0aa4d03a56b481a74941d92/dynamics-mlp.pt",
    "artifacts/runs/20261226T101159-87ef9e810de14d6080d766cca394bf59/risk-model.pt",
}


def _lock() -> dict[str, object]:
    return json.loads((PROJECT_ROOT / "configs" / "phase09-freeze.json").read_text(encoding="utf-8"))


def _tracked_locked_paths(lock: dict[str, object]) -> set[str]:
    paths = list(lock["sha256"])
    result = subprocess.run(
        ["git", "ls-files", "--", *paths],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return set(result.stdout.splitlines())


def test_all_tracked_frozen_inputs_verify_and_present_assets_are_checked() -> None:
    lock = _lock()
    expected_hashes = lock["sha256"]
    tracked = _tracked_locked_paths(lock)
    assert tracked == set(expected_hashes) - OPTIONAL_RESEARCH_ASSETS

    result = verify_frozen_inputs(
        PROJECT_ROOT,
        PROJECT_ROOT / "configs" / "benchmark.toml",
        allow_missing_research_assets=True,
    )

    assert all(result["sha256"][path] == expected_hashes[path] for path in tracked)
    for path in OPTIONAL_RESEARCH_ASSETS:
        if (PROJECT_ROOT / path).is_file():
            assert result["sha256"][path] == expected_hashes[path]


def test_frozen_hash_inventory_matches_blobs_and_lf_checkout_bytes() -> None:
    lock = _lock()
    expected_hashes = lock["sha256"]
    tracked = _tracked_locked_paths(lock)
    historical_protocol_blob_sha256 = "db331c809de7b0e84e4a24f82ef36499525fd60b6ad20c2e09f4d963d0e2707c"

    for relative_path in tracked:
        expected = expected_hashes[relative_path]
        checkout_bytes = (PROJECT_ROOT / relative_path).read_bytes()
        git_blob_bytes = subprocess.run(
            ["git", "show", f"HEAD:{relative_path}"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
        ).stdout
        lf_bytes = checkout_bytes.replace(b"\r\n", b"\n")
        crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")
        assert hashlib.sha256(checkout_bytes).hexdigest() == expected
        assert hashlib.sha256(lf_bytes).hexdigest() == expected
        assert hashlib.sha256(crlf_bytes).hexdigest() != expected

        git_blob_sha256 = hashlib.sha256(git_blob_bytes).hexdigest()
        allowed_blob_hashes = {expected}
        if relative_path == "docs/PHASE09_PROTOCOL.md":
            allowed_blob_hashes.add(historical_protocol_blob_sha256)
        assert git_blob_sha256 in allowed_blob_hashes


def test_reviewed_development_manifest_verifies_all_inputs() -> None:
    result = verify_reviewed_inputs(PROJECT_ROOT)
    expected = json.loads((PROJECT_ROOT / "configs" / "dev-smoke-v2.json").read_text(encoding="utf-8"))

    assert result["schema_id"] == "rewind-development-smoke-v2"
    assert result["sha256"] == expected["reviewed_inputs_sha256"]


def test_real_reviewed_content_edit_fails_development_verification(tmp_path: Path) -> None:
    relative_path = "configs/benchmark.toml"
    original = (PROJECT_ROOT / relative_path).read_bytes()
    expected_hash = hashlib.sha256(original).hexdigest()
    candidate = tmp_path / relative_path
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(original)
    manifest_path = tmp_path / "configs" / "dev-smoke-v2.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_id": "rewind-development-smoke-v2",
                "reviewed_inputs_sha256": {relative_path: expected_hash},
            }
        ),
        encoding="utf-8",
    )

    verify_reviewed_inputs(tmp_path)
    candidate.write_bytes(original + b"# edited after review\n")
    with pytest.raises(StudySmokeError, match="checksum mismatch"):
        verify_reviewed_inputs(tmp_path)


def test_tampered_development_manifest_digest_fails_closed(tmp_path: Path) -> None:
    relative_path = "configs/benchmark.toml"
    candidate = tmp_path / relative_path
    candidate.parent.mkdir(parents=True)
    shutil.copyfile(PROJECT_ROOT / relative_path, candidate)
    manifest_path = tmp_path / "configs" / "dev-smoke-v2.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_id": "rewind-development-smoke-v2",
                "reviewed_inputs_sha256": {relative_path: "0" * 64},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(StudySmokeError, match="checksum mismatch"):
        verify_reviewed_inputs(tmp_path)


def test_present_wrong_optional_frozen_asset_fails_closed(tmp_path: Path) -> None:
    relative_path = "artifacts/datasets/phase04-pilot-final-20261226/splits.json"
    expected = hashlib.sha256(b"authentic asset").hexdigest()
    protocol = tmp_path / "configs" / "benchmark.toml"
    protocol.parent.mkdir(parents=True)
    protocol.write_text("[protocol]\nid = 'rewind-phase09-controlled-benchmark-v1'\n", encoding="utf-8")
    lock_path = tmp_path / "configs" / "phase09-freeze.json"
    lock_path.write_text(
        json.dumps(
            {
                "protocol_id": "rewind-phase09-controlled-benchmark-v1",
                "sha256": {relative_path: expected},
            }
        ),
        encoding="utf-8",
    )
    asset = tmp_path / relative_path
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"not the frozen asset")

    with pytest.raises(BenchmarkError, match="checksum mismatch"):
        verify_frozen_inputs(tmp_path, protocol, allow_missing_research_assets=True)


def test_clean_checkout_freeze_verifier_needs_no_author_local_assets(tmp_path: Path) -> None:
    lock = _lock()
    tracked_paths = _tracked_locked_paths(lock)
    checkout_paths = tracked_paths | {"configs/phase09-freeze.json"}
    for relative_path in checkout_paths:
        source = PROJECT_ROOT / relative_path
        destination = tmp_path / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    result = verify_frozen_inputs(
        tmp_path,
        tmp_path / "configs" / "benchmark.toml",
        allow_missing_research_assets=True,
    )

    assert set(result["sha256"]) == tracked_paths
    assert set(result["optional_research_assets_not_present"]) == OPTIONAL_RESEARCH_ASSETS


def test_clean_checkout_keeps_frozen_text_hashes_with_autocrlf_true(tmp_path: Path) -> None:
    lock = _lock()
    expected_hashes = lock["sha256"]
    tracked_paths = sorted(_tracked_locked_paths(lock))
    development_manifest = json.loads((PROJECT_ROOT / "configs" / "dev-smoke-v2.json").read_text(encoding="utf-8"))
    reviewed_hashes = development_manifest["reviewed_inputs_sha256"]
    checkout_paths = sorted(
        set(tracked_paths)
        | set(reviewed_hashes)
        | {"configs/phase09-freeze.json", "configs/dev-smoke-v2.json"}
    )
    seed_repo = tmp_path / "seed-repository"
    checkout = tmp_path / "clean-checkout"
    seed_repo.mkdir()
    for relative_path in checkout_paths:
        source = PROJECT_ROOT / relative_path
        destination = seed_repo / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    subprocess.run(["git", "init", "--quiet", str(seed_repo)], check=True, capture_output=True, text=True)
    for key, value in (("core.autocrlf", "true"), ("user.name", "REWIND CI test"), ("user.email", "ci@example.invalid")):
        subprocess.run(["git", "-C", str(seed_repo), "config", key, value], check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "-C", str(seed_repo), "add", "--", *checkout_paths],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(seed_repo), "commit", "--quiet", "-m", "seed locked text checkout"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "clone", "--quiet", "--no-hardlinks", str(seed_repo), str(checkout)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(checkout), "config", "core.autocrlf", "true"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(checkout), "checkout", "--force", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )

    actual_hashes = {
        relative_path: hashlib.sha256((checkout / relative_path).read_bytes()).hexdigest()
        for relative_path in tracked_paths
    }
    assert actual_hashes == {path: expected_hashes[path] for path in tracked_paths}
    assert {
        relative_path: hashlib.sha256((checkout / relative_path).read_bytes()).hexdigest()
        for relative_path in reviewed_hashes
    } == reviewed_hashes
    assert verify_reviewed_inputs(checkout)["sha256"] == reviewed_hashes
    verify_frozen_inputs(
        checkout,
        checkout / "configs" / "benchmark.toml",
        allow_missing_research_assets=True,
    )