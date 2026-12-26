import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from rewind.benchmark import (
    BenchmarkError,
    _RiskAlarm,
    _consume_frozen_test_lock,
    _history,
    _load_scenarios,
    _risk_prefix,
    _root_bootstrap,
    _summarize,
    _write_csv,
    recompute_benchmark_summary,
    verify_frozen_inputs,
)


def _row(root: str, condition: str, policy: str, success: bool) -> dict[str, object]:
    return {
        "root_scene_id": root,
        "scenario_id": f"{root}:{condition}",
        "condition": condition,
        "policy": policy,
        "study_success": success,
        "status": "completed",
        "technical_failure": False,
        "censored": False,
        "intervention_count": 0,
        "prediction_failures": 0,
        "risk_model_inference_ms": [],
        "planner_latency_ms": [],
    }


def test_history_uses_current_and_past_only_with_aligned_requested_commands() -> None:
    observations = [np.full(31, index, dtype=np.float32) for index in range(3)]
    actions = [np.full(4, index, dtype=np.float32) for index in range(2)]

    states, past_actions = _history(observations, actions, 2)

    assert states[:, 0].tolist() == [1.0, 2.0]
    assert past_actions[:, 0].tolist() == [1.0]


def test_risk_prefix_keeps_global_index_alignment_beyond_model_history() -> None:
    observations = [np.full(31, index, dtype=np.float32) for index in range(12)]
    actions = [np.full(4, index, dtype=np.float32) for index in range(11)]

    states, past_actions = _risk_prefix(observations, actions)

    assert states.shape == (12, 31)
    assert past_actions.shape == (11, 4)
    assert len(past_actions) == len(states) - 1
    with pytest.raises(BenchmarkError, match="prior commands"):
        _risk_prefix(observations, actions[:-1])


def test_risk_alarm_dwell_release_and_cooldown_are_stable() -> None:
    alarm = _RiskAlarm(0.8, 2, 0.5, 3)

    assert alarm.update(0.9, 0) is False
    assert alarm.update(0.9, 1) is True
    assert alarm.update(0.3, 2) is False
    assert alarm.update(0.9, 3) is False
    assert alarm.update(0.9, 4) is True
    with pytest.raises(BenchmarkError):
        alarm.update(float("nan"), 5)


def test_root_bootstrap_keeps_sibling_pairs_together_and_is_reproducible() -> None:
    pairs = [("root-a", 1.0), ("root-a", 1.0), ("root-b", -1.0)]

    first = _root_bootstrap(pairs, seed=17, replicates=1000)
    second = _root_bootstrap(pairs, seed=17, replicates=1000)

    assert first == second
    assert first["root_count"] == 2
    assert first["paired_unit_count"] == 3
    assert first["estimate_percentage_points"] == 0.0


def test_summary_recomputes_primary_and_null_denominators() -> None:
    rows = []
    for policy, success in (("A", False), ("B", False), ("D", True)):
        rows.append(_row("root-a", "familiar_disturbed", policy, success))
    for policy, success in (("A", True), ("B", True), ("D", False)):
        rows.append(_row("root-b", "heldout_disturbance", policy, success))
    for policy, success in (("A", True), ("B", True), ("D", True)):
        rows.append(_row("root-c", "clean", policy, success))
    rows.append(_row("root-d", "familiar_disturbed", "A", True))
    rows.append(_row("root-d", "familiar_disturbed", "B", True))
    technical_d = _row("root-d", "familiar_disturbed", "D", False)
    technical_d.update({"status": "technical_failure", "technical_failure": True, "study_success": None})
    rows.append(technical_d)
    protocol = {"protocol": {"bootstrap_seed": 9, "bootstrap_replicates": 100}}

    report = _summarize(rows, protocol)

    assert report["primary_disturbed_D_minus_B"]["estimate_percentage_points"] == pytest.approx(-100 / 3)
    assert report["primary_disturbed_D_minus_B"]["root_count"] == 3
    assert report["by_condition_and_policy"]["familiar_disturbed"]["D"]["success_rate_all_assigned"] == {
        "numerator": 1,
        "denominator": 2,
        "rate": 0.5,
    }
    assert report["by_condition_and_policy"]["familiar_disturbed"]["D"]["technical_failures"] == 1
    assert report["rescue_rate_where_A_failed"]["D"] == {"numerator": 1, "denominator": 1, "rate": 1.0}
    assert report["harm_rate_where_A_succeeded"]["D"] == {"numerator": 1, "denominator": 1, "rate": 1.0}
    assert report["rescue_rate_where_A_failed"]["B"]["rate"] == 0.0


def test_frozen_input_verification_rejects_mutated_config(tmp_path: Path) -> None:
    config_directory = tmp_path / "configs"
    config_directory.mkdir()
    protocol = config_directory / "benchmark.toml"
    protocol.write_text('[protocol]\nid="rewind-phase09-controlled-benchmark-v1"\n', encoding="utf-8")
    checksum = hashlib.sha256(protocol.read_bytes()).hexdigest()
    lock = {
        "protocol_id": "rewind-phase09-controlled-benchmark-v1",
        "sha256": {"configs/benchmark.toml": checksum},
    }
    (config_directory / "phase09-freeze.json").write_text(json.dumps(lock), encoding="utf-8")

    assert verify_frozen_inputs(tmp_path, protocol)["sha256"]["configs/benchmark.toml"] == checksum
    protocol.write_text(protocol.read_text(encoding="utf-8") + "# altered\n", encoding="utf-8")
    with pytest.raises(BenchmarkError, match="checksum mismatch"):
        verify_frozen_inputs(tmp_path, protocol)


def test_frozen_test_lock_is_single_use(tmp_path: Path) -> None:
    lock_info = {"protocol_id": "rewind-phase09-controlled-benchmark-v1", "lock_manifest_sha256": "a" * 64}

    record = _consume_frozen_test_lock(tmp_path, tmp_path / "artifacts" / "runs" / "run-1", lock_info)

    assert record["test_cohort_opened"] is True
    assert (tmp_path / "artifacts" / "phase09-frozen-test-consumed.json").is_file()
    with pytest.raises(BenchmarkError, match="already opened"):
        _consume_frozen_test_lock(tmp_path, tmp_path / "artifacts" / "runs" / "run-2", lock_info)


def test_frozen_scenario_assignment_is_paired_without_running_scenes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    protocol = project_root / "configs" / "benchmark.toml"
    import tomllib

    document = tomllib.loads(protocol.read_text(encoding="utf-8"))
    evaluation_seed_path = tmp_path / "configs" / "evaluation_seeds.json"
    evaluation_seed_path.parent.mkdir(parents=True)
    evaluation_seed_path.write_bytes((project_root / "configs" / "evaluation_seeds.json").read_bytes())
    document["sampling"]["familiar_test_seed_file"] = "configs/evaluation_seeds.json"
    document["models"]["dataset"] = "fixture-dataset"
    document["models"]["split_checksum_sha256"] = "fixture-split-checksum"
    roots = [
        {"root_scene_id": f"heldout-root-{index:02d}", "seed": 5000000 + index, "split": "test"}
        for index in range(20)
    ]
    dataset_path = tmp_path / "fixture-dataset"
    dataset_path.mkdir()
    (dataset_path / "splits.json").write_text(
        json.dumps({"checksum_sha256": "fixture-split-checksum", "heldout_disturbance_roots": roots}),
        encoding="utf-8",
    )
    monkeypatch.setattr("rewind.benchmark.verify_split_manifest", lambda manifest: True)
    scenarios = _load_scenarios(tmp_path, document, "frozen-test")

    assert len(scenarios) == 80
    assert sum(item.condition == "clean" for item in scenarios) == 20
    assert sum(item.condition == "familiar_disturbed" for item in scenarios) == 20
    assert sum(item.condition == "heldout_clean" for item in scenarios) == 20
    assert sum(item.condition == "heldout_disturbance" for item in scenarios) == 20
    heldout_roots = {item.root_scene_id for item in scenarios if item.condition == "heldout_disturbance"}
    assert len(heldout_roots) == 20
    assert all(
        {item.condition for item in scenarios if item.root_scene_id == root_id}
        == {"heldout_clean", "heldout_disturbance"}
        for root_id in heldout_roots
    )


def test_report_generator_recomputes_headlines_from_raw_episode_csv(tmp_path: Path) -> None:
    rows = [
        _row("root-a", "familiar_disturbed", "A", False),
        _row("root-a", "familiar_disturbed", "B", False),
        _row("root-a", "familiar_disturbed", "D", True),
    ]
    episode_csv = tmp_path / "benchmark-episodes.csv"
    _write_csv(episode_csv, rows)
    protocol = Path(__file__).resolve().parents[1] / "configs" / "benchmark.toml"

    recomputed = recompute_benchmark_summary(episode_csv, protocol)

    assert recomputed["assigned_rows"] == 3
    assert recomputed["unique_root_scenes"] == 1
    assert recomputed["raw_episode_csv_sha256"]
    assert recomputed["analysis"]["primary_disturbed_D_minus_B"]["estimate_percentage_points"] == 100.0


def test_demo_video_duration_is_guarded_before_any_rendering(tmp_path: Path) -> None:
    from rewind.demo_video import export_development_demo

    with pytest.raises(ValueError, match="30 to 60 seconds"):
        export_development_demo(
            config=None,
            controller_config=None,
            seed_file=tmp_path / "not-read.json",
            output_path=tmp_path / "unused.gif",
            seconds=29,
        )