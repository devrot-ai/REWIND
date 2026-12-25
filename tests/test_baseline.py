from pathlib import Path

from rewind.baseline import run_baseline
from rewind.config import load_config
from rewind.control_config import load_controller_config

ROOT = Path(__file__).parents[1]


def test_baseline_repeat_is_deterministic(tmp_path: Path) -> None:
    environment_config = load_config(ROOT / "configs" / "default.toml")
    controller_config = load_controller_config(ROOT / "configs" / "controller.toml")
    first_directory = tmp_path / "first"
    second_directory = tmp_path / "second"
    first_directory.mkdir()
    second_directory.mkdir()

    first = run_baseline(environment_config, controller_config, episodes=1, seed=100, run_directory=first_directory)
    second = run_baseline(environment_config, controller_config, episodes=1, seed=100, run_directory=second_directory)

    assert first.summary["development_seed_ids"] == second.summary["development_seed_ids"]
    assert first.summary["evaluation_seed_ids_not_run"] == second.summary["evaluation_seed_ids_not_run"]
    assert first.episode_rows == second.episode_rows
    assert first.trace_rows == second.trace_rows
    assert (first_directory / "baseline-episodes.csv").read_bytes() == (
        second_directory / "baseline-episodes.csv"
    ).read_bytes()
    assert (first_directory / "baseline-trace.csv").read_bytes() == (
        second_directory / "baseline-trace.csv"
    ).read_bytes()