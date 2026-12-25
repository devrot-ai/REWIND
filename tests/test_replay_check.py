from pathlib import Path

from rewind.config import load_config
from rewind.control_config import load_controller_config
from rewind.replay_check import run_replay_check

ROOT = Path(__file__).parents[1]


def test_replay_check_replays_contact_and_branches_in_both_orders(tmp_path: Path) -> None:
    result = run_replay_check(
        environment_config=load_config(ROOT / "configs" / "default.toml"),
        controller_config=load_controller_config(ROOT / "configs" / "controller.toml"),
        episodes=1,
        seed=100,
        run_directory=tmp_path,
    )

    assert result.summary["gate_passed"] is True
    assert result.summary["branch_start_was_measured_grasp"] is True
    assert result.summary["replay_comparisons_passed"] == result.summary["replay_comparisons"]
    assert any(row["restore_method"] == "action_prefix_replay" for row in result.replay_rows)
    assert any(row["exact_state_passed"] is False for row in result.replay_rows)
    assert result.summary["branch_histories_match_across_orders"] is True
    assert result.summary["branch_maximum_observation_difference"] > 1e-6
    assert {row["execution_order"] for row in result.branch_rows} == {"A_then_B", "B_then_A"}
    assert all(path.is_file() for path in result.artifact_paths)