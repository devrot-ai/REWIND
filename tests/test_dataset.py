import json
from pathlib import Path

import numpy as np

from rewind import dataset
from rewind.config import EnvironmentConfig
from rewind.control_config import load_controller_config

ROOT = Path(__file__).parents[1]


class _ActionSpace:
    low = np.full(4, -1.0, dtype=np.float32)
    high = np.full(4, 1.0, dtype=np.float32)


class _FakeEnvironment:
    action_space = _ActionSpace()
    dt = 0.04
    distance_threshold = 0.05

    def __init__(self) -> None:
        self.unwrapped = self
        self.steps = 0
        self.closed = False

    @staticmethod
    def _observation() -> dict[str, np.ndarray]:
        raw = np.zeros(25, dtype=np.float64)
        raw[0:3] = [0.0, 0.0, 0.5]
        raw[3:6] = [0.5, 0.0, 0.42]
        raw[6:9] = raw[3:6] - raw[0:3]
        achieved_goal = raw[3:6].copy()
        desired_goal = np.array([0.5, 0.0, 0.62], dtype=np.float64)
        return {"observation": raw, "achieved_goal": achieved_goal, "desired_goal": desired_goal}

    def reset(self, seed: int) -> tuple[dict[str, np.ndarray], dict[str, object]]:
        self.steps = 0
        return self._observation(), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, bool]]:
        self.steps += 1
        return self._observation(), -1.0, False, self.steps == 2, {"is_success": False}

    def close(self) -> None:
        self.closed = True


def test_collector_writes_valid_aligned_nominal_package(tmp_path: Path, monkeypatch) -> None:
    environment = _FakeEnvironment()
    monkeypatch.setattr(dataset, "make_environment", lambda config: environment)

    collected = dataset.collect_dataset(
        environment_config=EnvironmentConfig(id="FetchPickAndPlace-v4", max_episode_steps=100),
        controller_config=load_controller_config(ROOT / "configs" / "controller.toml"),
        episodes=1,
        run_id="test-run",
        output_root=tmp_path,
    )

    package = Path(collected["dataset_directory"])
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    trajectory_id = manifest["trajectory_ids"][0]
    metadata = json.loads(
        (package / "trajectories" / f"{trajectory_id}.json").read_text(encoding="utf-8")
    )
    with np.load(package / "trajectories" / f"{trajectory_id}.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}

    assert environment.closed
    assert manifest["schema_id"] == "rewind-experience-v1"
    assert manifest["development_data"] is True
    assert manifest["seed_split_provenance"]["evaluation_seed_ids_loaded"] is False
    assert manifest["included_pair_count"] == 0
    assert metadata["branch_role"] == "nominal"
    assert metadata["event"] is None
    assert metadata["seed"] == manifest["seed_split_provenance"]["seed_ids"][0]
    assert arrays["state_features"].shape == (3, 31)
    assert arrays["state_features"].dtype == np.float32
    assert arrays["requested_actions"].shape == arrays["executed_actions"].shape == (2, 4)
    assert arrays["rewards"].shape == arrays["terminated"].shape == arrays["truncated"].shape == (2,)
    assert arrays["truncated"].tolist() == [False, True]
    assert metadata["episode_step_count"] == len(metadata["step_labels"]) == 2
    assert [label["state_index"] for label in metadata["step_labels"]] == [0, 1]
    assert all(label["event_kind"] == "none" for label in metadata["step_labels"])
    assert metadata["episode_outcome"]["study_success"] is False
    assert all(label["eventual_study_failure"] is True for label in metadata["step_labels"])
    dataset.validate_dataset_package(package)