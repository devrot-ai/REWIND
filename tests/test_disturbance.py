from pathlib import Path

import mujoco
import numpy as np
import pytest

from rewind.config import load_config
from rewind.disturbance import DisturbanceEvent, DisturbanceExecutor, resolve_body_id
from rewind.environment import make_environment
from rewind.simulator import SimulatorAdapter, SimulatorSnapshot, compare_observations

ROOT = Path(__file__).parents[1]


def make_adapter() -> SimulatorAdapter:
    config = load_config(ROOT / "configs" / "default.toml")
    return SimulatorAdapter(make_environment(config), config)


def test_cube_force_uses_named_dynamic_body_and_clears_after_step() -> None:
    adapter = make_adapter()
    try:
        adapter.environment.reset(seed=100)
        model = adapter.simulator.model
        body_id = resolve_body_id(model, "object0")
        assert mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) == "object0"
        assert model.body_geomnum[body_id] > 0
        assert model.body_mass[body_id] == pytest.approx(2.0)
        event = DisturbanceEvent("lateral_force", 1, 1, (5.0, 0.0, 0.0))
        executor = DisturbanceExecutor(adapter.simulator, adapter.environment.action_space, [event])

        executor.step(adapter.environment, np.zeros(4, dtype=np.float32), control_step=1)

        assert executor.body_id == body_id
        assert np.array_equal(adapter.simulator.data.xfrc_applied[body_id], np.zeros(6))
    finally:
        adapter.close()


def test_cube_force_is_cleared_even_when_environment_step_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = make_adapter()
    try:
        adapter.environment.reset(seed=100)
        event = DisturbanceEvent("lateral_force", 1, 1, (5.0, 0.0, 0.0))
        executor = DisturbanceExecutor(adapter.simulator, adapter.environment.action_space, [event])

        def fail_step(action: np.ndarray) -> tuple[object, ...]:
            assert adapter.simulator.data.xfrc_applied[executor.body_id, 0] == 5.0
            raise RuntimeError("synthetic step failure")

        monkeypatch.setattr(adapter.environment, "step", fail_step)
        with pytest.raises(RuntimeError, match="synthetic step failure"):
            executor.step(adapter.environment, np.zeros(4, dtype=np.float32), control_step=1)

        assert np.array_equal(adapter.simulator.data.xfrc_applied[executor.body_id], np.zeros(6))
    finally:
        adapter.close()


def test_gripper_open_event_changes_only_executed_gripper_command() -> None:
    adapter = make_adapter()
    try:
        adapter.environment.reset(seed=100)
        event = DisturbanceEvent("gripper_open", 1, 1)
        executor = DisturbanceExecutor(adapter.simulator, adapter.environment.action_space, [event])
        requested = np.asarray([0.1, -0.2, 0.3, -1.0], dtype=np.float32)

        _, preserved_request, executed = executor.step(adapter.environment, requested, control_step=1)

        assert np.array_equal(preserved_request, requested)
        assert np.array_equal(executed[:3], requested[:3])
        assert executed[3] == 1.0
        assert not executor.active_at(2)
    finally:
        adapter.close()


def test_delayed_action_queue_round_trips_through_snapshot_replay() -> None:
    adapter = make_adapter()
    branch = None
    try:
        observation, _ = adapter.environment.reset(seed=100)
        event = DisturbanceEvent("action_delay", 3, 4, delay_steps=2)
        executor = DisturbanceExecutor(adapter.simulator, adapter.environment.action_space, [event])
        prefix: list[np.ndarray] = []
        for control_step in range(1, 5):
            action = np.asarray([control_step / 10, 0.0, 0.0, 0.0], dtype=np.float32)
            (observation, _, terminated, truncated, _), requested, executed = executor.step(
                adapter.environment, action, control_step
            )
            assert not terminated and not truncated
            prefix.append(requested)
            if control_step == 3:
                assert np.array_equal(executed, np.asarray([0.1, 0.0, 0.0, 0.0], dtype=np.float32))
            if control_step == 4:
                assert np.array_equal(executed, np.asarray([0.2, 0.0, 0.0, 0.0], dtype=np.float32))

        snapshot = adapter.capture(
            seed=100,
            last_observation=observation,
            action_prefix=prefix,
            pending_actions=executor.pending_actions,
            disturbance_schedule=[event.to_dict()],
        )
        branch, restored_observation = adapter.fork(snapshot, restore_method="action_prefix_replay")
        branch_executor = DisturbanceExecutor(
            branch.simulator,
            branch.environment.action_space,
            [event],
            pending_actions=snapshot.arrays["pending_actions"],
        )

        assert compare_observations(restored_observation, observation)[0] is None
        assert np.array_equal(branch_executor.pending_actions, executor.pending_actions)
        for control_step in range(5, 7):
            action = np.asarray([control_step / 10, 0.0, 0.0, 0.0], dtype=np.float32)
            original, _, original_executed = executor.step(adapter.environment, action, control_step)
            replayed, _, replayed_executed = branch_executor.step(branch.environment, action, control_step)
            assert np.array_equal(replayed_executed, original_executed)
            assert compare_observations(replayed[0], original[0])[0] is None
            assert np.array_equal(branch_executor.pending_actions, executor.pending_actions)
    finally:
        if branch is not None:
            branch.close()
        adapter.close()


def test_event_time_and_force_are_identical_from_two_forks() -> None:
    adapter = make_adapter()
    branches: list[SimulatorAdapter] = []
    clean_branch = None
    try:
        observation, _ = adapter.environment.reset(seed=100)
        action = np.zeros(4, dtype=np.float32)
        prefix = []
        for _ in range(3):
            observation, _, _, _, _ = adapter.environment.step(action)
            prefix.append(action.copy())
        event = DisturbanceEvent("lateral_force", 5, 2, (7.0, 0.0, 0.0))
        snapshot = adapter.capture(
            seed=100,
            last_observation=observation,
            action_prefix=prefix,
            disturbance_schedule=[event.to_dict()],
        )
        clean_snapshot = SimulatorSnapshot(
            metadata={**snapshot.metadata, "disturbance_schedule": []},
            arrays=snapshot.arrays,
        )
        for _ in range(2):
            branch, _ = adapter.fork(snapshot, restore_method="action_prefix_replay")
            branches.append(branch)
        clean_branch, _ = adapter.fork(clean_snapshot, restore_method="action_prefix_replay")
        executors = [
            DisturbanceExecutor(branch.simulator, branch.environment.action_space, [event])
            for branch in branches
        ]

        assert not executors[0].active_at(4)
        assert executors[0].active_at(5) and executors[1].active_at(5)
        clean_branch.environment.step(action)
        transitions = [
            executor.step(branch.environment, action, control_step=4)[0]
            for branch, executor in zip(branches, executors)
        ]
        event_transitions = [
            executor.step(branch.environment, action, control_step=5)[0]
            for branch, executor in zip(branches, executors)
        ]

        assert compare_observations(transitions[0][0], transitions[1][0])[0] is None
        assert compare_observations(event_transitions[0][0], event_transitions[1][0])[0] is None
        clean_transition = clean_branch.environment.step(action)
        assert compare_observations(event_transitions[0][0], clean_transition[0])[1] > 1e-8
        assert np.array_equal(
            branches[0].simulator.data.xfrc_applied[executors[0].body_id], np.zeros(6)
        )
    finally:
        if clean_branch is not None:
            clean_branch.close()
        for branch in branches:
            branch.close()
        adapter.close()


def test_no_event_executor_does_not_change_clean_transition() -> None:
    config = load_config(ROOT / "configs" / "default.toml")
    plain = make_environment(config)
    wrapped = make_environment(config)
    try:
        plain.reset(seed=42)
        wrapped.reset(seed=42)
        executor = DisturbanceExecutor(wrapped.unwrapped, wrapped.action_space)
        action = np.asarray([0.1, -0.1, 0.05, 0.0], dtype=np.float32)

        expected = plain.step(action)
        actual, requested, executed = executor.step(wrapped, action, control_step=1)

        assert np.array_equal(requested, action)
        assert np.array_equal(executed, action)
        assert compare_observations(actual[0], expected[0])[0] is None
        assert actual[1:] == expected[1:]
    finally:
        plain.close()
        wrapped.close()