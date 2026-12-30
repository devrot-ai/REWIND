from __future__ import annotations

from pathlib import Path
import threading
import time

import gymnasium as gym
import numpy as np
import pytest

from rewind.control_config import load_controller_config
from rewind.controller import ScriptedFetchController, Stage
from rewind.dynamics import DynamicsPredictor, DynamicsSettings, _make_network
from rewind.planner import PlannerError, PlannerSettings, fetch_state_from_features, rank_counterfactual_actions
from rewind.recovery import SkillName
from rewind.state import FetchState
from rewind.study.planner_latency import (
    BatchedCounterfactualRanker,
    DeadlineAwareActionDispatch,
    PlannerLatencyError,
    _validated_predicted_state,
    _validate_root_split_document,
)


ROOT = Path(__file__).parents[1]
CONFIG = load_controller_config(ROOT / "configs" / "controller.toml")
ACTION_SPACE = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)


def _state(delta: float = 0.0) -> FetchState:
    gripper = np.asarray([1.22 + delta, 0.65, 0.70], dtype=np.float64)
    obj = np.asarray([1.20, 0.65, 0.80], dtype=np.float64)
    return FetchState(
        gripper_position=gripper,
        object_position=obj,
        object_relative_position=obj - gripper,
        gripper_finger_positions=np.asarray([0.02, 0.02]),
        object_rotation=np.zeros(3),
        object_relative_velocity_m_s=np.asarray([0.0, 0.0, 0.2]),
        object_angular_velocity_rad_s=np.zeros(3),
        gripper_velocity_m_s=np.zeros(3),
        gripper_finger_velocity_m_s=np.zeros(2),
        achieved_goal=obj.copy(),
        desired_goal=np.asarray([1.35, 0.80, 0.85]),
    )


def _features(state: FetchState) -> np.ndarray:
    return np.concatenate(
        (
            state.gripper_position,
            state.object_position,
            state.object_relative_position,
            state.gripper_finger_positions,
            state.object_rotation,
            state.object_relative_velocity_m_s,
            state.object_angular_velocity_rad_s,
            state.gripper_velocity_m_s,
            state.gripper_finger_velocity_m_s,
            state.achieved_goal,
            state.desired_goal,
        )
    ).astype(np.float32)


def _controller(state: FetchState) -> ScriptedFetchController:
    controller = ScriptedFetchController(CONFIG, state, ACTION_SPACE, 0.05)
    controller.stage = Stage.TRANSPORT
    controller.has_lifted = True
    controller.grasp_relative_position = state.object_relative_position.copy()
    return controller


def _predictor(model_type: str) -> DynamicsPredictor:
    torch = pytest.importorskip("torch")
    torch.manual_seed(20261227)
    settings = DynamicsSettings()
    network = _make_network(model_type, settings)
    scaler = {
        "observation_mean": [0.0] * 31,
        "observation_scale": [1.0] * 31,
        "normalized_delta_mean": [0.0] * 22,
        "normalized_delta_scale": [1e-5] * 22,
    }
    return DynamicsPredictor(model_type, scaler=scaler, network=network, history_length=8)


def _history() -> tuple[np.ndarray, np.ndarray]:
    states = np.stack([_features(_state(0.002 * index)) for index in range(4)])
    actions = np.asarray([[0.1, 0.0, -0.1, -1.0], [0.0, 0.1, 0.0, -1.0], [-0.1, 0.0, 0.1, -1.0]], dtype=np.float32)
    return states, actions


def test_validated_predicted_state_preserves_validation_and_returns_reusable_state() -> None:
    features = _features(_state())
    actual = _validated_predicted_state(features)
    expected = fetch_state_from_features(features)

    np.testing.assert_array_equal(actual.gripper_position, expected.gripper_position)
    np.testing.assert_array_equal(actual.object_position, expected.object_position)
    np.testing.assert_array_equal(actual.object_relative_position, expected.object_relative_position)
    np.testing.assert_array_equal(actual.desired_goal, expected.desired_goal)

    malformed = features.copy()
    malformed[6] += 0.1
    with pytest.raises(PlannerError, match="relative position"):
        _validated_predicted_state(malformed)

    out_of_bounds = features.copy()
    out_of_bounds[0] = 5.1
    with pytest.raises(PlannerError, match="physical-state bounds"):
        _validated_predicted_state(out_of_bounds)


@pytest.mark.parametrize("model_type", ["mlp", "gru"])
@pytest.mark.parametrize("selection_horizon", [8, 12])
def test_batched_ranker_matches_reference_scores_and_selection(model_type: str, selection_horizon: int) -> None:
    predictor = _predictor(model_type)
    ranker = BatchedCounterfactualRanker(predictor)
    observations, actions = _history()
    state = _state(0.006)
    controller = _controller(state)
    candidates = (SkillName.RETRY_FROM_ABOVE, SkillName.STABILIZE, SkillName.CONTINUE)
    settings = PlannerSettings(short_horizon_steps=4, selection_horizon_steps=selection_horizon)

    reference = rank_counterfactual_actions(
        initial_observations=observations,
        previous_requested_actions=actions,
        controller=controller,
        action_space=ACTION_SPACE,
        predictor=predictor,
        remaining_steps=60,
        candidate_names=candidates,
        settings=settings,
    )
    optimized = ranker.rank(
        initial_observations=observations,
        previous_requested_actions=actions,
        controller=controller,
        action_space=ACTION_SPACE,
        remaining_steps=60,
        candidate_names=candidates,
        settings=settings,
    )

    assert not reference.fallback_used
    assert not optimized.fallback_used
    assert optimized.chosen_skill == reference.chosen_skill
    assert optimized.short_horizon_winner == reference.short_horizon_winner
    assert [score.skill for score in optimized.candidates] == [score.skill for score in reference.candidates]
    expected = {score.skill: score for score in reference.candidates}
    for actual in optimized.candidates:
        target = expected[actual.skill]
        assert actual.short_horizon_cost == pytest.approx(target.short_horizon_cost, abs=1e-5)
        assert actual.selection_horizon_cost == pytest.approx(target.selection_horizon_cost, abs=1e-5)
        assert actual.short_horizon_terms == pytest.approx(target.short_horizon_terms, abs=1e-5)
        assert actual.selection_horizon_terms == pytest.approx(target.selection_horizon_terms, abs=1e-5)
        assert actual.timeout_observed is target.timeout_observed


def test_batched_gru_candidate_order_does_not_share_history_or_change_ties() -> None:
    predictor = _predictor("gru")
    ranker = BatchedCounterfactualRanker(predictor)
    observations, actions = _history()
    controller = _controller(_state(0.006))
    candidates = (SkillName.RETRY_FROM_ABOVE, SkillName.STABILIZE, SkillName.CONTINUE)
    settings = PlannerSettings(short_horizon_steps=4, selection_horizon_steps=8)
    first = ranker.rank(
        initial_observations=observations,
        previous_requested_actions=actions,
        controller=controller,
        action_space=ACTION_SPACE,
        remaining_steps=60,
        candidate_names=candidates,
        settings=settings,
    )
    reversed_order = ranker.rank(
        initial_observations=observations,
        previous_requested_actions=actions,
        controller=controller,
        action_space=ACTION_SPACE,
        remaining_steps=60,
        candidate_names=tuple(reversed(candidates)),
        settings=settings,
    )
    assert first.chosen_skill == reversed_order.chosen_skill
    assert {row.skill: row.selection_horizon_cost for row in first.candidates} == pytest.approx(
        {row.skill: row.selection_horizon_cost for row in reversed_order.candidates}, abs=1e-6
    )


def test_batched_ranker_uses_stable_fallback_on_inference_error() -> None:
    predictor = _predictor("mlp")

    class BrokenNetwork:
        def eval(self) -> None:
            return None

        def __call__(self, _inputs: object) -> object:
            raise RuntimeError("inference failed")

    predictor.network = BrokenNetwork()
    ranker = BatchedCounterfactualRanker(predictor)
    observations, actions = _history()
    result = ranker.rank(
        initial_observations=observations,
        previous_requested_actions=actions,
        controller=_controller(_state(0.006)),
        action_space=ACTION_SPACE,
        remaining_steps=20,
        settings=PlannerSettings(short_horizon_steps=4, selection_horizon_steps=8),
    )
    assert result.fallback_used
    assert result.chosen_skill == SkillName.CONTINUE.value
    assert result.candidates == ()


def test_deadline_dispatch_returns_bounded_reactive_action_when_worker_is_late() -> None:
    dispatcher = DeadlineAwareActionDispatch([-1.0] * 4, [1.0] * 4, max_wait_ms=1.0)
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def delayed() -> np.ndarray:
        started.set()
        release.wait(1.0)
        finished.set()
        return np.ones(4, dtype=np.float32)

    tag = dispatcher.tag("episode-a", 8, 11, 2)
    result = dispatcher.dispatch(tag=tag, reactive_fallback=[2.0, -2.0, 0.2, 0.0], infer=delayed)
    assert started.wait(1.0)
    assert not result.model_result_used
    assert result.reason == "deadline_fallback"
    np.testing.assert_allclose(result.action, [1.0, -1.0, 0.2, 0.0], atol=1e-7)
    dispatcher.invalidate()
    release.set()
    assert finished.wait(1.0)
    time.sleep(0.01)
    assert dispatcher.poll(tag) is None


def test_deadline_dispatch_discards_expired_result_and_returns_its_fallback() -> None:
    dispatcher = DeadlineAwareActionDispatch([-1.0] * 4, [1.0] * 4, max_wait_ms=1.0)
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def delayed() -> np.ndarray:
        started.set()
        release.wait(1.0)
        finished.set()
        return np.ones(4, dtype=np.float32)

    fallback = np.asarray([0.0, 0.1, 0.0, -1.0], dtype=np.float32)
    tag = dispatcher.tag("episode-expiry", 4, 9, 3)
    immediate = dispatcher.dispatch(tag=tag, reactive_fallback=fallback, infer=delayed)
    assert started.wait(1.0)
    assert not immediate.model_result_used
    release.set()
    assert finished.wait(1.0)
    time.sleep(0.01)
    expired = dispatcher.poll(tag)
    assert expired is not None
    assert not expired.model_result_used
    assert expired.reason == "expired_result_discarded"
    np.testing.assert_array_equal(expired.action, fallback)


def test_deadline_dispatch_drops_busy_request_for_new_observation_version() -> None:
    dispatcher = DeadlineAwareActionDispatch([-1.0] * 4, [1.0] * 4, max_wait_ms=1.0)
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def delayed() -> np.ndarray:
        started.set()
        release.wait(1.0)
        finished.set()
        return np.ones(4, dtype=np.float32)

    old_tag = dispatcher.tag("episode-version", 5, 10, 2)
    dispatcher.dispatch(tag=old_tag, reactive_fallback=[0.0, 0.0, 0.0, -1.0], infer=delayed)
    assert started.wait(1.0)
    new_tag = dispatcher.tag("episode-version", 6, 11, 2)
    new_result = dispatcher.dispatch(
        tag=new_tag,
        reactive_fallback=[0.1, 0.0, 0.0, -1.0],
        infer=lambda: np.ones(4, dtype=np.float32),
    )
    assert not new_result.model_result_used
    assert new_result.reason == "worker_busy_request_dropped"
    release.set()
    assert finished.wait(1.0)
    time.sleep(0.01)
    assert dispatcher.poll(old_tag) is None
    assert dispatcher.poll(new_tag) is None


def test_deadline_dispatch_rejects_old_generation_and_failed_inference() -> None:
    dispatcher = DeadlineAwareActionDispatch([-1.0] * 4, [1.0] * 4, max_wait_ms=10.0)
    stale = dispatcher.tag("episode-a", 0, 1, 0)
    dispatcher.invalidate()
    stale_result = dispatcher.dispatch(tag=stale, reactive_fallback=[0.1, 0.0, 0.0, -1.0], infer=lambda: np.ones(4))
    assert not stale_result.model_result_used
    assert stale_result.reason == "stale_request_generation"

    current = dispatcher.tag("episode-b", 0, 2, 0)

    def fail() -> np.ndarray:
        raise RuntimeError("worker failure")

    result = dispatcher.dispatch(tag=current, reactive_fallback=[0.0, 0.0, 0.0, -1.0], infer=fail)
    assert not result.model_result_used
    assert result.reason == "inference_failed_or_invalid"
    np.testing.assert_allclose(result.action, [0.0, 0.0, 0.0, -1.0], atol=1e-7)


def test_root_split_validator_rejects_tampering_and_overlap() -> None:
    from rewind.study.planner_diagnosis import _canonical_sha256

    unsigned = {
        "schema_id": "rewind-finish02-root-split-v1",
        "assignments": [
            {"root_scene_id": "diag-1", "group": "diagnosis"},
            {"root_scene_id": "valid-1", "group": "validation"},
            {"root_scene_id": "sealed-1", "group": "sealed_unopened"},
        ],
        "groups": {
            "diagnosis": ["diag-1"],
            "validation": ["valid-1"],
            "sealed_unopened": ["sealed-1"],
        },
    }
    split = {**unsigned, "checksum_sha256": _canonical_sha256(unsigned)}
    manifest = {"root_split_checksum_sha256": split["checksum_sha256"]}
    groups, sealed = _validate_root_split_document(split, manifest)
    assert groups == {"diag-1": "diagnosis", "valid-1": "validation", "sealed-1": "sealed_unopened"}
    assert sealed == {"sealed-1"}

    tampered = {**split, "groups": {**split["groups"], "validation": ["diag-1"]}}
    with pytest.raises(PlannerLatencyError, match="checksum"):
        _validate_root_split_document(tampered, manifest)

    overlap_unsigned = {
        **unsigned,
        "groups": {**unsigned["groups"], "validation": ["diag-1", "valid-1"]},
    }
    overlap = {**overlap_unsigned, "checksum_sha256": _canonical_sha256(overlap_unsigned)}
    with pytest.raises(PlannerLatencyError, match="group"):
        _validate_root_split_document(overlap, {"root_split_checksum_sha256": overlap["checksum_sha256"]})


def test_deadline_dispatch_accepts_on_time_result_after_clipping() -> None:
    dispatcher = DeadlineAwareActionDispatch([-1.0] * 4, [1.0] * 4, max_wait_ms=20.0)
    tag = dispatcher.tag("episode-fast", 1, 1, 1)
    result = dispatcher.dispatch(
        tag=tag,
        reactive_fallback=[0.0, 0.0, 0.0, -1.0],
        infer=lambda: np.asarray([2.0, -2.0, 0.3, 0.0], dtype=np.float32),
    )
    assert result.model_result_used
    assert result.reason == "model_result_before_deadline"
    np.testing.assert_allclose(result.action, [1.0, -1.0, 0.3, 0.0], atol=1e-7)