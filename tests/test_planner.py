from pathlib import Path
import gymnasium as gym
import numpy as np
import pytest

from rewind.cli import build_parser
from rewind.control_config import load_controller_config
from rewind.controller import ScriptedFetchController, Stage
from rewind.plan_demo import _WarningAlarm, load_planner_settings
from rewind.planner import PlannerError, PlannerSettings, rank_counterfactual_actions
from rewind.recovery import SkillName
from rewind.state import FetchState

ROOT = Path(__file__).parents[1]
CONTROLLER_CONFIG = load_controller_config(ROOT / "configs" / "controller.toml")
ACTION_SPACE = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)


def _state() -> FetchState:
    gripper = np.asarray([1.22, 0.65, 0.81], dtype=np.float64)
    obj = np.asarray([1.20, 0.65, 0.80], dtype=np.float64)
    return FetchState(
        gripper_position=gripper,
        object_position=obj,
        object_relative_position=obj - gripper,
        gripper_finger_positions=np.asarray([0.02, 0.02]),
        object_rotation=np.zeros(3),
        object_relative_velocity_m_s=np.zeros(3),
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


def _controller(state: FetchState | None = None) -> ScriptedFetchController:
    result = ScriptedFetchController(CONTROLLER_CONFIG, state or _state(), ACTION_SPACE, 0.05)
    result.stage = Stage.TRANSPORT
    result.has_lifted = True
    result.grasp_relative_position = (state or _state()).object_relative_position.copy()
    return result


class _FakeDynamics:
    def __init__(self, *, failure: str | None = None) -> None:
        self.model_type = "gru"
        self.history_length = 4
        self.failure = failure
        self.scaler = {"observation_mean": [0.0] * 31, "observation_scale": [10.0] * 31}
        self.inputs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.outputs: list[np.ndarray] = []

    def predict_step(
        self,
        history_observations: np.ndarray,
        history_actions: np.ndarray,
        proposed_action: np.ndarray,
    ) -> np.ndarray:
        if self.failure == "timeout":
            raise TimeoutError("synthetic inference timeout")
        self.inputs.append(
            (
                np.asarray(history_observations).copy(),
                np.asarray(history_actions).copy(),
                np.asarray(proposed_action).copy(),
            )
        )
        following = np.asarray(history_observations[-1], dtype=np.float32).copy()
        if self.failure == "nonfinite":
            following[0] = np.nan
        else:
            following[0] += 0.001 * float(proposed_action[0])
            following[6:9] = following[3:6] - following[0:3]
        self.outputs.append(following.copy())
        return following


def _rank(
    predictor: _FakeDynamics,
    *,
    names: tuple[SkillName, ...] | None = None,
    settings: PlannerSettings | None = None,
):
    state = _state()
    observations = np.stack((_features(state), _features(state)))
    actions = np.zeros((1, 4), dtype=np.float32)
    return rank_counterfactual_actions(
        initial_observations=observations,
        previous_requested_actions=actions,
        controller=_controller(state),
        action_space=ACTION_SPACE,
        predictor=predictor,
        remaining_steps=60,
        candidate_names=names,
        settings=settings or PlannerSettings(short_horizon_steps=2, selection_horizon_steps=2),
    )


def test_learned_ranking_does_not_call_simulator_and_is_order_invariant(monkeypatch: pytest.MonkeyPatch) -> None:
    import rewind.planner_evaluator as privileged_evaluator

    def forbidden(*args, **kwargs):
        raise AssertionError("learned ranking must not invoke a simulator")

    monkeypatch.setattr(privileged_evaluator, "make_environment", forbidden)
    monkeypatch.setattr(privileged_evaluator, "SimulatorAdapter", forbidden)
    available = (SkillName.CONTINUE, SkillName.STABILIZE, SkillName.LOWER_REGRASP)
    forward = _rank(_FakeDynamics(), names=available)
    reverse = _rank(_FakeDynamics(), names=tuple(reversed(available)))

    assert not forward.fallback_used
    assert forward.chosen_skill == reverse.chosen_skill
    assert forward.short_horizon_winner == reverse.short_horizon_winner
    assert {row.skill: row for row in forward.candidates} == {row.skill: row for row in reverse.candidates}


def test_recurrent_candidate_histories_are_cloned_and_feedback_is_branch_local() -> None:
    predictor = _FakeDynamics()
    state = _state()
    initial = np.stack((_features(state), _features(state)))
    previous = np.zeros((1, 4), dtype=np.float32)
    names = (SkillName.CONTINUE, SkillName.STABILIZE, SkillName.LOWER_REGRASP)
    decision = rank_counterfactual_actions(
        initial_observations=initial,
        previous_requested_actions=previous,
        controller=_controller(state),
        action_space=ACTION_SPACE,
        predictor=predictor,
        remaining_steps=60,
        candidate_names=names,
        settings=PlannerSettings(short_horizon_steps=2, selection_horizon_steps=2),
    )

    assert not decision.fallback_used
    assert len(predictor.inputs) == len(names) * 2
    for candidate_index in range(len(names)):
        first_call = candidate_index * 2
        first_observation, first_actions, _ = predictor.inputs[first_call]
        second_observation, second_actions, _ = predictor.inputs[first_call + 1]
        np.testing.assert_array_equal(first_observation, initial)
        np.testing.assert_array_equal(first_actions, previous)
        np.testing.assert_allclose(second_observation[-1], predictor.outputs[first_call], atol=0, rtol=0)
        assert second_actions.shape == (2, 4)
        np.testing.assert_array_equal(initial, np.stack((_features(state), _features(state))))


def test_ranker_rejects_a_trajectory_longer_than_the_observation_history() -> None:
    state = _state()
    future_observations = np.repeat(_features(state)[None, :], 5, axis=0)
    with pytest.raises(PlannerError, match="aligned finite public observations"):
        rank_counterfactual_actions(
            initial_observations=future_observations,
            previous_requested_actions=np.zeros((4, 4), dtype=np.float32),
            controller=_controller(state),
            action_space=ACTION_SPACE,
            predictor=_FakeDynamics(),
            remaining_steps=60,
            candidate_names=(SkillName.CONTINUE,),
            settings=PlannerSettings(short_horizon_steps=1, selection_horizon_steps=1),
        )


def test_timeout_and_nonfinite_predictions_use_stable_reactive_fallback() -> None:
    timeout_first = _rank(_FakeDynamics(failure="timeout"))
    timeout_second = _rank(_FakeDynamics(failure="timeout"))
    nonfinite = _rank(_FakeDynamics(failure="nonfinite"))

    assert timeout_first == timeout_second
    assert timeout_first.fallback_used
    assert timeout_first.chosen_skill == SkillName.CONTINUE.value
    assert "TimeoutError" in timeout_first.fallback_reason
    assert nonfinite.fallback_used
    assert "non-finite" in nonfinite.fallback_reason


def test_warning_alarm_honors_dwell_release_cooldown_and_no_alert_threshold() -> None:
    alarm = _WarningAlarm(threshold=0.7, dwell_steps=2, release_ratio=0.5, cooldown_steps=5)
    assert not alarm.update(0.8, 0)
    assert alarm.update(0.8, 1)
    assert alarm.update(0.8, 2)
    assert not alarm.update(0.2, 3)
    assert not alarm.update(0.8, 4)
    assert not alarm.update(0.8, 5)
    assert alarm.update(0.8, 6)

    no_alert = _WarningAlarm(threshold=1.0000000000000002, dwell_steps=2, release_ratio=0.5, cooldown_steps=3)
    assert not no_alert.update(1.0, 0)
    assert not no_alert.update(1.0, 1)


def test_plan_demo_parser_and_config_defaults() -> None:
    arguments = build_parser().parse_args(["plan-demo", "--split", "validation"])
    settings, evaluation = load_planner_settings(ROOT / "configs" / "planner.toml")

    assert arguments.command == "plan-demo"
    assert arguments.split == "validation"
    assert arguments.model == "mlp"
    assert settings.short_horizon_steps == 10
    assert settings.selection_horizon_steps == 30
    assert evaluation["privileged_commitment_steps"] == 30
