from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np

from rewind.controller import ScriptedFetchController, Stage
from rewind.dynamics import DynamicsPredictor
from rewind.recovery import RecoverySkill, SkillName
from rewind.state import FetchState


class PlannerError(ValueError):
    """Raised when counterfactual planning inputs violate the public-state contract."""


@dataclass(frozen=True)
class PlannerSettings:
    short_horizon_steps: int = 10
    selection_horizon_steps: int = 30
    replan_interval_steps: int = 10
    skill_commitment_steps: int = 30
    maximum_interventions: int = 2
    cooldown_steps: int = 10
    maximum_input_z: float = 12.0
    support_weight: float = 8.0
    goal_weight: float = 1.0
    effort_weight: float = 0.15
    switching_weight: float = 0.25
    uncertainty_weight: float = 0.5

    def __post_init__(self) -> None:
        if self.short_horizon_steps <= 0 or self.selection_horizon_steps < self.short_horizon_steps:
            raise ValueError("Planner horizons must be positive and the selection horizon cannot be shorter.")
        if self.replan_interval_steps <= 0 or self.skill_commitment_steps <= 0:
            raise ValueError("Replan interval and skill commitment must be positive.")
        if self.maximum_interventions < 0 or self.cooldown_steps < 0:
            raise ValueError("Intervention count and cooldown cannot be negative.")
        if not math.isfinite(self.maximum_input_z) or self.maximum_input_z <= 0:
            raise ValueError("maximum_input_z must be finite and positive.")
        for weight in (
            self.support_weight,
            self.goal_weight,
            self.effort_weight,
            self.switching_weight,
            self.uncertainty_weight,
        ):
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("Planner cost weights must be finite and non-negative.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CandidateScore:
    skill: str
    eligible: bool
    short_horizon_cost: float
    selection_horizon_cost: float
    short_horizon_terms: dict[str, float]
    selection_horizon_terms: dict[str, float]
    timeout_observed: bool


@dataclass(frozen=True)
class PlannerDecision:
    chosen_skill: str
    fallback_used: bool
    fallback_reason: str | None
    ranking_horizon_steps: int
    short_horizon_winner: str
    candidates: tuple[CandidateScore, ...]


def fetch_state_from_features(features: np.ndarray) -> FetchState:
    values = np.asarray(features, dtype=np.float64)
    if values.shape != (31,) or not np.isfinite(values).all():
        raise PlannerError("Predicted public Fetch state must be a finite 31-feature vector.")
    if not np.allclose(values[6:9], values[3:6] - values[0:3], atol=2e-5, rtol=0.0):
        raise PlannerError("Predicted relative position is inconsistent with predicted cube and gripper positions.")
    if not np.allclose(values[25:28], values[3:6], atol=2e-5, rtol=0.0):
        raise PlannerError("Predicted achieved_goal is inconsistent with predicted cube position.")
    return FetchState(
        gripper_position=values[0:3].copy(),
        object_position=values[3:6].copy(),
        object_relative_position=values[6:9].copy(),
        gripper_finger_positions=values[9:11].copy(),
        object_rotation=values[11:14].copy(),
        object_relative_velocity_m_s=values[14:17].copy(),
        object_angular_velocity_rad_s=values[17:20].copy(),
        gripper_velocity_m_s=values[20:23].copy(),
        gripper_finger_velocity_m_s=values[23:25].copy(),
        achieved_goal=values[25:28].copy(),
        desired_goal=values[28:31].copy(),
    )


def eligible_skills(
    state: FetchState,
    controller: ScriptedFetchController,
    remaining_steps: int,
    *,
    interventions_allowed: bool,
) -> tuple[SkillName, ...]:
    names = [SkillName.CONTINUE]
    if interventions_allowed:
        names.extend(
            name
            for name in (
                SkillName.STABILIZE,
                SkillName.LOWER_REGRASP,
                SkillName.RETRY_FROM_ABOVE,
            )
            if RecoverySkill.eligible(name, state, controller, remaining_steps)
        )
    return tuple(names)


def _novelty(observation: np.ndarray, predictor: DynamicsPredictor) -> tuple[float, float]:
    mean = np.asarray(predictor.scaler.get("observation_mean"), dtype=np.float64)
    scale = np.asarray(predictor.scaler.get("observation_scale"), dtype=np.float64)
    if mean.shape != (31,) or scale.shape != (31,) or not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise PlannerError("Learned dynamics checkpoint has no valid training-only observation scaler.")
    if np.any(scale <= 0):
        raise PlannerError("Learned dynamics scaler contains a non-positive feature scale.")
    z_values = np.abs((np.asarray(observation, dtype=np.float64) - mean) / scale)
    return float(np.sqrt(np.mean(np.square(z_values)))), float(np.max(z_values))


def _validate_predicted_observation(observation: np.ndarray) -> None:
    values = np.asarray(observation, dtype=np.float64)
    if values.shape != (31,) or not np.isfinite(values).all():
        raise PlannerError("Dynamics prediction is non-finite or has an invalid shape.")
    if np.any(np.abs(values[0:14]) > 5.0) or np.any(np.abs(values[14:25]) > 20.0):
        raise PlannerError("Dynamics prediction exceeds the planner's broad physical-state bounds.")
    fetch_state_from_features(values)


def _controller_copy(controller: ScriptedFetchController) -> ScriptedFetchController:
    return deepcopy(controller)


def _new_candidate_skill(
    name: SkillName,
    controller: ScriptedFetchController,
    state: FetchState,
    action_space: Any,
    active_skill: RecoverySkill | None,
) -> RecoverySkill | None:
    if name is SkillName.CONTINUE:
        return None
    if active_skill is not None and not active_skill.done and active_skill.name is name:
        cloned = deepcopy(active_skill)
        cloned.controller = controller
        return cloned
    return RecoverySkill(
        name,
        controller,
        action_space,
        state.object_relative_position,
        state,
    )


def _support_loss_cost(
    state: FetchState,
    controller: ScriptedFetchController,
    skill: RecoverySkill | None,
) -> float:
    if not controller.has_lifted or controller.stage not in (Stage.TRANSPORT, Stage.HOLD):
        return 0.0
    if skill is not None and skill.name in (SkillName.LOWER_REGRASP, SkillName.RETRY_FROM_ABOVE) and not skill.done:
        return 0.0
    reference = controller.grasp_relative_position
    if reference is None:
        return 0.0
    config = controller.config
    drop_m = max(
        0.0,
        float(controller.initial_object_position[2] + config.minimum_lift_m - state.object_position[2]),
    )
    separation_m = max(
        0.0,
        float(np.linalg.norm(state.object_relative_position - reference) - config.maximum_grasp_relative_drift_m),
    )
    # Phase 04 onset requires both a sustained vertical drop and physical separation.
    if drop_m == 0.0 or separation_m == 0.0:
        return 0.0
    return min(drop_m / config.minimum_lift_m, separation_m / config.maximum_grasp_relative_drift_m)


def _cost_terms(
    skill_name: SkillName,
    previous_skill: SkillName,
    support_values: Sequence[float],
    goal_values: Sequence[float],
    effort_values: Sequence[float],
    uncertainty_values: Sequence[float],
    settings: PlannerSettings,
) -> dict[str, float]:
    support = float(np.mean(support_values)) if support_values else 0.0
    goal = float(np.mean(goal_values) + goal_values[-1]) if goal_values else 0.0
    effort = float(np.mean(effort_values)) if effort_values else 0.0
    switching = float(skill_name is not previous_skill)
    uncertainty = float(np.mean(uncertainty_values)) if uncertainty_values else 0.0
    return {
        "support_loss_cost": settings.support_weight * support,
        "goal_distance_cost": settings.goal_weight * goal,
        "control_effort_cost": settings.effort_weight * effort,
        "switching_cost": settings.switching_weight * switching,
        "uncertainty_cost": settings.uncertainty_weight * uncertainty,
    }


def _score_candidate(
    *,
    name: SkillName,
    initial_observations: np.ndarray,
    previous_requested_actions: np.ndarray,
    controller: ScriptedFetchController,
    action_space: Any,
    predictor: DynamicsPredictor,
    remaining_steps: int,
    previous_skill: SkillName,
    active_skill: RecoverySkill | None,
    settings: PlannerSettings,
) -> CandidateScore:
    model_controller = _controller_copy(controller)
    model_state = fetch_state_from_features(initial_observations[-1])
    model_skill = _new_candidate_skill(name, model_controller, model_state, action_space, active_skill)
    history_observations = [row.copy() for row in initial_observations[-predictor.history_length :]]
    history_actions = [row.copy() for row in previous_requested_actions[-max(0, len(history_observations) - 1) :]]
    support_values: list[float] = []
    goal_values: list[float] = []
    effort_values: list[float] = []
    uncertainty_values: list[float] = []
    short_terms: dict[str, float] | None = None
    short_winner_horizon = min(settings.short_horizon_steps, remaining_steps)
    total_horizon = min(settings.selection_horizon_steps, remaining_steps)
    timeout_observed = False
    bounds = SimpleNamespace(low=model_controller.action_low.copy(), high=model_controller.action_high.copy())
    for offset in range(total_horizon):
        if model_skill is None or model_skill.done:
            action = model_controller.act(model_state)
        else:
            action = model_skill.act(model_state, remaining_steps - offset)
        command = np.asarray(action, dtype=np.float32)
        if command.shape != (4,) or not np.isfinite(command).all():
            raise PlannerError("Candidate controller emitted a non-finite or malformed action.")
        if np.any(command < bounds.low - 1e-6) or np.any(command > bounds.high + 1e-6):
            raise PlannerError("Candidate controller emitted an action outside the environment bounds.")
        next_observation = predictor.predict_step(
            np.asarray(history_observations, dtype=np.float32),
            np.asarray(history_actions, dtype=np.float32).reshape((-1, 4)),
            command,
        )
        _validate_predicted_observation(next_observation)
        novelty_rms, novelty_max = _novelty(next_observation, predictor)
        if novelty_max > settings.maximum_input_z:
            raise PlannerError(
                f"Predicted observation is outside the training support (max |z|={novelty_max:.3f})."
            )
        next_state = fetch_state_from_features(next_observation)
        support_values.append(_support_loss_cost(next_state, model_controller, model_skill))
        goal_distance = float(np.linalg.norm(next_state.object_position - next_state.desired_goal))
        goal_values.append(goal_distance / max(model_controller.goal_threshold_m, 1e-6))
        action_scale = np.maximum(np.maximum(np.abs(bounds.low), np.abs(bounds.high)), 1e-6)
        effort_values.append(float(np.mean(np.square(command / action_scale))))
        uncertainty_values.append(max(0.0, (novelty_rms - 2.0) / 2.0))

        model_controller.observe(next_state)
        if model_skill is not None:
            model_skill.observe(next_state)
            timeout_observed = timeout_observed or (
                model_skill.done and bool(model_skill.outcome) and "timeout" in model_skill.outcome
            )
        timeout_observed = timeout_observed or model_controller.stage is Stage.FAILED
        history_observations.append(np.asarray(next_observation, dtype=np.float32).copy())
        history_actions.append(command.copy())
        if len(history_observations) > predictor.history_length:
            history_observations.pop(0)
            history_actions.pop(0)
        model_state = next_state
        if offset + 1 == short_winner_horizon:
            short_terms = _cost_terms(
                name,
                previous_skill,
                support_values,
                goal_values,
                effort_values,
                uncertainty_values,
                settings,
            )
        if model_controller.stage is Stage.FAILED:
            break

    if short_terms is None:
        short_terms = _cost_terms(name, previous_skill, support_values, goal_values, effort_values, uncertainty_values, settings)
    long_terms = _cost_terms(
        name,
        previous_skill,
        support_values,
        goal_values,
        effort_values,
        uncertainty_values,
        settings,
    )
    return CandidateScore(
        skill=name.value,
        eligible=True,
        short_horizon_cost=float(sum(short_terms.values())),
        selection_horizon_cost=float(sum(long_terms.values())),
        short_horizon_terms=short_terms,
        selection_horizon_terms=long_terms,
        timeout_observed=timeout_observed,
    )


def rank_counterfactual_actions(
    *,
    initial_observations: np.ndarray,
    previous_requested_actions: np.ndarray,
    controller: ScriptedFetchController,
    action_space: Any,
    predictor: DynamicsPredictor,
    remaining_steps: int,
    previous_skill: SkillName = SkillName.CONTINUE,
    active_skill: RecoverySkill | None = None,
    candidate_names: Sequence[SkillName] | None = None,
    interventions_allowed: bool = True,
    settings: PlannerSettings = PlannerSettings(),
) -> PlannerDecision:
    """Rank skills using only cloned controller state and recursively predicted observations."""
    observations = np.asarray(initial_observations, dtype=np.float32)
    actions = np.asarray(previous_requested_actions, dtype=np.float32)
    if (
        observations.ndim != 2
        or observations.shape[1] != 31
        or not 1 <= observations.shape[0] <= predictor.history_length
        or actions.shape != (observations.shape[0] - 1, 4)
        or remaining_steps <= 0
        or not np.isfinite(observations).all()
        or not np.isfinite(actions).all()
    ):
        raise PlannerError("Planner requires aligned finite public observations, past requests, and a positive horizon.")
    state = fetch_state_from_features(observations[-1])
    allowed = eligible_skills(
        state,
        controller,
        remaining_steps,
        interventions_allowed=interventions_allowed,
    )
    if active_skill is not None and not active_skill.done and active_skill.name not in allowed:
        allowed = (*allowed, active_skill.name)
    names = tuple(candidate_names) if candidate_names is not None else allowed
    if not names or any(name not in allowed for name in names) or len(set(names)) != len(names):
        raise PlannerError("Candidate set is empty, duplicated, or contains an ineligible recovery skill.")

    try:
        scored = tuple(
            _score_candidate(
                name=name,
                initial_observations=observations,
                previous_requested_actions=actions,
                controller=controller,
                action_space=action_space,
                predictor=predictor,
                remaining_steps=remaining_steps,
                previous_skill=previous_skill,
                active_skill=active_skill,
                settings=settings,
            )
            for name in names
        )
    except (TimeoutError, FloatingPointError, RuntimeError, PlannerError, ValueError) as error:
        return PlannerDecision(
            chosen_skill=SkillName.CONTINUE.value,
            fallback_used=True,
            fallback_reason=f"candidate_prediction_failed:{type(error).__name__}:{error}",
            ranking_horizon_steps=min(settings.selection_horizon_steps, remaining_steps),
            short_horizon_winner=SkillName.CONTINUE.value,
            candidates=(),
        )

    short_winner = min(scored, key=lambda score: (score.short_horizon_cost, score.skill)).skill
    selected = min(scored, key=lambda score: (score.selection_horizon_cost, score.skill)).skill
    return PlannerDecision(
        chosen_skill=selected,
        fallback_used=False,
        fallback_reason=None,
        ranking_horizon_steps=min(settings.selection_horizon_steps, remaining_steps),
        short_horizon_winner=short_winner,
        candidates=tuple(sorted(scored, key=lambda score: (score.selection_horizon_cost, score.skill))),
    )


def planner_settings_document(settings: PlannerSettings) -> dict[str, Any]:
    return {
        **settings.to_dict(),
        "score_interpretation": "dimensionless additive cost; not a probability or calibrated outcome estimate",
        "support_loss_definition": "only in baseline transport/hold: both drop >= configured minimum lift and relative separation > configured grasp drift; intentional regrasp skills suppress this term until handoff",
        "uncertainty_proxy": "RMS absolute z-score of predicted public features against training-only scaler; not a calibrated predictive interval",
        "warning_model_use": "baseline-continuation forecast is an advisory alert only, never a recovery-alternative success probability",
    }