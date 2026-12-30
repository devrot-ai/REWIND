"""CPU latency study and opt-in batched planner; never part of the frozen Phase 09 path."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import queue
import subprocess
import sys
import threading
import time
import tomllib
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence
import uuid

_SINGLE_THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
for _thread_variable in _SINGLE_THREAD_ENV:
    os.environ[_thread_variable] = "1"

import numpy as np
import gymnasium as gym

from rewind.control_config import load_controller_config
from rewind.controller import ScriptedFetchController
from rewind.dynamics import (
    GRU_INPUT_WIDTH,
    MODEL_INPUT_WIDTH,
    PHYSICAL_STATE_WIDTH,
    PUBLIC_OBSERVATION_WIDTH,
    ROTATION_STATE_SLICE,
    _wrap_angles,
    load_predictor,
    observation_from_physical_state,
    physical_state_from_observation,
)
from rewind.planner import (
    CandidateScore,
    PlannerDecision,
    PlannerError,
    PlannerSettings,
    _cost_terms,
    _new_candidate_skill,
    _support_loss_cost,
    eligible_skills,
    fetch_state_from_features,
    rank_counterfactual_actions,
)
from rewind.recovery import RecoverySkill, SkillName
from rewind.risk import predict_risk_step
from rewind.state import FetchState


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = Path("artifacts/runs/finish02-planner-diagnosis-revalidation-20261227-1933")
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "planner-latency-v1.toml"
LATENCY_SCHEMA_ID = "rewind-planner-latency-v1"
CONTROL_PERIOD_S = 0.04


class PlannerLatencyError(RuntimeError):
    """Raised when saved development traces or v2 planner inputs fail validation."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, document: Mapping[str, Any]) -> None:
    destination = Path(path)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, destination)


def _git_head(project_root: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _empty_timing() -> dict[str, Any]:
    return {
        "copying_ms": 0.0,
        "history_preparation_ms": 0.0,
        "controller_expansion_ms": 0.0,
        "tensor_conversion_ms": 0.0,
        "model_inference_ms": 0.0,
        "state_reconstruction_ms": 0.0,
        "scoring_ms": 0.0,
        "ranking_ms": 0.0,
        "rollout_ms": 0.0,
        "step_batch_ms": [],
        "model_step_ms": [],
        "tensor_conversion_step_ms": [],
        "active_candidate_count_by_step": [],
    }


@dataclass
class _CandidateRuntime:
    name: SkillName
    controller: ScriptedFetchController
    state: FetchState
    skill: RecoverySkill | None
    observations: np.ndarray
    actions: np.ndarray
    history_count: int
    active: bool
    timeout_observed: bool
    support: np.ndarray
    goal: np.ndarray
    effort: np.ndarray
    uncertainty: np.ndarray
    scored_steps: int = 0
    short_terms: dict[str, float] | None = None


def _validated_predicted_state(observation: np.ndarray) -> FetchState:
    values = np.asarray(observation, dtype=np.float64)
    if values.shape != (PUBLIC_OBSERVATION_WIDTH,) or not np.isfinite(values).all():
        raise PlannerError("Dynamics prediction is non-finite or has an invalid shape.")
    if np.any(np.abs(values[0:14]) > 5.0) or np.any(np.abs(values[14:25]) > 20.0):
        raise PlannerError("Dynamics prediction exceeds the planner's broad physical-state bounds.")
    return fetch_state_from_features(values)


class BatchedCounterfactualRanker:
    """Candidate-batched CPU rollout with per-candidate histories and cloned controllers."""

    def __init__(self, predictor: Any) -> None:
        if getattr(predictor, "model_type", None) not in {"mlp", "gru"} or getattr(predictor, "network", None) is None:
            raise PlannerLatencyError("The v2 batched ranker requires a loaded MLP or GRU dynamics checkpoint.")
        self.predictor = predictor
        self.history_length = int(predictor.history_length)
        self._input_mean = self._cached_scaler("observation_mean", PUBLIC_OBSERVATION_WIDTH, np.float32)
        self._input_scale = self._cached_scaler("observation_scale", PUBLIC_OBSERVATION_WIDTH, np.float32)
        self._delta_mean = self._cached_scaler("normalized_delta_mean", PHYSICAL_STATE_WIDTH, np.float32)
        self._delta_scale = self._cached_scaler("normalized_delta_scale", PHYSICAL_STATE_WIDTH, np.float32)
        if np.any(self._input_scale <= 0) or np.any(self._delta_scale <= 0):
            raise PlannerLatencyError("Dynamics checkpoint has non-positive scaler values.")
        self._novelty_mean = self._input_mean.astype(np.float64)
        self._novelty_scale = self._input_scale.astype(np.float64)
        self._novelty_mean.setflags(write=False)
        self._novelty_scale.setflags(write=False)
        self.predictor.network.eval()

    def _cached_scaler(self, name: str, width: int, dtype: Any) -> np.ndarray:
        value = np.asarray(self.predictor.scaler.get(name), dtype=dtype)
        if value.shape != (width,) or not np.isfinite(value).all():
            raise PlannerLatencyError(f"Dynamics scaler {name!r} must contain {width} finite values.")
        value.setflags(write=False)
        return value

    def rank(
        self,
        *,
        initial_observations: np.ndarray,
        previous_requested_actions: np.ndarray,
        controller: ScriptedFetchController,
        action_space: Any,
        remaining_steps: int,
        previous_skill: SkillName = SkillName.CONTINUE,
        active_skill: RecoverySkill | None = None,
        candidate_names: Sequence[SkillName] | None = None,
        interventions_allowed: bool = True,
        settings: PlannerSettings = PlannerSettings(),
        timings: dict[str, Any] | None = None,
    ) -> PlannerDecision:
        durations = _empty_timing() if timings is None else timings
        for key, value in _empty_timing().items():
            durations.setdefault(key, value)
        observations = np.asarray(initial_observations, dtype=np.float32)
        actions = np.asarray(previous_requested_actions, dtype=np.float32)
        if (
            observations.ndim != 2
            or observations.shape[1] != PUBLIC_OBSERVATION_WIDTH
            or not 1 <= observations.shape[0] <= self.history_length
            or actions.shape != (observations.shape[0] - 1, 4)
            or remaining_steps <= 0
            or not np.isfinite(observations).all()
            or not np.isfinite(actions).all()
            or not np.allclose(observations[:, 6:9], observations[:, 3:6] - observations[:, 0:3], atol=2e-5, rtol=0.0)
            or not np.allclose(observations[:, 25:28], observations[:, 3:6], atol=2e-5, rtol=0.0)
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

        copy_started = time.perf_counter()
        runtimes: list[_CandidateRuntime] = []
        initial_count = len(observations)
        history_width = self.history_length
        for name in names:
            candidate_controller = deepcopy(controller)
            candidate_state = fetch_state_from_features(observations[-1])
            candidate_skill = _new_candidate_skill(name, candidate_controller, candidate_state, action_space, active_skill)
            history = np.zeros((history_width, PUBLIC_OBSERVATION_WIDTH), dtype=np.float32)
            action_history = np.zeros((max(0, history_width - 1), 4), dtype=np.float32)
            history[:initial_count] = observations
            if initial_count > 1:
                action_history[: initial_count - 1] = actions
            runtimes.append(
                _CandidateRuntime(
                    name=name,
                    controller=candidate_controller,
                    state=candidate_state,
                    skill=candidate_skill,
                    observations=history,
                    actions=action_history,
                    history_count=initial_count,
                    active=True,
                    timeout_observed=False,
                    support=np.empty(settings.selection_horizon_steps, dtype=np.float64),
                    goal=np.empty(settings.selection_horizon_steps, dtype=np.float64),
                    effort=np.empty(settings.selection_horizon_steps, dtype=np.float64),
                    uncertainty=np.empty(settings.selection_horizon_steps, dtype=np.float64),
                )
            )
        durations["copying_ms"] += (time.perf_counter() - copy_started) * 1000.0

        short_horizon = min(settings.short_horizon_steps, remaining_steps)
        total_horizon = min(settings.selection_horizon_steps, remaining_steps)
        max_candidates = len(runtimes)
        if self.predictor.model_type == "mlp":
            batch_input = np.empty((max_candidates, MODEL_INPUT_WIDTH), dtype=np.float32)
        else:
            batch_input = np.empty((max_candidates, history_width, GRU_INPUT_WIDTH), dtype=np.float32)
        current_batch = np.empty((max_candidates, PUBLIC_OBSERVATION_WIDTH), dtype=np.float32)
        command_batch = np.empty((max_candidates, 4), dtype=np.float32)
        next_observation_batch = np.empty((max_candidates, PUBLIC_OBSERVATION_WIDTH), dtype=np.float32)

        try:
            for offset in range(total_horizon):
                step_started = time.perf_counter()
                active_indexes = [index for index, item in enumerate(runtimes) if item.active]
                if not active_indexes:
                    break
                durations["active_candidate_count_by_step"].append(len(active_indexes))
                commands = command_batch[: len(active_indexes)]
                controller_started = time.perf_counter()
                for batch_index, candidate_index in enumerate(active_indexes):
                    item = runtimes[candidate_index]
                    action = (
                        item.controller.act(item.state)
                        if item.skill is None or item.skill.done
                        else item.skill.act(item.state, remaining_steps - offset)
                    )
                    command = np.asarray(action, dtype=np.float32)
                    if (
                        command.shape != (4,)
                        or not np.isfinite(command).all()
                        or np.any(command < item.controller.action_low - 1e-6)
                        or np.any(command > item.controller.action_high + 1e-6)
                    ):
                        raise PlannerError("Candidate controller emitted a malformed or out-of-bounds action.")
                    commands[batch_index] = command
                durations["controller_expansion_ms"] += (time.perf_counter() - controller_started) * 1000.0

                feature_started = time.perf_counter()
                for batch_index, candidate_index in enumerate(active_indexes):
                    item = runtimes[candidate_index]
                    current_batch[batch_index] = item.observations[item.history_count - 1]
                if self.predictor.model_type == "mlp":
                    batch_input[: len(active_indexes), :PUBLIC_OBSERVATION_WIDTH] = (
                        current_batch[: len(active_indexes)] - self._input_mean
                    ) / self._input_scale
                    batch_input[: len(active_indexes), PUBLIC_OBSERVATION_WIDTH:] = commands
                else:
                    batch_input[: len(active_indexes)].fill(0.0)
                    for batch_index, candidate_index in enumerate(active_indexes):
                        item = runtimes[candidate_index]
                        count = item.history_count
                        first = history_width - count
                        batch_input[batch_index, first:, :PUBLIC_OBSERVATION_WIDTH] = (
                            item.observations[:count] - self._input_mean
                        ) / self._input_scale
                        if count > 1:
                            batch_input[batch_index, first : history_width - 1, PUBLIC_OBSERVATION_WIDTH:MODEL_INPUT_WIDTH] = item.actions[: count - 1]
                        batch_input[batch_index, -1, PUBLIC_OBSERVATION_WIDTH:MODEL_INPUT_WIDTH] = commands[batch_index]
                        batch_input[batch_index, first:, MODEL_INPUT_WIDTH] = 1.0
                durations["history_preparation_ms"] += (time.perf_counter() - feature_started) * 1000.0

                conversion_started = time.perf_counter()
                import torch

                tensor_input = torch.from_numpy(np.ascontiguousarray(batch_input[: len(active_indexes)]))
                conversion_ms = (time.perf_counter() - conversion_started) * 1000.0
                durations["tensor_conversion_ms"] += conversion_ms
                durations["tensor_conversion_step_ms"].append(conversion_ms)
                inference_started = time.perf_counter()
                with torch.inference_mode():
                    normalized_delta = self.predictor.network(tensor_input).cpu().numpy()
                inference_ms = (time.perf_counter() - inference_started) * 1000.0
                durations["model_inference_ms"] += inference_ms
                durations["model_step_ms"].append(inference_ms)
                if normalized_delta.shape != (len(active_indexes), PHYSICAL_STATE_WIDTH) or not np.isfinite(normalized_delta).all():
                    raise PlannerError("Batched dynamics model returned malformed or non-finite physical deltas.")
                current_physical = physical_state_from_observation(current_batch[: len(active_indexes)])
                next_physical = current_physical + normalized_delta * self._delta_scale + self._delta_mean
                next_physical[:, ROTATION_STATE_SLICE] = _wrap_angles(next_physical[:, ROTATION_STATE_SLICE])

                reconstruct_started = time.perf_counter()
                for index in range(len(active_indexes)):
                    next_observation_batch[index] = observation_from_physical_state(next_physical[index], current_batch[index])
                durations["state_reconstruction_ms"] += (time.perf_counter() - reconstruct_started) * 1000.0

                score_started = time.perf_counter()
                next_states: list[FetchState] = []
                for batch_index, candidate_index in enumerate(active_indexes):
                    item = runtimes[candidate_index]
                    following = next_observation_batch[batch_index]
                    next_state = _validated_predicted_state(following)
                    next_states.append(next_state)
                    z_values = np.abs((following.astype(np.float64) - self._novelty_mean) / self._novelty_scale)
                    novelty_rms = float(np.sqrt(np.mean(np.square(z_values))))
                    novelty_max = float(np.max(z_values))
                    if novelty_max > settings.maximum_input_z:
                        raise PlannerError(
                            f"Predicted observation is outside the training support (max |z|={novelty_max:.3f})."
                        )
                    item.support[item.scored_steps] = _support_loss_cost(next_state, item.controller, item.skill)
                    item.goal[item.scored_steps] = float(
                        np.linalg.norm(next_state.object_position - next_state.desired_goal)
                        / max(item.controller.goal_threshold_m, 1e-6)
                    )
                    scale = np.maximum(np.maximum(np.abs(item.controller.action_low), np.abs(item.controller.action_high)), 1e-6)
                    item.effort[item.scored_steps] = float(np.mean(np.square(commands[batch_index] / scale)))
                    item.uncertainty[item.scored_steps] = max(0.0, (novelty_rms - 2.0) / 2.0)
                    item.scored_steps += 1
                durations["scoring_ms"] += (time.perf_counter() - score_started) * 1000.0

                controller_update_started = time.perf_counter()
                for batch_index, candidate_index in enumerate(active_indexes):
                    item = runtimes[candidate_index]
                    next_state = next_states[batch_index]
                    item.controller.observe(next_state)
                    if item.skill is not None:
                        item.skill.observe(next_state)
                        item.timeout_observed = item.timeout_observed or (
                            item.skill.done and bool(item.skill.outcome) and "timeout" in item.skill.outcome
                        )
                    item.timeout_observed = item.timeout_observed or item.controller.stage.value == "failed"
                    item.state = next_state
                    if item.scored_steps == short_horizon:
                        cost_started = time.perf_counter()
                        item.short_terms = _cost_terms(
                            item.name,
                            previous_skill,
                            item.support[: item.scored_steps].tolist(),
                            item.goal[: item.scored_steps].tolist(),
                            item.effort[: item.scored_steps].tolist(),
                            item.uncertainty[: item.scored_steps].tolist(),
                            settings,
                        )
                        durations["scoring_ms"] += (time.perf_counter() - cost_started) * 1000.0
                    if item.controller.stage.value == "failed":
                        item.active = False
                durations["controller_expansion_ms"] += (time.perf_counter() - controller_update_started) * 1000.0

                history_started_all = time.perf_counter()
                for batch_index, candidate_index in enumerate(active_indexes):
                    item = runtimes[candidate_index]
                    following = next_observation_batch[batch_index]
                    history_started = time.perf_counter()
                    count = item.history_count
                    if count < history_width:
                        if count > 0:
                            item.actions[count - 1] = commands[batch_index]
                        item.observations[count] = following
                        item.history_count += 1
                    else:
                        if history_width > 1:
                            item.observations[:-1] = item.observations[1:].copy()
                            item.actions[:-1] = item.actions[1:].copy()
                            item.actions[-1] = commands[batch_index]
                        item.observations[-1] = following
                    durations["history_preparation_ms"] += (time.perf_counter() - history_started) * 1000.0
                step_ms = (time.perf_counter() - step_started) * 1000.0
                durations["step_batch_ms"].append(step_ms)
                durations["rollout_ms"] += step_ms
        except (TimeoutError, FloatingPointError, RuntimeError, PlannerError, ValueError) as error:
            return PlannerDecision(
                chosen_skill=SkillName.CONTINUE.value,
                fallback_used=True,
                fallback_reason=f"candidate_prediction_failed:{type(error).__name__}:{error}",
                ranking_horizon_steps=min(settings.selection_horizon_steps, remaining_steps),
                short_horizon_winner=SkillName.CONTINUE.value,
                candidates=(),
            )

        scores: list[CandidateScore] = []
        scoring_started = time.perf_counter()
        for item in runtimes:
            count = item.scored_steps
            if count == 0:
                raise PlannerError("Batched planner produced no candidate transitions.")
            used_short = item.short_terms or _cost_terms(
                item.name,
                previous_skill,
                item.support[:count].tolist(),
                item.goal[:count].tolist(),
                item.effort[:count].tolist(),
                item.uncertainty[:count].tolist(),
                settings,
            )
            long_terms = _cost_terms(
                item.name,
                previous_skill,
                item.support[:count].tolist(),
                item.goal[:count].tolist(),
                item.effort[:count].tolist(),
                item.uncertainty[:count].tolist(),
                settings,
            )
            scores.append(
                CandidateScore(
                    skill=item.name.value,
                    eligible=True,
                    short_horizon_cost=float(sum(used_short.values())),
                    selection_horizon_cost=float(sum(long_terms.values())),
                    short_horizon_terms=used_short,
                    selection_horizon_terms=long_terms,
                    timeout_observed=item.timeout_observed,
                )
            )
        durations["scoring_ms"] += (time.perf_counter() - scoring_started) * 1000.0
        ranking_started = time.perf_counter()
        short_winner = min(scores, key=lambda score: (score.short_horizon_cost, score.skill)).skill
        selected = min(scores, key=lambda score: (score.selection_horizon_cost, score.skill)).skill
        ranked_scores = tuple(sorted(scores, key=lambda score: (score.selection_horizon_cost, score.skill)))
        durations["ranking_ms"] += (time.perf_counter() - ranking_started) * 1000.0
        return PlannerDecision(
            chosen_skill=selected,
            fallback_used=False,
            fallback_reason=None,
            ranking_horizon_steps=min(settings.selection_horizon_steps, remaining_steps),
            short_horizon_winner=short_winner,
            candidates=ranked_scores,
        )


@dataclass(frozen=True)
class RequestTag:
    episode_id: str
    step: int
    observation_version: int
    skill_version: int
    reset_generation: int


@dataclass(frozen=True)
class DeadlineAction:
    action: np.ndarray
    model_result_used: bool
    reason: str
    tag: RequestTag


@dataclass
class _WorkerJob:
    tag: RequestTag
    infer: Callable[[], Any]
    completed: threading.Event
    fallback_action: np.ndarray
    expires_at: float


class DeadlineAwareActionDispatch:
    """Bounded one-worker inference with precomputed reactive fallback and versioned results."""

    def __init__(self, action_low: Sequence[float], action_high: Sequence[float], max_wait_ms: float = 20.0) -> None:
        self.low = np.asarray(action_low, dtype=np.float32)
        self.high = np.asarray(action_high, dtype=np.float32)
        if self.low.shape != (4,) or self.high.shape != (4,) or not np.isfinite(self.low).all() or not np.isfinite(self.high).all():
            raise ValueError("Deadline fallback requires finite four-dimensional action bounds.")
        if np.any(self.low > self.high) or not math.isfinite(max_wait_ms) or not 0 <= max_wait_ms < 40.0:
            raise ValueError("Action bounds or deadline wait budget are invalid; wait must be below the 40 ms period.")
        self.max_wait_s = max_wait_ms / 1000.0
        self._queue: queue.Queue[_WorkerJob] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._busy = False
        self._current_tag: RequestTag | None = None
        self._completed: dict[RequestTag, tuple[Any, BaseException | None, np.ndarray, float]] = {}
        self._generation = 0
        self._worker = threading.Thread(target=self._run, name="rewind-planner-inference", daemon=True)
        self._worker.start()

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            result: Any = None
            error: BaseException | None = None
            try:
                result = job.infer()
            except Exception as caught:  # noqa: BLE001 - async errors become a safe fallback result
                error = caught
            with self._lock:
                if self._current_tag == job.tag:
                    self._completed[job.tag] = (result, error, job.fallback_action, job.expires_at)
                self._busy = False
            job.completed.set()
            self._queue.task_done()

    def invalidate(self) -> None:
        """Invalidate all in-flight work after reset or any state/skill version change."""
        with self._lock:
            self._generation += 1
            self._current_tag = None
            self._completed.clear()

    def tag(self, episode_id: str, step: int, observation_version: int, skill_version: int) -> RequestTag:
        with self._lock:
            generation = self._generation
        return RequestTag(str(episode_id), int(step), int(observation_version), int(skill_version), generation)

    def _bounded_action(self, value: Any) -> np.ndarray | None:
        action = np.asarray(value, dtype=np.float32)
        if action.shape != (4,) or not np.isfinite(action).all():
            return None
        return np.clip(action, self.low, self.high).astype(np.float32, copy=False)

    def dispatch(
        self,
        *,
        tag: RequestTag,
        reactive_fallback: Sequence[float],
        infer: Callable[[], Any],
    ) -> DeadlineAction:
        fallback = self._bounded_action(reactive_fallback)
        if fallback is None:
            raise ValueError("Reactive fallback must be a finite four-component action.")
        event = threading.Event()
        with self._lock:
            if tag.reset_generation != self._generation:
                return DeadlineAction(fallback, False, "stale_request_generation", tag)
            self._current_tag = tag
            self._completed.clear()
            if self._busy:
                return DeadlineAction(fallback, False, "worker_busy_request_dropped", tag)
            self._busy = True
            expires_at = time.perf_counter() + self.max_wait_s
            try:
                self._queue.put_nowait(_WorkerJob(tag, infer, event, fallback.copy(), expires_at))
            except queue.Full:
                self._busy = False
                return DeadlineAction(fallback, False, "bounded_queue_full", tag)
        if self.max_wait_s > 0 and event.wait(self.max_wait_s):
            with self._lock:
                if self._current_tag != tag or tag.reset_generation != self._generation:
                    return DeadlineAction(fallback, False, "stale_result_discarded", tag)
                completed = self._completed.get(tag)
            if completed is not None:
                result, error, _fallback, expires_at = completed
                if time.perf_counter() > expires_at:
                    self._completed.pop(tag, None)
                    return DeadlineAction(fallback, False, "expired_result_discarded", tag)
                action = None if error is not None else self._bounded_action(result)
                if action is not None:
                    return DeadlineAction(action, True, "model_result_before_deadline", tag)
                return DeadlineAction(fallback, False, "inference_failed_or_invalid", tag)
        return DeadlineAction(fallback, False, "deadline_fallback", tag)

    def poll(self, tag: RequestTag) -> DeadlineAction | None:
        """Return a result only while its full decision tag is still current."""
        with self._lock:
            if tag != self._current_tag or tag.reset_generation != self._generation:
                return None
            completed = self._completed.get(tag)
        if completed is None:
            return None
        value, error, fallback, expires_at = completed
        if time.perf_counter() > expires_at:
            with self._lock:
                self._completed.pop(tag, None)
            return DeadlineAction(fallback.copy(), False, "expired_result_discarded", tag)
        if error is not None:
            return DeadlineAction(fallback.copy(), False, "inference_failed", tag)
        action = self._bounded_action(value)
        if action is None:
            return DeadlineAction(fallback.copy(), False, "inference_result_invalid", tag)
        return DeadlineAction(action, True, "model_result_before_state_change", tag)


def _reference_line_profile(call: Callable[[], Any]) -> tuple[Any, dict[str, float]]:
    """Attribute the immutable reference ranker by source-line spans; do not use for latency percentiles."""
    profile = {
        "copying_ms": 0.0,
        "history_preparation_ms": 0.0,
        "controller_expansion_ms": 0.0,
        "tensor_conversion_ms": 0.0,
        "model_inference_ms": 0.0,
        "scoring_ms": 0.0,
        "ranking_ms": 0.0,
        "other_reference_ms": 0.0,
    }
    starts: dict[int, tuple[str, float | None]] = {}
    parents: dict[int, tuple[int, Any]] = {}

    def stage(function: str, line: int) -> str:
        if function == "_score_candidate":
            if line == 233 or line == 235:
                return "copying_ms"
            if line in {236, 237, 238, 283, 284, 285, 286, 287, 288}:
                return "history_preparation_ms"
            if line in {248, 249, 250, 251, 252, 253, 254, 255, 256, 276, 277, 278, 279, 280, 281, 282}:
                return "controller_expansion_ms"
            if line in {257, 258, 259, 260, 261, 262}:
                return "model_inference_ms"
            if 263 <= line <= 275 or 289 <= line <= 321:
                return "scoring_ms"
            return "other_reference_ms"
        if function == "rank_counterfactual_actions" and line >= 390:
            return "ranking_ms"
        return "other_reference_ms"

    def tracer(frame: Any, event: str, arg: Any) -> Any:
        name = frame.f_code.co_name
        if event == "call":
            if name in {"_score_candidate", "rank_counterfactual_actions"}:
                parent = frame.f_back
                while parent is not None and id(parent) not in starts:
                    parent = parent.f_back
                if parent is not None:
                    parent_stage, parent_started = starts[id(parent)]
                    if parent_started is not None:
                        profile[parent_stage] += (time.perf_counter() - parent_started) * 1000.0
                        starts[id(parent)] = (parent_stage, None)
                    parents[id(frame)] = (id(parent), parent)
                starts[id(frame)] = ("other_reference_ms", time.perf_counter())
                return tracer
            return None
        if id(frame) not in starts:
            return None
        now = time.perf_counter()
        if event == "line":
            previous_stage, previous_time = starts[id(frame)]
            if previous_time is not None:
                profile[previous_stage] += (now - previous_time) * 1000.0
            starts[id(frame)] = (stage(name, frame.f_lineno), now)
        elif event == "return":
            previous_stage, previous_time = starts.pop(id(frame))
            if previous_time is not None:
                profile[previous_stage] += (now - previous_time) * 1000.0
            parent_info = parents.pop(id(frame), None)
            if parent_info is not None:
                parent_id, parent_frame = parent_info
                if parent_id in starts:
                    starts[parent_id] = (stage(parent_frame.f_code.co_name, parent_frame.f_lineno), now)
        return tracer

    import torch

    original_from_numpy = torch.from_numpy

    def timed_from_numpy(array: np.ndarray) -> Any:
        conversion_started = time.perf_counter()
        tensor = original_from_numpy(array)
        profile["tensor_conversion_ms"] += (time.perf_counter() - conversion_started) * 1000.0
        return tensor

    previous_trace = sys.gettrace()
    torch.from_numpy = timed_from_numpy
    sys.settrace(tracer)
    try:
        result = call()
    finally:
        sys.settrace(previous_trace)
        torch.from_numpy = original_from_numpy
    return result, profile


def _percentiles(values: Sequence[float], deadline_ms: float = 40.0) -> dict[str, Any]:
    if not values:
        return {"samples": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "missed_deadlines": 0, "missed_deadline_rate": None}
    data = np.asarray(values, dtype=np.float64)
    return {
        "samples": int(data.size),
        "p50_ms": float(np.percentile(data, 50)),
        "p95_ms": float(np.percentile(data, 95)),
        "p99_ms": float(np.percentile(data, 99)),
        "missed_deadlines": int(np.count_nonzero(data > deadline_ms)),
        "missed_deadline_rate": float(np.mean(data > deadline_ms)),
        "deadline_ms": deadline_ms,
    }


def _set_single_cpu_thread() -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError as error:
        if torch.get_num_interop_threads() != 1:
            raise PlannerLatencyError(f"Could not enforce one PyTorch inter-op thread: {error}") from error
    return {
        "device": "cpu",
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "thread_environment": {name: os.environ.get(name) for name in _SINGLE_THREAD_ENV},
        "worker_count": 1,
    }


@dataclass(frozen=True)
class _SavedDecision:
    case_id: str
    root_scene_id: str
    cohort: str
    condition: str
    state_index: int
    observations_through_current: np.ndarray
    requested_actions_before_current: np.ndarray
    controller_before_command: ScriptedFetchController
    current_state: FetchState
    candidate_names: tuple[SkillName, ...]
    remaining_steps: int
    source_trace: str
    source_trace_sha256: str
    controller_replay_max_action_error: float

    def predictor_history(self, history_length: int) -> tuple[np.ndarray, np.ndarray]:
        start = max(0, len(self.observations_through_current) - history_length)
        observations = self.observations_through_current[start:]
        actions = self.requested_actions_before_current[start:]
        if actions.shape != (len(observations) - 1, 4):
            raise PlannerLatencyError(f"Saved history alignment failed for {self.case_id}.")
        return observations, actions


class _TimedPredictor:
    def __init__(self, predictor: Any, step_times_ms: list[float]) -> None:
        self._predictor = predictor
        self._step_times_ms = step_times_ms

    def __getattr__(self, name: str) -> Any:
        return getattr(self._predictor, name)

    def predict_step(self, *args: Any, **kwargs: Any) -> np.ndarray:
        started = time.perf_counter()
        try:
            return self._predictor.predict_step(*args, **kwargs)
        finally:
            self._step_times_ms.append((time.perf_counter() - started) * 1000.0)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as error:
        raise PlannerLatencyError(f"Could not read development JSONL {path}: {error}") from error


def _validate_root_split_document(
    root_split: Mapping[str, Any],
    run_manifest: Mapping[str, Any],
) -> tuple[dict[str, str], set[str]]:
    from rewind.study.planner_diagnosis import _canonical_sha256

    if root_split.get("schema_id") != "rewind-finish02-root-split-v1" or not isinstance(root_split.get("assignments"), list):
        raise PlannerLatencyError("Saved diagnosis split has an unsupported schema or no root assignments.")
    unsigned = {key: value for key, value in root_split.items() if key != "checksum_sha256"}
    split_sha = str(root_split.get("checksum_sha256", ""))
    if (
        not split_sha
        or _canonical_sha256(unsigned) != split_sha
        or run_manifest.get("root_split_checksum_sha256") != split_sha
    ):
        raise PlannerLatencyError("Saved diagnosis root split failed its canonical or run-manifest checksum check.")
    assignments = root_split["assignments"]
    root_groups = {str(item["root_scene_id"]): str(item["group"]) for item in assignments}
    if len(root_groups) != len(assignments):
        raise PlannerLatencyError("Saved root split contains duplicate root-scene assignments.")
    group_names = ("diagnosis", "validation", "sealed_unopened")
    declared_groups = root_split.get("groups", {})
    if not isinstance(declared_groups, Mapping) or any(group not in declared_groups for group in group_names):
        raise PlannerLatencyError("Saved root split groups field is malformed.")
    for group in group_names:
        declared = set(str(value) for value in declared_groups.get(group, []))
        assigned = {root for root, value in root_groups.items() if value == group}
        if declared != assigned:
            raise PlannerLatencyError(f"Saved root split group {group!r} does not match the assignments.")
    declared_all = set().union(*(set(declared_groups.get(group, [])) for group in group_names))
    if (
        set(root_groups) != declared_all
        or set(declared_groups["diagnosis"]) & set(declared_groups["validation"])
    ):
        raise PlannerLatencyError("Saved diagnosis/validation groups overlap or omit assigned roots.")
    return root_groups, set(str(value) for value in declared_groups["sealed_unopened"])


def _load_saved_decisions(
    *,
    input_directory: Path,
    controller_config: Any,
    checkpoint_indices: Sequence[int],
) -> tuple[list[_SavedDecision], dict[str, Any], Path, Path]:
    run_path = input_directory / "run-manifest.json"
    split_path = input_directory / "root-split-manifest.json"
    ledger_path = input_directory / "decision-ledger.jsonl"
    trajectories_directory = input_directory / "baseline-trajectories"
    try:
        run_manifest = json.loads(run_path.read_text(encoding="utf-8"))
        root_split = json.loads(split_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PlannerLatencyError(f"Saved Finish 02 run manifest/split is absent or invalid: {error}") from error
    if (
        run_manifest.get("status") != "PASS_DIAGNOSIS_PILOT"
        or run_manifest.get("schema_id") != "rewind-planner-diagnosis-run-v1"
        or run_manifest.get("frozen_test_command_run") is not False
        or run_manifest.get("sealed_new_roots_opened") is not False
        or run_manifest.get("sealed_new_roots_reset_or_simulated") is not False
    ):
        raise PlannerLatencyError("Refusing a Finish 02 input run that opened or simulated sealed roots.")
    root_groups, sealed_ids = _validate_root_split_document(root_split, run_manifest)
    split_sha = str(root_split["checksum_sha256"])
    declared_split_path = (PROJECT_ROOT / str(run_manifest.get("root_split_manifest", ""))).resolve()
    if declared_split_path != split_path.resolve():
        raise PlannerLatencyError("Saved run manifest names a different root-split file than the one being audited.")
    branch_path = input_directory / "privileged-branch-outcomes.jsonl"
    if not ledger_path.is_file() or not branch_path.is_file():
        raise PlannerLatencyError("Saved decision ledger or post-ranking privileged branch file is absent.")

    try:
        trace_paths = sorted(trajectories_directory.glob("*.npz"))
    except OSError as error:
        raise PlannerLatencyError(f"Cannot list the saved baseline trace directory: {error}") from error
    if not trace_paths:
        raise PlannerLatencyError("No saved Finish 02 baseline traces were found.")
    space = SimpleNamespace(low=np.full(4, -1.0, dtype=np.float64), high=np.full(4, 1.0, dtype=np.float64))
    decisions: list[_SavedDecision] = []
    trace_inventory: list[dict[str, Any]] = []
    maximum_action_error = 0.0
    for trace_path in trace_paths:
        stem = trace_path.stem
        if stem.endswith("-familiar_disturbed"):
            root_id = stem[: -len("-familiar_disturbed")]
            condition = "familiar_disturbed"
        elif stem.endswith("-clean"):
            root_id = stem[: -len("-clean")]
            condition = "clean"
        else:
            raise PlannerLatencyError(f"Unrecognized saved baseline trace name: {trace_path.name}.")
        if root_id in sealed_ids or root_groups.get(root_id) not in {"diagnosis", "validation"}:
            raise PlannerLatencyError(f"Refusing a trace from a sealed or unassigned root: {root_id}.")
        cohort = root_groups.get(root_id)
        if cohort not in {"diagnosis", "validation"}:
            raise PlannerLatencyError(f"No declared diagnosis/validation cohort is available for {root_id}.")
        trace_hash = _sha256_file(trace_path)
        try:
            with np.load(trace_path, allow_pickle=False) as archive:
                observations = np.asarray(archive["observations"], dtype=np.float32)
                requested_actions = np.asarray(archive["requested_actions"], dtype=np.float32)
        except (OSError, KeyError, ValueError) as error:
            raise PlannerLatencyError(f"Invalid public arrays in saved baseline trace {trace_path.name}: {error}") from error
        if (
            observations.ndim != 2
            or observations.shape[1] != PUBLIC_OBSERVATION_WIDTH
            or requested_actions.shape != (observations.shape[0] - 1, 4)
            or observations.shape[0] <= max(checkpoint_indices)
            or not np.isfinite(observations).all()
            or not np.isfinite(requested_actions).all()
        ):
            raise PlannerLatencyError(f"Saved trace has non-finite or misaligned public arrays: {trace_path.name}.")
        if not np.allclose(observations[:, 6:9], observations[:, 3:6] - observations[:, 0:3], atol=2e-5, rtol=0.0):
            raise PlannerLatencyError(f"Saved trace has inconsistent relative position: {trace_path.name}.")
        if not np.allclose(observations[:, 25:28], observations[:, 3:6], atol=2e-5, rtol=0.0):
            raise PlannerLatencyError(f"Saved trace has inconsistent achieved goals: {trace_path.name}.")

        trace_max_error = 0.0
        for state_index in sorted(set(int(value) for value in checkpoint_indices)):
            initial_state = fetch_state_from_features(observations[0])
            controller = ScriptedFetchController(controller_config, initial_state, space, 0.05)
            state_action_error = 0.0
            for step in range(state_index + 1):
                state = fetch_state_from_features(observations[step])
                controller.observe(state)
                if step == state_index:
                    controller_at_decision = deepcopy(controller)
                    current_state = state
                    break
                generated = np.asarray(controller.act(state), dtype=np.float32)
                error = float(np.max(np.abs(generated - requested_actions[step])))
                state_action_error = max(state_action_error, error)
                if error > 2e-5:
                    raise PlannerLatencyError(
                        f"Scripted controller replay diverged in {trace_path.name} at action {step}: {error:.8g}."
                    )
            trace_max_error = max(trace_max_error, state_action_error)
            prefix = observations[: state_index + 1].copy()
            past_actions = requested_actions[:state_index].copy()
            remaining = 100 - state_index
            eligible = eligible_skills(current_state, controller_at_decision, remaining, interventions_allowed=True)
            case_id = f"{root_id}|{condition}|{state_index}"
            decisions.append(
                _SavedDecision(
                    case_id=case_id,
                    root_scene_id=root_id,
                    cohort=cohort,
                    condition=condition,
                    state_index=state_index,
                    observations_through_current=prefix,
                    requested_actions_before_current=past_actions,
                    controller_before_command=controller_at_decision,
                    current_state=current_state,
                    candidate_names=tuple(eligible),
                    remaining_steps=remaining,
                    source_trace=str(trace_path.relative_to(PROJECT_ROOT)),
                    source_trace_sha256=trace_hash,
                    controller_replay_max_action_error=state_action_error,
                )
            )
        maximum_action_error = max(maximum_action_error, trace_max_error)
        trace_inventory.append(
            {
                "path": str(trace_path.relative_to(PROJECT_ROOT)),
                "sha256": trace_hash,
                "root_scene_id": root_id,
                "cohort": cohort,
                "condition": condition,
                "state_count": int(observations.shape[0]),
                "requested_action_count": int(requested_actions.shape[0]),
                "controller_replay_max_action_error": trace_max_error,
            }
        )
    decisions.sort(key=lambda item: (item.cohort, item.root_scene_id, item.condition, item.state_index))
    if len({item.case_id for item in decisions}) != len(decisions):
        raise PlannerLatencyError("Duplicate root/condition/state contexts exist in the saved decision set.")
    return (
        decisions,
        {
            "run_manifest_sha256": _sha256_file(run_path),
            "root_split_manifest_sha256": _sha256_file(split_path),
            "decision_ledger_sha256": _sha256_file(ledger_path),
            "root_split_checksum_sha256": split_sha,
            "root_groups_loaded": {name: sum(value == name for value in root_groups.values()) for name in ("diagnosis", "validation")},
            "sealed_unopened_root_count": len(sealed_ids),
            "sealed_root_ids_opened": [],
            "trace_count": len(trace_inventory),
            "trace_inventory": trace_inventory,
            "controller_replay_max_action_error": maximum_action_error,
        },
        ledger_path,
        branch_path,
    )


def _decision_call(
    *,
    context: _SavedDecision,
    predictor: Any,
    action_space: Any,
    settings: PlannerSettings,
    optimized_ranker: BatchedCounterfactualRanker | None,
    timing: dict[str, Any] | None = None,
    reference_step_times: list[float] | None = None,
) -> tuple[PlannerDecision, float]:
    observations, actions = context.predictor_history(predictor.history_length)
    started = time.perf_counter()
    if optimized_ranker is not None:
        result = optimized_ranker.rank(
            initial_observations=observations,
            previous_requested_actions=actions,
            controller=context.controller_before_command,
            action_space=action_space,
            remaining_steps=context.remaining_steps,
            previous_skill=SkillName.CONTINUE,
            candidate_names=context.candidate_names,
            settings=settings,
            timings=timing,
        )
    else:
        timed_predictor = _TimedPredictor(predictor, reference_step_times if reference_step_times is not None else [])
        result = rank_counterfactual_actions(
            initial_observations=observations,
            previous_requested_actions=actions,
            controller=context.controller_before_command,
            action_space=action_space,
            predictor=timed_predictor,
            remaining_steps=context.remaining_steps,
            previous_skill=SkillName.CONTINUE,
            candidate_names=context.candidate_names,
            settings=settings,
        )
    return result, (time.perf_counter() - started) * 1000.0


def _dispatch_selected_action(
    context: _SavedDecision,
    skill_name: str,
    controller_config: Any,
    action_space: Any,
) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    controller = deepcopy(context.controller_before_command)
    if skill_name == SkillName.CONTINUE.value:
        action = controller.act(context.current_state)
    else:
        skill = RecoverySkill(
            SkillName(skill_name),
            controller,
            action_space,
            context.current_state.object_relative_position,
            context.current_state,
        )
        action = skill.act(context.current_state, context.remaining_steps)
    result = np.asarray(action, dtype=np.float32)
    if result.shape != (4,) or not np.isfinite(result).all() or np.any(result < -1.000001) or np.any(result > 1.000001):
        raise PlannerLatencyError("Selected skill did not dispatch a finite action within the pinned bounds.")
    return result, (time.perf_counter() - started) * 1000.0


def _make_key(model: str, horizon: int, skill_count: int) -> tuple[str, int, int]:
    return model, horizon, skill_count


def _summarize_measurements(
    rows: Sequence[Mapping[str, Any]],
    warning_times: Sequence[float],
    warning_by_case: Mapping[str, float],
) -> dict[str, Any]:
    groups: dict[tuple[str, int, int], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[_make_key(str(row["model"]), int(row["horizon_steps"]), int(row["eligible_skill_count"]))].append(row)
    summaries: list[dict[str, Any]] = []
    for (model, horizon, skill_count), group in sorted(groups.items()):
        ref_decisions = [float(item["reference_decision_ms"]) for item in group]
        opt_decisions = [float(item["optimized_decision_ms"]) for item in group]
        ref_complete = [float(item["reference_complete_decision_ms"]) for item in group]
        opt_complete = [float(item["optimized_complete_decision_ms"]) for item in group]
        ref_steps = [float(value) for item in group for value in item["reference_model_step_ms"]]
        opt_steps = [float(value) for item in group for value in item["optimized_timing"]["model_step_ms"]]
        opt_rollout_steps = [float(value) for item in group for value in item["optimized_timing"]["step_batch_ms"]]
        warning_group = [warning_by_case[str(item["case_id"])] for item in group]
        stage_names = (
            "copying_ms",
            "history_preparation_ms",
            "controller_expansion_ms",
            "tensor_conversion_ms",
            "model_inference_ms",
            "state_reconstruction_ms",
            "scoring_ms",
            "ranking_ms",
        )
        optimized_stages = {
            name: _percentiles([float(item["optimized_timing"][name]) for item in group]) for name in stage_names
        }
        summaries.append(
            {
                "model": model,
                "selection_horizon_steps": horizon,
                "eligible_skill_count": skill_count,
                "decision_contexts": len(group),
                "reference_decision": _percentiles(ref_decisions),
                "optimized_decision": _percentiles(opt_decisions),
                "reference_complete_decision": _percentiles(ref_complete),
                "optimized_complete_decision": _percentiles(opt_complete),
                "reference_model_step": _percentiles(ref_steps),
                "optimized_model_batch_step": _percentiles(opt_steps),
                "reference_rollout_transition_step": _percentiles(ref_steps),
                "optimized_rollout_step_batch": _percentiles(opt_rollout_steps),
                "warning_inference": _percentiles(warning_group),
                "optimized_stage_decision_percentiles": optimized_stages,
                "decision_choice_changes": sum(bool(item["decision_changed"]) for item in group),
                "maximum_cost_component_absolute_delta": max(float(item["maximum_cost_component_absolute_delta"]) for item in group),
            }
        )
    overall: list[dict[str, Any]] = []
    model_horizon_pairs = sorted({(str(item["model"]), int(item["horizon_steps"])) for item in rows})
    for model, horizon in model_horizon_pairs:
        group = [item for item in rows if item["model"] == model and item["horizon_steps"] == horizon]
        overall.append(
            {
                "model": model,
                "selection_horizon_steps": horizon,
                "decision_contexts": len(group),
                "reference_decision": _percentiles([float(item["reference_decision_ms"]) for item in group]),
                "optimized_decision": _percentiles([float(item["optimized_decision_ms"]) for item in group]),
                "reference_complete_decision": _percentiles([float(item["reference_complete_decision_ms"]) for item in group]),
                "optimized_complete_decision": _percentiles([float(item["optimized_complete_decision_ms"]) for item in group]),
                "reference_model_step": _percentiles([float(value) for item in group for value in item["reference_model_step_ms"]]),
                "optimized_model_batch_step": _percentiles([float(value) for item in group for value in item["optimized_timing"]["model_step_ms"]]),
                "reference_rollout_transition_step": _percentiles([float(value) for item in group for value in item["reference_model_step_ms"]]),
                "optimized_rollout_step_batch": _percentiles([float(value) for item in group for value in item["optimized_timing"]["step_batch_ms"]]),
                "warning_inference": _percentiles([float(warning_by_case[str(item["case_id"])]) for item in group]),
                "decision_choice_changes": sum(bool(item["decision_changed"]) for item in group),
            }
        )
    return {
        "deadline_ms": CONTROL_PERIOD_S * 1000.0,
        "groups": summaries,
        "overall_by_model_and_horizon": overall,
        "warning_inference_all_contexts": _percentiles(warning_times),
    }


def _stage_profile_samples(
    *,
    contexts: Sequence[_SavedDecision],
    predictors: Mapping[str, Any],
    rankers: Mapping[str, BatchedCounterfactualRanker],
    action_space: Any,
    base_settings: PlannerSettings,
    horizons: Sequence[int],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for model_name, predictor in predictors.items():
        grouped: dict[int, _SavedDecision] = {}
        for context in contexts:
            grouped.setdefault(len(context.candidate_names), context)
        for horizon in horizons:
            settings = replace(base_settings, short_horizon_steps=min(10, horizon), selection_horizon_steps=horizon)
            for count, context in sorted(grouped.items()):
                reference, reference_stages = _reference_line_profile(
                    lambda: _decision_call(
                        context=context,
                        predictor=predictor,
                        action_space=action_space,
                        settings=settings,
                        optimized_ranker=None,
                    )[0]
                )
                optimized_timing = _empty_timing()
                optimized, _ = _decision_call(
                    context=context,
                    predictor=predictor,
                    action_space=action_space,
                    settings=settings,
                    optimized_ranker=rankers[model_name],
                    timing=optimized_timing,
                )
                output.append(
                    {
                        "model": model_name,
                        "selection_horizon_steps": horizon,
                        "eligible_skill_count": count,
                        "case_id": context.case_id,
                        "reference_chosen_skill": reference.chosen_skill,
                        "optimized_chosen_skill": optimized.chosen_skill,
                        "reference_source_line_profile_ms": {
                            **reference_stages,
                            "model_inference_predict_step_total_ms": reference_stages["model_inference_ms"],
                            "model_inference_exclusive_tensor_conversion_ms": max(
                                0.0,
                                reference_stages["model_inference_ms"] - reference_stages["tensor_conversion_ms"],
                            ),
                        },
                        "optimized_stage_profile_ms": {
                            key: optimized_timing[key]
                            for key in (
                                "copying_ms",
                                "history_preparation_ms",
                                "controller_expansion_ms",
                                "tensor_conversion_ms",
                                "model_inference_ms",
                                "state_reconstruction_ms",
                                "scoring_ms",
                                "ranking_ms",
                            )
                        },
                        "reference_line_profile_is_instrumented_not_latency_percentile": True,
                    }
                )
    return output


def _horizon_branch_comparison(
    rows: Sequence[Mapping[str, Any]],
    branch_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    decisions = {
        (str(row["model"]), int(row["horizon_steps"]), str(row["case_id"])): row
        for row in rows
    }
    branches = {
        (
            str(row.get("root_scene_id")),
            str(row.get("condition")),
            int(row.get("checkpoint_state_index", -1)),
            str(row.get("skill")),
        ): row
        for row in branch_rows
        if row.get("cohort") == "validation" and row.get("branch_type") == "privileged_offline_evaluator_only"
    }
    pairs: list[dict[str, Any]] = []
    for base in rows:
        if base["model"] != "mlp" or base["cohort"] != "validation" or int(base["horizon_steps"]) != 10:
            continue
        if int(base["state_index"]) not in {24, 26, 28, 29}:
            continue
        other = decisions.get(("mlp", 30, str(base["case_id"])))
        if other is None:
            continue
        root, condition, state_index = str(base["root_scene_id"]), str(base["condition"]), int(base["state_index"])
        skill_10, skill_30 = str(base["reference_chosen_skill"]), str(other["reference_chosen_skill"])
        outcome_10 = branches.get((root, condition, state_index, skill_10))
        outcome_30 = branches.get((root, condition, state_index, skill_30))
        if outcome_10 is None or outcome_30 is None:
            continue
        pairs.append(
            {
                "root_scene_id": root,
                "condition": condition,
                "state_index": state_index,
                "horizon_10_skill": skill_10,
                "horizon_10_branch_success": bool(outcome_10.get("study_success")),
                "horizon_30_skill": skill_30,
                "horizon_30_branch_success": bool(outcome_30.get("study_success")),
                "selected_skill_changed": skill_10 != skill_30,
            }
        )
    return {
        "source": "saved privileged evaluator forks at identical validation snapshots; used only after action ranking",
        "unit_of_analysis": "checkpoint branch choice, not independent episode or deployable closed-loop policy",
        "paired_checkpoint_count": len(pairs),
        "distinct_validation_roots": len({row["root_scene_id"] for row in pairs}),
        "horizon_10_selected_branch_successes": sum(bool(row["horizon_10_branch_success"]) for row in pairs),
        "horizon_30_selected_branch_successes": sum(bool(row["horizon_30_branch_success"]) for row in pairs),
        "selected_skill_changes": sum(bool(row["selected_skill_changed"]) for row in pairs),
        "paired_checkpoints": pairs,
        "selection_horizon_10_is_a_behavior_change_not_an_exact_optimization": True,
    }


def run_latency_study(
    *,
    project_root: Path = PROJECT_ROOT,
    input_directory: Path = PROJECT_ROOT / DEFAULT_INPUT,
    output_directory: Path | None = None,
    config_path: Path = DEFAULT_CONFIG,
    profile: str = "pilot",
) -> Path:
    """Profile frozen reference vs batched ranker on existing traces; creates no simulator environments."""
    root = Path(project_root).resolve()
    source = Path(input_directory)
    if not source.is_absolute():
        source = root / source
    source = source.resolve()
    if root not in source.parents:
        raise PlannerLatencyError("Latency input run must be inside this checkout.")
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = root / config_file
    config_file = config_file.resolve()
    try:
        config = tomllib.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise PlannerLatencyError(f"Latency config is absent or malformed: {error}") from error
    latency = config.get("latency", {})
    if latency.get("schema_id") != LATENCY_SCHEMA_ID or profile not in config.get("profiles", {}):
        raise PlannerLatencyError("Unsupported latency schema or profile.")
    thread_settings = _set_single_cpu_thread()

    from rewind.study.planner_diagnosis import _load_frozen_inputs

    (
        _environment_config,
        controller_config,
        protocol,
        mlp_predictor,
        risk_checkpoint,
        risk_networks,
        base_settings,
        frozen_provenance,
    ) = _load_frozen_inputs(root)
    split_sha = str(frozen_provenance["training_split_sha256"])
    gru_relative = str(config.get("models", {}).get("gru_checkpoint", ""))
    gru_path = (root / gru_relative).resolve()
    if root not in gru_path.parents or not gru_path.is_file():
        raise PlannerLatencyError(f"Configured GRU checkpoint is missing or outside the checkout: {gru_relative}.")
    gru_predictor, gru_checkpoint = load_predictor(gru_path)
    if gru_predictor.model_type != "gru" or gru_checkpoint.get("frozen_split_checksum_sha256") != split_sha:
        raise PlannerLatencyError("GRU checkpoint type/split provenance does not match the frozen MLP protocol.")
    if gru_checkpoint.get("official_test_roots_loaded") is True:
        raise PlannerLatencyError("GRU checkpoint reports that official test roots were loaded.")
    predictors = {"mlp": mlp_predictor, "gru": gru_predictor}
    rankers = {name: BatchedCounterfactualRanker(value) for name, value in predictors.items()}
    action_space = gym.spaces.Box(
        low=np.asarray(mlp_predictor.action_low, dtype=np.float32),
        high=np.asarray(mlp_predictor.action_high, dtype=np.float32),
        dtype=np.float32,
    )
    controller_config = load_controller_config(root / str(protocol["environment"]["controller_config"]))
    checkpoint_indices = tuple(int(value) for value in latency["checkpoint_state_indices"])
    contexts, source_provenance, decision_ledger_path, branch_outcomes_path = _load_saved_decisions(
        input_directory=source,
        controller_config=controller_config,
        checkpoint_indices=checkpoint_indices,
    )
    maximum = int(config["profiles"][profile]["maximum_decisions"])
    if maximum > 0:
        contexts = contexts[:maximum]
    if profile == "pilot" and len(contexts) < int(latency["required_pilot_decisions"]):
        raise PlannerLatencyError(
            f"Pilot has only {len(contexts)} representative saved decision contexts; "
            f"requires {latency['required_pilot_decisions']} where feasible."
        )

    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex
    if output_directory is None:
        output = root / "artifacts" / "runs" / f"finish03-planner-latency-{run_id}"
    else:
        output = Path(output_directory)
        if not output.is_absolute():
            output = root / output
        output = output.resolve()
    if root not in output.parents or output.exists():
        raise PlannerLatencyError("Latency output must be a new directory inside this checkout; refusing overwrite/outside paths.")
    output.mkdir(parents=True, exist_ok=False)
    input_model_info = {
        "mlp": {
            "path": frozen_provenance["dynamics_checkpoint"],
            "sha256": frozen_provenance["dynamics_checkpoint_sha256"],
            "training_run": protocol["models"]["dynamics_training_run"],
            "split_sha256": split_sha,
        },
        "gru": {
            "path": str(gru_path.relative_to(root)),
            "sha256": _sha256_file(gru_path),
            "training_run": gru_checkpoint.get("training_run_id"),
            "split_sha256": gru_checkpoint.get("frozen_split_checksum_sha256"),
        },
        "risk": {
            "path": frozen_provenance["risk_checkpoint"],
            "sha256": frozen_provenance["risk_checkpoint_sha256"],
            "model": str(protocol["warning"]["model"]),
        },
    }
    manifest: dict[str, Any] = {
        "schema_id": LATENCY_SCHEMA_ID,
        "run_id": run_id,
        "status": "RUNNING",
        "started_at_utc": now.isoformat(),
        "profile": profile,
        "project_head": _git_head(root),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "thread_settings": thread_settings,
        "control_deadline_ms": float(latency["control_period_ms"]),
        "source_run": str(source.relative_to(root)),
        "source_provenance": source_provenance,
        "frozen_input_check": frozen_provenance["frozen_input_check"],
        "checkpoint_provenance": input_model_info,
        "decision_context_count": len(contexts),
        "unique_roots": len({context.root_scene_id for context in contexts}),
        "condition_counts": {
            name: sum(context.condition == name for context in contexts) for name in sorted({context.condition for context in contexts})
        },
        "checkpoint_state_indices": list(checkpoint_indices),
        "sealed_roots_opened": False,
        "simulator_environments_created": 0,
        "predictive_path_uses_future_observations": False,
        "predictive_path_uses_future_actions": False,
        "predictive_path_uses_privileged_branch_outcomes": False,
        "deadline_dispatch": {
            "max_wait_budget_ms": float(latency["deadline_wait_budget_ms"]),
            "bounded_queue_capacity": 1,
            "synchronous_fallback_claim": False,
            "separate_opt_in_dispatch_helper": True,
        },
    }
    _write_json(output / "run-manifest.json", manifest)

    horizons = tuple(int(value) for value in latency["horizons_steps"])
    warmup_count = min(int(latency["warmup_decisions"]), len(contexts))
    measurement_rows: list[dict[str, Any]] = []
    warning_times: list[float] = []
    warning_by_case: dict[str, float] = {}
    warning_values: dict[str, float] = {}
    warning_model = str(protocol["warning"]["model"])
    for context in contexts[:warmup_count]:
        predict_risk_step(
            risk_checkpoint,
            risk_networks,
            warning_model,
            context.observations_through_current,
            context.requested_actions_before_current,
        )
    for context in contexts:
        started = time.perf_counter()
        probability = predict_risk_step(
            risk_checkpoint,
            risk_networks,
            warning_model,
            context.observations_through_current,
            context.requested_actions_before_current,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        warning_values[context.case_id] = float(probability)
        warning_times.append(elapsed_ms)
        warning_by_case[context.case_id] = elapsed_ms

    # Warm both paths on the same recorded public contexts; these calls do not enter the timing sample.
    for model_name, predictor in predictors.items():
        for horizon in horizons:
            settings = replace(base_settings, short_horizon_steps=min(10, horizon), selection_horizon_steps=horizon)
            for context in contexts[:warmup_count]:
                _decision_call(
                    context=context,
                    predictor=predictor,
                    action_space=action_space,
                    settings=settings,
                    optimized_ranker=None,
                )
                _decision_call(
                    context=context,
                    predictor=predictor,
                    action_space=action_space,
                    settings=settings,
                    optimized_ranker=rankers[model_name],
                )

    for model_name, predictor in predictors.items():
        for horizon in horizons:
            settings = replace(base_settings, short_horizon_steps=min(10, horizon), selection_horizon_steps=horizon)
            for index, context in enumerate(contexts):
                observation_history, action_history = context.predictor_history(predictor.history_length)
                if index % 2 == 0:
                    reference_step_times: list[float] = []
                    reference, reference_ms = _decision_call(
                        context=context,
                        predictor=predictor,
                        action_space=action_space,
                        settings=settings,
                        optimized_ranker=None,
                        reference_step_times=reference_step_times,
                    )
                    optimized_timing = _empty_timing()
                    optimized, optimized_ms = _decision_call(
                        context=context,
                        predictor=predictor,
                        action_space=action_space,
                        settings=settings,
                        optimized_ranker=rankers[model_name],
                        timing=optimized_timing,
                    )
                else:
                    optimized_timing = _empty_timing()
                    optimized, optimized_ms = _decision_call(
                        context=context,
                        predictor=predictor,
                        action_space=action_space,
                        settings=settings,
                        optimized_ranker=rankers[model_name],
                        timing=optimized_timing,
                    )
                    reference_step_times = []
                    reference, reference_ms = _decision_call(
                        context=context,
                        predictor=predictor,
                        action_space=action_space,
                        settings=settings,
                        optimized_ranker=None,
                        reference_step_times=reference_step_times,
                    )
                reference_costs = {row.skill: row for row in reference.candidates}
                optimized_costs = {row.skill: row for row in optimized.candidates}
                if set(reference_costs) != set(optimized_costs):
                    raise PlannerLatencyError(f"Candidate eligibility differs between reference and v2 for {context.case_id}.")
                if reference.fallback_used != optimized.fallback_used:
                    raise PlannerLatencyError(f"Reference/v2 fallback behavior differs for {context.case_id}.")
                cost_deltas = []
                for skill, expected in reference_costs.items():
                    actual = optimized_costs[skill]
                    for expected_terms, actual_terms in (
                        (expected.short_horizon_terms, actual.short_horizon_terms),
                        (expected.selection_horizon_terms, actual.selection_horizon_terms),
                    ):
                        if set(expected_terms) != set(actual_terms):
                            raise PlannerLatencyError(f"Cost term names differ for {context.case_id} / {skill}.")
                        cost_deltas.extend(
                            abs(float(expected_terms[name]) - float(actual_terms[name])) for name in expected_terms
                        )
                maximum_component_delta = max(cost_deltas, default=0.0)
                if maximum_component_delta > 1e-4:
                    raise PlannerLatencyError(
                        f"v2 score changed beyond parity tolerance for {context.case_id} ({model_name}, H={horizon}): "
                        f"{maximum_component_delta:.8g}."
                    )
                if reference.fallback_used:
                    if reference.chosen_skill != optimized.chosen_skill:
                        raise PlannerLatencyError(f"Reference/v2 fallback action differs for {context.case_id}.")
                    tied_best: list[str] = []
                    tie_rule_applied: bool | None = None
                else:
                    reference_order = [row.skill for row in sorted(reference.candidates, key=lambda row: (row.selection_horizon_cost, row.skill))]
                    optimized_order = [row.skill for row in sorted(optimized.candidates, key=lambda row: (row.selection_horizon_cost, row.skill))]
                    if (
                        reference_order != [row.skill for row in reference.candidates]
                        or optimized_order != [row.skill for row in optimized.candidates]
                        or reference_order != optimized_order
                        or reference.short_horizon_winner != optimized.short_horizon_winner
                    ):
                        raise PlannerLatencyError(f"Stable ranking/tie behavior differs for {context.case_id}.")
                    best_cost = min(row.selection_horizon_cost for row in reference.candidates)
                    tied_best = sorted(
                        row.skill for row in reference.candidates if row.selection_horizon_cost == best_cost
                    )
                    tie_rule_applied = reference.chosen_skill == tied_best[0]
                    if not tie_rule_applied:
                        raise PlannerLatencyError(f"Stable lexical tie rule differs for {context.case_id}.")
                selected_action, command_ms = _dispatch_selected_action(
                    context, optimized.chosen_skill, controller_config, action_space
                )
                complete_reference_ms = reference_ms + warning_by_case[context.case_id] + command_ms
                complete_optimized_ms = optimized_ms + warning_by_case[context.case_id] + command_ms
                measurement_rows.append(
                    {
                        "case_id": context.case_id,
                        "root_scene_id": context.root_scene_id,
                        "cohort": context.cohort,
                        "condition": context.condition,
                        "state_index": context.state_index,
                        "model": model_name,
                        "horizon_steps": horizon,
                        "remaining_steps": context.remaining_steps,
                        "eligible_skill_count": len(context.candidate_names),
                        "eligible_skills": [name.value for name in context.candidate_names],
                        "warning_probability_at_current_pre_action_state": warning_values[context.case_id],
                        "warning_ms": warning_by_case[context.case_id],
                        "reference_decision_ms": reference_ms,
                        "optimized_decision_ms": optimized_ms,
                        "reference_complete_decision_ms": complete_reference_ms,
                        "optimized_complete_decision_ms": complete_optimized_ms,
                        "reference_model_step_ms": reference_step_times,
                        "optimized_timing": optimized_timing,
                        "reference_chosen_skill": reference.chosen_skill,
                        "optimized_chosen_skill": optimized.chosen_skill,
                        "reference_short_horizon_winner": reference.short_horizon_winner,
                        "optimized_short_horizon_winner": optimized.short_horizon_winner,
                        "reference_fallback_used": reference.fallback_used,
                        "reference_fallback_reason": reference.fallback_reason,
                        "optimized_fallback_used": optimized.fallback_used,
                        "optimized_fallback_reason": optimized.fallback_reason,
                        "decision_changed": reference.chosen_skill != optimized.chosen_skill,
                        "candidate_order_reference": [row.skill for row in reference.candidates],
                        "candidate_order_optimized": [row.skill for row in optimized.candidates],
                        "candidate_costs_reference": [asdict(row) for row in reference.candidates],
                        "candidate_costs_optimized": [asdict(row) for row in optimized.candidates],
                        "maximum_cost_component_absolute_delta": maximum_component_delta,
                        "selection_tie_rule": str(latency["candidate_tie_rule"]),
                        "best_cost_tied_skills": tied_best,
                        "tie_rule_applied": tie_rule_applied,
                        "selected_command": selected_action.tolist(),
                        "command_dispatch_ms": command_ms,
                        "controller_replay_max_action_error": context.controller_replay_max_action_error,
                        "model_history_shape": list(observation_history.shape),
                        "previous_command_history_shape": list(action_history.shape),
                        "predictor_received_only_prefix_through_state": True,
                        "predictor_received_future_commands": False,
                        "privileged_outcomes_read_after_ranking_only": True,
                    }
                )

    stage_profiles = _stage_profile_samples(
        contexts=contexts,
        predictors=predictors,
        rankers=rankers,
        action_space=action_space,
        base_settings=base_settings,
        horizons=horizons,
    )

    decision_tmp = output / ".decision-pairs.jsonl.tmp"
    decision_tmp.write_text(
        "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in measurement_rows),
        encoding="utf-8",
    )
    os.replace(decision_tmp, output / "decision-pairs.jsonl")
    # These are read only after all reference/v2 rankings have been persisted.
    decision_ledger = _read_jsonl(decision_ledger_path)
    branch_rows = _read_jsonl(branch_outcomes_path)
    source_provenance["decision_ledger_sha256"] = _sha256_file(decision_ledger_path)
    source_provenance["privileged_branch_outcomes_sha256_post_ranking"] = _sha256_file(branch_outcomes_path)
    ledger_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in decision_ledger:
        if (
            row.get("policy") == "D"
            and row.get("condition") == "familiar_disturbed"
            and int(row.get("state_index", -1)) == 26
        ):
            ledger_by_key[(str(row["root_scene_id"]), str(row["condition"]), int(row["state_index"]))] = row
    reference_rows = {
        (str(row["root_scene_id"]), str(row["condition"]), int(row["state_index"])): row
        for row in measurement_rows
        if row["model"] == "mlp" and row["horizon_steps"] == 30
    }
    archived_parity: list[dict[str, Any]] = []
    for key, archived in sorted(ledger_by_key.items()):
        current = reference_rows.get(key)
        if current is None:
            continue
        archived_candidates = {
            str(item.get("skill")): item for item in archived.get("candidate_cost_terms", [])
        }
        current_candidates = {item["skill"]: item for item in current["candidate_costs_reference"]}
        shared = set(archived_candidates) & set(current_candidates)
        deltas = [
            abs(
                float(archived_candidates[name].get("selection_horizon_cost", math.nan))
                - float(current_candidates[name].get("selection_horizon_cost", math.nan))
            )
            for name in shared
        ]
        archived_parity.append(
            {
                "root_scene_id": key[0],
                "condition": key[1],
                "state_index": key[2],
                "archived_skill": archived.get("proposed_skill"),
                "recomputed_reference_skill": current["reference_chosen_skill"],
                "eligible_set_match": set(archived_candidates) == set(current_candidates),
                "maximum_selection_cost_delta": max(deltas, default=None),
                "matches_within_1e-4": bool(
                    set(archived_candidates) == set(current_candidates)
                    and deltas
                    and max(deltas) <= 1e-4
                    and archived.get("proposed_skill") == current["reference_chosen_skill"]
                ),
            }
        )

    # Privileged fork outcomes are joined only after all candidate decisions have been recorded.
    branch_comparison = _horizon_branch_comparison(measurement_rows, branch_rows)
    decisions_by_model_horizon_case = {
        (str(row["model"]), int(row["horizon_steps"]), str(row["case_id"])): str(row["reference_chosen_skill"])
        for row in measurement_rows
    }
    horizon_changes_by_model = {
        model_name: sum(
            decisions_by_model_horizon_case.get((model_name, 10, context.case_id))
            != decisions_by_model_horizon_case.get((model_name, 30, context.case_id))
            for context in contexts
        )
        for model_name in predictors
    }
    summary = _summarize_measurements(measurement_rows, warning_times, warning_by_case)
    reference_total = [float(row["reference_decision_ms"]) for row in measurement_rows]
    optimized_total = [float(row["optimized_decision_ms"]) for row in measurement_rows]
    reference_complete_total = [float(row["reference_complete_decision_ms"]) for row in measurement_rows]
    optimized_complete_total = [float(row["optimized_complete_decision_ms"]) for row in measurement_rows]
    v2_timing_stage_names = (
        "copying_ms",
        "history_preparation_ms",
        "controller_expansion_ms",
        "tensor_conversion_ms",
        "model_inference_ms",
        "state_reconstruction_ms",
        "scoring_ms",
        "ranking_ms",
    )
    any_optimized_over_deadline = any(
        item["optimized_complete_decision"]["p95_ms"] is None
        or item["optimized_complete_decision"]["p95_ms"] > CONTROL_PERIOD_S * 1000.0
        for item in summary["overall_by_model_and_horizon"]
    )
    report = {
        "schema_id": LATENCY_SCHEMA_ID,
        "status": (
            "SMOKE_ONLY"
            if len(contexts) < int(latency["required_pilot_decisions"])
            else "PARTIAL_OFFLINE_LATENCY"
            if any_optimized_over_deadline
            else "PASS_SOFTWARE_LATENCY_PROFILE"
        ),
        "analysis_scope": "CPU latency and deterministic parity on the saved development traces named by source_run; no simulator calls or new outcomes",
        "source_run": str(source.relative_to(root)),
        "historical_phase09_planner_reference_ms": {"p50_ms": 79.17, "p95_ms": 122.13, "control_period_ms": CONTROL_PERIOD_S * 1000.0},
        "historical_reference_workload_note": "This is the Phase 09 report's historical D timing; the CI plan-demo measurement was a different workload and is not mixed into this comparison.",
        "decision_latency_all_models_horizons": _percentiles(reference_total),
        "decision_latency_v2_all_models_horizons": _percentiles(optimized_total),
        "complete_decision_latency_including_warning_and_command": {
            "scope": "risk forecast + ranker decision + cloned selected-skill command; synchronous measured path",
            "reference": _percentiles(reference_complete_total),
            "optimized": _percentiles(optimized_complete_total),
        },
        "optimization_speedup_p50_ratio": (
            _percentiles(reference_total)["p50_ms"] / _percentiles(optimized_total)["p50_ms"]
            if _percentiles(optimized_total)["p50_ms"] else None
        ),
        "measurements": summary,
        "warning_model": {
            "model": warning_model,
            "purpose": "separately timed baseline-continuation risk forecast; not a recovery-success probability",
            "summary": _percentiles(warning_times),
        },
        "command_dispatch": {
            "scope": "cloned selected-skill first command only; excluded from rank decision timing",
            "summary": _percentiles([float(row["command_dispatch_ms"]) for row in measurement_rows]),
            "reactive_fallback_available_before_wait": True,
            "dispatch_guard_wait_budget_ms": float(latency["deadline_wait_budget_ms"]),
        },
        "parity": {
            "reference_vs_v2_context_model_horizon_comparisons": len(measurement_rows),
            "candidate_eligibility_mismatches": 0,
            "cost_component_tolerance": 1e-4,
            "maximum_cost_component_absolute_delta": max(
                (float(row["maximum_cost_component_absolute_delta"]) for row in measurement_rows), default=0.0
            ),
            "selection_changes": sum(bool(row["decision_changed"]) for row in measurement_rows),
            "matched_safe_fallback_decisions": sum(bool(row["reference_fallback_used"]) for row in measurement_rows),
            "archived_finish02_D_checkpoint_comparisons": len(archived_parity),
            "archived_finish02_D_matches": sum(bool(row["matches_within_1e-4"]) for row in archived_parity),
            "archived_finish02_D_checks": archived_parity,
            "tie_rule": str(latency["candidate_tie_rule"]),
            "same_horizon_v2_is_exact_optimization": True,
        },
        "horizon_quality_tradeoff": branch_comparison,
        "reference_stage_profiles": stage_profiles,
        "v2_stage_component_percentiles": {
            name: _percentiles([float(row["optimized_timing"][name]) for row in measurement_rows])
            for name in v2_timing_stage_names
        },
        "controller_model_step_summary": {
            "reference_predict_step": _percentiles(
                [float(value) for row in measurement_rows for value in row["reference_model_step_ms"]]
            ),
            "v2_batched_network_forward": _percentiles(
                [float(value) for row in measurement_rows for value in row["optimized_timing"]["model_step_ms"]]
            ),
            "v2_batch_rollout_step": _percentiles(
                [float(value) for row in measurement_rows for value in row["optimized_timing"]["step_batch_ms"]]
            ),
            "timing_sample_definition": "Each sample is one dependent rollout timestep (or one batch network forward); decision samples span the complete rank call.",
        },
        "behavioral_changes": {
            "same_horizon_candidate_decision_changes": sum(bool(row["decision_changed"]) for row in measurement_rows),
            "10_vs_30_step_decision_changes_by_model": horizon_changes_by_model,
            "10_vs_30_step_decision_changes_total": sum(horizon_changes_by_model.values()),
            "shorter_horizon_interpretation": "10-step selection is a separate behavior ablation; it is not claimed as a parity-preserving latency optimization.",
        },
        "coverage": {
            "decision_contexts_per_model_horizon": len(contexts),
            "unique_root_scenes": len({context.root_scene_id for context in contexts}),
            "decision_points_per_saved_trace": list(checkpoint_indices),
            "warmup_calls_per_model_horizon": warmup_count,
            "profiling_excludes": ["simulator", "video", "rendering", "artifact recording"],
            "profiling_includes": ["ranker controller expansion", "candidate cloning", "neural prediction", "cost scoring", "ranking", "separately timed warning and command dispatch"],
        },
        "limitations": [
            "This is a finite saved-trace CPU measurement on one Windows laptop, not a hard-real-time guarantee.",
            "The deadline dispatcher is an opt-in helper and is not wired into the legacy plan-demo or default planner.",
            "A reactive fallback action is selected immediately on late/error paths; the helper does not wait synchronously for late model work.",
            "The 10-step branch comparison reuses offline privileged forks at repeated validation checkpoints and is not an independent closed-loop episode comparison.",
        ],
    }
    _write_json(output / "planner-latency-report.json", report)
    _write_json(output / "source-provenance.json", source_provenance)
    _write_json(output / "archived-decision-parity.json", {"rows": archived_parity})
    _write_json(output / "horizon-branch-comparison.json", branch_comparison)
    _write_json(output / "stage-profiles.json", {"reference_line_profile": stage_profiles})
    manifest.update(
        {
            "status": report["status"],
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "report_path": str((output / "planner-latency-report.json").relative_to(root)),
            "decision_pairs_path": str((output / "decision-pairs.jsonl").relative_to(root)),
            "decision_pair_count": len(measurement_rows),
            "reference_decision_p95_ms": _percentiles(reference_total)["p95_ms"],
            "optimized_decision_p95_ms": _percentiles(optimized_total)["p95_ms"],
            "optimized_complete_decision_p95_ms": _percentiles(optimized_complete_total)["p95_ms"],
            "optimized_decision_deadline_misses": _percentiles(optimized_total)["missed_deadlines"],
            "optimized_complete_decision_deadline_misses": _percentiles(optimized_complete_total)["missed_deadlines"],
        }
    )
    _write_json(output / "run-manifest.json", manifest)
    return output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Profile the Study-v2 batched planner on saved development traces only.")
    parser.add_argument("--profile", choices=("smoke", "pilot"), default="pilot")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        output = run_latency_study(
            project_root=PROJECT_ROOT,
            input_directory=args.input,
            output_directory=args.output,
            config_path=args.config,
            profile=args.profile,
        )
    except Exception as error:
        print(f"Planner latency study: FAIL ({type(error).__name__}: {error})", file=sys.stderr)
        return 1
    print(f"Planner latency study: {json.loads((output / 'planner-latency-report.json').read_text(encoding='utf-8'))['status']}")
    print(f"Report: {output.relative_to(PROJECT_ROOT)}")
    return 0


__all__ = [
    "BatchedCounterfactualRanker",
    "DeadlineAction",
    "DeadlineAwareActionDispatch",
    "PlannerLatencyError",
    "RequestTag",
    "rank_counterfactual_actions",
    "run_latency_study",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())