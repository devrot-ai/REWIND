from __future__ import annotations

from collections import deque
from typing import Any, Mapping

import gymnasium as gym
import numpy as np

from rewind.control_config import ControllerConfig
from rewind.controller import Stage, ScriptedFetchController
from rewind.disturbance import DisturbanceEvent, DisturbanceExecutor
from rewind.episode_store import FEATURE_COUNT, feature_vector
from rewind.recovery import RecoverySkill, SkillName
from rewind.state import FetchState

SKILL_ACTIONS = tuple(SkillName)
SKILL_PHASES = ("idle", "continue", "stabilize", "settle", "approach_above", "open", "descend", "close", "lift")
HISTORY_LENGTH = 8
TRIGGER_DISPLACEMENT_M = 0.025
TRIGGER_SUSTAIN_STEPS = 3
TRIGGER_COOLDOWN_STEPS = 15
INTERVENTION_COOLDOWN_STEPS = 10
MAXIMUM_INTERVENTIONS = 2
STUDY_HOLD_STEPS = 5


def _one_hot(names: tuple[str, ...], value: str) -> np.ndarray:
    result = np.zeros(len(names), dtype=np.int8)
    try:
        result[names.index(value)] = 1
    except ValueError as error:
        raise ValueError(f"Unknown selector phase {value!r}.") from error
    return result


class SkillSelectorEnv(gym.Wrapper):
    """High-level discrete-skill interface over the frozen low-level Fetch controller.

    The wrapper advances exactly one environment control transition per call. Skills
    persist until their own completion/timeout; policy choices are enabled only at
    the Phase 09 relative-motion trigger and its fixed one-step decision interval.
    """

    def __init__(
        self,
        environment: gym.Env,
        controller_config: ControllerConfig,
        *,
        max_episode_steps: int = 100,
        control_period_s: float | None = None,
        goal_threshold_m: float | None = None,
        event: DisturbanceEvent | None = None,
        history_length: int = HISTORY_LENGTH,
        decision_interval_steps: int = 1,
        maximum_interventions: int = MAXIMUM_INTERVENTIONS,
        intervention_cooldown_steps: int = INTERVENTION_COOLDOWN_STEPS,
        intervention_cost: float = 0.01,
    ) -> None:
        super().__init__(environment)
        if isinstance(max_episode_steps, bool) or not isinstance(max_episode_steps, int) or max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be a positive integer.")
        if isinstance(history_length, bool) or not isinstance(history_length, int) or history_length <= 0:
            raise ValueError("history_length must be a positive integer.")
        if isinstance(decision_interval_steps, bool) or not isinstance(decision_interval_steps, int) or decision_interval_steps <= 0:
            raise ValueError("decision_interval_steps must be a positive integer.")
        if isinstance(maximum_interventions, bool) or not isinstance(maximum_interventions, int) or maximum_interventions < 0:
            raise ValueError("maximum_interventions must be a non-negative integer.")
        if isinstance(intervention_cooldown_steps, bool) or not isinstance(intervention_cooldown_steps, int) or intervention_cooldown_steps < 0:
            raise ValueError("intervention_cooldown_steps must be a non-negative integer.")
        if not np.isfinite(intervention_cost) or intervention_cost < 0:
            raise ValueError("intervention_cost must be finite and non-negative.")
        if not isinstance(environment.action_space, gym.spaces.Box) or tuple(environment.action_space.shape) != (4,):
            raise ValueError("SkillSelectorEnv requires the four-dimensional Fetch continuous action space.")

        simulator = environment.unwrapped
        self.control_period_s = float(simulator.dt if control_period_s is None else control_period_s)
        self.goal_threshold_m = float(
            simulator.distance_threshold if goal_threshold_m is None else goal_threshold_m
        )
        if not np.isfinite(self.control_period_s) or self.control_period_s <= 0:
            raise ValueError("control_period_s must be finite and positive.")
        if not np.isfinite(self.goal_threshold_m) or self.goal_threshold_m <= 0:
            raise ValueError("goal_threshold_m must be finite and positive.")

        self.controller_config = controller_config
        self.max_episode_steps = max_episode_steps
        self.event = event
        self.history_length = history_length
        self.decision_interval_steps = decision_interval_steps
        self.maximum_interventions = maximum_interventions
        self.intervention_cooldown_steps = intervention_cooldown_steps
        self.intervention_cost = float(intervention_cost)
        self.action_space = gym.spaces.Discrete(len(SKILL_ACTIONS))
        self.observation_space = gym.spaces.Dict(
            {
                "history": gym.spaces.Box(
                    low=-np.inf, high=np.inf, shape=(history_length, FEATURE_COUNT), dtype=np.float32
                ),
                "history_valid_mask": gym.spaces.MultiBinary(history_length),
                "previous_requested_actions": gym.spaces.Box(
                    low=-1.0, high=1.0, shape=(history_length, 4), dtype=np.float32
                ),
                "command_history_valid_mask": gym.spaces.MultiBinary(history_length),
                "controller_stage": gym.spaces.MultiBinary(len(Stage)),
                "skill_phase": gym.spaces.MultiBinary(len(SKILL_PHASES)),
                "active_skill": gym.spaces.MultiBinary(len(SKILL_ACTIONS)),
                "time_remaining": gym.spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
                "feasibility": gym.spaces.MultiBinary(len(SKILL_ACTIONS)),
                "trigger_active": gym.spaces.MultiBinary(1),
                "intervention_budget": gym.spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
            }
        )
        self._state: FetchState | None = None
        self.controller: ScriptedFetchController | None = None
        self.active_skill: RecoverySkill | None = None
        self.executor: DisturbanceExecutor | None = None
        self._state_history: deque[np.ndarray] = deque(maxlen=history_length)
        self._requested_action_history: deque[np.ndarray] = deque(maxlen=history_length)
        self._trigger_ready = False
        self._trigger_streak = 0
        self._last_trigger_step = -TRIGGER_COOLDOWN_STEPS
        self._last_intervention_step = -intervention_cooldown_steps
        self._step_count = 0
        self._goal_hold_count = 0
        self._native_success = False
        self._intervention_count = 0
        self._trigger_decision_count = 0
        self._invalid_action_count = 0
        self._policy_action_counts = {skill.value: 0 for skill in SKILL_ACTIONS}
        self._skill_start_counts = {skill.value: 0 for skill in SKILL_ACTIONS}
        self._skill_sequence: list[str] = []
        self._handoffs: list[dict[str, Any]] = []
        self._terminal_study_success = False
        self._terminated = False
        self._truncated = False
        self._time_limit_truncated = False
        self._censored = False
        self._initial_goal_lift_m: float | None = None
        self._last_skill = SkillName.CONTINUE

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def current_state(self) -> FetchState:
        if self._state is None:
            raise RuntimeError("The selector environment must be reset before reading its public state.")
        return self._state

    @property
    def current_controller(self) -> ScriptedFetchController:
        if self.controller is None:
            raise RuntimeError("The selector environment must be reset before reading controller memory.")
        return self.controller

    @property
    def episode_metrics(self) -> dict[str, Any]:
        return {
            "environment_steps": self._step_count,
            "study_success": self._terminal_study_success,
            "verified_lift": bool(self.controller and self.controller.has_lifted),
            "native_is_success": self._native_success,
            "intervention_count": self._intervention_count,
            "trigger_decision_count": self._trigger_decision_count,
            "invalid_action_count": self._invalid_action_count,
            "policy_action_counts": dict(self._policy_action_counts),
            "skill_start_counts": dict(self._skill_start_counts),
            "skill_sequence": list(self._skill_sequence),
            "repeated_skill_starts": sum(
                left == right for left, right in zip(self._skill_sequence, self._skill_sequence[1:])
            ),
            "skill_switches": sum(
                left != right for left, right in zip(self._skill_sequence, self._skill_sequence[1:])
            ),
            "handoffs": list(self._handoffs),
            "terminated": self._terminated,
            "truncated": self._truncated,
            "time_limit_truncated": self._time_limit_truncated,
            "censored": self._censored,
            "initial_goal_lift_m": self._initial_goal_lift_m,
            "final_goal_distance_m": (
                None
                if self._state is None
                else float(np.linalg.norm(self._state.object_position - self._state.desired_goal))
            ),
            "failure_stage": None if self.controller is None else self.controller.failure_stage,
            "failure_reason": None if self.controller is None else self.controller.failure_reason,
        }

    def reset(
        self, *, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        observation, info = self.env.reset(seed=seed, options=options)
        self._state = FetchState.from_observation(observation, self.control_period_s)
        self.controller = ScriptedFetchController(
            self.controller_config,
            self._state,
            self.env.action_space,
            self.goal_threshold_m,
        )
        self.active_skill = None
        self.executor = DisturbanceExecutor(
            self.env.unwrapped, self.env.action_space, () if self.event is None else (self.event,)
        )
        self._state_history.clear()
        self._requested_action_history.clear()
        self._state_history.append(feature_vector(self._state))
        self._trigger_ready = False
        self._trigger_streak = 0
        self._last_trigger_step = -TRIGGER_COOLDOWN_STEPS
        self._last_intervention_step = -self.intervention_cooldown_steps
        self._step_count = 0
        self._goal_hold_count = 0
        self._native_success = False
        self._intervention_count = 0
        self._trigger_decision_count = 0
        self._invalid_action_count = 0
        self._policy_action_counts = {skill.value: 0 for skill in SKILL_ACTIONS}
        self._skill_start_counts = {skill.value: 0 for skill in SKILL_ACTIONS}
        self._skill_sequence = []
        self._handoffs = []
        self._terminal_study_success = False
        self._terminated = False
        self._truncated = False
        self._time_limit_truncated = False
        self._censored = False
        self._initial_goal_lift_m = float(self._state.desired_goal[2] - self._state.object_position[2])
        self._last_skill = SkillName.CONTINUE
        return self._build_observation(), dict(info)

    def step(self, action: int) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if self._state is None or self.controller is None or self.executor is None:
            raise RuntimeError("Call reset() before step().")
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)) or not self.action_space.contains(int(action)):
            raise ValueError("High-level action must be an integer skill index in the Discrete action space.")

        action_index = int(action)
        action_mask = self._action_mask()
        invalid_action = not bool(action_mask[action_index])
        if invalid_action:
            self._invalid_action_count += 1
            action_index = 0
        self._policy_action_counts[SKILL_ACTIONS[action_index].value] += 1

        skill_started: str | None = None
        intervention_cost_paid = 0.0
        if self._trigger_ready:
            self._trigger_decision_count += 1
            self._last_trigger_step = self._step_count
            self._trigger_streak = 0
            self._trigger_ready = False
            selected = SKILL_ACTIONS[action_index]
            if selected is not SkillName.CONTINUE:
                self.active_skill = RecoverySkill(
                    selected,
                    self.controller,
                    self.env.action_space,
                    self._state.object_relative_position,
                    self._state,
                )
                skill_started = selected.value
                self._intervention_count += 1
                self._last_intervention_step = self._step_count
                self._skill_start_counts[selected.value] += 1
                self._skill_sequence.append(selected.value)
                self._last_skill = selected
                intervention_cost_paid = self.intervention_cost

        remaining_steps = max(1, self.max_episode_steps - self._step_count)
        if self.active_skill is not None and not self.active_skill.done:
            control_action = self.active_skill.act(self._state, remaining_steps)
            executed_skill = self.active_skill.name.value
            executed_skill_phase = self.active_skill.stage
        else:
            control_action = self.controller.act(self._state)
            executed_skill = SkillName.CONTINUE.value
            executed_skill_phase = "continue"

        control_step = self._step_count + 1
        transition, requested, applied = self.executor.step(self.env, control_action, control_step)
        next_observation, native_reward, terminated, truncated, native_info = transition
        next_state = FetchState.from_observation(next_observation, self.control_period_s)
        native_reward = float(native_reward)
        if not np.isfinite(native_reward):
            raise RuntimeError("Fetch returned a non-finite native reward.")

        self._step_count += 1
        if self._step_count >= self.max_episode_steps and not terminated and not truncated:
            truncated = True
        self._terminated = bool(terminated)
        self._truncated = bool(truncated)
        self._time_limit_truncated = bool(truncated and self._step_count >= self.max_episode_steps)
        self._native_success = bool((native_info or {}).get("is_success", self._native_success))
        self._goal_hold_count = (
            self._goal_hold_count + 1
            if float(np.linalg.norm(next_state.object_position - next_state.desired_goal)) < self.goal_threshold_m
            else 0
        )
        self.controller.observe(next_state)
        if self.active_skill is not None:
            self.active_skill.observe(next_state)
            if self.active_skill.done:
                self._handoffs.append(
                    {
                        "step": self._step_count,
                        "from_skill": self.active_skill.name.value,
                        "outcome": self.active_skill.outcome,
                        "to": SkillName.CONTINUE.value,
                    }
                )
                self.active_skill = None
                self._last_skill = SkillName.CONTINUE

        self._state = next_state
        self._state_history.append(feature_vector(next_state))
        self._requested_action_history.append(np.asarray(requested, dtype=np.float32).copy())
        self._update_trigger()

        episode_done = bool(terminated or truncated)
        if episode_done:
            self._terminal_study_success = bool(
                self.controller.has_lifted and self._goal_hold_count >= STUDY_HOLD_STEPS
            )
            self._censored = bool(
                terminated and self._step_count < self.max_episode_steps and not self._terminal_study_success
            )
        terminal_task_reward = (
            (1.0 if self._terminal_study_success else -1.0) if episode_done else 0.0
        )
        reward = terminal_task_reward - intervention_cost_paid
        info: dict[str, Any] = {
            "environment_step": self._step_count,
            "environment_transitions": 1,
            "requested_control_action": np.asarray(requested, dtype=np.float32).tolist(),
            "applied_control_action": np.asarray(applied, dtype=np.float32).tolist(),
            "selected_skill_index": action_index,
            "selected_skill": SKILL_ACTIONS[action_index].value,
            "skill_started": skill_started,
            "executed_skill": executed_skill,
            "executed_skill_phase": executed_skill_phase,
            "invalid_action_mapped_to_continue": invalid_action,
            "terminal_task_reward": terminal_task_reward,
            "intervention_cost_paid": intervention_cost_paid,
            "native_reward_diagnostic_only": native_reward,
            "native_is_success": self._native_success,
            "study_success": self._terminal_study_success if episode_done else None,
            "verified_lift": bool(self.controller.has_lifted),
            "time_limit_truncated": bool(truncated and self._step_count >= self.max_episode_steps),
        }
        return self._build_observation(), float(reward), bool(terminated), bool(truncated), info

    def _update_trigger(self) -> None:
        assert self._state is not None and self.controller is not None
        reference = self.controller.grasp_relative_position
        if not self.controller.has_lifted or reference is None:
            self._trigger_streak = 0
            self._trigger_ready = False
            return
        displacement = float(np.linalg.norm(self._state.object_relative_position - reference))
        self._trigger_streak = self._trigger_streak + 1 if displacement >= TRIGGER_DISPLACEMENT_M else 0
        self._trigger_ready = bool(
            self._trigger_streak >= TRIGGER_SUSTAIN_STEPS
            and self._step_count - self._last_trigger_step >= TRIGGER_COOLDOWN_STEPS
        )

    def _action_mask(self) -> np.ndarray:
        mask = np.zeros(len(SKILL_ACTIONS), dtype=np.int8)
        mask[0] = 1
        if (
            self._state is None
            or self.controller is None
            or not self._trigger_ready
            or self._step_count % self.decision_interval_steps != 0
            or self.active_skill is not None
            or self._intervention_count >= self.maximum_interventions
            or self._step_count - self._last_intervention_step < self.intervention_cooldown_steps
        ):
            return mask
        remaining = self.max_episode_steps - self._step_count
        for action_index, skill_name in enumerate(SKILL_ACTIONS[1:], start=1):
            mask[action_index] = int(RecoverySkill.eligible(skill_name, self._state, self.controller, remaining))
        return mask

    def _build_observation(self) -> dict[str, np.ndarray]:
        if self._state is None or self.controller is None:
            raise RuntimeError("Cannot construct selector observation before reset().")
        states = list(self._state_history)
        actions = list(self._requested_action_history)
        history = np.zeros((self.history_length, FEATURE_COUNT), dtype=np.float32)
        history_valid = np.zeros(self.history_length, dtype=np.int8)
        previous_actions = np.zeros((self.history_length, 4), dtype=np.float32)
        command_history_valid = np.zeros(self.history_length, dtype=np.int8)
        history[-len(states) :] = np.asarray(states, dtype=np.float32)
        history_valid[-len(states) :] = 1
        if actions:
            previous_actions[-len(actions) :] = np.asarray(actions, dtype=np.float32)
            command_history_valid[-len(actions) :] = 1
        current_skill = self.active_skill
        skill_phase = "idle" if current_skill is None else current_skill.stage
        active_skill = np.zeros(len(SKILL_ACTIONS), dtype=np.int8)
        if current_skill is not None:
            active_skill[SKILL_ACTIONS.index(current_skill.name)] = 1
        budget_remaining = max(0, self.maximum_interventions - self._intervention_count)
        budget_fraction = 0.0 if self.maximum_interventions == 0 else budget_remaining / self.maximum_interventions
        return {
            "history": history,
            "history_valid_mask": history_valid,
            "previous_requested_actions": previous_actions,
            "command_history_valid_mask": command_history_valid,
            "controller_stage": _one_hot(tuple(stage.value for stage in Stage), self.controller.stage.value),
            "skill_phase": _one_hot(SKILL_PHASES, skill_phase),
            "active_skill": active_skill,
            "time_remaining": np.asarray(
                [max(0, self.max_episode_steps - self._step_count) / self.max_episode_steps], dtype=np.float32
            ),
            "feasibility": self._action_mask(),
            "trigger_active": np.asarray([int(self._trigger_ready)], dtype=np.int8),
            "intervention_budget": np.asarray([budget_fraction], dtype=np.float32),
        }

    def planner_context(self, history_length: int) -> dict[str, Any]:
        """Expose only observable histories and controller memory to a simulator-free ranker."""
        if history_length <= 0:
            raise ValueError("history_length must be positive.")
        states = list(self._state_history)[-history_length:]
        action_count = max(0, len(states) - 1)
        actions = list(self._requested_action_history)[-action_count:] if action_count else []
        return {
            "initial_observations": np.asarray(states, dtype=np.float32),
            "previous_requested_actions": (
                np.asarray(actions, dtype=np.float32).reshape((-1, 4))
                if actions
                else np.empty((0, 4), dtype=np.float32)
            ),
            "controller": self.current_controller,
            "state": self.current_state,
            "remaining_steps": self.max_episode_steps - self._step_count,
            "previous_skill": self._last_skill,
        }