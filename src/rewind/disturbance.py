from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

EVENT_KINDS = {"lateral_force", "gripper_open", "action_delay"}
EVENT_FIELDS = {
    "kind",
    "start_step",
    "duration_steps",
    "force_newtons",
    "object_body_name",
    "open_action",
    "delay_steps",
}


@dataclass(frozen=True)
class DisturbanceEvent:
    """One fixed, one-based control-step event; force is expressed in newtons."""

    kind: str
    start_step: int
    duration_steps: int
    force_newtons: tuple[float, float, float] = (0.0, 0.0, 0.0)
    object_body_name: str = "object0"
    open_action: float = 1.0
    delay_steps: int = 0

    def __post_init__(self) -> None:
        if self.kind not in EVENT_KINDS:
            raise ValueError(f"Unknown disturbance kind: {self.kind!r}.")
        for key, value in (("start_step", self.start_step), ("duration_steps", self.duration_steps)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{key} must be a positive control-step count.")
        if self.kind == "action_delay":
            if isinstance(self.delay_steps, bool) or not isinstance(self.delay_steps, int) or self.delay_steps <= 0:
                raise ValueError("action_delay requires a positive delay_steps value.")
        elif self.delay_steps != 0:
            raise ValueError("delay_steps is only valid for action_delay events.")
        force = np.asarray(self.force_newtons, dtype=np.float64)
        if force.shape != (3,) or not np.isfinite(force).all():
            raise ValueError("force_newtons must be a finite three-vector in newtons.")
        if self.kind == "lateral_force":
            if not np.any(force[:2]) or force[2] != 0.0:
                raise ValueError("lateral_force requires a non-zero horizontal force and zero vertical force.")
            if np.linalg.norm(force) > 25.0:
                raise ValueError("lateral_force magnitude must not exceed the configured 25 N safety bound.")
            if not self.object_body_name:
                raise ValueError("lateral_force requires a named MuJoCo object body.")
        elif np.any(force):
            raise ValueError("force_newtons is only valid for lateral_force events.")
        if not np.isfinite(self.open_action) or not -1.0 <= self.open_action <= 1.0:
            raise ValueError("open_action must be a finite normalized action in [-1, 1].")
        if self.kind != "gripper_open" and self.open_action != 1.0:
            raise ValueError("open_action is only configurable for gripper_open events.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "start_step": self.start_step,
            "duration_steps": self.duration_steps,
            "force_newtons": list(self.force_newtons),
            "object_body_name": self.object_body_name,
            "open_action": float(self.open_action),
            "delay_steps": self.delay_steps,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DisturbanceEvent":
        if not isinstance(value, Mapping) or set(value) != EVENT_FIELDS:
            raise ValueError("Disturbance event has an unexpected layout.")
        try:
            force = tuple(float(part) for part in value["force_newtons"])
            event = cls(
                kind=value["kind"],
                start_step=value["start_step"],
                duration_steps=value["duration_steps"],
                force_newtons=force,
                object_body_name=value["object_body_name"],
                open_action=value["open_action"],
                delay_steps=value["delay_steps"],
            )
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Malformed disturbance event: {error}") from error
        return event


def normalize_schedule(schedule: Any | None) -> tuple[DisturbanceEvent, ...]:
    if schedule is None:
        return ()
    if not isinstance(schedule, (list, tuple)):
        raise ValueError("Disturbance schedule must be a list of event objects.")
    if len(schedule) > 1:
        raise ValueError("Exactly one disturbance family may be active in a schedule.")
    events = tuple(
        item if isinstance(item, DisturbanceEvent) else DisturbanceEvent.from_dict(item)
        for item in schedule
    )
    return events


def resolve_body_id(model: mujoco.MjModel, body_name: str) -> int:
    body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name))
    if body_id < 0:
        raise ValueError(f"MuJoCo model has no body named {body_name!r}.")
    resolved_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
    if resolved_name != body_name:
        raise ValueError(f"MuJoCo body lookup for {body_name!r} resolved to {resolved_name!r}.")
    if model.body_geomnum[body_id] <= 0 or model.body_mass[body_id] <= 0:
        raise ValueError(f"MuJoCo body {body_name!r} must have collision geometry and positive mass.")
    return body_id


class DisturbanceExecutor:
    """Applies one event on fixed control steps and keeps delay state snapshotable."""

    def __init__(
        self,
        simulator: Any,
        action_space: Any,
        schedule: Sequence[DisturbanceEvent] | Sequence[Mapping[str, Any]] = (),
        pending_actions: Any | None = None,
    ) -> None:
        self.simulator = simulator
        self.action_space = action_space
        self.schedule = normalize_schedule(list(schedule))
        if len(self.schedule) > 1:
            raise ValueError("Only one disturbance event may be executed at a time.")
        self.event = self.schedule[0] if self.schedule else None
        self.body_id = (
            resolve_body_id(simulator.model, self.event.object_body_name)
            if self.event is not None and self.event.kind == "lateral_force"
            else None
        )
        self._delay_steps = self.event.delay_steps if self.event is not None and self.event.kind == "action_delay" else 0
        action_shape = tuple(int(size) for size in action_space.shape)
        if len(action_shape) != 1 or action_shape[0] != 4:
            raise ValueError("Fetch disturbances require the four-component Fetch action space.")
        if pending_actions is None:
            queue = np.zeros((self._delay_steps, *action_shape), dtype=np.float32)
        else:
            queue = np.asarray(pending_actions, dtype=np.float32)
            if self._delay_steps and queue.shape != (self._delay_steps, *action_shape):
                raise ValueError("Restored action-delay queue has an incompatible shape.")
            if not self._delay_steps and queue.size:
                raise ValueError("A pending-action queue requires an action_delay schedule.")
            if not np.isfinite(queue).all():
                raise ValueError("Pending action queue contains non-finite values.")
        self._pending_actions = queue.copy()
        self.discarded_delayed_actions = 0

    @property
    def pending_actions(self) -> np.ndarray:
        return self._pending_actions.copy()

    def active_at(self, control_step: int) -> bool:
        event = self.event
        return bool(
            event is not None
            and event.start_step <= control_step < event.start_step + event.duration_steps
        )

    def step(
        self,
        environment: Any,
        requested_action: Any,
        control_step: int,
    ) -> tuple[tuple[Any, ...], np.ndarray, np.ndarray]:
        if isinstance(control_step, bool) or not isinstance(control_step, int) or control_step <= 0:
            raise ValueError("control_step must be a positive one-based action index.")
        requested = np.asarray(requested_action, dtype=np.float32)
        low = np.asarray(self.action_space.low, dtype=np.float32)
        high = np.asarray(self.action_space.high, dtype=np.float32)
        if requested.shape != low.shape or not np.isfinite(requested).all():
            raise ValueError("Requested action has an invalid shape or non-finite values.")
        if np.any(requested < low) or np.any(requested > high):
            raise ValueError("Requested action is outside the actual environment bounds.")

        executed = requested.copy()
        if self.event is not None and self.event.kind == "gripper_open" and self.active_at(control_step):
            executed[3] = float(self.event.open_action)
        elif self.event is not None and self.event.kind == "action_delay":
            if control_step < self.event.start_step:
                self._pending_actions = np.concatenate((self._pending_actions, requested.reshape(1, -1)), axis=0)[1:]
            elif self.active_at(control_step):
                self._pending_actions = np.concatenate((self._pending_actions, requested.reshape(1, -1)), axis=0)
                executed = self._pending_actions[0].copy()
                self._pending_actions = self._pending_actions[1:].copy()
            elif control_step >= self.event.start_step + self.event.duration_steps:
                self.discarded_delayed_actions += int(self._pending_actions.shape[0])
                self._pending_actions = np.zeros((self._delay_steps, *requested.shape), dtype=np.float32)

        force_active = self.event is not None and self.event.kind == "lateral_force" and self.active_at(control_step)
        if np.any(executed < low) or np.any(executed > high):
            raise ValueError("Executed action is outside the actual environment bounds.")
        previous_force: np.ndarray | None = None
        if force_active:
            assert self.body_id is not None
            previous_force = self.simulator.data.xfrc_applied[self.body_id].copy()
            self.simulator.data.xfrc_applied[self.body_id, :3] = np.asarray(self.event.force_newtons)
        try:
            transition = environment.step(executed)
        finally:
            if previous_force is not None:
                self.simulator.data.xfrc_applied[self.body_id] = previous_force
        return transition, requested.copy(), executed.copy()