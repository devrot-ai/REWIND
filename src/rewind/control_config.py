from dataclasses import asdict, dataclass
import math
from pathlib import Path
import tomllib

STAGE_NAMES = (
    "approach_above_cube",
    "open",
    "descend",
    "close",
    "settle",
    "lift",
    "transport",
    "hold",
)


class ControllerConfigError(ValueError):
    """Raised when scripted-controller configuration is malformed."""


@dataclass(frozen=True)
class StageRule:
    timeout_steps: int
    minimum_dwell_steps: int
    tolerance_m: float


@dataclass(frozen=True)
class ControllerConfig:
    position_gain: float
    cartesian_action_scale_m: float
    approach_clearance_m: float
    grasp_height_offset_m: float
    lift_command_m: float
    minimum_lift_m: float
    maximum_grasp_relative_drift_m: float
    minimum_airborne_goal_lift_m: float
    maximum_seed_attempts: int
    study_hold_steps: int
    open_action: float
    close_action: float
    evaluation_seed_start: int
    stages: dict[str, StageRule]

    def to_dict(self) -> dict[str, object]:
        return {
            "controller": {
                "position_gain": self.position_gain,
                "cartesian_action_scale_m": self.cartesian_action_scale_m,
                "approach_clearance_m": self.approach_clearance_m,
                "grasp_height_offset_m": self.grasp_height_offset_m,
                "lift_command_m": self.lift_command_m,
                "minimum_lift_m": self.minimum_lift_m,
                "maximum_grasp_relative_drift_m": self.maximum_grasp_relative_drift_m,
                "minimum_airborne_goal_lift_m": self.minimum_airborne_goal_lift_m,
                "maximum_seed_attempts": self.maximum_seed_attempts,
                "study_hold_steps": self.study_hold_steps,
                "open_action": self.open_action,
                "close_action": self.close_action,
                "evaluation_seed_start": self.evaluation_seed_start,
            },
            "stages": {name: asdict(rule) for name, rule in self.stages.items()},
        }


def _finite_number(value: object, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ControllerConfigError(f"controller.{key} must be a finite number.")
    return float(value)


def _positive_integer(value: object, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ControllerConfigError(f"controller.{key} must be a positive integer.")
    return value


def load_controller_config(path: Path) -> ControllerConfig:
    try:
        with path.open("rb") as config_file:
            document = tomllib.load(config_file)
    except FileNotFoundError as error:
        raise ControllerConfigError(f"Controller configuration does not exist: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ControllerConfigError(f"Invalid TOML in {path}: {error}") from error

    if not isinstance(document, dict) or set(document) != {"controller", "stages"}:
        raise ControllerConfigError("Controller configuration must contain only [controller] and [stages].")

    controller = document["controller"]
    expected_controller_keys = {
        "position_gain",
        "cartesian_action_scale_m",
        "approach_clearance_m",
        "grasp_height_offset_m",
        "lift_command_m",
        "minimum_lift_m",
        "maximum_grasp_relative_drift_m",
        "minimum_airborne_goal_lift_m",
        "maximum_seed_attempts",
        "study_hold_steps",
        "open_action",
        "close_action",
        "evaluation_seed_start",
    }
    if not isinstance(controller, dict) or set(controller) != expected_controller_keys:
        raise ControllerConfigError("[controller] must contain exactly the documented controller fields.")

    numeric_keys = (
        "position_gain",
        "cartesian_action_scale_m",
        "approach_clearance_m",
        "grasp_height_offset_m",
        "lift_command_m",
        "minimum_lift_m",
        "maximum_grasp_relative_drift_m",
        "minimum_airborne_goal_lift_m",
        "open_action",
        "close_action",
    )
    values = {key: _finite_number(controller[key], key) for key in numeric_keys}
    integer_keys = ("maximum_seed_attempts", "study_hold_steps", "evaluation_seed_start")
    for key in integer_keys:
        value = controller[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ControllerConfigError(f"controller.{key} must be a non-negative integer.")
        values[key] = value

    for key in (
        "position_gain",
        "cartesian_action_scale_m",
        "approach_clearance_m",
        "lift_command_m",
        "minimum_lift_m",
        "maximum_grasp_relative_drift_m",
        "minimum_airborne_goal_lift_m",
    ):
        if values[key] <= 0:
            raise ControllerConfigError(f"controller.{key} must be greater than zero.")
    if values["grasp_height_offset_m"] < 0:
        raise ControllerConfigError("controller.grasp_height_offset_m must be non-negative.")
    if values["lift_command_m"] <= values["minimum_lift_m"]:
        raise ControllerConfigError("controller.lift_command_m must exceed controller.minimum_lift_m.")
    if values["maximum_seed_attempts"] <= 0 or values["study_hold_steps"] <= 0:
        raise ControllerConfigError("maximum_seed_attempts and study_hold_steps must be positive.")
    if values["open_action"] <= values["close_action"]:
        raise ControllerConfigError("controller.open_action must be greater than close_action.")
    if any(not -1.0 <= values[key] <= 1.0 for key in ("open_action", "close_action")):
        raise ControllerConfigError("Gripper actions must lie in the normalized [-1, 1] range.")

    stages_document = document["stages"]
    if not isinstance(stages_document, dict) or set(stages_document) != set(STAGE_NAMES):
        raise ControllerConfigError(f"[stages] must define exactly: {', '.join(STAGE_NAMES)}.")

    stages: dict[str, StageRule] = {}
    for name in STAGE_NAMES:
        stage_document = stages_document[name]
        if not isinstance(stage_document, dict) or set(stage_document) != {
            "timeout_steps",
            "minimum_dwell_steps",
            "tolerance_m",
        }:
            raise ControllerConfigError(
                f"[stages.{name}] must contain timeout_steps, minimum_dwell_steps, and tolerance_m."
            )
        timeout = _positive_integer(stage_document["timeout_steps"], f"stages.{name}.timeout_steps")
        dwell = _positive_integer(
            stage_document["minimum_dwell_steps"], f"stages.{name}.minimum_dwell_steps"
        )
        tolerance = _finite_number(stage_document["tolerance_m"], f"stages.{name}.tolerance_m")
        if tolerance <= 0 or timeout < dwell:
            raise ControllerConfigError(
                f"[stages.{name}] requires positive tolerance and timeout_steps >= minimum_dwell_steps."
            )
        stages[name] = StageRule(timeout, dwell, tolerance)

    return ControllerConfig(**values, stages=stages)