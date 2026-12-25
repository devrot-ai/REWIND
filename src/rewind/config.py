from dataclasses import asdict, dataclass
from pathlib import Path
import tomllib

EXPECTED_ENVIRONMENT_ID = "FetchPickAndPlace-v4"
EXPECTED_MAX_EPISODE_STEPS = 100


class ConfigError(ValueError):
    """Raised when a REWIND configuration violates the Phase 00 contract."""


@dataclass(frozen=True)
class EnvironmentConfig:
    id: str
    max_episode_steps: int

    def to_dict(self) -> dict[str, object]:
        return {"environment": asdict(self)}


def load_config(path: Path) -> EnvironmentConfig:
    try:
        with path.open("rb") as config_file:
            document = tomllib.load(config_file)
    except FileNotFoundError as error:
        raise ConfigError(f"Configuration file does not exist: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"Invalid TOML in {path}: {error}") from error

    if not isinstance(document, dict) or set(document) != {"environment"}:
        raise ConfigError("Configuration must contain only an [environment] table.")

    environment = document["environment"]
    if not isinstance(environment, dict) or set(environment) != {"id", "max_episode_steps"}:
        raise ConfigError("[environment] must contain exactly id and max_episode_steps.")

    environment_id = environment["id"]
    if not isinstance(environment_id, str) or environment_id != EXPECTED_ENVIRONMENT_ID:
        raise ConfigError(f"Phase 00 supports only {EXPECTED_ENVIRONMENT_ID}; tasks are never substituted.")

    max_episode_steps = environment["max_episode_steps"]
    if isinstance(max_episode_steps, bool) or not isinstance(max_episode_steps, int):
        raise ConfigError("environment.max_episode_steps must be an integer.")
    if max_episode_steps != EXPECTED_MAX_EPISODE_STEPS:
        raise ConfigError(f"Phase 00 requires max_episode_steps={EXPECTED_MAX_EPISODE_STEPS}.")

    return EnvironmentConfig(id=environment_id, max_episode_steps=max_episode_steps)