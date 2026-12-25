from pathlib import Path

import pytest

from rewind.config import ConfigError, EXPECTED_ENVIRONMENT_ID, load_config


def test_loads_phase_00_default_config() -> None:
    config = load_config(Path(__file__).parents[1] / "configs" / "default.toml")

    assert config.id == EXPECTED_ENVIRONMENT_ID
    assert config.max_episode_steps == 100


@pytest.mark.parametrize(
    "contents",
    [
        "[environment\nid = 'FetchPickAndPlace-v4'\nmax_episode_steps = 100\n",
        '[environment]\nid = "FetchPickAndPlace-v4"\nmax_episode_steps = "100"\n',
        '[environment]\nid = "SomeOtherTask-v0"\nmax_episode_steps = 100\n',
        '[environment]\nid = "FetchPickAndPlace-v4"\nmax_episode_steps = 100\nextra = true\n',
    ],
)
def test_rejects_malformed_or_unsupported_config(tmp_path: Path, contents: str) -> None:
    config_path = tmp_path / "malformed.toml"
    config_path.write_text(contents, encoding="utf-8")

    with pytest.raises(ConfigError):
        load_config(config_path)