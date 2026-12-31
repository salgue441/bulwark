from pathlib import Path

import pytest

from bulwark.config import ExperimentConfig, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS = sorted((REPO_ROOT / "configs").glob("*.yaml"))


def test_the_repository_ships_experiment_configs() -> None:
    assert CONFIGS


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.name)
def test_every_shipped_config_validates(path: Path) -> None:
    assert isinstance(load_config(path), ExperimentConfig)
