from pathlib import Path
import tomllib

import pytest


@pytest.fixture
def config():
    return tomllib.loads((Path(__file__).parents[1] / "config.toml").read_text())
