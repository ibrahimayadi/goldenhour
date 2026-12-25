"""Settings shared by the ML package's tests, and what more than one test file needs to build."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from run_world import World

# MLflow starts its usage-telemetry client when it is imported, unless this is set (ADR-0020).
# goldenhour.tracking sets it before its own import, but a test module that imports MLflow
# first, as isort orders them, would start the client: so the whole session sets it first.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"


@pytest.fixture(scope="session")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    """The test run's invented release and models, which take some seconds to make."""
    from run_world import make_world

    return make_world(tmp_path_factory.mktemp("world"))
