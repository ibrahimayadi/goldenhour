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


@pytest.fixture(scope="session")
def scored(world: World, tmp_path_factory: pytest.TempPathFactory) -> World:
    """The same world once its run has scored, for the tests of what comes after."""
    with pytest.MonkeyPatch.context() as patch:
        return world.own(tmp_path_factory.mktemp("scored"), patch).score()


@pytest.fixture(scope="session")
def metrics_file(scored: World, tmp_path_factory: pytest.TempPathFactory) -> bytes:
    """The metrics of that run, with few resamples."""
    from goldenhour.test_run import measure
    from run_world import QUICK

    with pytest.MonkeyPatch.context() as patch:
        here = scored.own(tmp_path_factory.mktemp("measured"), patch)
        patch.setattr(measure, "load_params", lambda: QUICK)
        saved = measure.load(here.path)
        return measure.as_bytes(measure.compute(saved, QUICK, commit=here.repo.head(), workers=1))
