"""What the API's tests share. They use the real model files and no collision data."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from goldenhour_api.app import create_app
from goldenhour_api.settings import Settings

SITE = "https://site.example"


@pytest.fixture
def app() -> FastAPI:
    return create_app(Settings())


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


@pytest.fixture
def failing(app: FastAPI) -> Callable[[], TestClient]:
    """A client of an API with one more route, which takes a number and may fail."""

    def build() -> TestClient:
        @app.get("/v1/divide")
        def divide(by: int) -> float:
            if by == 0:
                raise ValueError("secret detail 51.5074")
            return 1 / by

        return TestClient(app)

    return build
