"""The logs are JSON, and hold nothing that a caller sent."""

from __future__ import annotations

import asyncio
import importlib
import io
import json
import logging
import sys
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from goldenhour_api import logs
from goldenhour_api.middleware import RequestContext


@pytest.fixture
def lines(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], list[dict[str, Any]]]]:
    """Set the logs up as the server does, into a buffer, and put them back afterwards."""
    root = logging.getLogger()
    access = logging.getLogger("uvicorn.access")
    before = (root.level, root.handlers[:], access.disabled)
    root.handlers.clear()  # configure() would close pytest's own handlers.
    output = io.StringIO()
    monkeypatch.setattr(sys, "stdout", output)
    logs.configure()
    yield lambda: [json.loads(line) for line in output.getvalue().splitlines()]
    root.level, root.handlers[:], access.disabled = before


def _ours(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [line for line in lines if line["logger"] == "goldenhour_api.middleware"]


def test_a_request_is_one_line(
    lines: Callable[[], list[dict[str, Any]]], client: TestClient
) -> None:
    response = client.get("/v1/health")
    (line,) = _ours(lines())
    assert line.pop("duration_ms") >= 0
    assert line.pop("time").endswith("+00:00")
    assert line == {
        "level": "INFO",
        "logger": "goldenhour_api.middleware",
        "message": "request",
        "request_id": response.headers["x-request-id"],
        "method": "GET",
        "route": "/v1/health",
        "status": 200,
    }


def test_nothing_the_caller_sent_is_logged(
    lines: Callable[[], list[dict[str, Any]]], failing: Callable[[], TestClient]
) -> None:
    client = failing()
    client.get("/v1/51.5074", headers={"User-Agent": "51.5074"}, params={"at": "51.5074"})
    client.get("/v1/divide", params={"by": "51.5074"})
    client.get("/v1/divide", params={"by": 0})
    logged = lines()
    assert len(_ours(logged)) == 4, "three requests and one failure"
    text = json.dumps(_ours(logged))
    assert "51.5074" not in text
    assert "testclient" not in text, "the caller's address"


def test_a_failure_is_logged_with_its_place_and_the_requests_id(
    lines: Callable[[], list[dict[str, Any]]], failing: Callable[[], TestClient]
) -> None:
    response = failing().get("/v1/divide", params={"by": 0})
    failure, request = _ours(lines())
    assert failure["level"] == "ERROR"
    assert failure["exception"] == "ValueError"
    assert failure["stack"][-1].endswith("in divide")
    assert failure["request_id"] == request["request_id"] == response.headers["x-request-id"]
    assert request["status"] == 500


def test_a_message_cannot_forge_a_second_line(
    lines: Callable[[], list[dict[str, Any]]],
) -> None:
    logging.getLogger("test").warning('one\n{"level": "INFO"}')
    (line,) = lines()
    assert line["message"] == 'one\n{"level": "INFO"}'
    assert line["request_id"] is None


def test_the_servers_own_logs_are_json_and_its_access_log_is_off(
    lines: Callable[[], list[dict[str, Any]]],
) -> None:
    logging.getLogger("uvicorn.access").info("127.0.0.1 GET /v1/model?at=51.5074")
    logging.getLogger("uvicorn.error").info("started")
    (line,) = lines()
    assert line["message"] == "started"


async def _nothing(*_: object) -> None:
    """An application that answers nothing."""


@pytest.mark.parametrize("kind", ["lifespan", "websocket"])
def test_what_is_not_a_request_passes_through(
    lines: Callable[[], list[dict[str, Any]]], kind: str
) -> None:
    asyncio.run(RequestContext(_nothing)({"type": kind}, _nothing, _nothing))  # type: ignore[arg-type]
    assert _ours(lines()) == []


def test_a_failure_halfway_through_an_answer_is_logged(
    lines: Callable[[], list[dict[str, Any]]], app: FastAPI
) -> None:
    """The status is sent already, so the connection is cut instead."""

    @app.get("/v1/halfway")
    def halfway() -> StreamingResponse:
        def body() -> Iterator[str]:
            yield "1"
            raise ValueError("51.5074")

        return StreamingResponse(body())

    with pytest.raises(ValueError, match=r"51\.5074"):
        TestClient(app).get("/v1/halfway")
    failure, request = _ours(lines())
    assert failure["exception"] == "ValueError"
    assert request["status"] == 200
    assert "51.5074" not in json.dumps([failure, request])


def test_what_the_server_runs_is_the_api_with_these_logs(
    lines: Callable[[], list[dict[str, Any]]], capsys: pytest.CaptureFixture[str]
) -> None:
    """The import sets the logs up again, on the standard output of this moment."""
    sys.modules.pop("goldenhour_api.main", None)
    main = importlib.import_module("goldenhour_api.main")
    TestClient(main.app).get("/v1/model")
    (line,) = _ours([json.loads(line) for line in capsys.readouterr().out.splitlines()])
    assert line["route"] == "/v1/model"
    assert lines() == []
