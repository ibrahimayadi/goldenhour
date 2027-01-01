"""The logs are JSON, and hold nothing that a caller sent."""

from __future__ import annotations

import asyncio
import importlib
import io
import json
import logging
import subprocess
import sys
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from goldenhour_api import logs
from goldenhour_api.call import EXAMPLE
from goldenhour_api.frozen_model import FrozenModel
from goldenhour_api.middleware import RequestContext
from goldenhour_api.model_files import MODEL_FOLDER, read_approved


@pytest.fixture
def lines(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], list[dict[str, Any]]]]:
    """Set the logs up as the server does, into a buffer, and put them back afterwards."""
    root = logging.getLogger()
    servers = [logging.getLogger(name) for name in ("uvicorn.access", "uvicorn.error")]
    before = (root.level, root.handlers[:])
    root.handlers.clear()  # configure() would close pytest's own handlers.
    output = io.StringIO()
    monkeypatch.setattr(sys, "stdout", output)
    logs.configure()
    yield lambda: [json.loads(line) for line in output.getvalue().splitlines()]
    root.level, root.handlers[:] = before
    for server in servers:
        server.filters.clear()


def _ours(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [line for line in lines if line["logger"] == "goldenhour_api.middleware"]


def _all_but_the_callers_own(lines: list[dict[str, Any]]) -> str:
    """Every line, from any logger, except those of the test's client, which is the caller here."""
    return json.dumps([line for line in lines if line["logger"] != "httpx2"])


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
    client.get("/v1/health", headers={"X-Request-ID": "51.5074"})
    client.request("AT51.5074", "/v1/health")
    logged = lines()
    assert len(_ours(logged)) == 6, "five requests and one failure"
    assert _ours(logged)[-1]["method"] is None
    text = _all_but_the_callers_own(logged)
    assert "51.5074" not in text
    assert "testclient" not in text, "the caller's address"


@pytest.mark.parametrize(
    ("changes", "status"),
    [
        ({}, 200),
        ({"51.5074": 1}, 422),  # Its name comes back in the answer, to its sender only.
        ({"road_type": "51.5074"}, 422),
        ({"speed_limit": "51.5074"}, 422),
    ],
)
def test_no_detail_of_a_call_is_logged(
    lines: Callable[[], list[dict[str, Any]]],
    client: TestClient,
    changes: dict[str, object],
    status: int,
) -> None:
    """Neither what was sent nor what the model answered: both are about somebody's accident."""
    call = EXAMPLE | {"place": {"latitude": 51.5074, "longitude": -0.1278}} | changes
    response = client.post("/v1/triage", json=call)
    assert response.status_code == status
    logged = lines()
    (line,) = _ours(logged)
    del line["time"], line["duration_ms"]
    assert line == {
        "level": "INFO",
        "logger": "goldenhour_api.middleware",
        "message": "request",
        "request_id": response.headers["x-request-id"],
        "method": "POST",
        "route": "/v1/triage",
        "status": status,
    }
    text = _all_but_the_callers_own(logged)
    for detail in ("51.5074", "0.1278", "E08000035", "P1", "risk"):
        assert detail not in text


@pytest.mark.parametrize(
    ("body", "status"), [(b'{"place": 51.5074', 422), (b"51.5074" * 5_000, 413), (b"\xff", 400)]
)
def test_an_unreadable_call_is_not_logged_either(
    lines: Callable[[], list[dict[str, Any]]], client: TestClient, body: bytes, status: int
) -> None:
    response = client.post("/v1/triage", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == status
    assert "51.5074" not in response.text
    logged = lines()
    assert [line["status"] for line in _ours(logged)] == [status], "no failure of the code"
    assert "51.5074" not in _all_but_the_callers_own(logged)


def test_a_failure_on_a_call_is_logged_without_its_details(
    lines: Callable[[], list[dict[str, Any]]], client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(model: FrozenModel, inputs: object) -> None:
        raise ValueError(f"failed on {inputs}")

    monkeypatch.setattr(FrozenModel, "answer", fail)
    call = EXAMPLE | {"place": {"latitude": 51.5074, "longitude": -0.1278}}
    response = client.post("/v1/triage", json=call)
    assert response.status_code == 500
    logged = lines()
    assert [line["message"] for line in _ours(logged)] == ["unexpected error", "request"]
    for text in (response.text, _all_but_the_callers_own(logged)):
        for detail in ("51.5074", "0.1278", "E08000035", "failed on"):
            assert detail not in text


def test_lightgbms_own_messages_are_json_too(lines: Callable[[], list[dict[str, Any]]]) -> None:
    """By default it prints them. A setting that it does not know makes it warn."""
    files = read_approved(MODEL_FOLDER)
    text = files["model.txt"].replace(b"[num_threads:", b"[num_threadz:")
    FrozenModel(files | {"model.txt": text}, "test")
    (line,) = lines()
    assert line["logger"] == "lightgbm"
    assert "num_threadz" in line["message"]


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


def test_the_servers_own_logs_are_json_without_any_request(
    lines: Callable[[], list[dict[str, Any]]],
) -> None:
    """The two lines are uvicorn's own, word for word; the second needs a WebSocket library."""
    logging.getLogger("uvicorn.access").warning('127.0.0.1:1 - "GET /v1/model?at=51.5074"')
    logging.getLogger("uvicorn.error").info('127.0.0.1:1 - "WebSocket /v1/model?at=51.5074" 403')
    logging.getLogger("uvicorn.error").warning("Invalid HTTP request received.")
    (line,) = lines()
    assert line["message"] == "Invalid HTTP request received."


SERVER = """
import json, socket, threading, time
import uvicorn
from goldenhour_api.call import EXAMPLE
{imports}
server = uvicorn.Server(uvicorn.Config({app}, port=0))
thread = threading.Thread(target=server.run)
thread.start()
while not server.started:
    time.sleep(0.01)
address = server.servers[0].sockets[0].getsockname()
rest = " /v1/health?at=51.5074 HTTP/1.1\\r\\nHost: a51.5074\\r\\nConnection: close\\r\\n\\r\\n"
body = json.dumps(EXAMPLE | {{"place": {{"latitude": 51.5074, "longitude": -0.1278}}}})
call = (
    "POST /v1/triage HTTP/1.1\\r\\nHost: a\\r\\nConnection: close\\r\\n"
    f"Content-Type: application/json\\r\\nContent-Length: {{len(body)}}\\r\\n\\r\\n{{body}}"
)
for request in ("GET" + rest, "AT51.5074" + rest, call, "51.5074 is no request\\r\\n\\r\\n"):
    with socket.create_connection(address) as caller:
        caller.sendall(request.encode())
        assert caller.recv(20).startswith(b"HTTP/1.1 ")
server.should_exit = True
thread.join()
"""
UNREADABLE = "Invalid HTTP request received."


@pytest.mark.parametrize(
    ("imports", "app"),
    [
        ("", "'goldenhour_api.main:app'"),  # as `make api` does
        ("from goldenhour_api.main import app", "app"),  # uvicorn sets its logs up after ours
    ],
)
def test_a_real_server_logs_no_address_and_nothing_it_was_sent(imports: str, app: str) -> None:
    run = subprocess.run(  # noqa: S603 - this Python, on fixed code
        [sys.executable, "-c", SERVER.format(imports=imports, app=app)],
        cwd=MODEL_FOLDER.parent / "src",
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr
    lines = [json.loads(line) for line in run.stdout.splitlines()]
    messages = [line["message"] for line in lines]
    assert [line["method"] for line in _ours(lines)] == ["GET", None, "POST"]
    assert [line["status"] for line in _ours(lines)] == [200, 405, 200]
    if imports:  # Only then does uvicorn write its own warnings in its own format.
        assert messages == ["the API is ready", *["request"] * 3]
        assert run.stderr.split(maxsplit=1)[1].strip() == UNREADABLE
    else:
        assert messages == ["the API is ready", *["request"] * 3, UNREADABLE]
        assert run.stderr == ""
    for text in ("51.5074", "0.1278", "127.0.0.1"):
        assert text not in run.stdout + run.stderr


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
