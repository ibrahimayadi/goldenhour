"""A real server on this machine passes the check that a host must pass (``check_host.py``).

It gives the frozen model's answers over a real connection, and meets the spec's target: 95% of warm
requests answered in under 300 ms (section 5). The times are those of this machine, without a
network: ADR-0035 has those of the host.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI

import check_host
from stored import ANSWERS

API = Path(__file__).parents[1]
TARGET_MS = 300


@pytest.fixture
def address(app: FastAPI) -> Iterator[str]:
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_config=None))
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    server.should_exit = True
    thread.join()


def test_a_running_server_gives_the_models_answers_in_time(address: str) -> None:
    # As CONTRIBUTING.md says to run it, without the path that pytest or the image adds.
    alone = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
    command = [sys.executable, "tests/check_host.py", address]
    run = subprocess.run(  # noqa: S603 - this Python, on fixed code
        command, cwd=API, env=alone, capture_output=True, text=True, check=False
    )
    assert run.returncode == 0, run.stderr
    found = json.loads(run.stdout)
    # Shown with `pytest --log-cli-level=INFO`.
    logging.getLogger(__name__).info("%s", found)
    assert (found["calls_compared"], found["calls_that_differ"]) == (198, {})
    assert found["one_caller_ms"]["p95"] < TARGET_MS


def test_an_answer_that_differs_is_noticed(address: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """One wrong stored risk is enough to fail the check."""
    monkeypatch.setitem(ANSWERS, "risk", [0.5, *ANSWERS["risk"][1:]])
    assert check_host.compare(check_host.Host(address))[1] == {0: ["risk"]}


def test_the_hosts_cookie_is_sent_and_a_refusal_stops_the_check(
    address: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[dict[str, str]] = []
    # A pasted value often ends with a line ending.
    monkeypatch.setenv(check_host.COOKIE, "opens=the-preview\r\n")
    host = check_host.Host(address)
    request = host.connection.request

    def record(method: str, path: str, body: str, headers: dict[str, str]) -> None:
        sent.append(headers)
        request(method, path, body, headers)

    monkeypatch.setattr(host.connection, "request", record)
    with pytest.raises(RuntimeError, match="the API answered 422"):
        host.ask({})
    assert sent == [{"Content-Type": "application/json", "Cookie": "opens=the-preview"}]


@pytest.mark.parametrize("address", ["the-api.example", "https://", "ftp://the-api.example"])
def test_an_address_that_is_not_whole_is_refused(address: str) -> None:
    """Without its scheme, it would be read as no host, which means this computer."""
    with pytest.raises(ValueError, match="must be a whole one"):
        check_host.Host(address)


@pytest.mark.parametrize(
    ("address", "cookie"),
    [
        ("http://the-api.example", "opens=secret"),
        ("https://the-api.example", "opens=sec\rret"),
        ("https://the-api.example", "opens=secr\u00e9t"),
    ],
    ids=["not encrypted", "control character", "not ASCII"],
)
def test_the_hosts_cookie_is_refused_without_being_shown(
    address: str, cookie: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(check_host.COOKIE, cookie)
    with pytest.raises(ValueError, match=check_host.COOKIE) as refused:
        check_host.Host(address)
    assert "opens" not in str(refused.value)
