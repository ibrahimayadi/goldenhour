"""The speed target of the spec: 95% of warm requests answered in under 300 ms (section 5).

The time is that of a real server on this machine, with the client's own. The network and the host
are not in it: the hosting step measures those (#25).
"""

from __future__ import annotations

import http.client
import json
import logging
import threading
import time
from collections.abc import Iterator
from http import HTTPStatus

import numpy as np
import pytest
import uvicorn
from fastapi import FastAPI

from goldenhour_api.call import EXAMPLE

TARGET_MS = 300
WARM_UP = 20
REQUESTS = 400
MILLISECONDS = 1000


@pytest.fixture
def port(app: FastAPI) -> Iterator[int]:
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_config=None))
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    yield server.servers[0].sockets[0].getsockname()[1]
    server.should_exit = True
    thread.join()


def test_95_percent_of_warm_requests_meet_the_target(port: int) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", port)
    times = []
    for number in range(WARM_UP + REQUESTS):
        body = json.dumps(EXAMPLE | {"hour_of_day": number % 24})
        start = time.perf_counter()
        connection.request("POST", "/v1/triage", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        response.read()
        times.append((time.perf_counter() - start) * MILLISECONDS)
        assert response.status == HTTPStatus.OK
    connection.close()
    half, most, longest = np.percentile(times[WARM_UP:], [50, 95, 100])
    # Shown with `pytest --log-cli-level=INFO`.
    logging.getLogger(__name__).info("median %.1f, p95 %.1f, max %.1f ms", half, most, longest)
    assert most < TARGET_MS
