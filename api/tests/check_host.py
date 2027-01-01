"""Checks an API that runs somewhere: are its answers the frozen model's, and how fast are they?

    uv --directory api run python tests/check_host.py https://the-api.example

It sends the stored calls, which are invented or made up (``stored.py``), then times one caller, and
several at once. The times are the caller's: they include the network. It prints one JSON object
without the address, and fails if an answer differs.

A preview on Vercel opens only to its owner. ``GOLDENHOUR_COOKIE`` holds the cookie that opens it.
It is a secret: it is never printed, and must not be written in a file or a command.
"""

from __future__ import annotations

import http.client
import json
import os
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np

# The API is not installed (``package = false``), so a command must say where its code is.
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from goldenhour_api.call import EXAMPLE
from stored import CALLS, as_a_caller, differences, stored_inputs

COOKIE = "GOLDENHOUR_COOKIE"
WARM_UP = 20
REQUESTS = 400
CALLERS = 8
TIMEOUT = 60
MILLISECONDS = 1000


class Host:
    """One connection to the API, kept open between requests as a browser does."""

    def __init__(self, address: str) -> None:
        """Connect to ``address``, such as ``https://the-api.example``."""
        parts = urlsplit(address)
        kind = (
            http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        )
        self.connection = kind(parts.netloc, timeout=TIMEOUT)
        self._headers = {"Content-Type": "application/json"}
        if cookie := os.environ.get(COOKIE):
            self._headers["Cookie"] = cookie

    def ask(self, call: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """Send one call. Return the answer, and the milliseconds it took."""
        start = time.perf_counter()
        self.connection.request("POST", "/v1/triage", json.dumps(call), self._headers)
        response = self.connection.getresponse()
        body = response.read()
        took = (time.perf_counter() - start) * MILLISECONDS
        if response.status != HTTPStatus.OK:
            raise RuntimeError(f"the API answered {response.status}")
        answer: dict[str, Any] = json.loads(body)
        return answer, took


def _times(address: str, requests: int) -> list[float]:
    host = Host(address)
    times = [host.ask(EXAMPLE | {"hour_of_day": n % 24})[1] for n in range(WARM_UP + requests)]
    return times[WARM_UP:]


def _summary(times: Sequence[float]) -> dict[str, float]:
    half, most, longest = np.percentile(times, [50, 95, 100])
    return {"median": round(half, 1), "p95": round(most, 1), "largest": round(longest, 1)}


def compare(host: Host) -> tuple[int, dict[int, list[str]]]:
    """Send each stored call that has a request. Return how many, and what differs in which."""
    sent, differing = 0, {}
    for place in range(CALLS):
        call = as_a_caller(stored_inputs(place))
        if call is not None:
            sent += 1
            if found := differences(host.ask(call)[0], place):
                differing[place] = found
    return sent, differing


def check(address: str) -> dict[str, Any]:
    """Compare the answers of the API at ``address`` with the stored ones, and time it."""
    host = Host(address)
    _, first = host.ask(EXAMPLE)
    compared, differing = compare(host)
    with ThreadPoolExecutor(CALLERS) as pool:
        together = pool.map(_times, [address] * CALLERS, [REQUESTS // CALLERS] * CALLERS)
        several = [time for times in together for time in times]
    return {
        "calls_compared": compared,
        "calls_that_differ": differing,
        "first_request_ms": round(first, 1),
        "one_caller_ms": {"requests": REQUESTS, **_summary(_times(address, REQUESTS))},
        "several_callers_ms": {
            "callers": CALLERS,
            "requests": len(several),
            **_summary(several),
        },
    }


if __name__ == "__main__":
    result = check(sys.argv[1])
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    sys.exit(1 if result["calls_that_differ"] else 0)
