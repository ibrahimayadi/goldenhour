"""What happens around every request: an ID, one log line, and a clean answer if the code fails."""

from __future__ import annotations

import logging
import re
import time
import uuid
from http import HTTPStatus

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from goldenhour_api.logs import FIELDS, REQUEST_ID
from goldenhour_api.problems import problem

REQUEST_ID_HEADER = "X-Request-ID"
# A caller's own ID is kept only if it can do no harm in a log or a header.
ACCEPTED_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
MILLISECONDS = 1000

logger = logging.getLogger(__name__)


class RequestContext:
    """Gives each request an ID, in its answer and its logs, and logs it in one line.

    The line has the route's pattern and not the path: an unknown path can hold anything.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Wrap an application."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one request."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        given = Headers(scope=scope).get(REQUEST_ID_HEADER, "")
        request_id = given if ACCEPTED_ID.fullmatch(given) else uuid.uuid4().hex
        token = REQUEST_ID.set(request_id)
        status: int | None = None
        start = time.perf_counter()

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            fields = {
                "method": scope["method"],
                "route": getattr(scope.get("route"), "path", None),
                "status": status,
                "duration_ms": round((time.perf_counter() - start) * MILLISECONDS, 1),
            }
            logger.info("request", extra={FIELDS: fields})
            REQUEST_ID.reset(token)


class UnexpectedErrors:
    """Answers 500 when the code fails, and keeps the reason for the log."""

    def __init__(self, app: ASGIApp) -> None:
        """Wrap an application."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one request."""
        started = False

        async def watched_send(message: Message) -> None:
            nonlocal started
            started = True
            await send(message)

        try:
            await self.app(scope, receive, watched_send)
        except Exception:
            logger.exception("unexpected error")
            if started:  # Too late for another answer: the server cuts the connection.
                raise
            response = problem(
                HTTPStatus.INTERNAL_SERVER_ERROR, "The service failed. The error was logged."
            )
            await response(scope, receive, send)
