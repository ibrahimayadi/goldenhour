"""Logs as one JSON object per line, without anything a caller sent (ADR-0033).

A call's details say where and when someone may have been hurt. So no log holds a request's body,
query, headers, address, invented method or unknown path, and an exception is logged without its
message, which could quote them.
"""

from __future__ import annotations

import json
import logging
import sys
import traceback
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

REQUEST_ID: ContextVar[str | None] = ContextVar("request_id", default=None)
FIELDS = "fields"


class JsonFormatter(logging.Formatter):
    """Writes a record as one line of JSON."""

    def format(self, record: logging.LogRecord) -> str:
        """Format a record: its time, level, source and message, then the fields given with it."""
        line: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": REQUEST_ID.get(),
            **getattr(record, FIELDS, {}),
        }
        if record.exc_info and record.exc_info[0]:
            line["exception"] = record.exc_info[0].__name__
            line["stack"] = [
                f"{frame.filename}:{frame.lineno} in {frame.name}"
                for frame in traceback.extract_tb(record.exc_info[2])
            ]
        return json.dumps(line)


def _nothing(_: logging.LogRecord) -> bool:
    return False


def _problems_only(record: logging.LogRecord) -> bool:
    return record.levelno >= logging.WARNING


def configure() -> None:
    """Send every log, uvicorn's included, to the standard output as JSON.

    Uvicorn writes the caller's address and the whole path in its access log, and in a line of its
    ordinary log when a WebSocket is refused. ``middleware.RequestContext`` logs each request
    without them, so the first is silenced and the second keeps only warnings and errors. Filters do
    this because they stay when uvicorn sets its own logs up after this call, unlike its handlers
    and levels. The JSON format does need this call to come last, as it does with ``make api``.
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    for name in ("uvicorn", "uvicorn.error"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True
    logging.getLogger("uvicorn.access").addFilter(_nothing)
    logging.getLogger("uvicorn.error").addFilter(_problems_only)
