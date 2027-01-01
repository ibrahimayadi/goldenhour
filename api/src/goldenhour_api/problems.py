"""Errors in the format of RFC 9457, ``application/problem+json``."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException

from goldenhour_api.logs import REQUEST_ID

MEDIA_TYPE = "application/problem+json"
SCHEMAS = "#/components/schemas/"


class InvalidField(BaseModel):
    """One thing to correct in the request, as Pydantic says it, without the value that was sent."""

    location: str = Field(description="Where it is, such as body/speed_limit.")
    detail: str


class Problem(BaseModel):
    """An error (RFC 9457), with two fields of this API: request_id and errors."""

    type: str = Field(default="about:blank", description="No more meaning than the status's own.")
    title: str
    status: int
    detail: str
    request_id: str | None = Field(description="The same as in the X-Request-ID header.")
    errors: list[InvalidField] = []


# For every route: whatever is not a success is a problem.
RESPONSES: dict[int | str, dict[str, Any]] = {
    "default": {
        "description": "An error, as a problem of RFC 9457.",
        "content": {MEDIA_TYPE: {"schema": {"$ref": f"{SCHEMAS}Problem"}}},
    }
}


def add_schemas(openapi: dict[str, Any]) -> None:
    """Add the schemas that ``RESPONSES`` points to. FastAPI adds those of successes only."""
    problem = Problem.model_json_schema(ref_template=f"{SCHEMAS}{{model}}")
    schemas = openapi.setdefault("components", {}).setdefault("schemas", {})
    schemas.update(problem.pop("$defs"), Problem=problem)


def problem(
    status: int,
    detail: str,
    errors: list[InvalidField] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Make an error's response.

    Args:
        status: The HTTP status.
        detail: What went wrong, for the caller.
        errors: The fields to correct, if the request was not valid.
        headers: Headers that the status needs, such as ``Allow``.

    Returns:
        The response.
    """
    content = Problem(
        title=HTTPStatus(status).phrase,
        status=status,
        detail=detail,
        request_id=REQUEST_ID.get(),
        errors=errors or [],
    )
    return JSONResponse(content.model_dump(), status, headers, MEDIA_TYPE)


def register(app: FastAPI) -> None:
    """Answer with a problem whenever FastAPI or a route refuses a request."""

    @app.exception_handler(HTTPException)
    async def refused(_: Request, error: HTTPException) -> JSONResponse:
        headers = dict(error.headers) if error.headers else None
        return problem(error.status_code, error.detail, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, error: RequestValidationError) -> JSONResponse:
        errors = [
            InvalidField(location="/".join(map(str, found["loc"])), detail=found["msg"])
            for found in error.errors()
        ]
        return problem(HTTPStatus.UNPROCESSABLE_ENTITY, "The request is not valid.", errors)
