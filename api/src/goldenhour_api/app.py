"""The application: its routes, and what surrounds them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from goldenhour_api import problems
from goldenhour_api.middleware import (
    REQUEST_ID_HEADER,
    LimitedBody,
    RequestContext,
    UnexpectedErrors,
)
from goldenhour_api.model_card import model_card
from goldenhour_api.model_files import MODEL_FOLDER, read_approved
from goldenhour_api.schemas import Health, ModelCard
from goldenhour_api.settings import Settings
from goldenhour_api.triage import add_triage

VERSION = "v1"
# In bytes. A call is under 1,000.
LARGEST_REQUEST = 16 * 1024


class GoldenHourAPI(FastAPI):
    """FastAPI, with the errors' schemas in the OpenAPI document."""

    def openapi(self) -> dict[str, Any]:
        """Return the OpenAPI document."""
        if self.openapi_schema is None:
            problems.add_schemas(super().openapi())
        return super().openapi()


def create_app(settings: Settings, model_folder: Path = MODEL_FOLDER) -> FastAPI:
    """Build the API. The model's files are checked first, so a wrong one means no API at all.

    Args:
        settings: What differs between the places that run it.
        model_folder: Where the model's files are.

    Returns:
        The application.

    Raises:
        ModelFilesError: If a model file is missing or is not the approved one.
    """
    files = read_approved(model_folder)
    card = model_card(files)
    app = GoldenHourAPI(
        title="GoldenHour",
        version=VERSION,
        description=card.description,
        docs_url=f"/{VERSION}/docs",
        openapi_url=f"/{VERSION}/openapi.json",
        redoc_url=None,
        swagger_ui_oauth2_redirect_url=None,
        redirect_slashes=False,
    )
    router = APIRouter(prefix=f"/{VERSION}", responses=problems.RESPONSES)

    @router.get("/health", summary="Is the service running?")
    def health() -> Health:
        return Health()

    @router.get("/model", summary="Which model answers, and how good is it?")
    def model() -> ModelCard:
        return card

    add_triage(router, files, card.version)
    app.include_router(router)
    problems.register(app)
    # The last one added is the outermost: every answer gets an ID and a log line.
    app.add_middleware(LimitedBody, largest=LARGEST_REQUEST)
    app.add_middleware(UnexpectedErrors)
    if settings.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.allowed_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
            expose_headers=[REQUEST_ID_HEADER],
        )
    app.add_middleware(RequestContext)
    return app
