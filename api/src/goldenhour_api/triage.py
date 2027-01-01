"""The route ``/v1/triage``."""

from __future__ import annotations

import json
from collections.abc import Mapping

from fastapi import APIRouter

from goldenhour_api.call import Call, adoption_dates, call_type
from goldenhour_api.frozen_model import FrozenModel
from goldenhour_api.schemas import Triage


def add_triage(router: APIRouter, files: Mapping[str, bytes], version: str) -> None:
    """Load the model, and add the route that asks it.

    Args:
        router: The API's routes.
        files: The model's approved files, from ``model_files.read_approved``.
        version: The model's version.
    """
    metadata = json.loads(files["metadata.json"])
    model = FrozenModel(files, version)
    injury_based_from = adoption_dates(metadata)

    def triage(call: Call) -> Triage:
        """Estimate the risk that a collision is fatal or serious, from what the first call says.

        A research prototype, not for operational use. The API keeps nothing that is sent.
        """
        return model.answer(call.inputs(injury_based_from))

    # FastAPI reads the request's type here. It is known only now, because it has the model's codes.
    triage.__annotations__["call"] = call_type(metadata["features"])
    router.post("/triage", summary="How severe is this collision likely to be?")(triage)
