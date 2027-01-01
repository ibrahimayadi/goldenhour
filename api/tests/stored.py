"""The frozen model's stored answers, and the same calls written as a caller would send them.

The pipeline wrote them in ``reports/metrics/lightgbm_export.json`` by asking the frozen model
itself, for three invented calls and 250 made-up ones that use every code it knows (ADR-0032).
None is a real collision.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Mapping
from typing import Any

from goldenhour_api.call import DERIVED, KINDS_OF_VEHICLE, adoption_dates
from goldenhour_api.model_files import MODEL_FOLDER, read_approved

METADATA = json.loads(read_approved(MODEL_FOLDER)["metadata.json"])
FEATURES = {feature["name"]: feature for feature in METADATA["features"]}
ADOPTION = adoption_dates(METADATA)
STORED = json.loads(
    (MODEL_FOLDER.parents[1] / "reports" / "metrics" / "lightgbm_export.json").read_text("utf-8")
)
ANSWERS = STORED["answers"]
CALLS = len(STORED["calls"])
# ADR-0015's: the most that two machines may differ.
TOLERANCE = 1e-9


def stored_inputs(place: int) -> dict[str, Any]:
    """Return the model's inputs for one stored call."""
    return {name: values[place] for name, values in STORED["inputs"].items()}


def differences(answer: Mapping[str, Any], place: int) -> list[str]:
    """Name what differs from the stored answer: the risk, the level or one of the five factors."""
    shap = {name: values[place] for name, values in ANSWERS["contributions"].items()}
    largest = sorted(shap, key=lambda name: abs(shap[name]), reverse=True)[:5]
    factors = answer["factors"]
    found = []
    if not _close(answer["risk"], ANSWERS["risk"][place]):
        found.append("risk")
    if answer["priority"] != ANSWERS["level"][place]:
        found.append("priority")
    if [factor["feature"] for factor in factors] != largest:
        return [*found, "factors"]
    for factor in factors:
        name = factor["feature"]
        if factor["label"] != FEATURES[name]["label"]:
            found.append(f"label of {name}")
        if not _close(factor["contribution"], shap[name]):
            found.append(f"contribution of {name}")
    return found


def _close(given: float, stored: float) -> bool:
    return math.isclose(given, stored, rel_tol=TOLERANCE, abs_tol=TOLERANCE)


def as_a_caller(model_inputs: Mapping[str, Any]) -> dict[str, Any] | None:
    """Write a stored call as a caller would, or None if none could send it.

    The made-up calls mix their values at random. One with a latitude and no longitude, with fewer
    vehicles than kinds of vehicle, or with a reporting system that its police force never had, has
    no equivalent request.
    """
    if (model_inputs["latitude"] is None) != (model_inputs["longitude"] is None):
        return None
    if model_inputs["number_of_vehicles"] < sum(model_inputs[kind] for kind in KINDS_OF_VEHICLE):
        return None
    start = ADOPTION[model_inputs["police_force"]]
    for day in range(40 * 366):
        date = dt.date(1990, 1, 1) + dt.timedelta(days=day)
        if (
            str(date.month) == model_inputs["month"]
            and date.strftime("%A")
            == FEATURES["day_of_week"]["labels"][model_inputs["day_of_week"]]
            and (start is not None and date >= start) == model_inputs["reporting_regime"]
        ):
            break
    else:
        return None
    worked_out = {"latitude", "longitude", "reporting_regime", *DERIVED}
    speed = model_inputs["speed_limit"]
    return {name: value for name, value in model_inputs.items() if name not in worked_out} | {
        "date": date.isoformat(),
        "hour_of_day": int(model_inputs["hour_of_day"]),
        "place": None
        if model_inputs["latitude"] is None
        else {"latitude": model_inputs["latitude"], "longitude": model_inputs["longitude"]},
        "speed_limit": None if speed is None else int(speed),
        "number_of_vehicles": int(model_inputs["number_of_vehicles"]),
    }
