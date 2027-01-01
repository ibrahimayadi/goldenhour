"""What a caller sends to ``/v1/triage``, and the model's 26 inputs that follow from it.

The codes that are accepted are those the model met in training, from its own ``metadata.json``.
DfT's data guide gives their meaning. Every field is required, and "not known" is accepted only
where training had it too: the code -1, or null for the speed limit and the place (ADR-0034).
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationInfo,
    create_model,
    field_validator,
)
from pydantic.config import JsonDict

# The pipeline's own limits for Great Britain (ml/configs/contracts.yaml); a test compares them.
LATITUDES = (49.5, 61.5)
LONGITUDES = (-8.5, 2.5)
# Only to refuse a senseless number. Above 17, the most in training, the risk stays the same.
MOST_VEHICLES = 999
LAST_HOUR = 23
MISSING_CODE = "-1"
# The model's inputs that the API works out. The caller is not asked for them.
DERIVED = frozenset({"hour_of_day", "day_of_week", "month"})
DAYS_IN_A_WEEK = 7
# In the data a vehicle is of one kind only, so there are never fewer vehicles than kinds.
KINDS_OF_VEHICLE = (
    "cyclist_involved",
    "motorcycle_involved",
    "hgv_involved",
    "bus_or_coach_involved",
)

type Value = str | float | bool | None

# An invented call, one of the three in ml/configs/invented_calls.yaml. It describes no real
# collision.
EXAMPLE: JsonDict = {
    "date": "2023-11-10",
    "hour_of_day": 22,
    "place": {"latitude": 53.8, "longitude": -1.5},
    "police_force": "13",
    "local_authority": "E08000035",
    "urban_or_rural_area": "1",
    "first_road_class": "3",
    "road_type": "6",
    "speed_limit": 30,
    "junction_detail": "0",
    "junction_control": "-1",
    "second_road_class": "0",
    "pedestrian_crossing": "0",
    "trunk_road_flag": "2",
    "light_conditions": "4",
    "weather_conditions": "1",
    "road_surface_conditions": "1",
    "number_of_vehicles": 1,
    "pedestrian_casualty": True,
    "cyclist_involved": False,
    "motorcycle_involved": False,
    "hgv_involved": False,
    "bus_or_coach_involved": False,
}


def _iso_date(value: object) -> object:
    """Let through only text like 2027-01-31. Pydantic would also take a number of seconds."""
    if isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        return value
    raise ValueError("the date must be text like 2027-01-31")


def _whole(value: object) -> object:
    """Read 2.0 as 2. They are the same number in JSON, and some clients write it so."""
    return int(value) if isinstance(value, float) and value.is_integer() else value


class Given(BaseModel):
    """What the caller gives: nothing unlisted, and no value of another type."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class Place(Given):
    """Coordinates in degrees (WGS 84), within Great Britain."""

    latitude: float = Field(ge=LATITUDES[0], le=LATITUDES[1])
    longitude: float = Field(ge=LONGITUDES[0], le=LONGITUDES[1])


class Call(Given):
    """What is known when a road collision is first reported.

    ``call_type`` adds the coded fields.
    """

    model_config = ConfigDict(json_schema_extra={"examples": [EXAMPLE]})

    date: Annotated[dt.date, BeforeValidator(_iso_date)] = Field(
        strict=False,
        description="The date in Great Britain. It gives the day of the week, the month, and the "
        "system in which the police force records severity.",
    )
    hour_of_day: Annotated[int, BeforeValidator(_whole)] = Field(
        ge=0, le=LAST_HOUR, description="The hour in Great Britain, 0 to 23."
    )
    place: Place | None = Field(description="Where it is. Null if not known.")
    speed_limit: Literal[20, 30, 40, 50, 60, 70] | None = Field(
        description="In miles per hour. Null if not known."
    )
    pedestrian_casualty: bool = Field(description="Whether a pedestrian is injured.")
    cyclist_involved: bool = Field(description="Whether a pedal cycle is involved.")
    motorcycle_involved: bool = Field(description="Whether a motorcycle of any size is involved.")
    hgv_involved: bool = Field(description="Whether a goods vehicle over 3.5 tonnes is involved.")
    bus_or_coach_involved: bool = Field(
        description="Whether a bus or coach with 17 or more passenger seats is involved."
    )
    number_of_vehicles: Annotated[int, BeforeValidator(_whole)] = Field(
        ge=1,
        le=MOST_VEHICLES,
        description="Every vehicle involved. Bicycles and motorcycles count, so a car that hits a "
        "cyclist is 2. Pedestrians do not. It cannot be less than the kinds of vehicle involved.",
    )

    @field_validator("number_of_vehicles")
    @classmethod
    def _one_for_each_kind(cls, count: int, others: ValidationInfo) -> int:
        """Refuse what no collision can be, such as a bicycle and a bus in one vehicle."""
        if count < sum(others.data.get(kind, False) for kind in KINDS_OF_VEHICLE):
            raise ValueError("fewer vehicles than kinds of vehicle: a bicycle is a vehicle too")
        return count

    def inputs(self, injury_based_from: Mapping[str, dt.date | None]) -> dict[str, Value]:
        """Work out the model's inputs, by their names.

        Args:
            injury_based_from: When each police force adopted injury-based severity reporting, or
                None if it has not, from ``adoption_dates``.

        Returns:
            The model's 26 inputs.
        """
        given: dict[str, Value] = self.model_dump(exclude={"date", "hour_of_day", "place"})
        start = injury_based_from[str(given["police_force"])]
        return given | {
            "hour_of_day": str(self.hour_of_day),
            # DfT counts from Sunday, 1, to Saturday, 7.
            "day_of_week": str(self.date.isoweekday() % DAYS_IN_A_WEEK + 1),
            "month": str(self.date.month),
            "latitude": self.place.latitude if self.place else None,
            "longitude": self.place.longitude if self.place else None,
            "reporting_regime": start is not None and self.date >= start,
        }


def adoption_dates(metadata: Mapping[str, Any]) -> dict[str, dt.date | None]:
    """Read when each police force adopted injury-based severity reporting."""
    return {
        force: None if start is None else dt.date.fromisoformat(start)
        for force, start in metadata["injury_based_reporting_from"].items()
    }


def call_type(features: Sequence[Mapping[str, Any]]) -> type[Call]:
    """Make the type of a call that has the model's own codes.

    Args:
        features: The model's inputs, from ``metadata.json``.

    Returns:
        ``Call`` with one more field for each coded input that the caller must give.
    """
    coded: dict[str, Any] = {
        feature["name"]: (
            StrEnum(_type_name(feature["name"]), {code: code for code in feature["codes"]}),
            Field(strict=False, description=_description(feature)),
        )
        for feature in features
        if feature["codes"] and feature["name"] not in DERIVED
    }
    summary = "What is known when a road collision is first reported."
    return create_model("Call", __base__=Call, __doc__=summary, **coded)


def _type_name(name: str) -> str:
    return "".join(word.capitalize() for word in name.split("_"))


def _description(feature: Mapping[str, Any]) -> str:
    """Say what the codes mean, for the documentation page."""
    labels = "; ".join(f"{code}: {label}" for code, label in feature["labels"].items())
    unknown = f"{MISSING_CODE} if not known" if MISSING_CODE in feature["codes"] else None
    sentences = [feature["label"], feature["codes_are"], labels, unknown, feature["note"]]
    return " ".join(f"{sentence.rstrip('.')}." for sentence in sentences if sentence)
