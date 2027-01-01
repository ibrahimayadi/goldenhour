"""``/v1/triage`` gives the frozen model's answers, and takes only what the model was trained on.

The expected answers are in ``reports/metrics/lightgbm_export.json``. The pipeline wrote them by
asking the frozen model itself, for three invented calls and 250 made-up ones that use every code
it knows (ADR-0032). None is a real collision.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import math
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.exceptions import HTTPException
from starlette.types import Message, Receive, Scope, Send

from goldenhour_api.app import LARGEST_REQUEST
from goldenhour_api.call import (
    DERIVED,
    EXAMPLE,
    KINDS_OF_VEHICLE,
    LATITUDES,
    LONGITUDES,
    MOST_VEHICLES,
    Call,
    adoption_dates,
    call_type,
)
from goldenhour_api.frozen_model import FACTORS, FrozenModel
from goldenhour_api.middleware import LimitedBody
from goldenhour_api.model_files import MODEL_FOLDER, read_approved
from goldenhour_api.problems import MEDIA_TYPE

FILES = read_approved(MODEL_FOLDER)
METADATA = json.loads(FILES["metadata.json"])
FEATURES = {feature["name"]: feature for feature in METADATA["features"]}
ADOPTION = adoption_dates(METADATA)
CODED = [name for name, f in FEATURES.items() if f["codes"] and name not in DERIVED]
STORED = json.loads(
    (MODEL_FOLDER.parents[1] / "reports" / "metrics" / "lightgbm_export.json").read_text("utf-8")
)
ANSWERS = STORED["answers"]
# ADR-0015's: the most that two machines may differ.
TOLERANCE = 1e-9


@pytest.fixture(scope="module")
def model() -> FrozenModel:
    return FrozenModel(FILES, "test")


def _inputs(place: int) -> dict[str, Any]:
    return {name: values[place] for name, values in STORED["inputs"].items()}


def _close(stored: float) -> Any:
    return pytest.approx(stored, rel=TOLERANCE, abs=TOLERANCE)


def _check(answer: Mapping[str, Any], place: int) -> None:
    """Compare one answer with the stored one: the risk, the level and the five factors."""
    assert answer["risk"] == _close(ANSWERS["risk"][place])
    assert answer["priority"] == ANSWERS["level"][place]
    shap = {name: values[place] for name, values in ANSWERS["contributions"].items()}
    largest = sorted(shap, key=lambda name: abs(shap[name]), reverse=True)[:5]
    assert [factor["feature"] for factor in answer["factors"]] == largest
    for factor in answer["factors"]:
        assert factor["label"] == FEATURES[factor["feature"]]["label"]
        assert factor["contribution"] == _close(shap[factor["feature"]])


def test_every_stored_answer_is_given_again(model: FrozenModel) -> None:
    count = len(STORED["calls"])
    assert count == 253
    for place in range(count):
        _check(model.answer(_inputs(place)).model_dump(), place)


def _as_a_caller(inputs: Mapping[str, Any]) -> dict[str, Any] | None:
    """Write a stored call as a caller would, or None if none could send it.

    The made-up calls mix their values at random. One with a latitude and no longitude, with fewer
    vehicles than kinds of vehicle, or with a reporting system that its police force never had, has
    no equivalent request.
    """
    if (inputs["latitude"] is None) != (inputs["longitude"] is None):
        return None
    if inputs["number_of_vehicles"] < sum(inputs[kind] for kind in KINDS_OF_VEHICLE):
        return None
    for day in range(40 * 366):
        date = dt.date(1990, 1, 1) + dt.timedelta(days=day)
        start = ADOPTION[inputs["police_force"]]
        if (
            str(date.month) == inputs["month"]
            and date.strftime("%A") == FEATURES["day_of_week"]["labels"][inputs["day_of_week"]]
            and (start is not None and date >= start) == inputs["reporting_regime"]
        ):
            break
    else:
        return None
    worked_out = {"latitude", "longitude", "reporting_regime", *DERIVED}
    speed = inputs["speed_limit"]
    return {name: value for name, value in inputs.items() if name not in worked_out} | {
        "date": date.isoformat(),
        "hour_of_day": int(inputs["hour_of_day"]),
        "place": None
        if inputs["latitude"] is None
        else {"latitude": inputs["latitude"], "longitude": inputs["longitude"]},
        "speed_limit": None if speed is None else int(speed),
        "number_of_vehicles": int(inputs["number_of_vehicles"]),
    }


def test_the_stored_answers_come_back_over_http(client: TestClient) -> None:
    """This also tests what the API works out: the day, the month and the reporting system."""
    sent = 0
    for place in range(len(STORED["calls"])):
        call = _as_a_caller(_inputs(place))
        if call is not None:
            response = client.post("/v1/triage", json=call)
            assert response.status_code == HTTPStatus.OK, response.text
            _check(response.json(), place)
            sent += 1
    assert sent == 198, "the other 55 have no equivalent request"


def test_the_example_is_the_published_invented_call(client: TestClient) -> None:
    assert STORED["calls"][0] == "pedestrian_at_night"
    answer = client.post("/v1/triage", json=EXAMPLE).json()
    _check(answer, 0)
    assert answer["model_version"] == client.get("/v1/model").json()["version"]
    document = client.get("/v1/openapi.json").json()
    assert document["components"]["schemas"]["Call"]["examples"] == [EXAMPLE]


def test_the_factors_are_five_and_the_largest_first(model: FrozenModel) -> None:
    answers = [model.answer(_inputs(place)) for place in range(20)]
    for answer in answers:
        sizes = [abs(factor.contribution) for factor in answer.factors]
        assert len(sizes) == FACTORS == 5
        assert sizes == sorted(sizes, reverse=True)
    signs = {factor.contribution > 0 for answer in answers for factor in answer.factors}
    assert signs == {True, False}, "a factor that lowers the risk counts too"


@pytest.mark.parametrize(
    ("step", "level"), [(0.0, "P1"), (-1.0, "P1"), (1.0, "P2")], ids=["at", "below", "above"]
)
def test_a_risk_exactly_at_a_cut_off_is_the_more_urgent_level(
    model: FrozenModel, step: float, level: str
) -> None:
    """The cut-off is moved to one call's own risk, or to the next number below or above it."""
    risk = model.answer(_inputs(0)).risk
    thresholds = json.loads(FILES["thresholds.json"])
    first = thresholds["levels"][0]
    first["at_or_above"] = risk if step == 0 else math.nextafter(risk, step)
    moved = FrozenModel({**FILES, "thresholds.json": json.dumps(thresholds).encode()}, "test")
    assert moved.answer(_inputs(0)).priority == level


def test_several_requests_at_once_get_their_own_answers(model: FrozenModel) -> None:
    alone = [model.answer(_inputs(place)) for place in range(100)]
    with ThreadPoolExecutor(8) as pool:
        together = pool.map(lambda place: model.answer(_inputs(place % 100)), range(400))
        assert list(together) == alone * 4


def test_more_vehicles_than_in_training_count_as_the_most_in_training(model: FrozenModel) -> None:
    most, more = (
        model.answer(_inputs(0) | {"number_of_vehicles": count}).risk
        for count in (17, MOST_VEHICLES)
    )
    assert more == most


@pytest.mark.parametrize("change", [{"ksi": 1.0}, {"month": None}], ids=["one more", "one less"])
def test_the_model_takes_exactly_its_own_inputs(
    model: FrozenModel, change: dict[str, float | None]
) -> None:
    inputs = _inputs(0) | change
    with pytest.raises(ValueError, match="not the model's"):
        model.answer({name: value for name, value in inputs.items() if value is not None})


# --- what the caller may send -------------------------------------------------------------------


def _worked_out(**changes: Any) -> dict[str, Any]:
    call: Call = call_type(METADATA["features"]).model_validate(EXAMPLE | changes)
    return call.inputs(ADOPTION)


def test_the_date_gives_dfts_day_of_the_week() -> None:
    """DfT's week starts on Sunday, with 1. 3 January 2027 is a Sunday."""
    days = [_worked_out(date=f"2027-01-0{day}")["day_of_week"] for day in range(3, 10)]
    assert days == ["1", "2", "3", "4", "5", "6", "7"]
    labels = FEATURES["day_of_week"]["labels"]
    assert labels["1"] == "Sunday"
    assert labels["7"] == "Saturday"


def test_the_examples_inputs_are_the_invented_calls() -> None:
    assert _worked_out() == _inputs(0)


def test_the_date_gives_the_month_and_the_hour_is_kept() -> None:
    inputs = _worked_out(date="2026-12-31", hour_of_day=0)
    assert (inputs["month"], inputs["hour_of_day"]) == ("12", "0")


@pytest.mark.parametrize(
    ("force", "date", "injury_based"),
    [
        ("6", "2021-01-31", False),
        ("6", "2021-02-01", True),  # Greater Manchester's first day
        ("12", "2027-01-01", False),  # North Yorkshire has no date
    ],
)
def test_the_force_and_the_date_give_the_reporting_system(
    force: str, date: str, injury_based: bool
) -> None:
    assert _worked_out(police_force=force, date=date)["reporting_regime"] is injury_based


def test_an_unknown_place_or_speed_limit_is_a_missing_number() -> None:
    inputs = _worked_out(place=None, speed_limit=None)
    assert [inputs[name] for name in ("latitude", "longitude", "speed_limit")] == [None] * 3


def test_the_accepted_codes_are_the_models_own(client: TestClient) -> None:
    schemas = client.get("/v1/openapi.json").json()["components"]["schemas"]
    call = schemas["Call"]["properties"]
    for name in CODED:
        enum = schemas[call[name]["$ref"].rpartition("/")[2]]["enum"]
        assert enum == FEATURES[name]["codes"], name
        for label in FEATURES[name]["labels"].values():
            assert label.rstrip(".") in call[name]["description"], name
    assert set(schemas["Call"]["required"]) == set(call), "nothing is optional"
    assert call["junction_control"]["description"].endswith("(ADR-0024).")
    given = set(call) - {"date", "place"} | {"latitude", "longitude", "reporting_regime"} | DERIVED
    assert given == set(FEATURES), "nothing is asked for that the model does not use"


def _refused(client: TestClient, call: object) -> list[str]:
    """Send a request that must be refused, and return where its errors are."""
    response = client.post("/v1/triage", json=call)
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY, response.text
    assert response.headers["content-type"] == MEDIA_TYPE
    return [error["location"] for error in response.json()["errors"]]


@pytest.mark.parametrize("name", EXAMPLE)
def test_every_field_is_required(client: TestClient, name: str) -> None:
    call = {field: value for field, value in EXAMPLE.items() if field != name}
    assert _refused(client, call) == [f"body/{name}"]


@pytest.mark.parametrize("name", CODED)
def test_a_code_the_model_does_not_know_is_refused(client: TestClient, name: str) -> None:
    """The pipeline's own encoding would take it for a missing value, without a word."""
    codes = FEATURES[name]["codes"]
    wrong: list[object] = ["98", "", " 1", None, True, 1]
    if "-1" not in codes:
        wrong.append("-1")  # Never missing in training, so "not known" is not an answer.
    for value in wrong:
        assert _refused(client, EXAMPLE | {name: value}) == [f"body/{name}"], value


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("date", ["2023-02-29", "10/11/2023", "2023-11-10T00:00:00", ""]),
        ("date", [1699574400, "1699574400"]),  # Midnight, in seconds: Pydantic would take both.
        ("hour_of_day", [-1, 24, "22", 22.5, True, None]),
        ("speed_limit", [0, 25, 80, -1, 99, "30", True]),
        ("number_of_vehicles", [0, MOST_VEHICLES + 1, 10**400, "2", 1.5, True, None]),
        ("pedestrian_casualty", [1, "true", None]),
    ],
)
def test_a_value_of_another_kind_is_refused(
    client: TestClient, name: str, values: list[object]
) -> None:
    for value in values:
        assert _refused(client, EXAMPLE | {name: value}) == [f"body/{name}"], value


def test_fewer_vehicles_than_kinds_of_vehicle_are_refused(client: TestClient) -> None:
    """A lorry and a bicycle are two vehicles, in the data and so in the model."""
    call = EXAMPLE | {"hgv_involved": True, "cyclist_involved": True}
    assert _refused(client, call | {"number_of_vehicles": 1}) == ["body/number_of_vehicles"]
    response = client.post("/v1/triage", json=call | {"number_of_vehicles": 2})
    assert response.status_code == HTTPStatus.OK
    for kind in KINDS_OF_VEHICLE:  # Alone, each can be the only vehicle.
        response = client.post("/v1/triage", json=EXAMPLE | {kind: True})
        assert response.status_code == HTTPStatus.OK


def test_the_document_says_that_a_bicycle_is_a_vehicle(client: TestClient) -> None:
    """A caller who counts only the car would get another risk, and no error."""
    call = client.get("/v1/openapi.json").json()["components"]["schemas"]["Call"]["properties"]
    assert "a car that hits a cyclist is 2" in call["number_of_vehicles"]["description"]


@pytest.mark.parametrize("axis", ["latitude", "longitude"])
def test_a_place_outside_great_britain_is_refused(client: TestClient, axis: str) -> None:
    place: dict[str, object] = {"latitude": 53.8, "longitude": -1.5}
    lowest, highest = {"latitude": LATITUDES, "longitude": LONGITUDES}[axis]
    for inside in (lowest, highest):
        call = EXAMPLE | {"place": place | {axis: inside}}
        assert client.post("/v1/triage", json=call).status_code == HTTPStatus.OK
    for outside in (lowest - 0.1, highest + 0.1, "53.8", None):
        call = EXAMPLE | {"place": place | {axis: outside}}
        assert _refused(client, call) == [f"body/place/{axis}"]
    del place[axis]
    assert _refused(client, EXAMPLE | {"place": place}) == [f"body/place/{axis}"]


def test_a_field_the_model_does_not_use_is_refused(client: TestClient) -> None:
    """Above all what nobody knows at the first call, such as the severity itself."""
    assert _refused(client, EXAMPLE | {"collision_severity": "1"}) == ["body/collision_severity"]
    assert _refused(client, EXAMPLE | {"reporting_regime": True}) == ["body/reporting_regime"]


@pytest.mark.parametrize(
    ("body", "status"),
    [
        *((body, 422) for body in (b"NaN", b"[]", b"", b"{", b'"\xed\xa0\x80"')),
        *((body, 400) for body in (b"\xff", b"[" * 10_000, b"9" * 5_000)),
    ],
    ids=lambda value: str(value)[:12],
)
def test_what_is_not_a_call_is_refused(client: TestClient, body: bytes, status: int) -> None:
    response = client.post("/v1/triage", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == status
    assert response.headers["content-type"] == MEDIA_TYPE


def test_a_whole_number_may_be_written_with_a_point(client: TestClient) -> None:
    """JSON has one kind of number, and its schema calls 2.0 an integer."""
    written = EXAMPLE | {"hour_of_day": 22.0, "number_of_vehicles": 1.0, "speed_limit": 30.0}
    answers = [client.post("/v1/triage", json=call).json() for call in (EXAMPLE, written)]
    assert answers[0] == answers[1]
    assert answers[0]["priority"] == "P1"


def test_not_a_number_is_refused(client: TestClient) -> None:
    """Python reads NaN in JSON, and the model would take it for a missing value."""
    body = json.dumps(EXAMPLE).replace("53.8", "NaN")
    response = client.post("/v1/triage", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    assert [e["location"] for e in response.json()["errors"]] == ["body/place/latitude"]


def test_a_request_that_is_too_large_is_refused(client: TestClient) -> None:
    headers = {"Content-Type": "application/json"}
    call = json.dumps(EXAMPLE).encode()
    largest = client.post("/v1/triage", content=call.ljust(LARGEST_REQUEST), headers=headers)
    assert largest.status_code == HTTPStatus.OK
    response = client.post("/v1/triage", content=call.ljust(LARGEST_REQUEST + 1), headers=headers)
    assert response.status_code == HTTPStatus.REQUEST_ENTITY_TOO_LARGE
    assert response.headers["content-type"] == MEDIA_TYPE
    assert len(response.headers["x-request-id"]) == 32


def test_a_request_that_is_too_large_is_refused_while_it_arrives() -> None:
    """Otherwise it would fill the memory first. The test client sends a body in one piece, so this
    test plays the server."""
    received = 0

    async def receive() -> Message:
        nonlocal received
        received += 1
        return {"type": "http.request", "body": b" " * 100, "more_body": received < 50}

    async def read_everything(scope: Scope, receive: Receive, send: Send) -> None:
        while (await receive())["more_body"]:
            pass

    async def send(message: Message) -> None:
        raise AssertionError("nothing is answered here")

    with pytest.raises(HTTPException, match="413"):
        asyncio.run(LimitedBody(read_everything, 1000)({"type": "http"}, receive, send))
    assert received == 11, "ten pieces are allowed, and the next one is refused"
