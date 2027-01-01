"""The two pages, the errors, the request ID and the access from other websites."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from http import HTTPStatus

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from conftest import SITE
from goldenhour_api.app import create_app
from goldenhour_api.model_files import MODEL_FOLDER
from goldenhour_api.problems import MEDIA_TYPE
from goldenhour_api.settings import Settings


def test_health(client: TestClient) -> None:
    response = client.get("/v1/health")
    assert response.status_code == HTTPStatus.OK
    assert response.json() == {"status": "ok"}


def test_the_model_page_says_what_the_files_say(client: TestClient) -> None:
    """Every number is compared with the file it comes from, which the registry wrote."""
    record = json.loads((MODEL_FOLDER / "record.json").read_text(encoding="utf-8"))
    metadata = json.loads((MODEL_FOLDER / "metadata.json").read_text(encoding="utf-8"))
    sha256 = hashlib.sha256((MODEL_FOLDER / "model.txt").read_bytes()).hexdigest()
    page = client.get("/v1/model").json()
    scores = page.pop("pr_auc")
    assert page == {
        "name": "lightgbm_frozen",
        "version": sha256[:12],
        "description": metadata["description"],
        "training_years": [2019, 2020, 2021, 2022],
        "calibration_years": [2023],
        "data": metadata["data"],
    }
    validation, test = record["metrics"]["validation"], record["metrics"]["test"]["results"]
    assert scores == {
        "validation": {
            "year": 2023,
            **validation["pr_auc"],
            "calibrated": False,
            "chosen_on_this_year": True,
        },
        "test": {
            "year": 2024,
            **test["pr_auc"],
            "calibrated": True,
            "chosen_on_this_year": False,
        },
    }


def test_the_description_says_it_is_not_for_operational_use(client: TestClient) -> None:
    assert "not for operational use" in client.get("/v1/model").json()["description"]
    assert "not for operational use" in client.get("/v1/openapi.json").json()["info"]["description"]


@pytest.mark.parametrize(
    ("method", "path", "status"),
    [
        ("GET", "/v1/nothing", HTTPStatus.NOT_FOUND),
        ("GET", "/", HTTPStatus.NOT_FOUND),
        ("GET", "/v1/health/", HTTPStatus.NOT_FOUND),
        ("POST", "/v1/health", HTTPStatus.METHOD_NOT_ALLOWED),
    ],
)
def test_a_refused_request_gets_a_problem(
    client: TestClient, method: str, path: str, status: HTTPStatus
) -> None:
    response = client.request(method, path)
    assert response.status_code == status
    assert response.headers["content-type"] == MEDIA_TYPE
    assert response.json() == {
        "type": "about:blank",
        "title": status.phrase,
        "status": status.value,
        "detail": status.phrase,
        "request_id": response.headers["x-request-id"],
        "errors": [],
    }


def test_a_wrong_method_is_told_the_right_one(client: TestClient) -> None:
    assert client.post("/v1/health").headers["allow"] == "GET"


def test_an_invalid_request_is_told_what_to_correct(failing: Callable[[], TestClient]) -> None:
    response = failing().get("/v1/divide", params={"by": "51.5074,-0.1278"})
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    assert response.headers["content-type"] == MEDIA_TYPE
    (error,) = response.json()["errors"]
    assert error["location"] == "query/by"
    assert "valid integer" in error["detail"]
    assert "51.5074" not in response.text, "what the caller sent is not repeated"


def test_a_failure_of_the_code_says_nothing_about_it(failing: Callable[[], TestClient]) -> None:
    response = failing().get("/v1/divide", params={"by": 0})
    assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert response.headers["content-type"] == MEDIA_TYPE
    assert response.json()["request_id"] == response.headers["x-request-id"]
    assert "secret" not in response.text
    assert "ValueError" not in response.text


def test_a_callers_request_id_is_kept_if_it_is_harmless(client: TestClient) -> None:
    response = client.get("/v1/health", headers={"X-Request-ID": "call-42_a.b"})
    assert response.headers["x-request-id"] == "call-42_a.b"


@pytest.mark.parametrize("given", ["", "a b", "x" * 65, '{"level":"ERROR"}', "a;b"])
def test_any_other_request_id_is_replaced(client: TestClient, given: str) -> None:
    answers = [client.get("/v1/health", headers={"X-Request-ID": given}) for _ in range(2)]
    first, second = (answer.headers["x-request-id"] for answer in answers)
    assert len(first) == len(second) == 32
    assert first != second


def test_no_website_may_call_the_api_by_default(client: TestClient) -> None:
    response = client.get("/v1/health", headers={"Origin": SITE})
    assert "access-control-allow-origin" not in response.headers


def test_only_the_listed_website_may_call_the_api() -> None:
    client = TestClient(create_app(Settings(allowed_origins=(SITE,))))
    allowed = client.get("/v1/health", headers={"Origin": SITE})
    assert allowed.headers["access-control-allow-origin"] == SITE
    assert "access-control-allow-credentials" not in allowed.headers
    other = client.get("/v1/health", headers={"Origin": "https://other.example"})
    assert "access-control-allow-origin" not in other.headers
    ask = {"Origin": SITE, "Access-Control-Request-Method": "POST"}
    assert client.options("/v1/model", headers=ask).status_code == HTTPStatus.OK
    refused = client.options("/v1/model", headers=ask | {"Access-Control-Request-Method": "PUT"})
    assert refused.status_code == HTTPStatus.BAD_REQUEST


def test_a_failure_can_be_read_by_the_listed_website() -> None:
    """A browser hides an answer without the header, so the site could not show the error."""
    app = create_app(Settings(allowed_origins=(SITE,)))

    @app.get("/v1/fail")
    def fail() -> None:
        raise ValueError

    response = TestClient(app).get("/v1/fail", headers={"Origin": SITE})
    assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert response.headers["access-control-allow-origin"] == SITE


def test_the_documentation_describes_every_route_and_its_errors(
    app: FastAPI, client: TestClient
) -> None:
    assert client.get("/v1/docs").status_code == HTTPStatus.OK
    assert client.get("/docs").status_code == HTTPStatus.NOT_FOUND
    document = client.get("/v1/openapi.json").json()
    assert document == app.openapi(), "a second reading is the same"
    assert set(document["paths"]) == {"/v1/health", "/v1/model"}
    for path in document["paths"].values():
        for operation in path.values():
            assert set(operation["responses"]) == {"200", "default"}
            assert set(operation["responses"]["default"]["content"]) == {MEDIA_TYPE}
    text = json.dumps(document)
    schemas = document["components"]["schemas"]
    pointed = {part.split('"')[0] for part in text.split("#/components/schemas/")[1:]}
    assert pointed <= set(schemas), "every reference leads somewhere"
    assert {"Problem", "InvalidField"} <= pointed
