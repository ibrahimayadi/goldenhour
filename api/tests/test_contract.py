"""The API does what its OpenAPI document says, for requests that Schemathesis makes up (#24).

It sends valid requests and broken ones, from the document alone. Each answer must have a status, a
type and a content that the document announces. A valid request must be accepted, a broken one
refused, and none may make the code fail.
"""

from __future__ import annotations

from typing import Any

import schemathesis
from hypothesis import HealthCheck, settings
from schemathesis import Case

from goldenhour_api.app import create_app
from goldenhour_api.call import KINDS_OF_VEHICLE
from goldenhour_api.settings import Settings

schema = schemathesis.openapi.from_asgi("/v1/openapi.json", create_app(Settings()))


# The same requests each time: a pull request must not fail by chance. No time limit for a single
# one, because GitHub's machines are sometimes slow.
@schema.parametrize()
@settings(
    max_examples=100, derandomize=True, deadline=None, suppress_health_check=list(HealthCheck)
)
def test_the_api_does_what_its_document_says(case: Case[Any]) -> None:
    call: Any = case.body
    count = call.get("number_of_vehicles") if isinstance(call, dict) else None
    if count in (1, 2, 3) and count is not True:  # 1.0 too, which JSON calls an integer.
        # The one rule that the document can only say in words. test_triage.py tests it.
        kinds = sum(call.get(kind) is True for kind in KINDS_OF_VEHICLE)
        call["number_of_vehicles"] = max(count, kinds)
    case.call_and_validate()
