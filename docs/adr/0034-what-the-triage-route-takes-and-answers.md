---
status: accepted
date: 2027-01-01
decision-makers: project owner (choices 4, 5 and 6 of M4's plan and its conditions 1, 4 and 5, 2026-12-31); Claude Code (proposed the rest in issues #23 and #24, for the owner's review before the merge)
---

# Ask for what a caller knows, and answer with the frozen model's own numbers

## Context and Problem Statement

`POST /v1/triage` is the API's purpose: the details of a collision go in, and its risk of being fatal or serious
comes out, with a priority level and the five factors that weighed most (spec §5). The model takes 26 numbers in an
encoding of its own, and some are not things that a person on the phone would say, such as the system in which
the police force records severity.

What does the caller send, what is refused, and how do we know that the answer is the frozen model's?

## Decision Drivers

* The model must not be asked about values it never saw in training, or answer as if nothing were wrong.
* The answers must be the evaluated model's. Nothing about it may change (M4's condition 1).
* A call says where and when someone may have been hurt. Nothing of it may stay in the logs.
* 95% of warm requests must be answered in under 300 ms (spec §5).

## Considered Options

1. The caller sends what they know, and the API works out the rest.
2. The caller sends the model's 26 inputs.

## Decision Outcome

Chosen option: "1" (the owner's choice 5).

**What the caller sends.** 23 fields, all required. The date and the hour give the hour, the day of the week, the
month and, with the police force, the reporting system. The place is one field with both coordinates, or null. The
other fields are the model's own.

**What is refused**, with the name of the field:

* a code that the model does not know. The accepted codes are those of its training, from its own `metadata.json`.
  DfT's data guide gives their meaning. Issue #23 asked for the guide's own list, but the model knows nothing about a
  code that is in the guide and was never in training;
* "not known" in a field where training never had it. Where it did, it is the code -1, or null for the place and
  the speed limit (choice 4);
* a field that is missing, or one that the model does not use, such as the severity itself;
* a value of another type, such as `"30"` or `1` for true. The one tolerance is 2.0 for 2, which JSON does not
  distinguish;
* fewer vehicles than kinds of vehicle. In the data a vehicle is of one kind, so a lorry and a bicycle are two;
* a place outside Great Britain, by the limits that the pipeline's own data contract uses;
* a request of more than 16 KB, while it is still arriving.

**What the API does not check:**

* whether the vehicles were counted as the data counts them, where a bicycle is a vehicle. A car that hits a cyclist
  is 2. A caller who sends 1 describes a cyclist alone, which is possible, so the API cannot tell. The mistake matters:
  in one example it turns P3 into P1. The field's description warns of it, and the website must ask the question
  clearly (M5);
* whether the local authority, the police force and the coordinates agree: the project has no table that links them;
* whether the junction fields agree with each other. Away from a junction, the training data has the code -1 for
  the junction's control, not 0, and the field's description says so;
* the year. Only its effect on the reporting system counts, so any date is accepted. The model learnt from 2019 to
  2022. It was tested on 2024 and checked on 2025, where its probabilities are less well calibrated (README). No
  later year has been checked;
* a field that is written twice in the same request. The last one counts, as Python reads JSON.

**What the API answers:**

* `risk`, after calibration and without rounding;
* `priority`, P1, P2 or P3, from the frozen cut-offs. A risk exactly at one gets the more urgent level (choice 6);
* `factors`, the five inputs with the largest SHAP values in either direction. They are in log-odds before
  calibration, as LightGBM gives them (ADR-0024). They explain the model's answer, and not what causes severe
  collisions. The field's description says so;
* `model_version`, the same as in `/v1/model`.

**LightGBM is in one module**, `goldenhour_api/frozen_model.py`. It is given the bytes whose hash was checked, and
loads the model once, when the API starts. Each request uses one thread. LightGBM's own messages go to the JSON logs.

**The model is asked without the gate.** In the pipeline, `goldenhour.models.gate` makes every model call. The API
cannot use it: it is part of the pipeline's package, with pandas and the rest. So two calls need an exemption from
the leakage test, which the owner approved on 2027-01-01 (ADR-0007, note of that day). In place of the gate:

* a test compares the model's inputs with the allowlist, in both directions;
* `FrozenModel.answer` refuses inputs that are not exactly the model's;
* the request refuses any field that is not listed.

### Consequences

* Good, because a caller needs no knowledge of the model's encoding or of DfT's reporting systems.
* Good, because the same list of codes makes the check, the documentation page and the encoding.
* Bad, because a caller must give DfT's codes, such as `"6"` for a single carriageway. The documentation page lists
  them, and the website will show words (M5).
* Bad, because strict types refuse some requests that a person would understand.
* Bad, because every caller waits for the factors, which take far longer to compute than the risk.
* Neutral: the tests need Schemathesis, which brings 18 more packages to the development tools. The API itself
  still needs four.

### Confirmation

* `api/tests/test_triage.py`: the 253 stored answers of the frozen model (ADR-0032) come back within ADR-0015's
  tolerance of 1e-9, with the same levels and the same five factors. 198 of them are also sent over HTTP, as a
  caller would write them. The other 55 have no equivalent request, such as a latitude without a longitude. On the
  development machine every risk and every factor was identical to the last digit.
* `api/tests/test_contract.py`: Schemathesis makes up valid and broken requests from the OpenAPI document. The API
  must accept the first, refuse the second and never fail. The rule on the number of vehicles is not in the document's
  schema, only in its words, so the test raises that number where the rule needs it.
* `api/tests/test_logs.py`: accepted, refused and unreadable calls with coordinates, one of them on a real server,
  leave only the route, the status and the duration.
* `api/tests/test_speed.py`: 400 requests to a real server, one at a time. In four runs on the development machine on
  2027-01-01, 95% of them took at most 15 to 22 ms. The network and the host are not in this: #25 measures them.
* `tests/test_api_model.py`: the model's inputs are the allowed features, and the API's limits for a place are the
  pipeline's.

## Pros and Cons of the Options

### 2. The caller sends the model's 26 inputs

* Good, because the API would do nothing but pass them on.
* Bad, because each caller would have to work out the day's number, which DfT counts from Sunday, and the
  reporting system. A mistake in either would change the risk without any error.

## More Information

* Issues #23 and #24; the plan's choices are in `docs/STATUS.md`, "Decided for M4".
* ADR-0007 (the gate and its exemptions), ADR-0024 (SHAP), ADR-0032 (the model's files and stored answers),
  ADR-0033 (the API's base).
* [Schemathesis](https://schemathesis.readthedocs.io/).
