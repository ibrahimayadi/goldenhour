---
status: accepted
date: 2027-01-01
decision-makers: project owner (choices 1 and 2 of M4's plan and its conditions 4 and 5, 2026-12-31); Claude Code (proposed the rest in issue #23, for the owner's review before the merge)
---

# Make the API a small project of its own, which starts only with the approved model

## Context and Problem Statement

The API answers requests from the internet with the frozen model (ADR-0032). The pipeline's environment does
not suit it: it has far more packages than the four that spec §5 allows, and 36 of the pipeline's 44 stages depend
on its lock, so each security update for the API would rerun hours of training. Its Python, 3.12.7, is frozen
too, without the security fixes of later releases.

Where do the API's packages and Python come from, how does it know that its model is the approved one, and what
do its errors and logs say? This record covers the base: two pages, and no prediction yet.

## Decision Drivers

* The API's answers must be the frozen model's, so what computes them must not drift from the pipeline.
* A service open to the internet needs security updates that do not wait for the pipeline.
* A call says where and when someone may have been hurt. The API must not keep or repeat it.
* LightGBM's parser trusts the text it reads (SECURITY.md, CVE-2026-92786).

## Considered Options

1. A separate uv project in `api/`, with its own lock and Python.
2. A member of the existing uv workspace, which shares `uv.lock`.

## Decision Outcome

Chosen option: "1" (the owner's choice 1).

**Packages.** `api/pyproject.toml` lists four packages to answer requests: FastAPI, Pydantic, NumPy and LightGBM.
`api/uv.lock` pins them and all that they need. LightGBM and NumPy are pinned to the pipeline's exact versions, and a
test on every pull request compares the two locks. The server itself, uvicorn, is a development tool for now:
the hosting decision (#25) settles what runs the API elsewhere.

**Python.** `api/.python-version` pins 3.12.16, the latest 3.12 when this was written (choice 2). It changes by
hand, without touching the pipeline. What the host really runs is for #25.

**The model's files are checked before anything reads them.** The code holds one hash, written by hand: that
of `api/model/checksums.json`, which holds the hash of each other file. At start, the API reads each file once,
compares it, and uses the very bytes it compared. If a file is missing or differs, the API does not start, and
its log says which file.

What this proves is limited:

* It shows that the files are the reviewed ones. It does not show that the model is right, or that its text
  is safe to parse.
* It stops a change made in the model's folder alone, by accident or not. It does not stop someone who can change
  the code too. Against that there are the pull request's review and the history of `main`.
* It happens once, at start.

**Errors** have RFC 9457's format, `application/problem+json`. An invalid request is told which fields to
correct. The API leaves out the value that was sent, but Pydantic's own words can quote a part of it, such as the name
of an unknown field. That goes back to its sender only, and into no log. No page takes input yet, so the next step
tests this on its own fields. A failure of the code says only that it was logged.

**Each request has an ID**, made by the API, in its answer's `X-Request-ID` and in its logs. An ID that the caller
sends is ignored, because it would put the caller's text in the logs.

**Logs** are one JSON object per line. They hold the route, the method if it is a standard one, the status and the
duration. They hold nothing that the caller wrote: no body, query, header, address, invented method or unknown
path. An exception is logged by its type and place, without its message, which could quote the request. Uvicorn's
own lines about requests, which have the address and the path, are filtered out, and only its warnings and
errors stay.

Two limits. The JSON format, and the exceptions without their message, need the start that `make api` uses,
where the API's set-up of the logs comes after uvicorn's. And a host may keep logs of its own. The hosting step
(#25) has to check both.

**Other websites** cannot call the API from a browser, unless `GOLDENHOUR_ALLOWED_ORIGINS` lists their exact
address. A wildcard stops the API. This limits browsers only, not other programs.

**`/v1/model`** gives the name, version, training years, published PR-AUC and data licence, all read from the
model's files. The version is the start of the model file's SHA-256, so it cannot be forgotten when the file
changes.

### What is left for the next step

LightGBM is installed, and not yet used. `ml/tests/test_features.py` lets only approved modules import it, and an
exemption needs the owner's approval and a note in ADR-0007. The next step, `/v1/triage`, asks for one exemption
for both the loading and the predictions. That test is in `ml/`, so that pull request will run the full pipeline.

### Consequences

* Good, because an update of the API's packages reruns no stage of the pipeline.
* Good, because a change in the model's files stops the API instead of changing its answers.
* Bad, because there are two locks and two Pythons. The tests compare LightGBM and NumPy only. SciPy, which
  LightGBM installs, and the rest can differ. The API's answers are to be compared with the frozen model's in the
  next step.
* Bad, because a new model needs the hash in the code changed by hand. That is the point of it.
* Bad, because a log without the exception's message makes some failures harder to explain.
* Bad, because the environment must stay out of `api/` (the Makefile puts it in `.venv-api/`): tests in
  `ml/tests/test_features.py` and `ml/tests/test_adjusted_labels.py` read every Python file there, and would read
  the installed packages too.
* Neutral: the page `/v1/docs` loads its script and style from a public CDN, as FastAPI does by default. The API
  itself loads nothing.
* Neutral: a browser's preliminary request that CORS refuses gets a plain text, not a problem of RFC 9457.

### Confirmation

* `api/tests/`: one changed character in any file, a missing file, or a changed model with a matching checksum
  each stop the API; each file is read once. A real server, started in two ways, is sent coordinates in the method,
  the query and a header, and logs none of them, nor the caller's address.
* `tests/test_api_project.py`, on every pull request: the four packages, the equal versions, the Python, and the
  CI job.
* CI's job "API types and tests": `mypy --strict`, and at least 85% coverage. `pip-audit` audits this lock like the
  other.

## Pros and Cons of the Options

### 2. A member of the workspace

* Good, because there is one lock, so the versions cannot differ.
* Bad, because each update of an API package changes `uv.lock`. The last rerun that such a change caused, of 33
  stages, took 2 h 49 min.
* Bad, because the API would keep the pipeline's Python.

## More Information

* Issue #23; the plan's choices are in `docs/STATUS.md`, "Decided for M4".
* [RFC 9457](https://www.rfc-editor.org/rfc/rfc9457.html);
  [uv: the scope of `.python-version`](https://docs.astral.sh/uv/concepts/python-versions/).
* ADR-0007 (the gate), ADR-0015 (the pinned Python), ADR-0017 (the audit), ADR-0032 (the model's files).
