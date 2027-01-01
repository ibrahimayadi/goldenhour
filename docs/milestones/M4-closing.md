# M4 (API): closing report

_Date: 2027-01-01 · Milestone: M4 · Status: **for the owner's review.** The last pull request, #201, is not merged._

The frozen model now answers over HTTP. `POST /v1/triage` takes what is known at the first call, and gives the risk, the
priority level and the five factors that weighed most. It runs online as a private preview that only the owner can open.
Its answers are the frozen model's.

Nothing was trained, and no result changed. `params.yaml`, the models, the evaluation protocol and the results of 2024
are the same files as before M4.

## 1. What M4 had to deliver

The list is that of the specification (§5 and §9).

| Asked | Where it is |
|---|---|
| Export step | `make export`, with checksums (#22, merged with #196; [ADR-0032](../adr/0032-the-models-files-for-the-api.md)) |
| FastAPI service | `api/` (#23, merged with #197 and #200; [ADR-0033](../adr/0033-the-api-as-a-project-of-its-own.md) and [ADR-0034](../adr/0034-what-the-triage-route-takes-and-answers.md)) |
| Golden and contract tests | `api/tests/test_triage.py` and `test_contract.py`, in CI (#24, merged with #200) |
| Preview deployment working | Yes, on #201 (#25; [ADR-0035](../adr/0035-the-api-in-a-container-on-vercel.md)) |

Three things differ from the specification:

* **A container, not a "Python function on Vercel".** LightGBM does not start in Vercel's own Python service, because a
  system library is missing there. Vercel labels its containers Beta.
* **The map layers are not exported yet.** The owner moved them to the website's issue (#28).
* **No release v0.4.0.** The owner paused all release work on 2026-12-12.

## 2. The issues' boxes

Issue #22 has both its boxes ticked. Issues #23 and #24 were closed by #200 with their boxes still unticked, so their
evidence is here. The tests named are in `api/tests`, and CI runs them on every pull request that changes the API.

| Box | Met? | Evidence |
|---|---|---|
| **#23.** `/v1/health`, `/v1/model`, `/v1/triage`, docs at `/v1/docs` | Yes | `test_app.py`, `test_triage.py` |
| Enums generated from the data guide | **Not as written** | The accepted codes are those the model saw in training, read from its own file (`test_the_accepted_codes_are_the_models_own`). The guide lists others, and the model knows nothing about them (ADR-0034; the owner's choice 4). |
| RFC 9457 errors, request-ID header, JSON logs, CORS restricted | Yes | `test_app.py`, `test_logs.py`. By default no website may call the API. |
| Runtime packages limited to four; model loaded once | **Yes, with a note** | uvicorn is a fifth package, because a container brings no server (ADR-0035). `test_each_file_is_read_once` |
| Top-5 factors with `pred_contrib`; 95% of warm requests under 300 ms, measured | Yes | `test_the_factors_are_five_and_the_largest_first`. The times, on a computer and on Vercel, are in ADR-0035. |
| **#24.** Fixed inputs give the stored outputs | Yes | All 253 stored calls in `test_every_stored_answer_is_given_again`; the 198 that a request can carry also over HTTP |
| Schemathesis against the OpenAPI document, in CI | Yes | `test_contract.py` |
| At least 85% coverage on `api/` | Yes | CI's job "API types and tests" fails below it |
| **#25.** ADR: two projects or one | Yes | ADR-0035: two. M5 creates the website's. |
| Preview deployment working on pull requests; the owner creates any account or token | **Yes, with a note** | It works on #201, the only pull request so far that had one. The account is the owner's, who connected the repository. Claude Code created the project in it, on the owner's go. No token was created. |

## 3. The owner's conditions

| Condition | State |
|---|---|
| The model, its calibration, the thresholds, the encoding and `params.yaml` stay frozen | Kept: a comparison with the last commit before M4 shows no change to them |
| The model is public only if it holds nothing private | Checked before it was committed; ADR-0032 lists what comes from single public records |
| A trial with real LightGBM predictions, on synthetic inputs | Done on 2026-12-31 |
| The checksum is verified before loading, and is not presented as complete security | The API does not start on another file. ADR-0033 and `SECURITY.md` say what a checksum does not prove. |
| The same LightGBM and NumPy as the pipeline, and a test that the answers match | `tests/test_api_project.py` and `test_triage.py` |
| 2024 stays sealed | No step used a record or a prediction of 2024. The API shows the published scores of 2024 only. The full pipeline ran on #196 and #200, from the saved raw data, which has no 2024. |
| The project's normal Docker pipeline is not run | Not run on the owner's computer. CI builds and checks that image as before. |
| Each step is reviewed, and merged on the owner's word | #196, #197 and #200; #201 waits |
| Nothing costs money | Vercel's free plan, which has no billing |

## 4. What to know before the API is public

* **The first answer after a quiet period takes 3 to 4 seconds.** Vercel stops a container that nobody uses.
* **The free plan's limits are the account's.** Heavy use could pause the owner's other sites.
* **Vercel's logs are not a full record.** It dropped about a tenth of the lines during the test.
* **Vercel can see a caller's IP address,** although the API never logs it. A public page has to say so.
* **LightGBM's known flaw has no fix yet** (CVE-2026-92786). It stays out of reach because the API parses only the
  approved model.
* **A bicycle counts as a vehicle.** The website has to ask for the number of vehicles clearly (M5).

The first five belong to M6, when the API opens to the public.

## 5. What the owner decides

| Question | Proposal |
|---|---|
| Merge #201? It accepts ADR-0035 and closes #25. | Yes, after this review |
| Tick the boxes of #23 and #24 that are met, with a comment on the one that is not as written? | Yes |
| Close the M4 milestone? #154, the Pillow upgrade, is still open in it. It asked for a new check before the API: nothing calls for the upgrade, because the API does not use Pillow and opens no image. | Move #154 out of it, then close it |
| Should ADR-0030's scan for downloads also read the API's two Dockerfiles? | Not needed now: another test already lists every command they may run |

M5, the website, starts only when the owner says so.
