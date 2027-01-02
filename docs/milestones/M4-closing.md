# M4 (API): closing report

_Date: 2027-01-02 · Milestone: M4 · Status: **closed on the owner's decision, 2027-01-02.**_

The frozen model now answers over HTTP. `POST /v1/triage` takes what is known at the first call, and gives the risk, the
priority level and the five factors that weighed most. It runs online as a private preview that only the owner can open.
Its answers are the frozen model's.

No new model was trained, and no result changed. CI's full pipeline trained the same models again on #196 and #200, and
reproduced every committed output. `params.yaml`, the models, the evaluation protocol and the results of 2024 are the same
files as before M4.

## 1. What M4 had to deliver

The list is that of the specification (§5 and §9).

| Asked | Where it is |
|---|---|
| Export step | `make export`, with checksums (#22, merged with #196; [ADR-0032](../adr/0032-the-models-files-for-the-api.md)) |
| FastAPI service | `api/` (#23, merged with #197 and #200; [ADR-0033](../adr/0033-the-api-as-a-project-of-its-own.md) and [ADR-0034](../adr/0034-what-the-triage-route-takes-and-answers.md)) |
| Golden and contract tests | `api/tests/test_triage.py` and `test_contract.py`, in CI (#24, merged with #200) |
| Preview deployment working | Yes, on #201 (#25; [ADR-0035](../adr/0035-the-api-in-a-container-on-vercel.md)) |

Five things differ from the specification:

* **A container, not a "Python function on Vercel".** LightGBM does not start in Vercel's own Python service, because a
  system library is missing there. Vercel labels its containers Beta.
* **A fifth package, uvicorn.** The specification names four, for a service that brings its own server. A container
  has none (ADR-0035).
* **The accepted codes come from the model's own file,** not from DfT's data guide (ADR-0034; the owner's choice 4).
* **The map layers are not exported yet.** The owner moved them to the website's issue (#28).
* **No release v0.4.0.** The owner paused all release work on 2026-12-12.

## 2. The issues' boxes

Issues #22 and #194 (the pipeline's Docker image, merged with #195) have all their boxes ticked. Issues #23 and #24 were
closed by #200 with their boxes still unticked, so their evidence is here. Section 5 says what was ticked since. The tests
named in this section are in `api/tests`, unless another folder is given. CI runs them on every pull request that changes
the API.

| Box | Met? | Evidence |
|---|---|---|
| **#23.** `/v1/health`, `/v1/model`, `/v1/triage`, docs at `/v1/docs` | Yes | `test_app.py`, `test_triage.py` |
| Enums generated from the data guide | **Not as written** | The accepted codes are those the model saw in training, read from its own file (`test_the_accepted_codes_are_the_models_own`). The guide lists others, and the model knows nothing about them (ADR-0034; the owner's choice 4). |
| RFC 9457 errors, request-ID header, JSON logs, CORS restricted | Yes | `test_app.py`, `test_logs.py`. By default no website may call the API. |
| Runtime packages limited to four; model loaded once | **Packages: not as written. Loaded once: yes** | uvicorn is the fifth: `test_the_api_needs_four_packages_to_answer_and_one_to_serve`, in `tests/test_api_project.py`. The files are read once, at start: `test_each_file_is_read_once`. |
| Top-5 factors with `pred_contrib`; 95% of warm requests under 300 ms, measured | Yes | `test_every_stored_answer_is_given_again` compares the factors with the frozen model's. The times, on a computer and on Vercel, are in ADR-0035. |
| **#24.** Fixed inputs give the stored outputs | Yes | All 253 stored calls in `test_every_stored_answer_is_given_again`; the 198 that a request can carry also over HTTP |
| Schemathesis against the OpenAPI document, in CI | Yes | `test_contract.py` |
| At least 85% coverage on `api/` | Yes | CI's job "API types and tests" fails below it |
| **#25.** ADR: two projects or one | Yes | ADR-0035: two. M5 creates the website's. |
| Preview deployment working on pull requests; the owner creates any account or token | **Yes, with a note** | It works: #201 had the first one, and after its merge the pull requests of bots got one too (ADR-0035). The account is the owner's, who connected the repository. Claude Code created the project in it, on the owner's go. No API token was created. A temporary link to the preview was, with the owner's approval, and it was cancelled after the test. |

## 3. The owner's conditions

| Condition | State |
|---|---|
| The model, its calibration, the thresholds, the encoding and `params.yaml` stay frozen | Kept: a comparison with the last commit before M4 shows no change to them |
| The model is public only if it holds nothing private | Checked before it was committed; ADR-0032 lists what comes from single public records |
| A trial of the hosting first, with LightGBM itself and made-up numbers, without the project's model or data | Done on 2026-12-31 |
| The checksum is verified before loading, and is not presented as complete security | The API does not start on another file. ADR-0033 and `SECURITY.md` say what a checksum does not prove. |
| The same LightGBM and NumPy as the pipeline, and a test that the answers match | `tests/test_api_project.py` and `test_triage.py` |
| 2024 stays sealed | No step used a record or a prediction of 2024. The API shows the published scores of 2024 only. The full pipeline ran on #196 and #200, from the saved raw data, which has no 2024. |
| The project's normal Docker pipeline is not run | Not run on the owner's computer. CI builds and checks that image, and since #195 also tries LightGBM in it, on made-up data. |
| Each step is reviewed, and merged on the owner's word | #196, #197, #200 and #201 |
| Nothing costs money | Vercel's free plan, which has no billing |

## 4. What to know before the API is public

* **The first answer after a quiet period takes 3 to 4 seconds.** Vercel stops a container that nobody uses.
* **The free plan's limits are the account's.** Heavy use could pause the owner's other sites. ADR-0035 gives the
  monthly allowance.
* **Vercel's logs are not a full record.** It dropped about a tenth of the lines during the test.
* **Vercel records a caller's IP address,** although the API never logs it. A public page has to say so.
* **LightGBM's known flaw has no fix yet** (CVE-2026-92786). It stays out of reach because the API parses only the
  approved model.
* **A bicycle counts as a vehicle.** The website has to ask for the number of vehicles clearly (M5).

The first five belong to M6, when the API opens to the public.

## 5. What the owner decided

All on 2027-01-02 (UTC), except the release's pause. The questions, as they were put to the owner, are in the
[earlier version of this page](https://github.com/ibrahimayadi/goldenhour/blob/50315325b6b271c581f9bf337c3bb07c88df73cb/docs/milestones/M4-closing.md#5-what-the-owner-decides).

| Question | Decision |
|---|---|
| Merge #201 | Merged. ADR-0035 is accepted, and #25 is closed. Its two boxes are met (section 2), but they were not ticked on GitHub. |
| The boxes of #23 and #24 | Five of the seven are ticked. Boxes 2 and 3 of #23 are not true as written and stay unticked: the codes' source, and the fifth package. A comment on the issue says why. |
| The M4 milestone | Closed. #154, the Pillow upgrade, was taken out of it first and stays open. It asked for a new check before the API: none of its reasons for an upgrade applies, because the API does not install Pillow and M4 added nothing that uses it. |
| Whether ADR-0030's scan for downloads also reads the API's two Dockerfiles | Not decided. Another test already lists every command they may run. |
| The release v0.4.0 | Still paused, since 2026-12-12 |

M5, the website, starts only when the owner says so.
