---
status: proposed
date: 2027-01-01
decision-makers: project owner (choice 7 of M4's plan, its conditions 3 and 7, and "no cost", 2026-12-31); Claude Code (proposed the rest in issue #25, for the owner's review before the merge)
---

# Run the API in a container on Vercel, in a project of its own

## Context and Problem Statement

Spec §5 plans the API as a "Python function on Vercel", and the website in a second Vercel project. It asks for
an ADR if one project is cleaner. Two things have changed since:

* the trial of 2026-12-31 showed that LightGBM 4.7.0 does not load in Vercel's own Python service. The system
  library `libgomp.so.1` is missing there;
* the owner decided that the project must cost nothing. A free plan that can turn into a bill is excluded, and so
  is one that asks for a payment card.

Where does the API run, and is it deployed alone or with the website?

## Considered Options

The host, as its own pages described it on 2027-01-01:

1. A container on Vercel's Hobby plan. It is free and has no billing: over its limits, it pauses the projects
   ([plan](https://vercel.com/docs/plans/hobby)). Containers are in Beta
   ([containers](https://vercel.com/docs/functions/runtimes/container)).
2. Vercel's Python service, with a copy of `libgomp` added by this project.
3. A free web service on Render. It stops after 15 minutes without a request, and takes about one minute to start
   again ([Render](https://render.com/docs/free)).
4. A Docker Space on Hugging Face. Creating one now needs a paid plan
   ([Spaces](https://huggingface.co/docs/hub/spaces-overview)).
5. Google Cloud Run. Its free tier belongs to a billing account, and use above it is billed
   ([pricing](https://cloud.google.com/run/pricing)).

The projects: two Vercel projects, one for `api/` and one for `web/`, or one project with Vercel's Services, which
deploys both together and is in Beta too ([Services](https://vercel.com/docs/services)).

## Decision Outcome

**The host is option 1, a container on Vercel.** Options 4 and 5 are excluded by the cost rule. Option 2 puts a system
library into a service that does not plan for it, and an update there could break it without notice. Option 3
is the fallback: the same image runs there, but a visitor can wait a minute for the first answer.

**Two projects** (the owner's choice 7). The website does not exist yet, so the API can be tried now without it. Each
one is then deployed, and rolled back, without the other. One project would join them through a second Beta
feature, to avoid a rewrite rule of one line. M5 creates the website's project.

**The image** is built from `api/Dockerfile`:

* The build sees five entries of `api/`, and copies each by name: the code, the model's files and three files that
  pin the packages and Python. Nothing of the pipeline, its data or its reports can enter.
* Python is `api/.python-version`'s, which closes what ADR-0033 left open. uv installs the packages from
  `api/uv.lock`, which has their hashes.
* uvicorn serves the API, and becomes its fifth package. The spec names four, for a service that brings its own
  server. A container has none.
* It runs as `nobody`, an account that owns nothing.
* The last step of the build starts the API's code once. It checks the model's files and loads the model. So an image
  that could not start is never deployed.

**What is deployed** is in `api/vercel.json`. Pull requests get a preview, and `main` is not deployed before M6. The API
runs in London, near the callers it is written for. Images are not stored in Vercel's registry, which has a price.

**Who can open a preview.** Vercel asks for the owner's login, which is its default. So the previews are not public, and no
secret is kept in GitHub to open them. CI tests the image itself instead.

**CI runs the API's tests inside the image,** the comparison with the frozen model's 253 stored answers included. They run
as a step of a second build. The policy tests of ADR-0030 let CI start no other container than the pipeline's
image, and they stay as they are.

### Consequences

* Good, because what CI tests, what runs on a computer and what Vercel builds come from the same file.
* Good, because the image can move to another host. Only `vercel.json` is Vercel's.
* Bad, because containers are in Beta there, without a commitment on availability. The fallback is option 3.
* Bad, because the first request after a quiet period waits for a start. Vercel stops a preview after 30 seconds
  without traffic, and a production deployment after 5 minutes.
* Bad, because Vercel builds the image again instead of using CI's. Two builds can differ in Debian's `libgomp1`, which
  is not pinned.
* Bad, because every push to any branch is built, even if the API did not change. Vercel can only skip one by comparing
  recent commits, which could miss a change pushed with others. The plan allows 100 deployments a day.
* Bad, because nothing scans the image's Debian packages for advisories. `pip-audit` covers Python's only. Dependabot
  proposes newer base images.
* Neutral: Vercel keeps its own log of each request for one hour, with its path, its search parameters and the
  caller's browser ([logs](https://vercel.com/docs/logs/runtime)). A call's details are in the request's body, which is not
  in that list.

### Measurements

The image, on the owner's computer on 2027-01-01, with one processor and 2 GB, which is what the Hobby plan gives. It ran
with a read-only disk, no Linux capability and no folder of the computer. The answers and the times of requests come from
`check_host.py`, without a network in between.

| What | Measured |
|---|---|
| Stored calls that a request can carry | 198 compared, none differs |
| From `docker run` to the first answer, four starts | 3.7 to 4.4 s |
| One caller, 400 requests | median 13 ms, 95% under 15 ms |
| Eight callers at once, 400 requests | median 102 ms, 95% under 177 ms |
| Most memory the server's process held | 87 MiB |

Both are under the spec's 300 ms for 95% of warm requests. Vercel's own figures are still to be measured on the first
preview, before this decision is accepted.

### Confirmation

* `tests/test_api_project.py`, on every pull request: what the build copies, the pinned releases, the account, the
  command, Vercel's settings and the CI job.
* CI's job "API image passes the API's tests".
* `api/tests/check_host.py` compares the answers of any running API with the stored ones and times it. Its own test runs
  on every change of the API.

## More Information

* ADR-0033: the API's packages, its checks at start and its logs. ADR-0034: what `/v1/triage` takes and answers.
* `SECURITY.md`, CVE-2026-92786: LightGBM's parser and the deployed API.
