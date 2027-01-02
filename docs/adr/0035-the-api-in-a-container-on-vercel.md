---
status: accepted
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

1. A container on Vercel's Hobby plan. It is free and has no billing: over its limits, Vercel can pause the account
   ([plan](https://vercel.com/docs/plans/hobby),
   [fair use](https://vercel.com/docs/limits/fair-use-guidelines)). Containers are in Beta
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
* The last step of the build loads the API's code once, which checks the model's files and loads the model. An image
  that cannot do so is not built. This step does not start the server: CI does, as described below.

**What is deployed** is in `api/vercel.json`. Pull requests get a preview, and `main` is not deployed before M6. The API
runs in London, near the callers it is written for. Images are not stored in Vercel's registry, which
[has a price](https://vercel.com/docs/container-registry/limits-and-pricing).

**Five settings are kept at Vercel,** where no test of this repository sees them:

| Setting of the project | Value | Otherwise |
|---|---|---|
| Root directory | `api` | Vercel looks for the container's file at the root, and finds the pipeline's |
| Environment variable `PORT`, in every environment | 8080 | Vercel sends the requests to [port 80](https://vercel.com/docs/functions/runtimes/container), where nothing listens |
| Vercel Authentication | All Deployments | A production deployment would be public (below) |
| Vercel's system variables | Exposed to the build | The command below cancels every build |
| [Ignored build step](https://vercel.com/docs/project-configuration/project-settings) | The command below | `main` would be built until this decision is merged, and so would `badges`, a branch that CI writes and that has no `api/` |

The command cancels every build that is not a pull request's preview. Vercel's ready-made choice, "Only
build previews for pull requests", still builds production deployments. The command reads Vercel's system variables, and
without them it cancels everything:

```bash
[ "$VERCEL_ENV" = preview ] && [ -n "$VERCEL_GIT_PULL_REQUEST_ID" ] && exit 1 || exit 0
```

**The first deployment is cancelled on purpose.** A project's first deployment is always a production one, even from a
pull request, and the owner approved previews only. A cancelled one counts as the first, and the next one is then a
preview ([first deployment](https://vercel.com/docs/deployments/environments)). So the ignored build step started as `exit 0`,
which cancels every build. Vercel recorded that first deployment as a cancelled production one on 2027-01-01, and the
command above took its place.

**Who can open a deployment:** the owner, after a login at Vercel. Vercel's default leaves the project's production address
open. "All Deployments" closes it too, in case one exists by mistake. Vercel's documentation gives it to
[all plans](https://vercel.com/docs/deployment-protection), so to the free one. If the setting turns out to cost
something, nothing is deployed, and the question goes back to the owner. No secret is kept in GitHub to open a preview:
CI tests the image itself instead. To test the first preview, the owner approved a temporary link, which was cancelled
after the test. On the free plan a new link cancels the account's other ones
([links](https://vercel.com/docs/deployment-protection/methods-to-bypass-deployment-protection/sharable-links)).

**The repository is connected last,** after the settings, and once the pull request with `vercel.json` is open. Nothing else
is merged before that pull request: until then, `main` has no file that says not to deploy it.

**CI tests the image in a second build,** in two steps. First it starts the image by its own command, as it is, and asks for
the stored answers at the container's own address. Then it adds the tests' packages and runs all the API's tests, the
comparison with the frozen model's 253 stored answers included. The policy tests of ADR-0030 let CI start no other
container than the pipeline's image, and they stay as they are. Of the Dockerfiles, their scan for downloads reads the
pipeline's only. So other tests list every command that the API's two may run.

### Consequences

* Good, because what CI tests, what runs on a computer and what Vercel builds come from the same file.
* Good, because the image can move to another host. In this repository, only `vercel.json` is Vercel's.
* Bad, because containers are in Beta there, without a commitment on availability. The fallback is option 3.
* Bad, because the first request after a quiet period waits for a start. Vercel stops a preview after 30 seconds
  without traffic, and a production deployment after 5 minutes
  ([containers](https://vercel.com/docs/functions/runtimes/container)).
* Bad, because the limits are the account's, not the project's. Heavy use of the API could pause the owner's other sites.
  Previews behind a login see little traffic, but a public API might: M6 has to look at this again. A month includes
  4 hours of processor time, 360 GB-hours of memory and 1 million requests
  ([allowance](https://vercel.com/docs/functions/usage-and-pricing)). At 2 GB, that memory is enough for 180 hours with a
  request in progress.
* Bad, because a branch pushed before its pull request is opened gets no preview until
  [the next push](https://vercel.com/docs/builds/reduce-build-costs).
* Bad, because Vercel builds the image again instead of using CI's. Two builds can differ in Debian's `libgomp1`, which
  is not pinned.
* Bad, because every push to a pull request is built, even if the API did not change. Vercel can compare it with the
  branch's last deployment and skip it, but the comparison is one more thing that can be wrong, to save builds that are
  free. The plan allows [100 deployments a day](https://vercel.com/docs/limits).
* Bad, because a package or a base image that Dependabot proposes runs at Vercel before anyone has reviewed it. The
  project keeps no secret there, and the preview is behind the login.
* Bad, because nothing scans the image's Debian packages for advisories. `pip-audit` covers Python's only. Dependabot
  proposes newer base images.
* Bad, because Vercel's copy of the API's logs is incomplete and partly misfiled. It keeps
  [256 lines per request](https://vercel.com/docs/logs/runtime), and filed lines of other requests under the one that had
  started the container. Only the `request_id` inside a line says which request it is about.
* Neutral: Vercel keeps its own log of each request for one hour, with its path, its search parameters and the
  caller's browser ([logs](https://vercel.com/docs/logs/runtime)). A call's details are in the request's body, which is not
  in that list. Its metrics can also be split by the caller's IP address (seen in the project's list of metrics on
  2027-01-01), which the API itself never logs. A public API has to tell its visitors (M6).

### Measurements

**On the owner's computer.** The image ran there on 2027-01-01, with one processor and 2 GB, which is
[what the Hobby plan gives](https://vercel.com/docs/functions/limitations), a read-only disk, no Linux capability
and no folder of the computer. The answers and the times of requests come from `check_host.py`, without a network in
between. The starts were timed by hand, from the command to the first answer of `/v1/health`. The memory is the peak that
Linux reports for the server's process (`VmHWM`), after the 1,179 requests.

| What | Measured |
|---|---|
| Stored calls that a request can carry | 198 compared, none differs |
| From `docker run` to the first answer, four starts | 3.7 to 4.4 s |
| One caller, 400 requests | median 13 ms, 95% under 15 ms |
| Eight callers at once, 400 requests | median 102 ms, 95% under 177 ms |
| Most memory the server's process held | under 87 MiB |

Both times are under the spec's 300 ms for 95% of warm requests. The logs of that run are what ADR-0033 asked the
hosting step to check: every line was one JSON object, and none held an address or a detail of a call.

**On Vercel.** The first preview, of commit `6f51062`, was tested the same day, from the owner's computer. The callers'
times include the network between that computer and London.

| What | Measured |
|---|---|
| Stored calls that a request can carry | 198 compared, none differs |
| First answer of `/v1/health` after a quiet period, four starts, without the time to connect | 2.9 to 4.1 s |
| One caller, 400 requests | median 101 ms, 95% under 269 ms |
| Eight callers at once, 400 requests | median 105 ms, 95% under 202 ms |
| All 1,179 triage requests of the check, as Vercel times them at the host | median 10 ms, 95% within 12 ms |
| Processor time of one triage request, on average | 12 ms |
| Most memory, as Vercel counts it for the whole container | 260 MB of 2,048 |

* **Speed.** The spec's 300 ms for 95% of warm requests are met here too, with the network, in this one run. The slowest
  request took 620 ms. One caller's 95% is higher than eight callers', although the host answers within 12 ms. So the
  difference probably comes from the network, which was not tested. Another network can be slower.
* **Logs.** Four starts and 1,189 requests (the 1,179, nine of `/v1/health` and one refused on purpose) should make 1,193
  lines, and Vercel shows 1,068. The limit above is the likely reason: 257 lines are filed under one request. All 1,068
  have the API's own format, and none is a warning or an error. None contains `latitude` or `police_force`, and none
  contains `HTTP/1.1`, as uvicorn's lines with a caller's address do. The missing lines could not be checked.
* **Login.** Without one, each address of the two deployments sends the caller to Vercel's login (302), and a triage
  call to the preview gets 401. The two addresses that a production deployment could have answer 404: there is none.
  The cancelled link leads to the login page too.

**Pull requests of bots get a preview too.** After this decision was merged, on 2027-01-02, Vercel built one for each that
was opened or updated: Dependabot's, and the one that prepares the release. They ask for the login like the others.

Not tried: traffic from several places.

### Confirmation

* `tests/test_api_project.py`, on every pull request: what the build copies, the pinned releases, the account, the
  command, Vercel's settings and the CI job.
* CI's job "API image passes the API's tests", which also starts the image by its own command (`check_image.py`).
* `api/tests/check_host.py` compares the answers of any running API with the stored ones and times it. Its own test runs
  on every change of the API.

## More Information

* ADR-0033: the API's packages, its checks at start and its logs. ADR-0034: what `/v1/triage` takes and answers.
* `SECURITY.md`, CVE-2026-92786: LightGBM's parser and the deployed API.
