---
status: accepted
date: 2026-12-10
decision-makers: project owner (accepted at the M2 STOP, 2026-12-10); Claude Code (proposed in #13)
---

# What a pipeline rerun on CI must reproduce, and where it gets the raw data

## Context and Problem Statement

Spec §7 asks CI to rerun `dvc repro` on every pull request that touches the pipeline and to
comment the metrics diff (issue #13). The committed outputs are made on the owner's Windows
machine; CI reruns them on GitHub's Linux runner. Two questions follow. When does a rerun count
as reproducing the committed outputs? And where does the runner get the raw STATS19 shards,
which no DVC remote holds yet (STATUS item H)? Each download streams about 4.3 GB from DfT and
keeps about 300 MB; the Actions cache stores those shards compressed, in about 78 MB.

The first runs on PR #86 measured the answer to the first question. Run
[48402649361](https://github.com/ibrahimayadi/goldenhour/actions/runs/48402649361) kept the files
its rerun changed:

| Output | Linux rerun against the committed (Windows) file |
|---|---|
| results table, `eda.json`, `contracts.json`, `features.json` | identical bytes |
| `baselines.json`, `baselines_curves.json` | 36 floats differ, by at most 1.9e-13; every integer equal, the solver's iteration count (71) included |
| nine figures | identical decoded pixels; only the PNG compression differs |
| EDA notebook | identical cells and outputs; embedded PNGs as above; kernel Python 3.12.3 against 3.12.7 |
| `dvc.lock` | hashes of the regenerated binary outputs |

## Decision Drivers

* A rerun that changes a published number, table or figure must fail the pull request.
* Platform noise in the last bits of a float, or in an image encoder, must not.
* The sealed test year (2024) must never reach the runner (ADR-0005).
* No paid storage or new account without the owner (CLAUDE.md rule 5).

## Considered Options

For what counts as reproduced:

1. Identical bytes for every committed output.
2. Each output judged by what it publishes: floats within a tolerance, everything else exact.
3. Only the metrics files, through `dvc metrics diff` at its default precision.

For the raw data:

* (a) Download from DfT on every run.
* (b) The Actions cache, keyed on the committed manifest and verified against it on every run.
* (c) A DVC remote.

## Decision Outcome

Chosen options: "2" and "(b)".

**What counts as reproduced.** `goldenhour.reproduction` judges every output the rerun changed,
deleted or created:

* **JSON:** two floats may differ by `ml/configs/reproduction.yaml`'s tolerance, 1e-9 relative
  or absolute. That is over three orders of magnitude above the measured noise and six below the
  third decimal the tables publish. Integers, strings, booleans and null must be equal.
* **Notebooks:** cells and outputs are compared as JSON, and embedded images by their pixels. The
  kernel's Python patch version is ignored.
* **PNG:** identical pixels.
* **`dvc.lock`:** not judged. The repository's policy tests check it against `dvc.yaml`,
  `params.yaml` and git on every pull request.
* **Anything else, the results tables included:** identical bytes.
* **A deleted output, or a new file outside git's ignore rules:** fails.

The pull-request comment shows `dvc metrics diff` between the committed metrics of the base and
the head. The rerun's own noise is left to the reproduction check.

If a future rerun differs by more than the tolerance, the tolerance is not widened to absorb it.
For example, an iterative solver might stop at a different iteration on another CPU; the
iteration count, an integer, would then be reported as differing. The fix is in the model: a
tighter solver tolerance, or a fixed iteration count, in its own pull request with its own metrics
diff.

**Raw data.** The runner restores `data/raw` from the Actions cache, keyed on the hash of
`data/manifest.json`. On a miss, the download stage runs as it does locally: it checks DfT's
files against the hashes pinned in `data_sources.yaml` and drops the 2024 rows while streaming.
On every run, `--verify-only` then checks every shard against the committed manifest, and
`dvc commit --force download` records the checked shards, so DVC does not download them again.
Pushes to main run the workflow too, which keeps a cache in main's scope that every pull request
can restore.

### Consequences

* Good, because the check fails on any change to what the project publishes, and passes the
  measured platform noise.
* Good, because every committed output is regenerated on each run. The processed Parquet file
  differs in bytes between platforms, so DVC reruns every stage after `download`.
* Good, because no 2024 row and no secret reaches the runner, and nothing costs money.
* Bad, because `dvc.lock` and the notebook's kernel version are outside the comparison.
* Bad, because the runner's Python (3.12.3) is not the owner's (3.12.7): `.python-version` pins
  only the minor version. Pinning the patch version for CI, the Docker image and the dev
  container is a separate change (made in #87, see the amendment of 2026-12-27).
* Bad, because the cache is evicted after 7 days without use. If DfT revises its files during
  such a gap, the download stops on the pinned hashes and the workflow fails until the owner
  reviews the new release. A DVC remote, option (c), would remove this.

### Confirmation

* `ml/tests/test_reproduction.py` tests each rule, with 100% coverage of the module.
* `tests/test_repository_policies.py` checks the workflow's triggers and the order verify, record,
  reproduce, judge. It also checks that the workflow fails when the check fails and that its only
  write token goes to a job that runs no repository code.
* The workflow's runs on PR #86 apply all of this to the real outputs.

### Amendment (2026-12-10, #97): `uv.lock` as a dependency of the rendering stages

On CI every stage with a DVC-cached output reruns, but the EDA and figure stages had rerun only
because their inputs differ in bytes between platforms; locally, DVC reported them up to date
after a package update. The owner decided that `uv.lock` is a dependency of `eda` and
`plot_baselines`, so that a dependency change makes them out of date locally and on CI, rather
than forcing their rerun on CI only. A policy test requires the dependency of every stage that
draws a figure or executes a notebook.

Cost: every `uv.lock` change, dev tools included, needs those stages rerun and `dvc.lock`
committed in the same PR (CONTRIBUTING.md). Not covered: other stages with git-tracked outputs
that depend on library versions (`validate_baselines`, `features`, `build`) are not invalidated
locally by a dependency change; on CI they rerun anyway.

### Amendment (2026-12-15, #121): a stage CI does not rerun

This amendment corrects the consequence that "every committed output is regenerated on each
run". The feature table reproduces byte for byte on Linux, even though the processed Parquet
file does not. A stage whose outputs are all committed to git, and whose inputs all reproduce,
is up to date for DVC, so CI does not rerun it. The first such stage is `tune_lightgbm`,
LightGBM's search (ADR-0018). On PR #121, DVC skipped it (run 49573077865).

The owner accepted this on 2026-12-15 (option C). The search is not forced to rerun on CI,
because it takes about an hour, against the job's 60-minute limit, on every pipeline pull
request and release build. For such a stage:
* CI checks that its inputs reproduce exactly on Linux. If they do not, DVC reruns the stage.
  The search cannot finish within the job's 60-minute limit, so the job fails.
* The policy test checks that `dvc.lock` matches the files committed with it. It cannot tell a
  rerun from a `dvc commit`, which CONTRIBUTING.md forbids for this reason. A record left stale
  by a `dvc commit` would pass both checks: that is option C's residual risk, and the rule in
  CONTRIBUTING.md is what stands against it.
* The stage itself is reproduced on the development machine: the search's two runs, on
  2026-12-12 and 2026-12-15, gave identical trials.

LightGBM's cross-platform reproduction is checked where CI must rerun a LightGBM fit. #15's
second pull request keeps the refit model as a DVC-cached output, and commits what it computes
from it, such as its scores on the validation year. The judge compares only committed outputs,
so the model alone would give it nothing to compare. CI must then refit the model, and the
judge compares those outputs. If the rerun differs beyond the tolerance, work stops and the
owner decides; the tolerance is not widened (above). This response was fixed before that
rerun.

### Amendment (2026-12-23, #18): the job's limit is 90 minutes

The owner raised the limit of "Reproduce the pipeline" from 60 to 90 minutes (ADR-0024, K8),
because each analysis stage adds to the job. CI still does not rerun the search. If the search's
inputs ever did not reproduce, DVC would rerun it, and the amendment above says that the job
would then fail at its limit. At 90 minutes that is no longer certain. If the search
did finish, the check would judge its record like any other output, so a search that differs
would still fail the job.

### Amendment (2026-12-24, #19): the job's limit is 120 minutes

The owner raised the limit from 90 to 120 minutes (ADR-0026), because the fatal-only model's
evaluation adds to the job. There are now two searches that CI does not rerun, the primary's and the
fatal-only one. The rest of the amendment above applies to both: if a search's inputs did not
reproduce, the job would either fail at its limit or judge the new record like any other output.

### Amendment (2026-12-27, #87): one Python patch release everywhere

`.python-version` pinned only 3.12, so each environment had its own patch release: 3.12.7 on the
owner's machine, where the committed outputs are made, 3.12.3 on GitHub's runner and 3.12.16 in the
Docker image. The owner decided to pin **3.12.7** everywhere, the release that made the committed
outputs, so that no committed result is recomputed on another Python.

* **CI** has nothing of its own to set: uv follows `.python-version` and downloads that release,
  because the runner's Python is another one. The issue had proposed `UV_PYTHON_PREFERENCE:
  only-managed`. It is not needed, since uv accepts no other patch release from any source.
* **The Docker image** is built from the `python:3.12.7-slim-bookworm` image.
  `UV_PYTHON_DOWNLOADS=never` makes the build fail if that image ever has another Python.
* **The dev container** keeps its image, because Microsoft publishes no patch-level tag of it
  (checked on 2026-12-27). Its environment is made by `uv sync`, which gets 3.12.7.
* The policy tests compare the Dockerfile with `.python-version`, check the Python they run on,
  and refuse the settings and options by which uv, or the action that installs it, would use
  another one.

The notebook's kernel version stays outside the comparison: the rule above is unchanged.

The cost is security fixes. 3.12.7 dates from 2024, and nine later patch releases exist:

* **On CI this is a step back.** The runner's 3.12.3 is Ubuntu's own package, which still gets
  security updates (the last on 2026-12-16). uv's build of 3.12.7 gets none, nor do the libraries
  inside it, such as OpenSSL. CI uses it to audit the dependencies and to download DfT's files. The
  risk is judged low: the jobs that run it have read-only tokens and no secret, and DfT's files are
  checked against pinned hashes.
* **The base image** is as old, so its system packages miss two years of updates. It only reproduces
  the pipeline, and it is not published.
* pip-audit sees neither the interpreter nor the base image. Dependabot keeps proposing the newer
  releases, and those PRs stay red until the pin moves with them.

No service runs on either today. **The API's image (M4) must not inherit this choice without a new
decision by the owner.** Between STOP 1 and the test run, moving the pin, even for a security fix,
would make the approval invalid, as any other merge to `main` would (ADR-0028).

The option not chosen was 3.12.16, the newest. It has the fixes, but the owner's environment would
have had to be rebuilt, and every result shown unchanged on it, just before the final test.

### Amendment (2026-12-28, #172): when the rerun stops early or is skipped

ADR-0029 changes when the rerun happens, not what it must reproduce. A stale lock file stops the job
before the raw data are restored. A push to `main` runs the workflow, but skips the rerun if it is
proven to repeat the pull request's. If the cache in `main`'s scope is missing, the rerun happens and
saves it. The whole pipeline also runs every week.

One statement above was wrong: CI can finish the search. Dependabot's `uv.lock` updates make DVC rerun
it, and in the 16 such runs whose logs were read, the primary search took 16 to 27 minutes. Each time,
its record differed from the committed one in 8 or 9 trial scores, by up to 1.2e-7 among those the
report lists. That is more than the 1e-9 tolerance, so the check failed, as the amendments above expect.

The updated libraries do not explain it. The same scores differ when only development tools change
(hypothesis, mypy, ruff and type stubs; run 50348415626), and the pipeline imports none of them. So the
search does not reproduce on GitHub's machines within the tolerance. Nothing committed changes: CI does
not rerun the search while its inputs match, and the development machine's two runs were identical.

## Pros and Cons of the Options

### 1. Identical bytes

* Good, because it is the simplest rule and needs no tolerance.
* Bad, because it fails every cross-platform run. Measured: 13 of 13 changed outputs differ in
  bytes while publishing the same results.

### 2. Judged by what each output publishes

* Good, because it tells noise from change, and names each difference with its location.
* Bad, because the tolerance is a choice. It is set from the measured gaps and documented in its
  config file.

### 3. Metrics only

* Good, because DVC does it already.
* Bad, because it ignores tables, figures and the notebook. Its default precision (5 decimals)
  would also hide a real change below 1e-5.

### (a) Download on every run

* Good, because it needs no cache.
* Bad, because it means 4.3 GB per run from DfT, and a revised DfT file breaks every run at once.

### (b) Actions cache, verified against the manifest

* Good, because it costs nothing, and the manifest check makes the cache's content irrelevant
  to trust.
* Bad, because of the 7-day eviction above, and because a cache saved by a pull request is
  visible to that pull request only.

### (c) DVC remote

* Good, because it is the standard DVC answer and also serves contributors.
* Bad, because it needs an account, credentials and possibly money: the owner's decision
  (STATUS item H).
