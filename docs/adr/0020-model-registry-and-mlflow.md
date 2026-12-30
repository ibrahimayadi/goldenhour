---
status: accepted
date: 2026-12-16
decision-makers: project owner (MLflow minimal and local at the M3 GO, 2026-12-12; no hosted service, and a git reference to the final merged model and its source, 2026-12-16; accepted on 2026-12-18 after the review, #126; the test metrics added after STOP 2, 2026-12-30); Claude Code (proposed in #15)
---

# The model registry and MLflow: the merged source commit, and a local SQLite store

## Context and Problem Statement

Spec §4: "MLflow with a local file store (gitignored) logs every run's params, metrics and
artifacts. DVC tracks params and metrics. `models/registry.json` records, per model version:
model hash, data hash, git SHA, params, validation and test metrics, and promotion status."
Issue #15's last criterion asks for both. At the M3 GO the owner kept MLflow minimal: local runs
only, never committed. On 2026-12-16 the owner asked for no hosted service and no unnecessary
infrastructure, and for a git reference that is a reproducible, meaningful reference to the final
merged model and its source.

Two facts the spec did not anticipate, both checked on 2026-12-16:
* **MLflow refuses the file store by default.** In a scratch environment, MLflow 3.18.1, the
  current release, raised an error when opening a `./mlruns` file store: the filesystem backend
  "is in maintenance mode and will not receive further updates", and the message asks for a
  database backend such as SQLite. It also names an opt-out, `MLFLOW_ALLOW_FILE_STORE=true`,
  which is not used: it keeps a backend that gets no more fixes. A SQLite store worked. MLflow
  3.7 made SQLite the default backend.
* **Branch commits never reach `main`.** `main` takes squash merges only, and merged branches are
  deleted. Its ruleset forbids force-pushes and deletion, and requires linear history and an
  up-to-date branch. A model is built on a branch whose commits the squash commit replaces, so a
  branch commit's SHA points outside `main`'s history.

## Decision Drivers

* Every registry field is derived from committed files and `main`'s history, and a test checks
  it.
* The git reference identifies the exact code, configs, parameters and `dvc.lock` that produced
  the model, and never changes.
* Minimal: no hosted service, no server, and nothing added to `dvc repro` or CI's pipeline run.
* The required `pip-audit` check stays green.

## Considered Options

The git reference:
* A. The branch commit that produced the model.
* B. The squash commit on `main` whose `dvc.lock` first records the model's hash, with its pull
  request.
* C. The release tag that first publishes the model.

MLflow's store: a SQLite file under the gitignored `mlruns/`; the file store; a tracking server.

When MLflow logs: inside the DVC stages; or a separate command that logs the registered model
versions from the committed records.

## Decision Outcome

**The git reference is B.** The squash commit's tree is the pull request's final, tested tree,
because the ruleset requires the branch to be up to date before it merges. So it holds the code,
the configs, `params.yaml` and the `dvc.lock` that produced the model, and `main`'s ruleset keeps
it from ever changing. A is unreachable from `main` once merged. C leaves every model between two
releases without a reference, and releases are paused.

The consequence: **a model version is registered after it is merged**, in a later pull request.
The command refuses a model that `main` does not hold yet. The registry may trail each model's
newest version by one, and no more: a pull request that changes a model whose previous version is
not registered yet fails the check.

A version that becomes current again, after a revert for instance, keeps its first source: that
commit produced the same bytes first. It moves to the end of the model's history, so the checks
below treat it as the newest version.

**The registry** is `models/registry.json`, committed and written by
`python -m goldenhour.models.registry`. It is not a DVC stage: the merge it records comes after
the run. One entry per model version:
* the name, the DVC stage and the model's path;
* **model hash**: the md5 that `dvc.lock` records for the model file;
* **data hash**: the md5 that `dvc.lock` records for the feature table the stage read. A model
  that also reads the borderline table (ADR-0022) has that table's md5 in its params, and S4a's
  model that of the reporting systems' dates (ADR-0025);
* **source**: the squash commit (B) and its pull request number;
* **params**: the settings that define the fit. For LightGBM: the fixed settings, the best
  trial's hyperparameters, the seed, the rounds and the class weighting. For the baselines:
  `params.yaml`'s `baselines` section;
* **metrics**: on validation, PR-AUC on 2023 copied from the stage's record, which the entry
  names. On test: null until the single test evaluation, after STOP 1, and filled since STOP 2
  (amendment of 2026-12-30 below);
* **status**: one of
  * `candidate`: fitted, not frozen;
  * `frozen`: frozen with its calibrator and thresholds for the test run. It does not mean
    primary: the baselines and the sensitivity models are frozen too, and the sensitivity models'
    params say `role: sensitivity` (ADR-0023, ADR-0025);
  * `superseded`: a later version replaced it;
  * `evaluated`: frozen, then scored in the single evaluation on the test year. Added after STOP 2,
    with the test metrics (amendment of 2026-12-30 below).

Every field but the status and the test metrics is read from the files at the source commit, so an
entry describes the run that produced the model even after a later pull request edits its record or
config. For LightGBM the entry says its validation PR-AUC is uncalibrated and was chosen on that same
year, so it is an optimistic estimate (ADR-0019).

`ml/configs/registry.yaml` gives the status of each model's current *registered* version, so a
promotion is a reviewed one-line change, made in the pull request that registers the version: a
pull request that changes a model cannot also promote it, since its version is not registered
yet. A version that `dvc.lock` no longer holds stays listed as superseded.

The check that guards the registry:
* an entry that `main`'s registry holds stays, unchanged but for its status and, once, its test
  metrics (amendment of 2026-12-30 below). It was checked
  against its source when it reached `main`, so a later change to how records are read never
  rewrites history;
* every other entry is what the files at its source give;
* each model's entries are the versions that were current on `main`, in order, with no gap, from
  its first registered version to the current one, which comes last with the config's status;
* the current entry trails the model's newest version by at most one.

The first entries:
* the baselines, `frozen`, from M2;
* LightGBM, `candidate`: the uncalibrated first-seed refit of #125 (ADR-0019).

The model hash is the development machine's file. CI and release builds refit the models on
Linux, and their files may differ in bytes. Their records are judged against the committed ones
(ADR-0015), and a release lists its own hashes in its build's `dvc.lock` (ADR-0016). So a release
asset's hash need not match the registry's, and the tracking command, which checks the model
file's hash, works where the development machine's files are: there is no DVC remote.

**MLflow: `mlflow-skinny` 3.18.1**, MLflow's client without its server and UI dependencies.
`python -m goldenhour.tracking` logs each registered version not yet logged as one run, in a local
SQLite store at `mlruns/mlflow.db`, with its artifacts under `mlruns/`; both are gitignored. A run
holds:
* the params;
* the validation metric;
* tags: the model's hash and the data hash, the source commit, the pull request and the status.
  The borderline table's md5 is logged with the params;
* artifacts: the model file, after its hash is checked against the registry, and the stage's
  records.

A version already logged is not logged again; only its status tag follows the registry. Every
record is read before a run starts; a run that still fails is marked failed and logged again
next time. MLflow 3 sends usage telemetry to its servers by default, so the command switches it
off (`MLFLOW_DISABLE_TELEMETRY`) before it imports MLflow, and the ML package's tests set it for
their whole session.

The command reads only committed files and the model. It is not part of `dvc repro` or CI, so
MLflow cannot change a pipeline result. The committed records stay the source of truth, and MLflow
is a local, browsable view of them. The spec's "every run" is read as every registered model
version. The search's 100 trials are in its committed record (ADR-0018), which LightGBM's run
holds as an artifact.

`mlflow-skinny` is a dependency of the `goldenhour` package, since `goldenhour.tracking` imports
it. The pipeline's Docker image therefore installs it, with the rest of the package and the
development tools, though it never runs it. A dependency group would keep it out of the image,
but not out of `uv.lock`: the lock is shared, so its version bounds (for instance FastAPI below
1, Starlette below 2) bind the M4 API either way.

On 2026-12-16, `pip-audit` 2.10.1 found no known vulnerability in `mlflow-skinny` 3.18.1 or the
21 other packages it adds, in PyPI's or OSV's data.

### Consequences

* Good: every registry field is derived from committed files and `main`'s history, and a test
  checks it on every pull request.
* Good: MLflow stays outside the pipeline, so it changes neither a result nor CI's run time.
* Bad: the registry trails `main` by one pull request, after each pull request that changes a
  model.
* Bad: adding the package changed `uv.lock`, so the four stages that depend on it reran, the
  search among them. Their outputs came out byte for byte the same on 2026-12-16.
* Bad: 22 more locked packages, FastAPI, Uvicorn, OpenTelemetry, the Databricks SDK and
  google-auth among them, audited like the rest; the pipeline's image holds them too.
* Bad: the M4 API must fit the versions MLflow accepts, or MLflow moves out of the lock.
* Neutral: the spec's local file store is a local SQLite file, still gitignored.
* Neutral: CI's `policy` and `python` jobs, which both run the check, fetch `main`'s history
  (`fetch-depth: 0`), so it can find each source commit.

### Confirmation

* `tests/test_model_registry.py`, on the committed files, in CI's `policy` and `python` jobs:
  the committed registry passes the check above against `main`'s history. A second test pins
  the jobs' `fetch-depth: 0`.
* `ml/tests/test_registry.py`, on temporary git repositories with squash-style history:
  * the first merged commit is found;
  * a model not merged yet, a commit that is not a pull request's and anything but a full commit
    id are refused;
  * an entry keeps its source's files;
  * a replaced version becomes superseded, and the statuses come from the config;
  * a version that returns (A, B, A and A, B, C, A) is registered again, and refits go on;
  * commit subjects in any script are read;
  * the check finds each kind of error.
* `ml/tests/test_tracking.py`, on temporary SQLite stores:
  * importing the command starts no telemetry client, outside CI, while importing MLflow first
    does;
  * each version is logged once, with its params, metrics, tags and byte-exact artifacts;
  * a promotion updates the status tag;
  * a model file whose hash differs is refused, and an entry unlike the registry's too;
  * a run that fails is marked and logged again.

Written before any code (5987dc0). Implementation added:
* the limit of one version behind;
* the reading of each entry at its source commit;
* the telemetry switch;
* the `python` job's history.

The review of #126 added:
* reverts;
* the stricter check;
* the dropped `evaluated` status;
* failed runs;
* the dependency's trade-off;
* the file store's opt-out.

#17 added the borderline table's md5 and the sensitivity role, both in that model's params
(ADR-0023). The data hash of every entry keeps its meaning, so no earlier entry changes.

#61 added its two sensitivity models, S3 and S4a (ADR-0025). One stage writes both, with one record;
each entry's params give the model's one change: the dropped feature group, or the flag-derived
switch months with the md5 of the reporting systems' dates.

The rest is as first proposed.

### Amendment (2026-12-30, issue #21): the test metrics

The owner approved it at STOP 2: "Model registry: I approve adding the final test results." No model,
threshold or published result changes, and nothing is computed: the values are copied by code.

* **Where they come from.** `reports/test_run/metrics.json`, which the single evaluation published.
  `ml/configs/registry.yaml` names it, like every other record: no module but the test run's own may name
  `test_run`, and the test that says so is unchanged (ADR-0028). As on validation, an entry holds the
  PR-AUC only, with its 95% interval, and for the primary model its mean and standard deviation across the
  seeds. It names the record, which has everything else, and the run, its commit and the year. The drift
  year is left to the record.
* **Not like for like with validation.** On the test year the calibrated risk ranks the collisions
  (ADR-0014) and nothing was chosen, so LightGBM's entries say `calibrated: true` and
  `chosen_on_this_year: false`. Their validation metrics say the opposite on both points. Each baseline
  also says whether its calibrated risk ranked the collisions: the heuristic has none.
* **Which versions get them.** Only the five files that the run scored. The record names each approved
  file by its SHA-256, and the registry names models by their md5. The approved `dvc.lock` links the
  two: the code reads it at the run's commit, checks its SHA-256 against the record and takes the md5s
  from it. The candidate `lightgbm` keeps null, because the run never opened that file, although the
  primary model holds the same fit. A version fitted later keeps null too.
* **The check.** An entry on `main` could change its status only. It may now also go, once, from null to
  exactly the test metrics that the record gives for its version; it must do so, and they can never change
  or disappear after that, even if someone edits the record. The status is `evaluated` if, and only if,
  the current version has test metrics.
* **If a metric turns out to be wrong.** Protocol §10 and ADR-0028 allow the metrics to be computed again
  from the saved predictions, as a reported deviation. The record would then change, and the check fails
  whichever values the registry holds: the old ones no longer match the record, and new ones may not
  replace them. That is meant. The registry follows only through a change to the check that the owner
  approves, so no published test metric is ever replaced silently.
* **`evaluated` does not mean chosen.** The primary model stays `lightgbm_frozen`, whatever the others
  scored (ADR-0023, ADR-0025).
* **MLflow.** `goldenhour.tracking` does not change. The status tag follows the registry, so it becomes
  `evaluated`. A run already logged is not logged again, so MLflow holds the validation metrics only, and
  the registry stays the source for the test year.

`ml/tests/test_registry.py` covers each rule on invented files: every model gets its own values and the
candidate none; a wrong, missing or invented value fails the check, and so does any other change made
with the fill; filled values never change or go, and a record that differs from them is reported; a later
version has none; a record whose `dvc.lock` is not the approved one is refused. Another test compares the
registry's files, stages and names with the test run's own. `tests/test_model_registry.py` runs the check
on the committed registry.

## More Information

* Spec §4 and §9; ADR-0015, ADR-0016, ADR-0018, ADR-0019.
* MLflow's backend stores: <https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/>;
  MLflow 3.7.0's release notes: <https://mlflow.org/releases/3.7.0/>.
* Issue #15.
