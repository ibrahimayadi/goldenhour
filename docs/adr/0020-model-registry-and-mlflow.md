---
status: proposed
date: 2026-12-16
decision-makers: project owner (MLflow minimal and local at the M3 GO, 2026-12-12; no hosted service, and a git reference to the final merged model and its source, 2026-12-16); Claude Code (proposed in #15)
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
* **MLflow refuses the file store.** In a scratch environment, MLflow 3.18.1, the current
  release, raised an error when opening a `./mlruns` file store: the filesystem backend "is in
  maintenance mode", and the message asks for a database backend such as SQLite. A SQLite store
  worked. MLflow 3.7 made SQLite the default backend.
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

The consequence: **a model version is registered after it is merged**, in a later pull request,
so the registry can trail `main` by one pull request. The command refuses a model that `main`
does not hold yet.

**The registry** is `models/registry.json`, committed and written by
`python -m goldenhour.models.registry`. It is not a DVC stage: the merge it records comes after
the run. One entry per model version:
* the name, the DVC stage and the model's path;
* **model hash**: the md5 that `dvc.lock` records for the model file;
* **data hash**: the md5 that `dvc.lock` records for the feature table the stage read;
* **source**: the squash commit (B) and its pull request number;
* **params**: the settings that define the fit. For LightGBM: the fixed settings, the best
  trial's hyperparameters, the seed, the rounds and the class weighting. For the baselines:
  `params.yaml`'s `baselines` section;
* **metrics**: on validation, PR-AUC on 2023 copied from the stage's record, which the entry
  names. On test: null until the single test evaluation, after STOP 1;
* **status**: one of
  * `candidate`: fitted, not frozen;
  * `frozen`: frozen with its calibrator and thresholds for the test run;
  * `evaluated`: scored once on the test year;
  * `superseded`: a later version replaced it.

`ml/configs/registry.yaml` gives the status of each model's current version, so a promotion is a
reviewed one-line change. A version that `dvc.lock` no longer holds stays listed as superseded.

The first entries:
* the baselines, `frozen`, from M2;
* LightGBM, `candidate`: the uncalibrated first-seed refit of #125 (ADR-0019).

The model hash is the development machine's file. CI and release builds refit the models on
Linux, and their files may differ in bytes. Their records are judged against the committed ones
(ADR-0015), and a release lists its own hashes in its build's `dvc.lock` (ADR-0016).

**MLflow: `mlflow-skinny` 3.18.1**, MLflow's client without its server and UI dependencies.
`python -m goldenhour.tracking` logs each registered version not yet logged as one run, in a local
SQLite store at `mlruns/mlflow.db`, with its artifacts under `mlruns/`; both are gitignored. A run
holds:
* the params;
* the validation metric;
* tags: the hashes, the source commit, the pull request and the status;
* artifacts: the model file, after its hash is checked against the registry, and the stage's
  records.

The command reads only committed files and the model. It is not part of `dvc repro` or CI, so
MLflow cannot change a pipeline result. The committed records stay the source of truth, and MLflow
is a local, browsable view of them. The spec's "every run" is read as every registered model
version. The search's 100 trials are in its committed record (ADR-0018), which LightGBM's run
holds as an artifact.

On 2026-12-16, `pip-audit` 2.10.1 found no known vulnerability in `mlflow-skinny` 3.18.1 or the
22 packages it adds, in PyPI's or OSV's data.

### Consequences

* Good: every registry field is derived from committed files and `main`'s history, and a test
  checks it on every pull request.
* Good: MLflow stays outside the pipeline, so it changes neither a result nor CI's run time.
* Bad: the registry trails `main` by one pull request.
* Bad: 22 more locked packages, FastAPI, Uvicorn, OpenTelemetry, the Databricks SDK and
  google-auth among them, audited like the rest.
* Neutral: the spec's local file store is a local SQLite file, still gitignored.
* Neutral: CI's policy job fetches `main`'s history, so the test can check each source commit.

### Confirmation

* `tests/test_registry.py`, on the committed files, in CI's policy job: every entry matches
  `dvc.lock`, the records and `params.yaml`, and each source is the first commit on `main` whose
  `dvc.lock` records the model's hash, with that pull request's number.
* `ml/tests/test_registry.py`, on a temporary git repository with squash-style history: the
  first merged commit is found, a model not yet merged is refused, a replaced version becomes
  superseded, and statuses come from the config.
* `ml/tests/test_tracking.py`, on a temporary SQLite store: each version is logged once, with
  its params, metric, tags and artifacts, and a model file whose hash differs is refused.

## More Information

* Spec §4 and §9; ADR-0015, ADR-0016, ADR-0018, ADR-0019.
* MLflow's backend stores: <https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/>;
  MLflow 3.7.0's release notes: <https://mlflow.org/releases/3.7.0/>.
* Issue #15.
