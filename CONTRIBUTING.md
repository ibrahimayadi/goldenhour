# Contributing to GoldenHour

Thank you for your interest. This repository follows **GitHub Flow** strictly; the rules below
apply to the maintainer as well as to outside contributors.

## Workflow

1. **Open (or pick) an issue.** Every change starts from an issue with labels, a milestone
   (M0–M7) and an acceptance-criteria checklist. Use the templates in `.github/ISSUE_TEMPLATE/`.
2. **Branch from `main`**, one branch per issue:
   `feat/<issue>-<slug>`, `fix/<issue>-<slug>`, `docs/…`, `chore/…`, or `exp/…` for experiments.
3. **Commit with [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/)**
   (`feat:`, `fix:`, `docs:`, `chore:`, `test:`, `refactor:`, `ci:`, `perf:`). Keep commits small.
4. **Open a pull request** with a conventional title. Fill in the template (What / Why / How
   tested / Metrics impact / Screenshots) and write `Closes #N`.
5. **Merge** only when CI is green and review findings are fixed or answered. Pull requests are
   squash-merged, so `main` has a linear history.

Keep pull requests reviewable: ideally fewer than 400 changed lines, excluding generated files.

## Local setup

```bash
make setup   # uv sync, pnpm install, pre-commit install
make lint    # ruff, mypy --strict, eslint, prettier, tsc
make test    # pytest and vitest with coverage (>= 85% required)
```

On Windows without `make`, run the underlying commands from the `Makefile` directly
(for example `uv run pytest`). The dev container (`.devcontainer/`) has everything installed.

### Updating uv

uv is pinned to one version in the `Dockerfile` (`ghcr.io/astral-sh/uv:<version>@sha256:…`),
in `.devcontainer/devcontainer.json` (`pipx install uv==<version>`) and in the `version` input of
every `astral-sh/setup-uv` step in `.github/workflows/`. A policy test fails if they differ. When
Dependabot bumps the Dockerfile image, update the other places in the same PR.

### Updating Python

`.python-version` pins one patch release of Python 3.12. uv uses it on every machine and on CI, and
downloads it where it is missing. The Docker image takes its Python from the base image, so the
`Dockerfile` names the same release (`python:<version>-slim-bookworm@sha256:…`), and the policy
tests fail if the two differ. The dev container's image has no patch-level tag, so its environment
comes from uv too.

A Dependabot PR that proposes a newer patch release therefore fails until `.python-version` changes
in the same PR. Do not merge it on green checks alone: CI does not rerun the two searches
(ADR-0015). No DVC stage depends on Python's version either, so `make repro` reports everything up
to date, which proves nothing. Ask the owner first, then force the rerun, with `DVC_SITE_CACHE_DIR`
set as below:

```bash
uv run dvc repro --force --downstream build
```

It reruns every stage except the three that download, both searches included. `download` is left out
because it would write new retrieval times into `data/manifest.json`; the two others are frozen ("Raw
data" below). ADR-0021 accepts the rerun only if every output is identical ("Protecting 2023"). The
approval of STOP 1 covers Python's version too (ADR-0028).

### Raw data

DfT's files hold 2024 beside the other years. The owner allowed the pipeline to download them again at
STOP 2 (ADR-0030, amended). 2024's rows are dropped while they stream, and never stored:

- In a clone without `data/raw`, `make repro` downloads them. It also does if the download's code, its
  configuration or the splits change, and `dvc repro --force` always does, unless it is limited to
  `--downstream build` as above. A new release of DfT's stops the stage (ADR-0005).
- Within this project, running `python -m goldenhour.data.download`, `goldenhour.data.reference` or
  `goldenhour.data.reporting_systems` by hand still needs the owner's approval, and so does accepting a
  new release. `--verify-only` and `--help` open no address and need none.
- A download writes new retrieval times into `data/manifest.json`. Do not commit a manifest in which only
  the times changed: CI's saved raw data are found by that file's hash, so CI would download them again.
- CI takes the raw data from GitHub's cache, and downloads them only if none are saved for this manifest.
  The policy tests look for any other automation that would download, or rerun the pipeline.
- `reference` and `reporting_systems` stay frozen in `dvc.yaml`, so `make repro` never runs them. DfT's
  totals and adoption dates are read from `data/reference/`, whose two files are in git. Commits
  from before ADR-0030 do not track them, so checking one out removes them from the working copy. A
  return to a newer commit brings them back. On the older commit, `dvc checkout` does so only if this
  clone's DVC cache still holds them.
- Do not rerun the pipeline at a commit from before ADR-0030, or an old run on GitHub, and do not
  approve a run that has been waiting since before ADR-0030 was merged (#177): they use the old code,
  which also reads DfT's table with 2024's national totals.

### Updating Python dependencies (`uv.lock`)

The stages that draw figures or execute the notebook depend on `uv.lock` (the owner's decision,
2026-12-10, #97; ADR-0015), and so do the LightGBM stages, the search included (ADR-0018).
Every change to `uv.lock`, Dependabot's included and even a dev-tool bump that cannot change a
result, therefore needs a rerun of those stages, about two hours locally, and a new `dvc.lock` in
the same PR, or `test_dvc_lock_matches_the_files_in_git` fails. "Reproduce the pipeline" runs that
test first and stops there, so it shows nothing about the update until the new `dvc.lock` is pushed
(ADR-0029):

1. Bring the branch up to date with `main`, then `uv sync --all-packages --locked`.
2. `make repro`. It reruns the stages whose dependencies changed. Without `make` (on Windows,
   for example), first set `DVC_SITE_CACHE_DIR` to `.dvc/tmp/site-cache`, as the Makefile does
   (SECURITY.md, "DVC's cache folder"), then run `uv run dvc repro`.
3. Check that `git status` shows `dvc.lock` and no changed report, figure or notebook, and that no
   output's MD5 changed in `dvc.lock`. A changed output means the update changed a result: say so
   in the PR. If a stage that reads 2023 wrote it, commit nothing and ask the owner (ADR-0021,
   "Protecting 2023").
4. Commit `dvc.lock`, and any output that changed, to the PR's branch.

The rerun needs the raw data, so it is done locally. Two shortcuts satisfy the test without a
rerun and must not be used: `dvc commit` (or editing a hash by hand), and copying `dvc.lock` from
CI's artifact, whose hashes are the Linux build's (ADR-0015). The one exception is a frozen stage
("Raw data" above) whose code changed: `dvc commit --force <stage>` records the change without
running it. It also records the outputs as they are on disk, so check that only hashes of
dependencies changed in `dvc.lock`, and say in the PR why the output cannot differ (ADR-0030).

Once you commit to a Dependabot PR, Dependabot stops rebasing it, so update open Dependabot PRs one
at a time.

### The API's packages and Python (`api/`)

The API is a uv project of its own, with its own `uv.lock` and `.python-version` (ADR-0033). Changing
them reruns no pipeline stage. Two rules:

- LightGBM and NumPy follow the root `uv.lock`. Change them there first; a policy test fails while the
  two locks differ.
- Keep its environment out of `api/`, as the Makefile does. Without `make`, set
  `UV_PROJECT_ENVIRONMENT=../.venv-api` before `uv --directory api …`. Tests in two files of
  `ml/tests/` read every Python file in `api/`, and would read an environment there too. CI does not
  have this problem: the job that installs the API's packages does not run those tests.

Dependabot proposes newer base images for `api/Dockerfile`, and does not know `api/.python-version`. A new
Python release needs both changed in one PR, or a policy test fails. Look for a new 3.12 release at every
milestone STOP.

The three Dockerfiles (`Dockerfile`, `api/Dockerfile`, `api/tests/Dockerfile`) use the same uv image, so a
new one changes in all three in one PR. A policy test also lists every command that the two in `api/` may
run: none may download data (ADR-0030).

To check an API that runs somewhere, in a container or on Vercel, set `UV_PROJECT_ENVIRONMENT` as above and
run `uv --directory api run python tests/check_host.py <address>`. It compares its answers with the frozen
model's, and times them (ADR-0035).

### The website (`web/`)

It needs Node.js 24 (22.13 or a later 22 works too) and the pnpm version in `web/package.json`. The dev container has both.

```bash
make api   # the API, which the website calls
make web   # the website, on http://localhost:3000
pnpm --dir web exec playwright install chromium   # once, for the next command
make e2e   # builds the website, and tests it in a browser with the API itself
```

* **The API's contract.** `web/openapi.json` is a copy of what the API publishes, and `web/src/api/contract.ts` is generated
  from it. When the API changes, run `make api`, then `pnpm --dir web contract:update` and `pnpm --dir web contract`.
  CI fails while either one is out of date.
* **Packages.** Versions are exact. pnpm refuses a release younger than 7 days (`web/pnpm-workspace.yaml`), and any
  package that wants to run a script when it is installed. An exception needs a reason in ADR-0036. pnpm and
  Node.js each have one version, in `web/package.json`, the dev container and CI: a policy test compares them.
* **The token.** On the website, only `web/src/server/` may read the environment or a request's headers, or pass a
  request on, because the host puts a token there ([ADR-0036](docs/adr/0036-the-website-and-how-it-reaches-the-api.md)).

## Standards

- Python 3.12 (`.python-version`), `ruff` (lint and format), `mypy --strict`, Google-style
  docstrings, `logging` rather than `print`. No logic in notebooks.
- Parameters live in `params.yaml` and `ml/configs/`; no magic numbers in code.
- Every bug fix comes with a test that would have caught it.
- **Leakage control:** only features listed in `ml/configs/features_allowlist.yaml` may reach a
  model. A test enforces this. Do not weaken it.
- **Sealed test set:** the 2024 test year is evaluated exactly once (milestone M3). Do not load it
  in exploratory code.
- Never commit secrets, raw data, `.env`, MLflow runs or large binaries.

## Significant decisions

Record them as Architecture Decision Records in `docs/adr/` using the MADR template
(`docs/adr/0000-template.md`).
