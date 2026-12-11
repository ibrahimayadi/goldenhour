# GoldenHour

[![CI](https://github.com/ibrahimayadi/goldenhour/actions/workflows/ci.yml/badge.svg)](https://github.com/ibrahimayadi/goldenhour/actions/workflows/ci.yml)
[![Coverage (from CI on main)](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fibrahimayadi%2Fgoldenhour%2Fbadges%2Fcoverage.json)](https://github.com/ibrahimayadi/goldenhour/actions/workflows/ci.yml?query=branch%3Amain)
[![Security](https://github.com/ibrahimayadi/goldenhour/actions/workflows/security.yml/badge.svg)](https://github.com/ibrahimayadi/goldenhour/actions/workflows/security.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/ibrahimayadi/goldenhour/badge)](https://scorecard.dev/viewer/?uri=github.com/ibrahimayadi/goldenhour)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](.python-version)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/ibrahimayadi/goldenhour)

The Security check passes while known, unpatched advisories are accepted in packages that DVC
installs; the API depends on none of them. See [SECURITY.md](SECURITY.md#accepted-advisories).

**Predicting, at the moment a road collision is first reported, the probability that it is fatal
or serious, to support ambulance dispatch prioritisation in Great Britain.**

> **Status: milestone M1 (data and evaluation protocol), in progress.** There is no model or
> website yet, so this README contains **no results**. Results will appear here only when they
> are produced by code from artifacts in `reports/`. Progress is tracked in
> [`docs/STATUS.md`](docs/STATUS.md).

> **Research prototype, not for operational use.** GoldenHour is a research demo and
> decision-support prototype. It is not a dispatch system, and it must not be used to make
> judgments about individual drivers, to price insurance or to target enforcement.

## The problem

When a road collision is reported, dispatchers must decide what to send before anyone knows how
badly people are hurt. GoldenHour asks four questions (full detail in
[`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md)):

1. Using only information available at the first report, how well can killed-or-seriously-injured
   (KSI) collisions be told apart from slight ones, and are the probabilities calibrated?
2. At a fixed alert budget (top 10/20/30% of reports), how many more KSI collisions does a model
   catch than a transparent rule-based heuristic?
3. Is performance consistent across nations, urban/rural areas, day/night and road-user groups?
4. Where are collisions systematically more severe than expected given their conditions?

## Quick start

```bash
git clone https://github.com/ibrahimayadi/goldenhour.git
cd goldenhour
make setup   # uv sync + pre-commit hooks (requires uv and Python 3.12)
make lint
make test
```

Or open the repository in GitHub Codespaces / the dev container in `.devcontainer/`.

## Project structure

| Path | Contents | Milestone |
|---|---|---|
| `ml/` | Python package `goldenhour`: data, features, models, evaluation | M0 (skeleton), M1–M3 |
| `params.yaml`, `dvc.yaml` | Pipeline parameters and DVC stages | M0, stages from M1 |
| `docs/` | Specification, status, ADRs, evaluation protocol, report | M0 onwards |
| `api/` | FastAPI service | M4 |
| `web/` | Next.js website | M5 |

Why some directories do not exist yet: [ADR-0002](docs/adr/0002-m0-bootstrap-scope.md).

## How the work is run

GitHub Flow: every change is an issue, a branch, a pull request with green CI and a review, then
a squash merge. Decisions are recorded as ADRs in [`docs/adr/`](docs/adr/). See
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## Licence and attribution

* **Code:** MIT, see [`LICENSE`](LICENSE).
* **Data:** UK Department for Transport road safety data (STATS19), used under the
  [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)
  (see [`DATA_LICENSE.md`](DATA_LICENSE.md)).
  Contains public sector information licensed under the Open Government Licence v3.0.

## Citation

See [`CITATION.cff`](CITATION.cff).
