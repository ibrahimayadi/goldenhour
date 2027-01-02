# GoldenHour

[![CI](https://github.com/ibrahimayadi/goldenhour/actions/workflows/ci.yml/badge.svg)](https://github.com/ibrahimayadi/goldenhour/actions/workflows/ci.yml)
[![Coverage (from CI on main)](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fibrahimayadi%2Fgoldenhour%2Fbadges%2Fcoverage.json)](https://github.com/ibrahimayadi/goldenhour/actions/workflows/ci.yml?query=branch%3Amain)
[![Security](https://github.com/ibrahimayadi/goldenhour/actions/workflows/security.yml/badge.svg)](https://github.com/ibrahimayadi/goldenhour/actions/workflows/security.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/ibrahimayadi/goldenhour/badge)](https://scorecard.dev/viewer/?uri=github.com/ibrahimayadi/goldenhour)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](.python-version)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/ibrahimayadi/goldenhour)

**Predicting, at the moment a road collision is first reported, the probability that it is fatal
or serious, to support ambulance dispatch prioritisation in Great Britain.**

> **Status: the work of milestone M3 (model and analysis) is done.** The model is trained and frozen, and it was
> evaluated once on the test year, 2024: see [Results](#results). The owner accepted these results as final on
> 2026-12-30 ([report](docs/milestones/M3-stop2-report.md)). The API of
> milestone M4 is done too ([evidence](docs/milestones/M4-closing.md)). It runs online as a private preview only. Milestone M5
> has begun: the website has its base, and its pages are not open yet. There is no release. Progress is tracked in [`docs/STATUS.md`](docs/STATUS.md).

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

## Results

**On the collisions of 2024, which no model had seen, the model finds more of those recorded as KSI than a
simple rule does.** When each flags 20% of the year's collisions, LightGBM finds 34.3% of the KSI collisions
and the rule 26.6%. The difference is 7.7 percentage points (95% interval 7.3 to 8.2). The test was fixed in
advance: the model beats the rule only if this whole interval is above 0
([protocol](docs/EVALUATION_PROTOCOL.md), §7), and it is. Every other comparison here is descriptive.

The rule was fixed before any model was fitted. It counts three things: a pedestrian or a motorcycle involved,
a speed limit of at least 60 mph, and unlit darkness (protocol, §5). Many collisions tie on it, and ties count
by their expected value.

The year has 79,096 collisions, of which 22,769 KSI (28.8%). The brackets hold 95% intervals, and the first
seed's model is the primary one:

| Metric | Prior rate | Rule heuristic | Logistic regression | LightGBM (first seed) | LightGBM, 5 seeds, mean ± sd |
|---|---|---|---|---|---|
| Recall at 20% | 0.200 (0.200 to 0.200) | 0.266 (0.263 to 0.270) | 0.323 (0.318 to 0.328) | 0.343 (0.339 to 0.348) | 0.343 ± 0.0007 |
| Precision at 20% | 0.288 (0.285 to 0.291) | 0.383 (0.378 to 0.389) | 0.465 (0.457 to 0.473) | 0.494 (0.486 to 0.503) | 0.493 ± 0.0010 |
| PR-AUC | 0.288 (0.285 to 0.291) | 0.369 (0.363 to 0.374) | 0.429 (0.422 to 0.436) | 0.464 (0.457 to 0.471) | 0.463 ± 0.0003 |
| ROC-AUC | 0.500 (0.500 to 0.500) | 0.595 (0.591 to 0.599) | 0.653 (0.649 to 0.657) | 0.675 (0.670 to 0.678) | 0.674 ± 0.0002 |
| Brier score | 0.205 (0.204 to 0.206) | not a probability | 0.193 (0.191 to 0.194) | 0.188 (0.187 to 0.189) | 0.188 ± 0.0000 |
| ECE | undefined | not a probability | 0.021 (0.018 to 0.024) | 0.013 (0.011 to 0.016) | 0.014 ± 0.0005 |

Recall at 20% is the share of the KSI collisions that are among the 20% flagged, and precision the share of
the flagged collisions that are KSI. PR-AUC and ROC-AUC measure the ranking (higher is better). The Brier
score measures the error of the probabilities, and ECE the mean gap between predicted risks and observed rates
(lower is better). The prior rate gives every collision the same risk, so it shows what ranking at random
achieves.

The complete results, with every budget, subgroup and sensitivity analysis, are in
[`reports/test_run/results.md`](reports/test_run/results.md).

### How it was measured

* **Rules first.** The first version of the [evaluation protocol](docs/EVALUATION_PROTOCOL.md) came before any
  model code. Its history lists each later change, all made before 2024 was scored. The model was trained on
  2019 to 2022, then calibrated on 2023, which also fixed its alert thresholds.
* **Once.** 2024 was scored in one run, on 2026-12-30, with every model frozen. Nothing about a model may
  change after it. The [log](docs/STATUS.md#test-set-evaluation-log) records the run, and how the year's data
  had been accessed in passing before it.
* **The budget.** The 20% is chosen over the whole year at once, which a live service could not do. With the
  threshold frozen on 2023 instead, LightGBM flags 19.6% of the collisions of 2024 and finds 33.9% of the KSI
  ones. The rule flags 20.6% and finds 27.3%.
* **Intervals.** They come from 2,000 bootstrap resamples of the year's collisions, the same ones for both
  models of a difference.
* **Numbers.** Every result here comes from the run's [metrics file](reports/test_run/metrics.json) or, for
  2023, from [`lightgbm_validation.json`](reports/metrics/lightgbm_validation.json), and a test compares them.
  The count of 26 rows below comes from ADR-0031.

### On 2025, as a robustness check

The same run scored 2025 with the same frozen models. That year played no part in fitting or choosing a model.
In 2025, LightGBM finds 33.5% of the KSI collisions and the rule 26.4%, a difference of 7.1 percentage points
(6.6 to 7.6). Its probabilities are less well calibrated in 2025 than in 2024: ECE is 0.019 (0.016 to 0.022)
against 0.013 (0.011 to 0.016). For the collisions that forces recorded with injury-based systems of a kind
that no training year holds, ECE is 0.060 (0.053 to 0.069) and the risks are too low (calibration intercept
0.321). The dates on which forces adopted these systems are uncertain, and for 2025 the effect of that is not
measured.

### Limits

* **It misses most KSI collisions.** At the 20% budget on 2024 it misses 65.7% of them, and 50.6% of its
  alerts are for collisions recorded as slight.
* **Much of the gain does not need LightGBM.** The logistic regression finds 32.3%; LightGBM adds 2.1
  percentage points (1.7 to 2.4).
* **It does less well on 2024 than on 2023,** the year used to calibrate it and to choose its class weighting.
  On 2023 it finds 35.5%, which is 8.5 percentage points more than the rule. On 2024 its risks are also
  slightly too low overall (calibration intercept 0.064) and slightly too spread out (slope 0.923).
* **Recording changed in 2024.** DfT changed its form that year and converted the earlier years to it, so 2023
  could not show a problem that the change causes. Five police forces also moved in 2024 to injury-based
  systems of a kind that no training year holds, on dates that DfT calls indicative. Moving those dates, by 1
  month earlier to 11 months later, changes the year's recall at the 20% budget by 0.03 percentage points at
  most, and by 0.40 among these forces' own collisions. That does not test the new systems themselves.
* **Recorded KSI is not injury severity alone.** Police forces record severity either by the officer's
  judgement or with an injury-based system, which tends to give more KSI. So a better score is not
  automatically a better identification of severe injuries. When each flags 20% of the collisions under
  injury-based reporting alone, the difference from the rule is 7.1 percentage points (6.6 to 7.6). There, the
  advantage cannot come from telling the two kinds of reporting apart.
* **Alerts are uneven.** 57.0% of Scotland's collisions of 2024 get one and 17.8% of England's, but only 5.9%
  of those without a pedestrian, a cyclist or a motorcycle. Their recorded KSI rates differ too: 44.5%, 27.7%
  and 22.2%. Part of this can come from recording practice. Calibration is also uneven: ECE is 0.049 in Wales
  and 0.038 in Scotland, against 0.013 for the whole year. ECE runs high in small groups, but the risks are
  also too low in both (calibration intercepts 0.208 and 0.164).
* **It was not tested on real calls.** The inputs are fields judged to be known at the first report, but their
  values come from police records completed after the collision. Collisions that the police never recorded, or
  that the public reported later on a form, are not covered.
* **The rule is this project's own.** The model was not compared with how ambulance services prioritise today,
  and nothing here shows that using it would help patients.
* **The intervals are probably too narrow.** They ignore clustering by police force and over time.

The generated report says more on
[how to read these results](reports/test_run/results.md#how-to-read-these-results).

### A deviation from the protocol

The protocol asks 2024 to pass the same data checks as the training years. A first attempt, on 2026-12-29,
stopped at one of them, before any model saw 2024. In 26 vehicle rows of the 2024 data, the vehicle's age is
given as 2023, which is impossible. The rows belong to collisions of 2024, not of 2023.
[ADR-0031](docs/adr/0031-an-impossible-vehicle-age-in-2024.md) accepts exactly that value, in that column, for
2024 only, and the owner approved a new run with it. So one check was changed after the data had been fetched.
No model, label or exclusion rule reads the column, so the change cannot affect a prediction or a metric.

## Quick start

```bash
git clone https://github.com/ibrahimayadi/goldenhour.git
cd goldenhour
make setup   # Python and website packages, pre-commit hooks (requires uv, Node.js 24 and pnpm)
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
| `api/` | FastAPI service: the frozen model's files, and the risk, priority and main factors of a collision (`make api`, then `/v1/docs`), and its container (`api/Dockerfile`) | M4 |
| `web/` | Next.js website: its base, and the server code that calls the API (`make api` and `make web`, then `http://localhost:3000`) | M5 |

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
