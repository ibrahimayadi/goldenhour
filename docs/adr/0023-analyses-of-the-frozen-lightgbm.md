---
status: accepted
date: 2026-12-20
decision-makers: project owner (decisions E3 to E7 of the plan for #72 and #17, approved as recommended on 2026-12-20); Claude Code (proposed in #17; the details under "Set in #17" below)
---

# The analyses of #17: variants of the frozen primary LightGBM, compared on 2023

## Context and Problem Statement

Issue #17 asks for four analyses of the main model on the validation year (spec §4): an ablation
by feature group, a learning curve, per-year stability, and the borderline-feature comparison.
It also holds the run without 2020 that protocol §4 pre-specifies. All of them run after the
primary model, its calibrator and its thresholds were frozen on 2023 (ADR-0021). Their results
are reported, and none of them changes the primary model or any other development decision.

The protocol fixes some of this and leaves the rest open:

* **Fixed:** the run without 2020 is compared with the primary model on 2023 only, and "if the two
  differ materially, both are reported" (§4). Per-year stability covers 2019–2023 only before the
  test run (§4). The borderline model is scored in the single test run, with the first seed (§10).
  The sensitivity analyses S2 and S4a reuse the primary's configuration, with no tuning, early
  stopping or weighting choice of their own (§3).
* **Open:** the configuration of #17's models, what "materially" means, how per-year stability is
  measured, how the learning curve's subsamples are drawn, and what the borderline model needs
  before the test run.

## Decision Drivers

* No influence on development, and the validation year protected: nothing is tuned on 2023
  beyond the primary model's weighting (ADR-0019) and the calibrator and the thresholds that §4
  fits there for a frozen model, and no result feeds back into a decision (protocol §3 and §4;
  the M3 GO's boundaries).
* Each variant differs from the primary model in one thing only, so its difference measures that
  thing.
* 2024 stays sealed, and no model is scored on 2025 before the test run (§4, §10).
* Every number reproduces on CI (ADR-0015).

## Considered Options

* **E3, the configuration of every #17 model:** (a) **the primary's frozen configuration**;
  (b) a new search per variant on the inner split; (c) the primary's hyperparameters with early
  stopping on 2023.
* **E4, per-year stability on 2019–2023:** (a) **an expanding window: each year scored by a model
  trained on all the earlier years**; (b) the frozen primary model scored on each of its own
  training years.
* **E5, the learning curve:** (a) **nested subsamples of 2019–2022, stratified by year and label**;
  (b) independent random subsamples; (c) training on fewer years.
* **E6, "materially":** (a) **both models always reported, with the paired-bootstrap PR-AUC
  difference; material when its 95% interval excludes 0**; (b) a fixed threshold on the
  difference.
* **E7, the borderline model:** (a) **its own 2023 calibrator and thresholds, frozen and
  registered like the primary's**; (b) the primary model's calibrator and thresholds.

## Decision Outcome

Chosen: E3 (a), E4 (a), E5 (a), E6 (a) and E7 (a), approved by the owner on 2026-12-20.

* **E3.** Every model of #17 is fitted with the primary's frozen configuration: the search's best
  trial (59) and its number of rounds (646), the refit's weighting choice (none, ADR-0019), and
  the first seed. There is no tuning and no early stopping. This is the protocol's rule for S2 and
  S4a (§3), applied to every model of #17.
* **E4.** Per-year stability trains on all the years before the scored one: 2019 → 2020,
  2019–2020 → 2021, 2019–2021 → 2022. The 2023 point is the primary model. Each point gets its
  metrics with bootstrap intervals.
* **E5.** The learning curve fits at 10, 25, 50, 75 and 100% of 2019–2022. Each subsample keeps
  the year and label mix, is drawn with the first seed, and contains the smaller ones. There is
  one fit per fraction; 100% is the primary model.
* **E6.** The run without 2020 always reports both models, with the paired-bootstrap difference in
  PR-AUC. The difference is called material only if its 95% interval excludes 0. Either way, the
  primary model is unchanged, and the run is never scored on 2024 or 2025 (§10).
* **E7.** The model with the borderline tier gets its own 2023 calibrator, by ADR-0013's rule, and
  its own thresholds at the 10, 20 and 30% budgets, as the primary's (ADR-0021). It is frozen, then
  registered as `frozen` in a separate pull request, as #133 did for the primary model
  (ADR-0020).

**Every variant reports** PR-AUC, ROC-AUC and KSI recall at the 10, 20 and 30% budgets (matched
form) on 2023, from uncalibrated scores (ADR-0014). Each is compared with the primary model by a
paired bootstrap on the same 2,000 resamples as the primary's intervals (protocol §7). These are
secondary comparisons: they are reported descriptively, without significance claims (§7). E6's
rule is the one exception, because the protocol itself asks whether the run without 2020
differs materially.

**#17 comes in four pull requests:** the ablation and the run without 2020, with this ADR; the
learning curve and per-year stability; the frozen borderline model; its registration. Each runs
on the real data once, in its last commit, after its tests pass on synthetic data.

### Set in #17

Claude Code set these details while implementing the plan:

* **One shared module, one stage per pull request.** `goldenhour.evaluation.variants` reads and
  checks the primary's configuration (the refit's record against the search's), fits a variant
  through the gate with the variant's run settings, and runs the bootstrap tasks. Each pull
  request adds its own stage, so a later analysis does not rerun an earlier one's fits, as long
  as it puts its own code in its own module: `variants.py` is a dependency of every such stage,
  and a change to it reruns them all. None of the frozen stages' files changes, so no frozen
  stage reruns (as for ADR-0022).
* **The ablation's groups** are the allowlist's six groups but `reporting`: `temporal`,
  `location`, `area`, `road`, `environment` and `involvement` (spec §4's "spatial" is split into
  `location` and `area` by ADR-0007). Dropping `reporting` is S3, reported under #61. Each variant
  drops one group. The groups and the dropped year are in `ml/configs/ablation.yaml`.
* **The primary is refitted in the stage** with the shared code. Its PR-AUC must equal the refit's
  record exactly, and its five intervals must equal those of `lightgbm_validation.json` exactly:
  otherwise the stage stops. The first check shows that the shared code fits the primary model;
  the second, that the same collisions and the same resamples are used.
* **Outputs.** `reports/metrics/lightgbm_ablation.json` holds the numbers. A separate stage,
  `report_ablation`, draws `reports/figures/lightgbm_ablation.png` and writes
  `reports/tables/lightgbm_ablation.md` from that file alone, so a change to the figure refits
  nothing. The variants' models and predictions are not kept: nothing scores them again.
* **The learning curve and per-year stability** (part 2) are the `stability_lightgbm` stage
  (`goldenhour.evaluation.stability`). It refits and checks the primary model as the ablation
  does, with the ablation's functions, so `ablation.py` is one of its dependencies.
  * The fractions are in `ml/configs/stability.yaml`. Within each stratum (year and label), the
    training rows are put in one random order, drawn with the first seed, and the first share of
    them is kept, rounded to the nearest row (halves up). The order does not depend on the
    fraction, so each subsample contains the smaller ones. The kept rows stay in the training
    rows' order, so the subsample at 100% is the primary model's training set, row for row: the
    100% point is the stage's checked refit of the primary model, with no extra fit. The
    fractions must be whole percentages, since each is named by its percentage in the output.
  * Each subsample model is compared with the primary model on 2023 by a paired bootstrap, as
    the ablation's variants are.
  * The windows of E4 follow from the split in `params.yaml`. Each year's metrics get percentile
    intervals from the bootstrap on that year's collisions, with the first seed; years are not
    paired with each other, since they hold different collisions. The 2023 point is the primary
    model, with its committed intervals.
  * The window that is the search's inner split (`splits.inner_*` in `params.yaml`: 2019–2021 →
    2022) is flagged in the output, with the search's best PR-AUC on that year from
    `lightgbm_tuning.json` beside it. The stage stops, before reading any data, if that record
    is of other years than the inner split. The table and the figure mark that year's point as
    optimistic (see Consequences). Nothing else changes for it: E4 keeps the point.
  * `report_stability` draws `reports/figures/lightgbm_stability.png` and writes
    `reports/tables/lightgbm_stability.md` from `reports/metrics/lightgbm_stability.json` alone.
    The table gives each year's KSI rate beside its metrics.
* **The model with the borderline tier** (part 3, E7) is the `borderline_lightgbm` stage
  (`goldenhour.evaluation.borderline_lightgbm`). It refits and checks the primary model as the
  ablation does. It reads the training and validation years of the feature table and of the
  borderline table (ADR-0022), joined by `with_borderline`, which refuses other collisions or
  another order.
  * The model is the shared fit with the borderline tier (`include_borderline=True`): the
    primary's features and the allowlist's five borderline ones, through the gate. Its ranking
    metrics on 2023 are compared with the primary model's by the paired bootstrap, as the
    ablation's variants are.
  * Its calibrator is chosen by ADR-0013's rule with the primary model's code: Platt scaling
    against isotonic regression by pooled cross-fitted log loss, then refit on all of 2023. The
    folds are drawn with the first seed from the outcomes in the same order, so they are the
    primary model's folds. A constant model, or a calibrator that reverses the ranking, stops the
    stage. Its thresholds at the 10, 20 and 30% budgets are computed on the refit calibrator's
    risk by `lightgbm_validation`'s functions, with ADR-0021's priority levels. Its calibrated
    metrics are those of the cross-fitted predictions, as the primary's are.
  * The frozen model is `models/lightgbm_borderline_frozen.pkl`, a `FrozenVariant`
    (`goldenhour.models.frozen_variant`): the first seed's model, calibrator and thresholds (a
    `FrozenSeed`), the run settings it was fitted with, so the test run selects the same
    features, the priority levels and the library versions. It is a new class in its own module,
    so `frozen.py`, a dependency of the frozen stage, does not change. The release workflow copies
    the model, since every DVC-cached output is published or excluded with a reason (ADR-0016).
  * Part 4 registers it as `lightgbm_borderline_frozen`, with status `frozen` (ADR-0020). The
    entry's data hash is the feature table's, as for every model; the borderline table's md5 is
    in its params, with the borderline features, the calibrator and the thresholds. `frozen`
    means fixed for the test run, not chosen: `lightgbm_frozen` stays the primary model, and
    this entry's params say `role: sensitivity`.
  * `report_borderline` writes `reports/tables/lightgbm_borderline.md` from
    `reports/metrics/lightgbm_borderline.json` alone. It compares one model with one, so it has
    no figure.

### Consequences

* Good, because each variant differs from the primary model in one thing, and nothing tuned on
  2023 enters any of them, apart from the primary model's weighting (ADR-0019), which they share,
  and the borderline model's own calibrator and thresholds, fitted on 2023 as the primary's are
  (E7, protocol §4).
* Good, because no frozen stage reruns: the frozen models, their registry entries and their 2023
  results are untouched.
* Bad, because the rounds are fixed. 646 rounds may underfit or overfit a smaller or larger
  feature set or a smaller training set, so a difference measures the change at the primary's
  configuration, not what a model tuned without that group or those rows, or with the borderline
  tier, could reach.
* Bad, because the run without 2020 also trains on fewer collisions: 2020's 82,064 of the
  training years' 363,917 (`eda.json`, `lightgbm.json`). Its difference mixes the absence of 2020
  with a smaller training set; the learning curve (part 2) shows how much training size alone
  changes.
* Bad, because in per-year stability the scored year is confounded with the training size: each
  later year is scored by a model trained on more years.
* Bad, because the scored year is confounded with the base rate too. The KSI rate rose over
  these years (protocol §4). A random ranking's PR-AUC is about the KSI rate, and the best
  possible recall at a budget is the budget divided by the KSI rate (at most 1), so the table
  gives each year's KSI rate beside its metrics and says so. ROC-AUC is not mechanically affected
  by the base rate.
* Bad, because per-year stability's 2022 point is optimistic. Its window, 2019–2021 → 2022, is
  the search's inner split (protocol §4): the search fitted its trials on 2019–2021, stopped each
  early on 2022 (by LightGBM's average precision, `lightgbm.yaml`), and chose the primary's trial
  for its PR-AUC on 2022 at the rounds early stopping had picked. The 2022 model has that
  configuration, those training rows and those rounds, so its score measures
  the search's choice on the year it was made on, not a fresh estimate, and it is not comparable
  with the other years. The output flags it and reports the search's own score beside it; the
  table and the figure mark it. The 2020 and 2021 points are scored on years the search trained
  on: the configuration was not chosen on them, but they were among the data it was chosen with.
* Bad, because each learning-curve share is one subsample and one fit: its paired interval
  resamples 2023's collisions only and leaves out the variation from drawing another subsample,
  which matters most at 10%.
* Bad, because each analysis adds bootstrap time to CI's rerun. The first pull request measures
  it; if the job nears its 60-minute limit, work stops for the owner (the M3 GO's boundary 5).
* Good, because the test run gets the sensitivity model in the primary model's form: a model, a
  calibrator and thresholds, all frozen from 2023 (protocol §10).
* The ablation variant without `location` is not the spatial layer's expected-risk model, which
  #20 sets in its own ADR (protocol §9).

### Confirmation

`ml/tests/test_variants.py`, `ml/tests/test_ablation.py`, `ml/tests/test_stability.py` and
`ml/tests/test_borderline_lightgbm.py`, on synthetic data:

* the configuration is read from the search and the refit's record, and a record that differs
  from the search is refused before any data is read;
* every fit and prediction goes through the gate with the variant's run settings, with the
  primary's trial, rounds, weighting and first seed;
* the bootstrap tasks give the same intervals in parallel processes as in one, and the same as
  `goldenhour.evaluation.bootstrap`'s functions;
* the stage reads only the training and validation years; a primary refit or primary intervals
  that differ from the committed ones stop it; each variant drops exactly its group or years;
  "material" follows E6; two runs write the same bytes;
* the configuration file: an unknown group, `reporting`, a year outside the training years, or all
  of them, are refused;
* each subsample keeps each stratum's share, rounded to the nearest row, contains the smaller
  ones, keeps the rows' order and is drawn with its seed, and the subsample at 100% is every
  training row (a property-based test over random strata);
* each learning-curve point is the shared fit on its subsample, compared with the primary model
  by the paired bootstrap; each year is scored by the shared fit on all the years before it, with
  the bootstrap on its own collisions; the 2023 point and the 100% point carry the primary
  model's committed intervals;
* the window that is the inner split, and only that one, is flagged, with the search's score
  beside it; a search record of other years is refused before any read;
* the configuration file: fractions that do not increase to 1.0, that are not whole
  percentages, or that round to the same percentage, are refused, and so is a training year after
  the validation year; `dvc.yaml` gives the stage its configuration file, `ablation.py` and the
  inner split's params;
* each report is generated from its metrics file alone; the stability table's numbers (each
  year's KSI rate and PR-AUC, a difference row, the base-rate sentence, the inner split's
  paragraph) and the figure's points and intervals are the metrics file's;
* the borderline stage reads only the training and validation years of both tables; its model is
  the shared fit with the borderline tier, compared with the primary model by the paired
  bootstrap on its resamples; its calibration choice, calibrated and before-calibration metrics
  and thresholds are the primary model's rules applied to its scores, and each threshold records
  the collisions at its own cut-off; a constant model, a calibrator that reverses the ranking, a
  borderline table of other collisions, a primary that differs from the committed one, and a
  payload that is not valid JSON each stop it with no frozen model written; the frozen model,
  unpickled, scores 2023 as the stage did and a later synthetic year through the gate, with its
  own run settings, calibrator and thresholds; its table's rows, its caveats and the Platt
  sentence (for a Platt-calibrated model only) come from the metrics file; `dvc.yaml` wires the
  stages, and the release publishes the model.

Tests on the committed files check that the stage's primary is the committed refit, with the
configuration of E3, and that the committed outputs are of that primary model.

## Pros and Cons of the Options

### E3 (b), a new search per variant

* Good, because each variant would get its own best configuration.
* Bad, because it is about an hour of search per variant (ADR-0018), and it was not pre-specified.

### E3 (c), early stopping on 2023

* Bad, because it tunes on the validation year, which the protocol forbids for every model.

### E4 (b), the frozen model on its own training years

* Bad, because it measures in-sample fit, not stability.

### E5 (b) and (c)

* Bad, (b) because independent subsamples add sampling noise between the fractions.
* Bad, (c) because fewer years would confound the training size with the years, as in E4.

### E6 (b), a fixed threshold

* Bad, because any threshold would be chosen after the fact; an interval that excludes 0 needs no
  new number.

### E7 (b), the primary's calibrator and thresholds

* Bad, because the borderline model's raw scores differ from the primary's, so another model's
  calibrator would miscalibrate them.

## More Information

* Issue #17; protocol §3 (the same-configuration rule), §4 (the run without 2020, per-year
  stability), §7 (the paired bootstrap) and §10 (the test run's contents).
* ADR-0007 (the groups), ADR-0013 (calibration), ADR-0014 (the metrics), ADR-0015 (reproduction
  on CI), ADR-0018 and ADR-0019 (the search and the refit), ADR-0020 (the registry), ADR-0021 (the
  frozen primary model), ADR-0022 (the borderline features).

## History

* 2026-12-20: accepted with the owner's approval of E3 to E7 (#17).
* 2026-12-20: part 1's single run on the real data (`ablate_lightgbm` and `report_ablation`,
  945 s locally). The refitted primary reproduced the record's PR-AUC and
  `lightgbm_validation.json`'s five intervals exactly. By E6, the run without 2020 does not
  differ materially from the primary model: the interval of its PR-AUC difference includes 0
  (`reports/tables/lightgbm_ablation.md`).
* 2026-12-20: the reviewer of part 2 found that per-year stability's 2022 window is the
  search's inner split; the stage flags it, records the search's score beside it and checks
  that the search's record is of that split, and the report marks the point (part 2's fixes).
* 2026-12-20: part 2's single run on the real data (`stability_lightgbm` and
  `report_stability`, 976 s locally). The refitted primary reproduced the record's PR-AUC and
  `lightgbm_validation.json`'s five intervals exactly. The 2022 model's PR-AUC equals the
  search's best trial's to the last digit, 0.45812697886908293: it is the search's own score,
  as the flag says. The results are in `reports/tables/lightgbm_stability.md`.
* 2026-12-20: the reviewer of part 3 found nothing blocking. Its fixes: a docstring move in
  `stability_report.py` dropped, since it would have rerun the merged `report_stability`; the
  borderline table given the primary table's calibration caveats and the metrics before
  calibration; this ADR's wording on what is fitted on 2023 qualified; a trailing space in the
  table, which the pre-commit hook would have stripped after `dvc.lock` recorded it, removed.
* 2026-12-20: part 3's single run on the real data (`borderline_lightgbm` and
  `report_borderline`, 475 s locally). The refitted primary reproduced the record's PR-AUC and
  `lightgbm_validation.json`'s five intervals exactly. The model with the borderline tier was
  Platt-calibrated, and its calibrator and thresholds are frozen in
  `models/lightgbm_borderline_frozen.pkl`. The interval of its PR-AUC difference from the primary
  model excludes 0 (`reports/tables/lightgbm_borderline.md`). This is descriptive (§7).
* 2026-12-22: part 4 registers part 3's merged model, from #139's squash commit `30c7c1a`. Its
  reviewer suggested that the entry itself say it is the sensitivity model, before the merge
  fixes everything in it but its status; it does.
* 2026-12-22: a correction, from the same review. The entry above on part 3's run, STATUS and
  #139's description said that the borderline model differs materially "by E6". E6 covers only
  the run without 2020; every other comparison is descriptive, without significance claims (§7).
  The entry above and STATUS are corrected. No number changes, and the generated table never
  made the claim.
