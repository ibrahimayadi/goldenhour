---
status: proposed
date: 2026-12-08
decision-makers: Claude Code (proposed in #12); for the owner's review at the M2 STOP
---

# Reporting on the validation year: which predictions each metric uses, and what gets an interval

## Context and Problem Statement

The evaluation protocol fixes the metrics (§6), the bootstrap (§7) and the calibration (§5).
ADR-0012 and ADR-0013 settle how the baselines and the calibrators are built. Several reporting
questions are still open for the validation year, 2023:

* Each probabilistic model has two sets of 2023 predictions. The protocol requires the
  cross-fitted ones for the calibration metrics, but does not say which set the ranking metrics
  use.
* It does not say which quantities get a bootstrap interval, or with which seed.
* It does not say which baselines enter the decision curve, or which comparisons are shown on
  2023.

Each must be decided before any 2023 metric is computed.

## Decision Drivers

* Every 2023 number must be out of sample: nothing fitted on 2023 may score the rows it was
  fitted on.
* Follow the protocol where it speaks.
* Do not report an artefact of the folds as a result (ADR-0013).
* Make no claim on 2023 that the protocol reserves for the test year.

## Considered Options

* The ranking metrics (PR-AUC, ROC-AUC, recall and precision at the matched budgets) use one of:
  * **the uncalibrated score, from the model fitted on 2019–2022;**
  * the cross-fitted calibrated predictions;
  * the calibrator refit on all of 2023, applied to 2023.
* Intervals: **every scalar metric in the results table**; or the protocol's headline metrics
  only.
* The decision curve: **the protocol's list (the model, the heuristic, treat-all, treat-none)**;
  or every baseline.

## Decision Outcome

* **The ranking metrics use the uncalibrated score.** Nothing fitted on 2023 touches it, so it is
  out of sample.
  * The refit calibrator is fitted on 2023 itself, so scoring 2023 with it is in sample.
  * The cross-fitted predictions come from five calibrators, one per fold. Their scores are not
    on one scale across folds, so ranking them together mixes the folds' maps. For the constant
    prior, the folds alone would create a ranking: five slightly different leave-fold-out rates.
  * A calibrator does not reorder collisions. Platt scaling is strictly increasing when its slope
    is positive, so the ranking is the same. Isotonic regression is non-decreasing and can only
    merge neighbouring scores into ties. If it is chosen for a model, the PR states that model's
    2023 ranking metrics are those of the unmerged score.
  * The prior's ranking metrics are then the no-skill values by construction: PR-AUC is the KSI
    rate, ROC-AUC is 0.5, and recall at a budget equals the budget, because every collision is
    tied (protocol §6's expected value).
* **The probability and calibration metrics use the cross-fitted calibrated predictions:** the
  Brier score, the log loss, the calibration intercept, the slope, the curve and ECE (protocol
  §5). For the constant prior, the slope, the curve and ECE are undefined (ADR-0013).
* **Before calibration.** For the prior and the logistic regression, the same probability and
  calibration metrics are also reported on the uncalibrated predictions, as point estimates
  without intervals. They show how far the 2019–2022 fit is off on 2023, which is the reason for
  calibrating there (protocol §4, base-rate drift). They are a diagnostic, not a result.
* **The heuristic** gets the ranking metrics and the decision curve, not the probability metrics
  (ADR-0012). Its score distribution on 2023 is reported (protocol §5): for each score from 0 to
  3, the number of collisions, their share, and their KSI count and rate.
* **Intervals.** Every scalar metric in the results table gets a 95% percentile interval from
  2,000 resamples of the 2023 collisions (protocol §7).
  * The resampling seed is the first seed in `params.yaml`. Every model and metric uses the same
    2,000 resamples.
  * The matched budget's cut-off and the calibration bins are recomputed in each resample.
  * The calibration curve and the decision curve are shown without intervals.
* **One descriptive comparison on 2023:** the logistic regression minus the heuristic, in KSI
  recall at the primary budget (20%) and in PR-AUC, each with a paired bootstrap interval.
  * The protocol's primary comparison is LightGBM against the heuristic on 2024 (§7), so this one
    is secondary and descriptive. No significance claim is made from it.
* **The decision curve** covers the logistic regression (its cross-fitted calibrated
  predictions), the heuristic as the rule "score ≥ 1", treat-all and treat-none: protocol §6's
  list, with the logistic regression in the model's place until LightGBM exists.
  * The prior is left out. A constant model is treat-all below its rate and treat-none above it,
    so it adds nothing. Its cross-fitted predictions would also split at the five folds' rates.
* **Fixed thresholds** (protocol §6's secondary form) are not reported on 2023. There they equal
  the matched budget by definition. They are fixed from the frozen calibrated models in M3.
* **The logistic regression's solver.** Its number of iterations is reported with the iteration
  limit (ADR-0012).
* **Inputs.**
  * The baselines use the primary feature set: allowed features only, no borderline feature and
    no group dropped.
  * The stage reads the training and validation years with a year filter, so the drift year's
    rows are never loaded. The sealed year was never downloaded.
  * Each year's rows are ordered by `collision_index`, because the calibration folds depend on
    row order (ADR-0013).
* **Saved for later stages:**
  * the 2023 predictions (each model's score, and its cross-fitted calibrated prediction), for
    the figures;
  * the fitted baselines and their refit calibrators, frozen for the test run (protocol §10).

  Both are DVC outputs and are not committed to git.

### Consequences

* Good, because every 2023 number is out of sample, and no ranking depends on the folds.
* Good, because the prior's ranking metrics are exactly the no-skill values a reader expects.
* Good, because the before-calibration diagnostic shows the base-rate drift the calibration
  corrects, without presenting it as a result.
* Bad, because if isotonic regression is chosen, the 2023 ranking metrics and the test-year
  ranking metrics are computed on slightly different scores (unmerged and merged ties). The PR
  reports which method each model gets.
* Bad, because 2,000 resamples of about a dozen metrics per model take about half an hour in one
  process. The stage runs the bootstrap tasks in parallel processes. Each task draws from its own
  generator, seeded with the first seed, so the results do not depend on the number of processes.

### Confirmation

`ml/tests/test_suite.py`:

* a constant model gets the no-skill ranking values;
* a monotone change of the score changes no ranking metric, and shuffling the calibrated
  predictions changes every probability metric;
* a constant model's slope and ECE are `None`, and a score that is not a probability gets no
  probability metric;
* two models with the same ranking get identical intervals, and their paired difference is
  exactly 0: every model and metric uses the same resamples;
* the number of processes changes no result.

`ml/tests/test_validation.py`, which comes with the validation stage (issue #12's next PR):

* the stage asks for the training and validation years only, with a year filter, and keeps their
  rows in `collision_index` order. It fails on a missing or an unexpected year;
* the results table is generated from the metrics file alone, with the models in a fixed order;
* the metrics file follows this ADR: the prior's no-skill values and undefined metrics, the
  heuristic ranked only, and the solver's iterations;
* the decision curve holds the protocol's list, with the heuristic as "score ≥ 1";
* the frozen baselines reproduce the saved predictions;
* the calibration folds, the cross-fitted predictions and the intervals use the first seed;
* the number of processes changes no output.

Each of these mutants fails a test (the last four, the stage's tests):

* ranking on the calibrated predictions;
* reporting a constant model's slope and ECE;
* a different seed per bootstrap task;
* loading every year and filtering afterwards;
* leaving the rows in file order;
* the decision rule "score ≥ 2";
* the calibration folds drawn with the second seed.

## More Information

* `docs/EVALUATION_PROTOCOL.md` §5–§7.
* ADR-0012 (baselines) and ADR-0013 (calibration).
* Issues #11 and #12.
