---
status: accepted
date: 2026-12-10
decision-makers: project owner (accepted at the M2 STOP, 2026-12-10); Claude Code (proposed in #12)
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
* It fixes how tied scores count in the budget metrics (§6), but not in PR-AUC. A coarse
  score, such as the heuristic's four values, ties most collisions.

Each must be decided before any 2023 metric is reported. The last question was raised in
review, after a first full run on 2023 whose numbers were not published (see More
Information).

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
* PR-AUC with tied scores: **the expected value under random tie-breaking**; or scikit-learn's
  average precision.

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
  * On the test and drift years, the ranking metrics use the frozen calibrated predictions.
    There is one calibrator, refit on all of 2023 and fitted on none of the rows it scores, so
    neither objection above applies.
  * The prior's ranking metrics are then the no-skill values by construction, because every
    collision is tied: ROC-AUC is 0.5, recall at a budget equals the budget, and PR-AUC is the
    expected value below, q + (1 − q)·H_N/N with q = (P − 1)/(N − 1), N collisions, P of them
    KSI, and H_N the N-th harmonic number. That is the KSI rate plus a term of order
    (ln N)/N, negligible for a year of collisions.
* **PR-AUC with tied scores is the expected average precision under random tie-breaking,**
  the rule protocol §6 sets for the budget metrics, and the one ROC-AUC (trapezoid rule)
  already follows.
  * scikit-learn's `average_precision_score` takes precision once per distinct score, at the
    end of each tied group. That is not the expected value: for a constant score it gives
    P/N, not the value above.
  * In a tied group of n collisions with m KSI, below r collisions with h KSI, the j-th
    position contributes (m/n)·(h + 1 + (j − 1)(m − 1)/(n − 1))/(r + j): the chance that it
    is a KSI, times the expected precision there if it is.
  * Without ties, the two definitions agree.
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
  * ECE is a mean of absolute gaps, so sampling noise only adds to it: it is biased upward,
    and so is its percentile interval, which can exclude 0 for a perfectly calibrated model.
    It is reported as the protocol specifies, and the results table says so.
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
  * The stage reads the training and validation years with a year filter. The parquet reader
    drops the drift year's rows as it decodes the file, so they never reach the stage. No 2024
    collision, vehicle or casualty record was ever stored (ADR-0005).
  * Each year's rows are ordered by `collision_index`, because the calibration folds depend on
    row order (ADR-0013).
* **Saved for later stages:**
  * the 2023 predictions (each model's score, and its cross-fitted calibrated prediction), for
    the figures;
  * the fitted baselines and their refit calibrators, frozen for the test run (protocol §10).

  Both are DVC outputs and are not committed to git.

### Consequences

* Good, because every 2023 number is out of sample, and no ranking depends on the folds.
* Good, because the prior's ranking metrics are exactly the no-skill values (PR-AUC by the
  formula above).
* Good, because the before-calibration diagnostic shows the base-rate drift the calibration
  corrects, without presenting it as a result.
* Bad, because if isotonic regression is chosen, the 2023 ranking metrics and the test-year
  ranking metrics are computed on slightly different scores (unmerged and merged ties). The PR
  reports which method each model gets.
* Bad, because 2,000 resamples of about a dozen metrics per model take about half an hour in one
  process on the development machine (6 cores, 12 threads). The stage runs the bootstrap tasks
  in parallel processes. Each task draws from its own generator, seeded with the first seed,
  so the results do not depend on the number of processes.

### Confirmation

`ml/tests/test_suite.py`:

* a constant model gets the no-skill ranking values, with PR-AUC by the formula above;
* a monotone change of the score changes no ranking metric, and shuffling the calibrated
  predictions changes every probability metric;
* a constant model's slope and ECE are `None`, and a score that is not a probability gets no
  probability metric;
* two models with the same ranking get identical intervals, and their paired difference is
  exactly 0: every model and metric uses the same resamples;
* a comparison is the first model's metric minus the second's, on the uncalibrated scores;
* whether a model is constant is read from its score, not declared;
* the number of processes changes no result, and a failing task fails the run.

`ml/tests/test_evaluation.py`: PR-AUC on tied scores equals the average over every ordering of
the ties (enumerated exhaustively for small random cases), and without ties it equals
scikit-learn's average precision.

`ml/tests/test_validation.py`, the validation stage's tests:

* the stage asks for the training and validation years only, with a year filter, and keeps their
  rows in `collision_index` order. It fails on a missing or an unexpected year;
* every model is fitted on the training rows only: each call to the gate's `fit` sees exactly
  them, and the frozen prior's rate is theirs, not the validation year's;
* the results table is generated from the metrics file alone, with the models in a fixed order;
* the metrics file follows this ADR: the prior's no-skill values and undefined metrics, the
  heuristic ranked only, and the solver's iterations;
* the decision curve holds the protocol's list, with the heuristic as "score ≥ 1", and each curve
  equals the metric function on the predictions this ADR names;
* the frozen baselines reproduce the saved predictions; their calibrators, speed limit and
  heuristic scores are the ones the stage used; and their file names no class from the stage's
  module: DVC runs it as `__main__`, and such a class could not be loaded elsewhere;
* a Platt calibrator whose slope is not positive is refused, inside the stage too, because it
  would reverse the test year's ranking;
* the stage refuses a NaN in the metrics file and a heuristic score outside 0 to 3;
* the results table states its caveats: the intervals' limits (protocol §7), the PR-AUC tie
  rule, the prior's zero-width intervals and ECE's upward bias;
* the calibration folds, the cross-fitted predictions and the intervals use the first seed;
* the number of processes changes no output.

Each of these mutants fails a test (the last twelve, the stage's tests):

* ranking on the calibrated predictions;
* PR-AUC with scikit-learn's tie convention;
* the comparison reversed;
* reporting a constant model's slope and ECE;
* a different seed per bootstrap task;
* loading every year and filtering afterwards;
* leaving the rows in file order;
* the decision rule "score ≥ 2";
* the calibration folds drawn with the second seed;
* a pickled class defined in the stage's module;
* a fit on 2019–2023, of every model or of the logistic regression alone;
* the prior's calibrator frozen for the logistic regression;
* a hard-coded speed limit, frozen or used to score the heuristic;
* the curves computed on the uncalibrated score, or treat-all with no one treated;
* the stage not calling the slope check;
* the heuristic's score range or NaN in the metrics file left unchecked;
* the intervals' limits left out of the results table.

## More Information

* `docs/EVALUATION_PROTOCOL.md` §5–§7. Since version 1.3, its §6 points PR-AUC's ties here.
* ADR-0012 (baselines) and ADR-0013 (calibration).
* Issues #11 and #12.
* History: the first full run on 2023, made while this ADR was in review, used
  scikit-learn's average precision for PR-AUC. The author saw its numbers; they were not
  published, and its outputs are not committed. The reviewer found that this convention does
  not follow the tie rule the protocol sets for the budget metrics, and the definition was
  changed before any 2023 metric was reported. The change raises the heuristic's PR-AUC, so it
  narrows the logistic regression's lead over it rather than widening it; the logistic
  regression's own score has almost no ties. The review also added the test-year ranking rule and
  the ECE caveat, which change no 2023 number. No other choice was changed after that run.
