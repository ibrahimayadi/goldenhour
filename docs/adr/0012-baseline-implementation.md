---
status: accepted
date: 2026-12-10
decision-makers: project owner (accepted at the M2 STOP, 2026-12-10); Claude Code (proposed in #12)
---

# The baselines: the protocol's rules as code, with median imputation for the logistic regression

## Context and Problem Statement

The evaluation protocol (§5) fixes the three baselines: the prior rate, a rule heuristic with
three criteria, and a logistic regression with one-hot categorical features, standardised numeric
features and an L2 penalty of C = 1, not tuned. It does not say how the logistic regression
handles a missing numeric value or a category unseen in training, how a missing speed limit
scores in the heuristic, what happens when a solver does not converge, or which metrics apply to a
heuristic score that is not a probability. The feature table keeps missing values visible
(ADR-0011), so each model must decide.

## Decision Drivers

* Follow the protocol exactly where it speaks; decide the rest before any baseline is scored.
* No leakage: every fitted baseline goes through the gate (ADR-0007), and the heuristic reads
  only allowlisted features.
* A baseline must not fail on 2023 or 2025 data that is valid but was rare or absent in
  2019–2022.
* No silent numerical failure.

## Considered Options

* For a missing numeric value (`latitude`, `longitude`, `speed_limit`; `number_of_vehicles` is
  never missing):
  * **the training median, with a missing-value indicator;**
  * the training mean;
  * dropping the rows.
* For a category unseen in training: **no column (all zeros)**, or an error.
* For a solver that does not converge: **an error**, or scikit-learn's warning; and the
  iteration limit: **set now, in `params.yaml`**, or scikit-learn's default of 100.

## Decision Outcome

* **Prior rate:** scikit-learn's `DummyClassifier(strategy="prior")`, fitted through the gate on
  the training years: every collision gets their KSI rate. Calibration on 2023 then gives it the
  2023 rate (protocol §5).
* **Rule heuristic** (`goldenhour.models.baselines.heuristic_score`), one point per criterion,
  as in protocol §5:
  * a pedestrian casualty or a motorcycle involved counts once. The build's two flags use exactly
    the protocol's codes (`ml/configs/involvement.yaml`: `casualty_class` 3; `vehicle_type` 2, 3,
    4, 5, 23, 97);
  * a speed limit of at least `baselines.heuristic_min_speed_limit_mph` (60). A missing limit
    never counts. The protocol's 99 cannot occur: it is the self-reported "unknown" code, which
    the population excludes and the feature builder refuses (ADR-0008, ADR-0011);
  * `light_conditions` 6 only. Codes 5 (lights unlit), 7 (lighting unknown) and −1 do not count.

  The heuristic is not fitted, so it does not go through the gate. It checks its four inputs
  with `enforce`, so a run that drops their group fails rather than reading them. It also checks
  their types (boolean flags, a float speed limit, text lighting codes): a code stored as a
  number would never match, and the heuristic would weaken silently instead of failing.
* **The heuristic's metrics.** Its score is a rank, not a probability, and it is not
  calibrated. It is evaluated on PR-AUC and ROC-AUC, on recall and precision at the alert
  budgets, and in the decision curve as the rule "score ≥ 1" (protocol §5). Brier score, log
  loss and the calibration metrics do not apply to it. Its score takes four values, so each
  budget's cut-off falls inside a tied group, and its recall and precision there are expected
  values under random tie-breaking (protocol §6). Its score distribution is reported with them.
* **Seeds.** The three baselines are deterministic, so the protocol's mean ± sd across seeds
  (§7, for every stochastic model) does not apply to them.
* **Logistic regression** (`logistic_regression`): a scikit-learn pipeline, fitted through the
  gate:
  * categorical features one-hot encoded, every category kept. A category unseen in training
    gets no column, so that feature adds nothing to the collision's score;
  * numeric features: **the training median**, then standardised with the training mean and
    standard deviation, **plus a missing-value indicator** for each numeric feature with
    missing values in training. The indicator is 0 or 1 and is not standardised, like the
    flags;
  * binary flags as 0 and 1;
  * only the columns named in `kinds` are encoded, and the evaluation stage builds `kinds`
    with `feature_kinds` from the frame it fits on, so no column is left out;
  * L2 penalty with C = `baselines.logistic_regression_c` (1), stated explicitly (`l1_ratio`
    0: scikit-learn 1.9 deprecates `penalty`), scikit-learn's default `lbfgs` solver, and an
    iteration limit of `baselines.logistic_regression_max_iter` (1000).
* **Convergence:** `goldenhour.models.gate.fit` turns scikit-learn's `ConvergenceWarning` into an
  error for every model; other warnings stay warnings. In scratch runs on the training years,
  while writing this ADR, the fit converged within scikit-learn's default 100 iterations, but
  with little margin for nearby variants (fewer training years, or one feature group dropped).
  These were scratch runs, not committed results: the evaluation stage records the count. The
  limit is therefore set to 1000 now, before any baseline is scored, so that a failure is never
  remedied after it is seen. `lbfgs` stops at its tolerance, so a higher limit changes no fit
  that converges. The check uses Python's warning filters, which are global to the process:
  `gate.fit` must not be called from several threads at once.
* **Feature kinds** come from the table's column types (text: categorical, float: numeric,
  boolean: binary), and a test checks that they match the feature specs.

### Consequences

* Good, because the heuristic is the protocol's rule, written down, with a test for every code
  that does or does not count.
* Good, because a rare missing coordinate or speed limit does not drop a collision, and the
  indicator lets the model treat missingness itself as informative.
* Good, because a scikit-learn solver that warns it did not converge can no longer pass
  silently. Other libraries' limits, such as LightGBM's number of rounds, are not covered by
  this check.
* Bad, because coordinates enter the logistic regression as linear terms: risk cannot vary
  non-linearly over space, so the location signal is mostly carried by `police_force` and
  `local_authority`. This is what the protocol specifies for a baseline; LightGBM has no such
  limit.
* Neutral: missing values are rare. In `reports/data_quality/features.json` every numeric
  feature's missing share is below 0.03% in each training year (2019–2022), so the imputation
  choice has little room to change results.

### Confirmation

* `ml/tests/test_baselines.py`:
  * each heuristic criterion, including the codes that must not count, and its speed
    threshold read from its argument;
  * the protocol's vulnerable-road-user codes, pinned in `ml/configs/involvement.yaml`;
  * the heuristic's allowlist and type checks;
  * the logistic regression's L2 penalty, C, solver and iteration limit, with a stronger
    penalty shrinking the coefficients;
  * the encoding of each kind: the median, the 0/1 indicator and the standardisation, and an
    unseen category;
  * a real `lbfgs` fit stopped at one iteration fails at the gate.
* `ml/tests/test_features.py`: the gate refuses a fit that warns it did not converge and lets
  other warnings through, and the kinds read from the table equal the specs' kinds.

## Pros and Cons of the Options

### The training median, with a missing-value indicator

* Good, because the median is robust to skewed coordinates, and the indicator keeps the
  information that the value was missing.
* Bad, because it adds one column per numeric feature with missing values in training.
* Neutral: the indicator is not standardised. Standardised, an indicator whose share is p
  takes the value of about 1/√p where it is 1 (100 for a share of 0.01%), which changes how
  strongly the L2 penalty acts on it; as 0/1 it is penalised like the flags.

### The training mean

* Bad, because it is pulled by skew, and without an indicator missingness is invisible.

### Dropping rows with a missing value

* Bad, because every model must score every collision of the evaluation year: a dropped row
  would make the baselines' metrics incomparable with the main model's.

## More Information

* `docs/EVALUATION_PROTOCOL.md` §5: the baselines, and the heuristic as the rule "score ≥ 1" in
  the decision curve.
* ADR-0007 (allowlist and gate), ADR-0008 (population), ADR-0011 (feature table).
* Issue #12.
