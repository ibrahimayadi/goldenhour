---
status: proposed
date: 2026-12-08
decision-makers: Claude Code (proposed in #12); for the owner's review at the M2 STOP
---

# The baselines: the protocol's rules as code, with median imputation for the logistic regression

## Context and Problem Statement

The evaluation protocol (§5) fixes the three baselines: the prior rate, a rule heuristic with
three criteria, and a logistic regression with one-hot categorical features, standardised numeric
features and an L2 penalty of C = 1, not tuned. It does not say how the logistic regression
handles a missing numeric value or a category unseen in training, how a missing speed limit
scores in the heuristic, or what happens when a solver does not converge. The feature table keeps
missing values visible (ADR-0011), so each model must decide.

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
* For a solver that does not converge: **an error**, or scikit-learn's warning.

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
  with `enforce`, so a run that drops their group fails rather than reading them.
* **Logistic regression** (`logistic_regression`): a scikit-learn pipeline, fitted through the
  gate:
  * categorical features one-hot encoded, every category kept. A category unseen in training
    gets no column, so that feature adds nothing to the collision's score;
  * numeric features: **the training median, with a missing-value indicator**, then
    standardised with the training mean and standard deviation;
  * binary flags as 0 and 1;
  * L2 penalty with C = `baselines.logistic_regression_c` (1), scikit-learn's default `lbfgs`
    solver and iteration limit.
* **Convergence:** `goldenhour.models.gate.fit` turns scikit-learn's `ConvergenceWarning` into an
  error for every model. On 2019–2022 the logistic regression converges in 63 of its 100
  iterations (checked while writing this ADR; the evaluation stage records the count).
* **Feature kinds** come from the table's column types (text: categorical, float: numeric,
  boolean: binary), and a test checks that they match the feature specs.

### Consequences

* Good, because the heuristic is the protocol's rule, written down, with a test for every code
  that does or does not count.
* Good, because a rare missing coordinate or speed limit does not drop a collision, and the
  indicator lets the model treat missingness itself as informative.
* Good, because an unconverged fit can no longer pass silently, now or for later models.
* Bad, because coordinates enter the logistic regression as linear terms: risk cannot vary
  non-linearly over space, so the location signal is mostly carried by `police_force` and
  `local_authority`. This is what the protocol specifies for a baseline; LightGBM has no such
  limit.
* Neutral: missing values are rare. In `reports/data_quality/features.json` every numeric
  feature's missing share is below 0.1% in each year, so the imputation choice has little room
  to change results.

### Confirmation

* `ml/tests/test_baselines.py`: each heuristic criterion, including the codes that must not
  count; the heuristic's allowlist check; the encoding of each kind; the median, indicator and
  standardisation; an unseen category.
* `ml/tests/test_features.py`: the gate refuses a fit that warns it did not converge, and the
  kinds read from the table equal the specs' kinds.

## Pros and Cons of the Options

### The training median, with a missing-value indicator

* Good, because the median is robust to skewed coordinates, and the indicator keeps the
  information that the value was missing.
* Bad, because it adds one column per numeric feature with missing values in training.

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
