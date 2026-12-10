---
status: accepted
date: 2026-12-10
decision-makers: project owner (accepted at the M2 STOP, 2026-12-10); Claude Code (proposed in #12)
---

# Calibration: Platt on logit(p), a "constant" method, ties to Platt, and a gate-made input

## Context and Problem Statement

The evaluation protocol (§5) fixes how every probabilistic model is calibrated on 2023:
isotonic regression and Platt scaling are compared by cross-fitted log loss over five stratified
folds shuffled with the first seed, the lower pooled loss is refit on all of 2023, the 2023
calibration is reported from the cross-fitted predictions, and probabilities are clipped to
[ε, 1 − ε] before any log or logit. It does not say:

* exactly what "Platt scaling" fits;
* what happens for a model whose predictions are all equal, such as the prior rate;
* how an exact tie in log loss is broken;
* how a constant model's 2023 calibration is reported;
* how a calibrator's input is protected from leakage, since it is not a feature frame that
  `enforce` can check by name (ADR-0007).

Each must be decided before any 2023 prediction exists.

## Decision Drivers

* Follow the protocol where it speaks; decide the rest before any model is calibrated.
* No leakage: nothing but the output of a model whose columns were checked may reach a
  calibrator, and the repository's leakage guards are extended, never weakened (CLAUDE.md
  rule 3).
* No reported method or metric may depend on floating-point noise.
* Reproducible runs.

## Considered Options

* Platt scaling: **an unpenalised logistic regression of the outcome on logit(p)**; or a
  logistic regression on the score as given, with Platt's smoothed 0/1 targets (scikit-learn's
  sigmoid calibration).
* A model whose clipped predictions are all equal: **a separate method, `"constant"`**; or
  compare the two calibrators anyway.
* Ties: **isotonic must win by more than a relative tolerance**; or a strict comparison.
* The calibrator's input: **a `Risk` that only the gate makes**; an exemption from the gate's
  scan test; or a check of shape and range only.

## Decision Outcome

* **Platt scaling** is the unpenalised logistic regression of the outcome on logit(p), with an
  intercept: the same form as protocol §6's calibration slope. It is fitted by the Newton fit of
  `goldenhour.evaluation.metrics` on the standardised logit, and its coefficients are converted
  back exactly; raw logits leave the fit badly conditioned when the predictions barely vary
  (#75's re-review). On probabilities, a fit on the score as given is a different model from
  §6's slope, and smoothed targets are a regulariser the protocol does not ask for.
* **Constant models.** If the predictions are all equal once clipped, both calibrators reduce to
  the calibration rows' KSI rate. They are not compared, the method is `"constant"`, and the
  refit gives the 2023 rate, as protocol §5 states for the prior.
* **Ties.** Isotonic regression is chosen only if its pooled log loss is lower than Platt's by
  more than one part in 10⁹ (`calibration.TIE_TOLERANCE`); otherwise Platt, which has fewer
  parameters, is kept. Protocol §5 breaks the class-weighting tie the same way, towards the
  simpler option.
  * **Why a tolerance:** when a model has two distinct scores whose KSI rates increase, both
    calibrators fit each score's rate exactly and make the same predictions. Their losses then
    differ only in the last digits, in either direction, so a strict comparison would report a
    method chosen by rounding.
  * **Why in the code, not `params.yaml`:** it separates rounding from a real difference, like
    the Newton fit's tolerance. It is not a modelling choice to tune. A real difference smaller
    than one part in 10⁹ would not change any reported metric.
* **A constant model's 2023 calibration.** Its cross-fitted predictions are each fold's
  leave-fold-out KSI rate. They differ only by sampling noise, and a slope or a curve fitted to
  them is an artefact of the folds: the slope comes out near −(K − 1) for K folds, because a fold
  with more KSI collisions than average gets a lower leave-fold-out rate. So, for a constant model,
  the calibration slope, the calibration curve and ECE are reported as undefined: all three
  measure how calibration varies with the prediction, and a constant model's prediction does not
  vary. Calibration in the large, the Brier score and the log loss are reported.
* **The calibrator's input is a `goldenhour.models.gate.Risk`.**
  * Only the gate makes one: `predict_risk` makes it after `enforce` has checked the model's
    columns, and `calibrate` makes it by applying a calibrator to another `Risk`.
  * `fit_platt`, `fit_isotonic`, `choose_calibrator` and the gate's `fit_calibrator` and
    `calibrate` refuse anything else with `LeakageError`: an array, a feature column or the label.
  * A test checks that no module but the gate constructs a `Risk`, next to the unchanged test
    that no module but the gate fits a model or asks it for predictions.
  * A `Risk` cannot be subclassed or changed once made, and `calibrate` checks that a calibrator
    returns one probability per collision. The guard stops accidental misuse, not deliberately
    written code (a calibrator whose `predict` ignores its input, say), just as the column
    check cannot stop a column renamed on purpose. Review covers that.
  * An exemption from that scan test was rejected: it would weaken a leakage guard (CLAUDE.md
    rule 3). A shape-and-range check alone, the PR's first version, was rejected in review
    because it accepts any 1-D column in [0, 1], the label included.
* **Row order.** The folds depend on the order of the rows, so the evaluation stage passes each
  year's collisions in a fixed order.
* **Exact 0 and 1.** Isotonic regression can predict exactly 0 or 1 where all of a range's
  calibration rows have one outcome. The log loss clips them to [ε, 1 − ε], as protocol §5 says;
  the model card will note it.

### Consequences

* Good, because every rule the protocol leaves open is decided in code, with a test, before any
  2023 prediction exists.
* Good, because the reported method never depends on rounding, and a constant model's undefined
  metrics are not reported as numbers.
* Good, because the gate's guarantee now covers calibrators, with no exemption.
* Bad, because `gate.predict_risk` returns a `Risk` rather than an array: callers read `.values`.

### Confirmation

`ml/tests/test_calibration.py`:

* a tie keeps Platt at every fold seed, including the seeds where rounding alone favours isotonic,
  and the tolerance's value is pinned;
* a model that is constant once clipped is `"constant"`, with a constant calibrator;
* probabilities of exactly 0 and 1 are clipped before Platt's fit and prediction;
* each fit, the choice and the gate refuse an array, a feature column and the label;
* a `Risk` is 1-D, finite, within [0, 1] and read-only; it cannot be subclassed or changed, and a
  calibrator that drops collisions is refused.

`ml/tests/test_features.py`: no module but the gate constructs a `Risk`. Each of these tests was
checked to fail when the rule it covers is removed.

## More Information

* `docs/EVALUATION_PROTOCOL.md` §5 (calibration) and §6 (calibration metrics).
* ADR-0007 (allowlist and gate), with its note on calibrators.
* Issue #12; PR #76 and its review.
