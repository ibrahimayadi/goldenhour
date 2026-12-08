"""Calibration on the validation year (``docs/EVALUATION_PROTOCOL.md`` §5, "Calibration").

Every probabilistic model (prior, logistic regression, LightGBM) is calibrated on 2023 in the same
way:

* isotonic regression and Platt scaling are compared by **cross-fitted** log loss within 2023:
  ``cv_folds`` folds stratified on the outcome and shuffled with the first seed. Each calibrator
  is fitted on the other folds and predicts the held-out one, so the pooled log loss scores every
  collision exactly once, out of sample;
* the calibrator with the lower pooled log loss is refit on all of 2023;
* the 2023 calibration metrics are reported from the chosen calibrator's cross-fitted
  predictions, never in-sample.

Platt scaling is an unpenalised logistic regression of the outcome on logit(p), with an
intercept. Isotonic regression is the non-decreasing function of p fitted by pool-adjacent-
violators (scikit-learn), linear between its knots and flat beyond them. It is stored as its
knots, so applying it needs only NumPy.

A calibrator takes one model's risk as a :class:`goldenhour.models.gate.Risk`, which only the
gate makes, from a model whose input columns it has checked. :func:`fit_platt`,
:func:`fit_isotonic` and :func:`choose_calibrator` refuse anything else, so neither a feature
column nor the label can reach a calibrator (ADR-0007). Isotonic regression, a scikit-learn
model, is fitted inside the gate; Platt's two parameters come from the unpenalised logistic fit
of :mod:`goldenhour.evaluation.metrics`; every calibrator is applied by
:func:`goldenhour.models.gate.calibrate`.

A model whose clipped scores are all equal, such as the prior rate, has only its level to
calibrate. Both calibrators then reduce to the calibration rows' KSI rate, so they are not
compared and the method is ``"constant"``: for the prior model this gives the 2023 rate, as
protocol §5 states. Otherwise isotonic regression must lower Platt's pooled log loss by more than
:data:`TIE_TOLERANCE` to be chosen; a tie keeps Platt, which has fewer parameters (ADR-0013).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold

from goldenhour.evaluation.metrics import (
    Array,
    MetricError,
    checked,
    clipped,
    log_loss,
    logistic_fit,
    logit,
    require_both_classes,
    sigmoid,
)
from goldenhour.models import gate

Method = Literal["platt", "isotonic", "constant"]

TIE_TOLERANCE = 1e-9
"""Isotonic is chosen only if its pooled log loss is lower than Platt's by more than this share.

A smaller difference is floating-point rounding. When a model has only two distinct scores, for
example, both calibrators fit each score's KSI rate exactly and make the same predictions, and
their losses differ in the last digits only (ADR-0013).
"""


@dataclass(frozen=True)
class Constant:
    """Every collision gets the calibration rows' KSI rate."""

    rate: float

    def predict(self, p: Array) -> Array:
        """The rate, once per collision."""
        return np.full(p.size, self.rate)


@dataclass(frozen=True)
class Platt:
    """P(KSI) = sigmoid(intercept + slope * logit(p)), with p clipped to [epsilon, 1 - epsilon]."""

    intercept: float
    slope: float
    epsilon: float

    def predict(self, p: Array) -> Array:
        """The calibrated probability of each collision."""
        return sigmoid(self.intercept + self.slope * logit(clipped(p, self.epsilon)))


@dataclass(frozen=True, eq=False)
class Isotonic:
    """A non-decreasing map of p: linear between its knots and flat beyond them."""

    knots: Array
    """Increasing model probabilities."""
    values: Array
    """The calibrated probability at each knot."""

    def predict(self, p: Array) -> Array:
        """The calibrated probability of each collision."""
        return np.interp(p, self.knots, self.values)


Calibrator = Constant | Platt | Isotonic


def _inputs(y: npt.ArrayLike, risk: gate.Risk) -> tuple[Array, Array]:
    return checked(y, gate.require_risk(risk).values)


def is_constant(probabilities: Array, epsilon: float) -> bool:
    """Whether the probabilities are all equal once clipped, as before any logit or log."""
    return bool(np.ptp(clipped(probabilities, epsilon)) == 0.0)


def fit_platt(y: npt.ArrayLike, risk: gate.Risk, epsilon: float) -> Platt | Constant:
    """Platt scaling: the unpenalised logistic regression of ``y`` on logit(p).

    If the clipped probabilities are all equal the slope is undefined, and the maximum-likelihood
    prediction is the rows' KSI rate. Otherwise the fit uses the standardised logit, for a
    well-conditioned Hessian when the logits barely vary, and converts its coefficients back.

    Raises:
        LeakageError: If ``risk`` is not a :class:`~goldenhour.models.gate.Risk`.
        MetricError: If ``y`` is invalid or has one class, or the fit fails, as it does when the
            outcome is completely separated by p. Under quasi-complete separation the fit can
            instead return a very steep slope.
    """
    outcomes, probabilities = _inputs(y, risk)
    if is_constant(probabilities, epsilon):
        return Constant(rate=float(outcomes.mean()))
    require_both_classes(outcomes)
    logits = logit(clipped(probabilities, epsilon))
    centre, spread = float(logits.mean()), float(np.std(logits))
    design = np.column_stack([np.ones(outcomes.size), (logits - centre) / spread])
    level, scaled = logistic_fit(design, outcomes, np.zeros(outcomes.size))
    slope = float(scaled) / spread
    return Platt(intercept=float(level) - slope * centre, slope=slope, epsilon=epsilon)


def fit_isotonic(y: npt.ArrayLike, risk: gate.Risk) -> Isotonic | Constant:
    """Isotonic regression of ``y`` on p: non-decreasing, within [0, 1].

    Raises:
        LeakageError: If ``risk`` is not a :class:`~goldenhour.models.gate.Risk`.
        MetricError: If ``y`` is invalid.
    """
    outcomes, probabilities = _inputs(y, risk)
    if np.ptp(probabilities) == 0.0:
        return Constant(rate=float(outcomes.mean()))
    model = gate.fit_calibrator(
        IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip"),
        risk,
        outcomes,
    )
    return Isotonic(
        knots=np.asarray(model.X_thresholds_, dtype=np.float64),
        values=np.asarray(model.y_thresholds_, dtype=np.float64),
    )


def _fold_ids(y: Array, folds: int, seed: int) -> npt.NDArray[np.int64]:
    if folds < 2:
        raise MetricError("cross-fitting needs at least two folds")
    ksi = int(y.sum())
    if min(ksi, y.size - ksi) < folds:
        raise MetricError("every fold needs both KSI and non-KSI collisions")
    ids = np.empty(y.size, dtype=np.int64)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (_, held_out) in enumerate(splitter.split(np.zeros((y.size, 1)), y)):
        ids[held_out] = fold
    return ids


@dataclass(frozen=True, eq=False)
class CalibrationChoice:
    """The calibrator chosen on the validation year, with the evidence for the choice."""

    method: Method
    platt_log_loss: float
    """Pooled log loss of Platt's cross-fitted predictions."""
    isotonic_log_loss: float
    """Pooled log loss of isotonic regression's cross-fitted predictions."""
    folds: npt.NDArray[np.int64]
    """Each collision's fold."""
    cross_fitted: Array
    """The chosen method's out-of-fold predictions: report the year's calibration from these.

    For ``"constant"`` they are each fold's leave-fold-out KSI rate. They differ only by
    sampling noise, so a calibration slope or curve computed from them is an artefact of the
    folds: report both as undefined for a constant model (ADR-0013). Calibration in the large,
    the Brier score and the log loss remain meaningful.
    """
    calibrator: Calibrator
    """The chosen method, refit on every collision: apply it to other years."""


def choose_calibrator(
    y: npt.ArrayLike, risk: gate.Risk, *, folds: int, seed: int, epsilon: float
) -> CalibrationChoice:
    """Compare Platt and isotonic by cross-fitted log loss, and refit the better on every row.

    The folds depend on the order of the rows: pass them in a fixed order, so that a run can be
    reproduced.

    Args:
        y: The validation year's outcomes.
        risk: One model's uncalibrated probabilities for the same collisions.
        folds: The number of stratified folds (``evaluation.calibration.cv_folds``).
        seed: The fold shuffle's seed (the first of ``seeds``).
        epsilon: The clipping bound (``evaluation.calibration.probability_epsilon``).

    Raises:
        LeakageError: If ``risk`` is not a :class:`~goldenhour.models.gate.Risk`.
        MetricError: If ``y`` is invalid, a fold would lack a class, or a fit fails.
    """
    outcomes, probabilities = _inputs(y, risk)
    fold = _fold_ids(outcomes, folds, seed)
    platt = np.empty(outcomes.size)
    isotonic = np.empty(outcomes.size)
    for k in range(folds):
        held_out = fold == k
        rows, fitted_on, scored = outcomes[~held_out], risk.rows(~held_out), risk.rows(held_out)
        platt[held_out] = gate.calibrate(fit_platt(rows, fitted_on, epsilon), scored).values
        isotonic[held_out] = gate.calibrate(fit_isotonic(rows, fitted_on), scored).values
    platt_loss = log_loss(outcomes, platt, epsilon)
    isotonic_loss = log_loss(outcomes, isotonic, epsilon)
    method: Method
    calibrator: Calibrator
    if is_constant(probabilities, epsilon):
        method, cross_fitted = "constant", platt
        calibrator = Constant(rate=float(outcomes.mean()))
    elif isotonic_loss < platt_loss * (1.0 - TIE_TOLERANCE):
        method, cross_fitted = "isotonic", isotonic
        calibrator = fit_isotonic(outcomes, risk)
    else:
        method, cross_fitted = "platt", platt
        calibrator = fit_platt(outcomes, risk, epsilon)
    return CalibrationChoice(
        method=method,
        platt_log_loss=platt_loss,
        isotonic_log_loss=isotonic_loss,
        folds=fold,
        cross_fitted=cross_fitted,
        calibrator=calibrator,
    )
