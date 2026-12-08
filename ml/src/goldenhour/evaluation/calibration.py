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
knots, so applying it needs only NumPy. Like every model, a calibrator is fitted and applied
only through :mod:`goldenhour.models.gate`, which refuses anything but one model's
probabilities.

A model whose scores are all equal, such as the prior rate, has only its level to calibrate. Both
calibrators then reduce to the calibration rows' KSI rate, so they are not compared and the
method is ``"constant"``: for the prior model this gives the 2023 rate, as protocol §5 states.
Otherwise an exact tie in log loss keeps Platt, the calibrator with fewer parameters.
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


def _probabilities(p: npt.ArrayLike) -> Array:
    values = np.asarray(p, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise MetricError("probabilities must be a finite 1-D array")
    clipped(values, 0.0)
    return values


@dataclass(frozen=True)
class Constant:
    """Every collision gets the calibration rows' KSI rate."""

    rate: float

    def predict(self, p: npt.ArrayLike) -> Array:
        """The rate, once per collision."""
        return np.full(_probabilities(p).size, self.rate)


@dataclass(frozen=True)
class Platt:
    """P(KSI) = sigmoid(intercept + slope * logit(p)), with p clipped to [epsilon, 1 - epsilon]."""

    intercept: float
    slope: float
    epsilon: float

    def predict(self, p: npt.ArrayLike) -> Array:
        """The calibrated probability of each collision."""
        q = clipped(_probabilities(p), self.epsilon)
        return sigmoid(self.intercept + self.slope * logit(q))


@dataclass(frozen=True, eq=False)
class Isotonic:
    """A non-decreasing map of p: linear between its knots and flat beyond them."""

    knots: Array
    """Increasing model probabilities."""
    values: Array
    """The calibrated probability at each knot."""

    def predict(self, p: npt.ArrayLike) -> Array:
        """The calibrated probability of each collision."""
        return np.interp(_probabilities(p), self.knots, self.values)


Calibrator = Constant | Platt | Isotonic


def _inputs(y: npt.ArrayLike, p: npt.ArrayLike) -> tuple[Array, Array]:
    outcomes, probabilities = checked(y, p)
    clipped(probabilities, 0.0)
    return outcomes, probabilities


def fit_platt(y: npt.ArrayLike, p: npt.ArrayLike, epsilon: float) -> Platt | Constant:
    """Platt scaling: the unpenalised logistic regression of ``y`` on logit(``p``).

    If the clipped logits are all equal the slope is undefined, and the maximum-likelihood
    prediction is the rows' KSI rate. Otherwise the fit uses the standardised logit, for a
    well-conditioned Hessian when the logits barely vary, and converts its coefficients back.

    Raises:
        MetricError: If the inputs are invalid, ``y`` has one class, or the fit fails.
    """
    outcomes, probabilities = _inputs(y, p)
    logits = logit(clipped(probabilities, epsilon))
    if np.ptp(logits) == 0.0:
        return Constant(rate=float(outcomes.mean()))
    require_both_classes(outcomes)
    centre, spread = float(logits.mean()), float(np.std(logits))
    design = np.column_stack([np.ones(outcomes.size), (logits - centre) / spread])
    level, scaled = logistic_fit(design, outcomes, np.zeros(outcomes.size))
    slope = float(scaled) / spread
    return Platt(intercept=float(level) - slope * centre, slope=slope, epsilon=epsilon)


def fit_isotonic(y: npt.ArrayLike, p: npt.ArrayLike) -> Isotonic | Constant:
    """Isotonic regression of ``y`` on ``p``: non-decreasing, within [0, 1].

    Raises:
        MetricError: If the inputs are invalid.
    """
    outcomes, probabilities = _inputs(y, p)
    if np.ptp(probabilities) == 0.0:
        return Constant(rate=float(outcomes.mean()))
    model = gate.fit_calibrator(
        IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip"),
        probabilities,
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
    """The chosen method's out-of-fold predictions: report the year's calibration from these."""
    calibrator: Calibrator
    """The chosen method, refit on every collision: apply it to other years."""


def choose_calibrator(
    y: npt.ArrayLike, p: npt.ArrayLike, *, folds: int, seed: int, epsilon: float
) -> CalibrationChoice:
    """Compare Platt and isotonic by cross-fitted log loss, and refit the better on every row.

    Args:
        y: The validation year's outcomes.
        p: One model's uncalibrated probabilities for the same collisions.
        folds: The number of stratified folds (``evaluation.calibration.cv_folds``).
        seed: The fold shuffle's seed (the first of ``seeds``).
        epsilon: The clipping bound (``evaluation.calibration.probability_epsilon``).

    Raises:
        MetricError: If the inputs are invalid, a fold would lack a class, or a fit fails.
    """
    outcomes, probabilities = _inputs(y, p)
    fold = _fold_ids(outcomes, folds, seed)
    platt = np.empty(outcomes.size)
    isotonic = np.empty(outcomes.size)
    for k in range(folds):
        held_out = fold == k
        rows, scores = outcomes[~held_out], probabilities[~held_out]
        platt[held_out] = gate.calibrate(fit_platt(rows, scores, epsilon), probabilities[held_out])
        isotonic[held_out] = gate.calibrate(fit_isotonic(rows, scores), probabilities[held_out])
    platt_loss = log_loss(outcomes, platt, epsilon)
    isotonic_loss = log_loss(outcomes, isotonic, epsilon)
    method: Method
    calibrator: Calibrator
    if np.ptp(probabilities) == 0.0:
        method, cross_fitted = "constant", platt
        calibrator = Constant(rate=float(outcomes.mean()))
    elif isotonic_loss < platt_loss:
        method, cross_fitted = "isotonic", isotonic
        calibrator = fit_isotonic(outcomes, probabilities)
    else:
        method, cross_fitted = "platt", platt
        calibrator = fit_platt(outcomes, probabilities, epsilon)
    return CalibrationChoice(
        method=method,
        platt_log_loss=platt_loss,
        isotonic_log_loss=isotonic_loss,
        folds=fold,
        cross_fitted=cross_fitted,
        calibrator=calibrator,
    )
