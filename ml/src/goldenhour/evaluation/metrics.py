"""The protocol's metrics (``docs/EVALUATION_PROTOCOL.md`` §6), for one evaluation year at a time.

Every function takes the year's outcomes ``y`` (1 = KSI) and one model's scores or probabilities,
as 1-D arrays of the same length. The protocol fixes the definitions; the parameters (budgets,
bins, thresholds, epsilon) come from ``params.yaml`` through the caller.

* Tied scores are resolved by expected value under random tie-breaking, for every ranking metric
  and every model (protocol §6, ADR-0014):

  * PR-AUC is the average precision's expected value over the random orders of tied scores.
    Without ties it equals scikit-learn's ``average_precision_score``. With ties, scikit-learn
    credits a whole tied group at the precision reached at its end, which understates a coarse
    score such as the heuristic's;
  * ROC-AUC is the usual rank statistic (scikit-learn), which counts a tied pair as half
    correctly ordered: its expected value under random tie-breaking.
* Calibration uses equal-frequency bins of predicted risk, from that year's quantiles. Tied
  predictions always share a bin, so bins can be unequal and a constant prediction gives one bin.
* The calibration intercept and slope are unpenalised maximum-likelihood logistic fits (Van
  Calster et al., 2019), by Newton's method with step halving. It stops when a full step
  promises a negligible gain (half the Newton decrement), not when the step is small: near
  the optimum the gain of a small step is below the rounding error of a year-sized
  likelihood, and comparing likelihoods there would stall the line search.
* Alerts at a budget resolve ties by expected value under random tie-breaking: the tied group at
  the cut-off is flagged in proportion to the share of it needed to reach the budget, so every
  model raises exactly ``budget * n`` alerts in expectation. ``budget * n`` is computed
  exactly, from the budget as the decimal written in ``params.yaml``.
* Net benefit follows Vickers & Elkin (2006): a collision is treated when its risk is at least the
  threshold probability.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import numpy.typing as npt
from sklearn.metrics import roc_auc_score

Array = npt.NDArray[np.float64]

NEWTON_TOLERANCE = 1e-12
"""Newton's method stops when a full step promises a log-likelihood gain below this share of
|log-likelihood|. That is far above the rounding error of the likelihood's sum, and the full
step then leaves an error of order 1e-11 in the coefficients."""
NEWTON_MAX_ITERATIONS = 100
STEP_HALVINGS = 30
"""A Newton step is halved at most this many times while it lowers the likelihood."""


class MetricError(ValueError):
    """The inputs do not define the metric (for example a year without any KSI collision)."""


def checked(y: npt.ArrayLike, score: npt.ArrayLike) -> tuple[Array, Array]:
    """``y`` and ``score`` as float arrays, after checking they can enter a metric.

    Raises:
        MetricError: Unless both are non-empty 1-D arrays of one length, ``y`` is 0 or 1
            and every score is finite.
    """
    outcomes = np.asarray(y, dtype=np.float64)
    scores = np.asarray(score, dtype=np.float64)
    if outcomes.ndim != 1 or outcomes.shape != scores.shape or outcomes.size == 0:
        raise MetricError("y and score must be non-empty 1-D arrays of the same length")
    if not np.isin(outcomes, (0.0, 1.0)).all():
        raise MetricError("y must be 0 or 1")
    if not np.isfinite(scores).all():
        raise MetricError("scores must be finite")
    return outcomes, scores


def require_both_classes(y: Array) -> None:
    """Raise :class:`MetricError` unless ``y`` holds both KSI and non-KSI collisions."""
    if y.min() == y.max():
        raise MetricError("the metric needs both KSI and non-KSI collisions")


def clipped(p: Array, epsilon: float) -> Array:
    """``p`` clipped to ``[epsilon, 1 - epsilon]``, after checking it lies in [0, 1]."""
    if ((p < 0.0) | (p > 1.0)).any():
        raise MetricError("probabilities must lie in [0, 1]")
    return np.clip(p, epsilon, 1.0 - epsilon)


def logit(p: Array) -> Array:
    """The log-odds of ``p``; clip it first, so that 0 and 1 stay finite."""
    return np.log(p) - np.log1p(-p)


def sigmoid(eta: Array) -> Array:
    """The inverse of :func:`logit`, without overflow for large ``|eta|``."""
    return 0.5 * (1.0 + np.tanh(eta / 2.0))


def pr_auc(y: npt.ArrayLike, score: npt.ArrayLike) -> float:
    """PR-AUC, the protocol's primary metric: average precision, ties by expected value.

    Average precision is the mean, over KSI collisions, of the precision at each one's rank.
    Within a group of ``n`` tied scores holding ``m`` KSI collisions, after ``r`` collisions and
    ``h`` KSI collisions ranked above it, every order is equally likely. Position ``j`` of the
    group is then KSI with probability ``m / n``, and given that, the expected number of KSI
    collisions before it within the group is ``(j - 1)(m - 1)/(n - 1)``. Its expected precision
    is ``(h + 1 + (j - 1)(m - 1)/(n - 1)) / (r + j)``, exactly, because the rank ``r + j`` is
    fixed. Without ties every group has one collision, and this is the usual average precision.
    """
    outcomes, scores = checked(y, score)
    require_both_classes(outcomes)
    order = np.argsort(-scores, kind="stable")
    ranked, hits = scores[order], outcomes[order]
    starts = np.flatnonzero(np.r_[True, ranked[1:] != ranked[:-1]])
    sizes = np.diff(np.r_[starts, ranked.size])
    ksi = np.add.reduceat(hits, starts)
    ksi_above = np.cumsum(ksi) - ksi
    group = np.repeat(np.arange(starts.size), sizes)
    n, m, h, r = sizes[group], ksi[group], ksi_above[group], starts[group]
    j = np.arange(ranked.size) - r + 1
    others = np.where(n > 1, (m - 1.0) / np.maximum(n - 1, 1), 0.0)
    precision = (h + 1.0 + (j - 1) * others) / (r + j)
    return float(np.sum(m / n * precision) / outcomes.sum())


def roc_auc(y: npt.ArrayLike, score: npt.ArrayLike) -> float:
    """ROC-AUC."""
    outcomes, scores = checked(y, score)
    require_both_classes(outcomes)
    return float(roc_auc_score(outcomes, scores))


def brier(y: npt.ArrayLike, p: npt.ArrayLike) -> float:
    """Brier score: the mean squared difference between probability and outcome."""
    outcomes, probabilities = checked(y, p)
    clipped(probabilities, 0.0)
    return float(np.mean((probabilities - outcomes) ** 2))


def log_loss(y: npt.ArrayLike, p: npt.ArrayLike, epsilon: float) -> float:
    """Mean negative log-likelihood, after clipping to ``[epsilon, 1 - epsilon]``."""
    outcomes, probabilities = checked(y, p)
    q = clipped(probabilities, epsilon)
    return float(-np.mean(outcomes * np.log(q) + (1.0 - outcomes) * np.log1p(-q)))


def calibration_bins(p: npt.ArrayLike, bins: int) -> npt.NDArray[np.int64]:
    """Each prediction's equal-frequency bin, from the quantiles of ``p``; ties share a bin.

    Returns:
        Bin numbers 0, 1, ... in order of predicted risk, with no empty bin.
    """
    values = np.asarray(p, dtype=np.float64)
    edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, bins + 1)[1:-1]))
    raw = np.searchsorted(edges, values, side="right")
    _, dense = np.unique(raw, return_inverse=True)
    return dense.astype(np.int64)


@dataclass(frozen=True)
class CalibrationCurve:
    """Per bin, in order of predicted risk: collisions, mean predicted risk, observed KSI rate."""

    count: npt.NDArray[np.int64]
    predicted: Array
    observed: Array


def calibration_curve(y: npt.ArrayLike, p: npt.ArrayLike, bins: int) -> CalibrationCurve:
    """The calibration curve over equal-frequency bins of predicted risk."""
    outcomes, probabilities = checked(y, p)
    clipped(probabilities, 0.0)
    groups = calibration_bins(probabilities, bins)
    count = np.bincount(groups)
    return CalibrationCurve(
        count=count,
        predicted=np.bincount(groups, weights=probabilities) / count,
        observed=np.bincount(groups, weights=outcomes) / count,
    )


def ece(y: npt.ArrayLike, p: npt.ArrayLike, bins: int) -> float:
    """Expected calibration error: the count-weighted mean |predicted - observed| over the bins."""
    curve = calibration_curve(y, p, bins)
    weights = curve.count / curve.count.sum()
    return float(np.sum(weights * np.abs(curve.predicted - curve.observed)))


def _log_likelihood(design: Array, y: Array, offset: Array, beta: Array) -> float:
    eta = design @ beta + offset
    return float(np.sum(y * eta - np.logaddexp(0.0, eta)))


def logistic_fit(design: Array, y: Array, offset: Array) -> Array:
    """Unpenalised maximum-likelihood logistic coefficients, by Newton's method.

    Args:
        design: One row per collision, one column per coefficient.
        y: The outcomes, 0 or 1.
        offset: A fixed term added to the linear predictor (zeros for none).

    Raises:
        MetricError: If the fit does not converge (for example under complete separation).
    """
    beta = np.zeros(design.shape[1])
    current = _log_likelihood(design, y, offset, beta)
    for _ in range(NEWTON_MAX_ITERATIONS):
        mu = sigmoid(design @ beta + offset)
        gradient = design.T @ (y - mu)
        hessian = design.T @ (design * (mu * (1.0 - mu))[:, None])
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError as error:
            raise MetricError("the calibration fit is singular") from error
        if float(gradient @ step) / 2.0 < NEWTON_TOLERANCE * abs(current):
            return beta + step
        for _ in range(STEP_HALVINGS):
            likelihood = _log_likelihood(design, y, offset, beta + step)
            if likelihood >= current:
                break
            step = step / 2.0
        else:
            raise MetricError("the calibration fit stalled: no step improves the likelihood")
        beta, current = beta + step, likelihood
    raise MetricError("the calibration fit did not converge (separation?)")


def calibration_intercept(y: npt.ArrayLike, p: npt.ArrayLike, epsilon: float) -> float:
    """Calibration in the large: the intercept a in logit P(y = 1) = a + logit(p)."""
    outcomes, probabilities = checked(y, p)
    require_both_classes(outcomes)
    offset = logit(clipped(probabilities, epsilon))
    return float(logistic_fit(np.ones((outcomes.size, 1)), outcomes, offset)[0])


def calibration_slope(y: npt.ArrayLike, p: npt.ArrayLike, epsilon: float) -> float:
    """The calibration slope b in logit P(y = 1) = a + b * logit(p).

    The fit uses the standardised logit and divides its slope by the logit's standard
    deviation, which gives the same maximum-likelihood slope. Without that, predictions that
    barely vary leave the likelihood almost flat along the slope, and the fit could stop at
    an arbitrary point.
    """
    outcomes, probabilities = checked(y, p)
    require_both_classes(outcomes)
    logits = logit(clipped(probabilities, epsilon))
    if np.ptp(logits) == 0.0:
        raise MetricError("the calibration slope is undefined for a constant prediction")
    spread = float(np.std(logits))
    design = np.column_stack([np.ones(outcomes.size), (logits - logits.mean()) / spread])
    return float(logistic_fit(design, outcomes, np.zeros(outcomes.size))[1]) / spread


def _finite(score: npt.ArrayLike) -> Array:
    scores = np.asarray(score, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise MetricError("scores must be a finite 1-D array")
    return scores


@dataclass(frozen=True)
class Cutoff:
    """A budget's cut-off score, and the share of the collisions tied at it that are flagged."""

    score: float
    tied_fraction: float


def budget_cutoff(score: npt.ArrayLike, budget: float) -> Cutoff:
    """The cut-off that flags ``budget`` of the collisions, ties resolved by expected value.

    Args:
        score: One model's scores for one evaluation year.
        budget: The share of collisions to flag, strictly between 0 and 1.

    Returns:
        The score of the last collision needed to reach ``budget * n`` alerts, and the fraction
        of the collisions tied at that score that the budget leaves to flag.
    """
    if not 0.0 < budget < 1.0:
        raise MetricError("the budget must be strictly between 0 and 1")
    scores = np.sort(_finite(score))[::-1]
    if scores.size == 0:
        raise MetricError("a budget needs at least one collision")
    wanted = Fraction(repr(float(budget))) * scores.size
    cut = scores[math.ceil(wanted) - 1]
    above = int(np.sum(scores > cut))
    tied = int(np.sum(scores == cut))
    return Cutoff(score=float(cut), tied_fraction=float((wanted - above) / tied))


def alert_weights(score: npt.ArrayLike, cutoff: Cutoff) -> Array:
    """Each collision's expected alert: 1 above the cut-off, the tied fraction at it, else 0."""
    scores = _finite(score)
    weights = (scores > cutoff.score).astype(np.float64)
    weights[scores == cutoff.score] = cutoff.tied_fraction
    return weights


@dataclass(frozen=True)
class AlertResult:
    """KSI recall and precision of a set of (expected) alerts, and the realised alert rate."""

    recall: float
    precision: float
    alert_rate: float


def alerts(y: npt.ArrayLike, weights: npt.ArrayLike) -> AlertResult:
    """Recall, precision and alert rate of the expected alerts ``weights`` (each in [0, 1])."""
    outcomes, flagged = checked(y, weights)
    require_both_classes(outcomes)
    if ((flagged < 0.0) | (flagged > 1.0)).any():
        raise MetricError("alert weights must lie in [0, 1]")
    hits = float(np.sum(flagged * outcomes))
    raised = float(np.sum(flagged))
    return AlertResult(
        recall=hits / float(outcomes.sum()),
        precision=hits / raised if raised > 0.0 else float("nan"),
        alert_rate=raised / outcomes.size,
    )


def matched_budget(y: npt.ArrayLike, score: npt.ArrayLike, budget: float) -> AlertResult:
    """The primary form: flag the top ``budget`` of this year's collisions by the model's score."""
    return alerts(y, alert_weights(score, budget_cutoff(score, budget)))


def net_benefit(y: npt.ArrayLike, treat: npt.ArrayLike, threshold: float) -> float:
    """Net benefit of treating the collisions where ``treat`` is 1, at one threshold probability.

    Treat-all is ``treat`` all ones; treat-none has net benefit 0.
    """
    if not 0.0 < threshold < 1.0:
        raise MetricError("the threshold probability must be strictly between 0 and 1")
    outcomes, treated = checked(y, treat)
    if not np.isin(treated, (0.0, 1.0)).all():
        raise MetricError("treat must be 0 or 1")
    n = outcomes.size
    true_positive = float(np.sum(treated * outcomes)) / n
    false_positive = float(np.sum(treated * (1.0 - outcomes))) / n
    return true_positive - false_positive * threshold / (1.0 - threshold)


def decision_curve(y: npt.ArrayLike, p: npt.ArrayLike, grid: Sequence[float]) -> Array:
    """Net benefit, at each threshold, of treating every collision whose risk is at least it.

    Args:
        y: The year's outcomes.
        p: One model's probabilities.
        grid: The threshold probabilities (``evaluation.decision_curve.thresholds()``).
    """
    outcomes, probabilities = checked(y, p)
    clipped(probabilities, 0.0)
    return np.array(
        [net_benefit(outcomes, (probabilities >= t).astype(np.float64), t) for t in grid]
    )
