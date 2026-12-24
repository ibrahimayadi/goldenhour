"""Training, calibration and metrics against a soft label, for the sensitivity analysis S2 only.

Issue #61, ADR-0025, protocol §3. DfT's severity adjustment gives each collision a probability p of
being KSI. A collision then counts as two weighted rows: KSI with weight p, not KSI with weight
1 - p. With labels of only 0 and 1, everything here is what the primary model's code computes on
the recorded label; tests check it.

* **Training:** :class:`SoftBoosting` is LightGBM fitted on the two rows. A row of weight 0 is
  dropped, and a collision's two rows are next to each other. The gate checks the columns before
  every fit and prediction, as for every model.
* **Calibration:** :func:`choose_soft_calibrator` applies ADR-0013's rule to the two rows. For Platt
  scaling, the two rows' log-likelihood is the logistic one with p as the outcome. For isotonic
  regression, the two rows' weighted squared error is the squared error to p plus a term that does
  not depend on the fit. So both are fitted on one row per collision, with p as the outcome.
* **Metrics:** those of protocol §6 (:mod:`goldenhour.evaluation.metrics`), on the two rows. Only
  PR-AUC treats a collision's two rows as one unit in the ranking (:func:`pr_auc`).

The gate test's list of approved calls holds this module's two (ADR-0007, note of 2026-12-24):
``lightgbm.train`` in :meth:`SoftBoosting.fit`, and ``regression.fit`` in :func:`fit_soft_isotonic`.
Only :mod:`goldenhour.evaluation.adjusted_labels` may use this module; a test checks it.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

import lightgbm
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from goldenhour.evaluation import metrics, suite
from goldenhour.evaluation.bootstrap import Metric
from goldenhour.evaluation.calibration import (
    TIE_TOLERANCE,
    CalibrationChoice,
    Isotonic,
    Platt,
    is_constant,
)
from goldenhour.evaluation.metrics import (
    CalibrationCurve,
    MetricError,
    clipped,
    logistic_fit,
    logit,
)
from goldenhour.models import gate
from goldenhour.models.boosting import Boosting, BoostingError, _encode

Array = npt.NDArray[np.float64]


def soft_label(values: npt.ArrayLike) -> Array:
    """``values`` as a soft label: one probability of KSI per collision.

    Raises:
        MetricError: Unless it is a non-empty 1-D array of finite probabilities in [0, 1], with
            some weight on both outcomes.
    """
    label = np.asarray(values, dtype=np.float64)
    if label.ndim != 1 or label.size == 0:
        raise MetricError("a soft label must be a non-empty 1-D array")
    if not np.isfinite(label).all() or ((label < 0.0) | (label > 1.0)).any():
        raise MetricError("a soft label holds probabilities in [0, 1]")
    if not 0.0 < float(label.sum()) < label.size:
        raise MetricError("a soft label needs some weight on both outcomes")
    return label


def _checked(label: npt.ArrayLike, score: npt.ArrayLike) -> tuple[Array, Array]:
    outcomes = soft_label(label)
    scores = np.asarray(score, dtype=np.float64)
    if scores.shape != outcomes.shape or not np.isfinite(scores).all():
        raise MetricError("one finite score per collision is needed")
    return outcomes, scores


# Training


def two_rows(label: npt.ArrayLike) -> tuple[npt.NDArray[np.int64], Array, Array]:
    """The weighted rows a soft label becomes, without the rows of weight 0.

    Args:
        label: Each collision's probability of KSI.

    Returns:
        For each row, in the collisions' order and KSI first: the collision's position, the
        outcome (1 = KSI) and the weight.
    """
    p = soft_label(label)
    position = np.repeat(np.arange(p.size), 2)
    outcome = np.tile([1.0, 0.0], p.size)
    weight = np.column_stack([p, 1.0 - p]).ravel()
    kept = weight > 0.0
    return position[kept], outcome[kept], weight[kept]


class SoftBoosting(Boosting):
    """LightGBM fitted on a soft label's two weighted rows; it predicts as :class:`Boosting`."""

    def fit(self, features: pd.DataFrame, target: pd.Series) -> SoftBoosting:
        """Fit on ``features`` and the soft label ``target``; the gate has checked the columns.

        Args:
            features: The training frame, one row per collision.
            target: Each collision's probability of KSI.

        Returns:
            The fitted model.

        Raises:
            BoostingError: If early stopping is asked for, or a column has a type the feature
                table does not use.
            MetricError: If ``target`` is not a soft label.
        """
        if self.early_stopping is not None:
            raise BoostingError("S2 has no early stopping of its own (protocol §3)")
        columns = [str(name) for name in features.columns]
        categories = {
            str(name): sorted(str(value) for value in features[name].dropna().unique())
            for name in features.columns
            if isinstance(features[name].dtype, pd.StringDtype)
        }
        position, outcome, weight = two_rows(target)
        train = lightgbm.Dataset(
            _encode(features, columns, categories).iloc[position],
            label=outcome,
            weight=weight,
            free_raw_data=True,
        )
        booster = lightgbm.train(dict(self.params), train, num_boost_round=self.rounds)
        self.columns_, self.categories_, self.booster_ = columns, categories, booster
        self.best_iteration_ = int(booster.current_iteration())
        return self


# Calibration


def fit_soft_platt(label: npt.ArrayLike, risk: gate.Risk, epsilon: float) -> Platt:
    """Platt scaling on the two weighted rows: ``calibration.fit_platt`` with p as the outcome.

    Raises:
        LeakageError: If ``risk`` is not a :class:`~goldenhour.models.gate.Risk`.
        MetricError: If ``label`` is not a soft label, the risk is constant, or the fit fails.
    """
    outcomes, probabilities = _checked(label, gate.require_risk(risk).values)
    if is_constant(probabilities, epsilon):
        raise MetricError("a constant risk has no slope to calibrate")
    logits = logit(clipped(probabilities, epsilon))
    centre, spread = float(logits.mean()), float(np.std(logits))
    design = np.column_stack([np.ones(outcomes.size), (logits - centre) / spread])
    level, scaled = logistic_fit(design, outcomes, np.zeros(outcomes.size))
    slope = float(scaled) / spread
    return Platt(intercept=float(level) - slope * centre, slope=slope, epsilon=epsilon)


def fit_soft_isotonic(label: npt.ArrayLike, risk: gate.Risk) -> Isotonic:
    """Isotonic regression on the two weighted rows: ``calibration.fit_isotonic`` on p.

    Raises:
        LeakageError: If ``risk`` is not a :class:`~goldenhour.models.gate.Risk`.
        MetricError: If ``label`` is not a soft label.
    """
    outcomes, probabilities = _checked(label, gate.require_risk(risk).values)
    regression = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    regression.fit(probabilities, outcomes)
    return Isotonic(
        knots=np.asarray(regression.X_thresholds_, dtype=np.float64),
        values=np.asarray(regression.y_thresholds_, dtype=np.float64),
    )


def choose_soft_calibrator(
    label: npt.ArrayLike, risk: gate.Risk, folds: npt.NDArray[np.int64], *, epsilon: float
) -> CalibrationChoice:
    """ADR-0013's choice between Platt and isotonic, against a soft label, on given folds.

    Args:
        label: The validation year's soft label.
        risk: The model's uncalibrated risk for the same collisions.
        folds: Each collision's fold: the primary model's, which are drawn over collisions and
            stratified on the recorded label, so a collision's two rows stay together.
        epsilon: The clipping bound (``evaluation.calibration.probability_epsilon``).

    Returns:
        The better calibrator refit on every collision, its cross-fitted predictions and both
        methods' pooled log loss.

    Raises:
        LeakageError: If ``risk`` is not a :class:`~goldenhour.models.gate.Risk`.
        MetricError: If ``label`` is not a soft label, the risk is constant, the folds do not
            match the collisions, or a fit fails.
    """
    outcomes, probabilities = _checked(label, gate.require_risk(risk).values)
    if folds.shape != outcomes.shape:
        raise MetricError("one fold per collision is needed")
    if is_constant(probabilities, epsilon):
        raise MetricError("a constant risk has no slope to calibrate")
    platt, isotonic = np.empty(outcomes.size), np.empty(outcomes.size)
    for fold in np.unique(folds):
        held_out = folds == fold
        rows, fitted_on, scored = outcomes[~held_out], risk.rows(~held_out), risk.rows(held_out)
        platt[held_out] = gate.calibrate(fit_soft_platt(rows, fitted_on, epsilon), scored).values
        isotonic[held_out] = gate.calibrate(fit_soft_isotonic(rows, fitted_on), scored).values
    platt_loss = log_loss(outcomes, platt, epsilon)
    isotonic_loss = log_loss(outcomes, isotonic, epsilon)
    better = isotonic_loss < platt_loss * (1.0 - TIE_TOLERANCE)
    return CalibrationChoice(
        method="isotonic" if better else "platt",
        platt_log_loss=platt_loss,
        isotonic_log_loss=isotonic_loss,
        folds=folds,
        cross_fitted=isotonic if better else platt,
        calibrator=(
            fit_soft_isotonic(outcomes, risk) if better else fit_soft_platt(outcomes, risk, epsilon)
        ),
    )


# Metrics


def _groups(label: Array, score: Array) -> tuple[npt.NDArray[np.int64], Array, Array, Array]:
    """Each group of tied scores, highest first: its start, and its sums of 1, p and p²."""
    order = np.argsort(-score, kind="stable")
    ranked, p = score[order], label[order]
    starts = np.flatnonzero(np.r_[True, ranked[1:] != ranked[:-1]])
    size = np.diff(np.r_[starts, ranked.size]).astype(np.float64)
    return starts, size, np.add.reduceat(p, starts), np.add.reduceat(p * p, starts)


def pr_auc(label: npt.ArrayLike, score: npt.ArrayLike) -> float:
    """PR-AUC on the two weighted rows, a collision's two rows being one unit in the ranking.

    Without ties it is the average precision of the weighted rows. The two rows of a collision
    always have the same score, so splitting them would create ties that are not in the data. In
    a group of ``n`` tied collisions after ``r`` others, let ``h`` be the sum of p over those
    others, ``S`` the group's sum of p and ``Q`` its sum of p². Over the random orders of the
    group, position ``j`` adds in expectation ``[h S/n + Q/n + (j - 1)(S² - Q)/(n(n - 1))]/(r + j)``
    to the total, which is divided by the year's sum of p (ADR-0025). With labels of 0 and 1 this
    is ADR-0014's formula.
    """
    outcomes, scores = _checked(label, score)
    starts, size, total, squares = _groups(outcomes, scores)
    above = np.cumsum(total) - total
    pairs = np.where(
        size > 1.0, (total * total - squares) / (size * np.maximum(size - 1.0, 1.0)), 0.0
    )
    group = np.repeat(np.arange(starts.size), size.astype(np.int64))
    rank = np.arange(outcomes.size)
    inside = rank - starts[group]  # j - 1
    first = (above * total + squares) / size
    return float(np.sum((first[group] + inside * pairs[group]) / (rank + 1)) / outcomes.sum())


def roc_auc(label: npt.ArrayLike, score: npt.ArrayLike) -> float:
    """ROC-AUC on the two weighted rows: the weighted share of ordered pairs, ties as one half.

    As in any weighted ROC-AUC, a collision's own two rows are one of the tied pairs. In a year
    that is one pair per collision among about 80,000.
    """
    outcomes, scores = _checked(label, score)
    _, size, total, _ = _groups(outcomes, scores)
    negative = size - total
    below = negative.sum() - np.cumsum(negative)
    return float(np.sum(total * (below + negative / 2.0)) / (total.sum() * negative.sum()))


def recall_at(label: Array, score: Array, budget: float) -> float:
    """Recall of the expected KSI when the top ``budget`` of the year's collisions are flagged."""
    outcomes, scores = _checked(label, score)
    flagged = metrics.alert_weights(scores, metrics.budget_cutoff(scores, budget))
    return float(np.sum(flagged * outcomes) / outcomes.sum())


def precision_at(label: Array, score: Array, budget: float) -> float:
    """The mean soft label of the top ``budget`` of the year's collisions."""
    outcomes, scores = _checked(label, score)
    flagged = metrics.alert_weights(scores, metrics.budget_cutoff(scores, budget))
    return float(np.sum(flagged * outcomes) / np.sum(flagged))


def brier(label: npt.ArrayLike, probability: npt.ArrayLike) -> float:
    """Brier score on the two weighted rows: the mean of p(1 - q)² + (1 - p)q²."""
    p, q = _checked(label, probability)
    clipped(q, 0.0)
    return float(np.mean(p * (1.0 - q) ** 2 + (1.0 - p) * q**2))


def log_loss(label: npt.ArrayLike, probability: npt.ArrayLike, epsilon: float) -> float:
    """Mean weighted negative log-likelihood, after clipping to ``[epsilon, 1 - epsilon]``."""
    p, probabilities = _checked(label, probability)
    q = clipped(probabilities, epsilon)
    return float(-np.mean(p * np.log(q) + (1.0 - p) * np.log1p(-q)))


def calibration_intercept(
    label: npt.ArrayLike, probability: npt.ArrayLike, epsilon: float
) -> float:
    """Calibration in the large, fitted on the two weighted rows."""
    p, probabilities = _checked(label, probability)
    offset = logit(clipped(probabilities, epsilon))
    return float(logistic_fit(np.ones((p.size, 1)), p, offset)[0])


def calibration_slope(label: npt.ArrayLike, probability: npt.ArrayLike, epsilon: float) -> float:
    """The calibration slope, fitted on the two weighted rows: Platt scaling's own slope."""
    p, probabilities = _checked(label, probability)
    if is_constant(probabilities, epsilon):
        raise MetricError("the calibration slope is undefined for a constant prediction")
    logits = logit(clipped(probabilities, epsilon))
    spread = float(np.std(logits))
    design = np.column_stack([np.ones(p.size), (logits - logits.mean()) / spread])
    return float(logistic_fit(design, p, np.zeros(p.size))[1]) / spread


def calibration_curve(
    label: npt.ArrayLike, probability: npt.ArrayLike, bins: int
) -> CalibrationCurve:
    """The calibration curve; the observed rate of a bin is its mean soft label."""
    p, q = _checked(label, probability)
    clipped(q, 0.0)
    groups = metrics.calibration_bins(q, bins)
    count = np.bincount(groups)
    return CalibrationCurve(
        count=count,
        predicted=np.bincount(groups, weights=q) / count,
        observed=np.bincount(groups, weights=p) / count,
    )


def ece(label: npt.ArrayLike, probability: npt.ArrayLike, bins: int) -> float:
    """Expected calibration error over the same bins as :func:`calibration_curve`."""
    curve = calibration_curve(label, probability, bins)
    weights = curve.count / curve.count.sum()
    return float(np.sum(weights * np.abs(curve.predicted - curve.observed)))


def decision_curve(
    label: npt.ArrayLike, probability: npt.ArrayLike, grid: Sequence[float]
) -> Array:
    """Net benefit at each threshold: a treated collision is p of a hit, 1 - p of a false alarm."""
    p, q = _checked(label, probability)
    clipped(q, 0.0)
    return np.array(
        [
            float(np.sum((q >= t) * p) - np.sum((q >= t) * (1.0 - p)) * t / (1.0 - t)) / p.size
            for t in grid
        ]
    )


def ranking_metrics(budgets: Sequence[float]) -> dict[str, Metric]:
    """``suite.ranking_metrics`` against a soft label: the same names, in the same order."""
    named: dict[str, Metric] = {"pr_auc": pr_auc, "roc_auc": roc_auc}
    for budget in budgets:
        name = suite.budget_name(budget)
        named[f"recall_at_{name}"] = partial(recall_at, budget=budget)
        named[f"precision_at_{name}"] = partial(precision_at, budget=budget)
    return named


def probability_metrics(settings: suite.Settings) -> dict[str, Metric]:
    """``suite.probability_metrics`` against a soft label, for a model that is not constant."""
    return {
        "brier": brier,
        "log_loss": partial(log_loss, epsilon=settings.epsilon),
        "calibration_intercept": partial(calibration_intercept, epsilon=settings.epsilon),
        "calibration_slope": partial(calibration_slope, epsilon=settings.epsilon),
        "ece": partial(ece, bins=settings.calibration_bins),
    }
