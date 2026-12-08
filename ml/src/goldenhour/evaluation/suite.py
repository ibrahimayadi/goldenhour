"""The protocol's metrics for one evaluation year, each with its bootstrap interval (ADR-0014).

A model enters as :class:`Predictions`: the score that ranks collisions, and, for a probabilistic
model, its calibrated probabilities. On the validation year these are the cross-fitted ones
(protocol §5). The two serve different metrics:

* **ranking metrics** (PR-AUC, ROC-AUC, KSI recall and precision at each matched alert budget) use
  the score. A calibrator never reorders collisions, and the score is the one set of predictions
  that nothing fitted on the year has touched;
* **probability metrics** (Brier score, log loss, calibration intercept and slope, ECE) use the
  calibrated probabilities. A model whose score is not a probability (the heuristic) has none
  (ADR-0012). For a constant model the slope and ECE are undefined and are reported as ``None``
  (ADR-0013).

Every interval is a percentile bootstrap over the same resamples: every model and metric uses
the same seed, and the year's collisions are the same, so resample *k* draws the same rows for
all of them (:mod:`goldenhour.evaluation.bootstrap`). The bootstrap tasks can run in parallel
processes; each draws from its own generator with that seed, so the number of processes does not
change any result.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial

import numpy as np
import numpy.typing as npt

from goldenhour.evaluation import metrics
from goldenhour.evaluation.bootstrap import Interval, Metric, bootstrap, paired_bootstrap

Array = npt.NDArray[np.float64]
Results = dict[str, Interval | None]
"""Metric name to interval; ``None`` marks a metric that is undefined for the model."""

UNDEFINED_FOR_CONSTANT = ("calibration_slope", "ece")
"""Probability metrics that measure how calibration varies with the prediction (ADR-0013)."""


@dataclass(frozen=True)
class Predictions:
    """One model's predictions for the collisions of one evaluation year."""

    score: Array
    """Ranks the collisions: the uncalibrated score (ADR-0014)."""
    calibrated: Array | None
    """Calibrated probabilities, cross-fitted on the validation year; ``None`` if the score is
    not a probability, as for the heuristic."""
    constant: bool = False
    """Whether the model gives every collision the same score, as the prior rate does."""


@dataclass(frozen=True)
class Settings:
    """The protocol's settings for one evaluation (``params.yaml``, ``evaluation``)."""

    budgets: tuple[float, ...]
    calibration_bins: int
    epsilon: float
    resamples: int
    confidence: float
    seed: int


def budget_name(budget: float) -> str:
    """The percentage used in metric names: ``0.2`` gives ``"20"``."""
    return f"{round(budget * 100):d}"


def recall_at(y: Array, score: Array, budget: float) -> float:
    """KSI recall when the top ``budget`` of the year's collisions are flagged (matched form)."""
    return metrics.matched_budget(y, score, budget).recall


def precision_at(y: Array, score: Array, budget: float) -> float:
    """KSI precision when the top ``budget`` of the year's collisions are flagged."""
    return metrics.matched_budget(y, score, budget).precision


def ranking_metrics(budgets: Sequence[float]) -> dict[str, Metric]:
    """PR-AUC, ROC-AUC, and recall and precision at each budget, in reporting order."""
    named: dict[str, Metric] = {"pr_auc": metrics.pr_auc, "roc_auc": metrics.roc_auc}
    for budget in budgets:
        named[f"recall_at_{budget_name(budget)}"] = partial(recall_at, budget=budget)
        named[f"precision_at_{budget_name(budget)}"] = partial(precision_at, budget=budget)
    return named


def probability_metrics(settings: Settings, *, constant: bool) -> dict[str, Metric | None]:
    """The probability and calibration metrics, in reporting order; ``None`` if undefined."""
    named: dict[str, Metric | None] = {
        "brier": metrics.brier,
        "log_loss": partial(metrics.log_loss, epsilon=settings.epsilon),
        "calibration_intercept": partial(metrics.calibration_intercept, epsilon=settings.epsilon),
        "calibration_slope": partial(metrics.calibration_slope, epsilon=settings.epsilon),
        "ece": partial(metrics.ece, bins=settings.calibration_bins),
    }
    if constant:
        for name in UNDEFINED_FOR_CONSTANT:
            named[name] = None
    return named


@dataclass(frozen=True)
class _Task:
    """One bootstrap: a metric of one model, or of one model minus another (paired)."""

    metric: Metric
    y: Array
    score: Array
    baseline: Array | None = None


def _interval(task: _Task, *, resamples: int, confidence: float, seed: int) -> Interval:
    if task.baseline is None:
        return bootstrap(
            task.metric, task.y, task.score, resamples=resamples, confidence=confidence, seed=seed
        )
    return paired_bootstrap(
        task.metric,
        task.y,
        task.score,
        task.baseline,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )


def _run(tasks: Mapping[str, _Task], settings: Settings, workers: int) -> dict[str, Interval]:
    """Each task's interval, in parallel processes if ``workers`` > 1; same result either way."""
    if workers < 1:
        raise ValueError("at least one worker is needed")
    run_one: Callable[[_Task], Interval] = partial(
        _interval, resamples=settings.resamples, confidence=settings.confidence, seed=settings.seed
    )
    if workers == 1:
        return {key: run_one(task) for key, task in tasks.items()}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return dict(zip(tasks, pool.map(run_one, tasks.values()), strict=True))


@dataclass(frozen=True)
class Comparison:
    """Paired differences, ``minuend`` minus ``subtrahend``, in some ranking metrics."""

    minuend: str
    subtrahend: str
    metrics: tuple[str, ...]

    @property
    def name(self) -> str:
        """The comparison's key in the results, such as ``logistic_regression_minus_heuristic``."""
        return f"{self.minuend}_minus_{self.subtrahend}"


def evaluate(
    y: npt.ArrayLike,
    models: Mapping[str, Predictions],
    settings: Settings,
    *,
    comparisons: Sequence[Comparison] = (),
    workers: int = 1,
) -> tuple[dict[str, Results], dict[str, dict[str, Interval]]]:
    """Every model's metrics with intervals, and the paired comparisons, on one year.

    Args:
        y: The year's outcomes, one per collision, in the models' row order.
        models: Each model's predictions, by name.
        settings: The protocol's settings.
        comparisons: Paired differences in ranking metrics between two of ``models``.
        workers: The number of processes for the bootstrap; results do not depend on it.

    Returns:
        Per model, its metrics in reporting order (ranking first); and per comparison, by
        :attr:`Comparison.name`, each metric's paired difference.

    Raises:
        ValueError: If a model's predictions do not match ``y`` in length, or a comparison names
            an unknown model or a metric that is not a ranking metric.
    """
    outcomes = np.asarray(y, dtype=np.float64)
    ranking = ranking_metrics(settings.budgets)
    tasks: dict[str, _Task] = {}
    layout: dict[str, list[tuple[str, str | None]]] = {}
    for name, model in models.items():
        calibrated = () if model.calibrated is None else (model.calibrated.size,)
        if {model.score.size, *calibrated} != {outcomes.size}:
            raise ValueError(f"{name}: one prediction per collision is needed")
        layout[name] = []
        for metric_name, metric in ranking.items():
            tasks[f"{name}/{metric_name}"] = _Task(metric, outcomes, model.score)
            layout[name].append((metric_name, f"{name}/{metric_name}"))
        if model.calibrated is None:
            continue
        for metric_name, maybe in probability_metrics(settings, constant=model.constant).items():
            if maybe is None:
                layout[name].append((metric_name, None))
                continue
            tasks[f"{name}/{metric_name}"] = _Task(maybe, outcomes, model.calibrated)
            layout[name].append((metric_name, f"{name}/{metric_name}"))
    for comparison in comparisons:
        if not {comparison.minuend, comparison.subtrahend} <= set(models):
            raise ValueError(f"unknown model in comparison {comparison.name!r}")
        for metric_name in comparison.metrics:
            if metric_name not in ranking:
                raise ValueError(f"comparisons use ranking metrics, not {metric_name!r}")
            tasks[f"{comparison.name}/{metric_name}"] = _Task(
                ranking[metric_name],
                outcomes,
                models[comparison.minuend].score,
                models[comparison.subtrahend].score,
            )
    intervals = _run(tasks, settings, workers)
    results = {
        name: {metric: (intervals[key] if key is not None else None) for metric, key in rows}
        for name, rows in layout.items()
    }
    paired = {
        comparison.name: {
            metric: intervals[f"{comparison.name}/{metric}"] for metric in comparison.metrics
        }
        for comparison in comparisons
    }
    return results, paired


def point_estimates(
    y: npt.ArrayLike, probability: npt.ArrayLike, settings: Settings, *, constant: bool
) -> dict[str, float | None]:
    """The probability metrics without intervals: the before-calibration diagnostic (ADR-0014)."""
    outcomes = np.asarray(y, dtype=np.float64)
    values = np.asarray(probability, dtype=np.float64)
    return {
        name: (float(metric(outcomes, values)) if metric is not None else None)
        for name, metric in probability_metrics(settings, constant=constant).items()
    }
