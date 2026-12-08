"""The protocol's metrics for one evaluation year, each with its bootstrap interval (ADR-0014).

A model enters as :class:`Predictions`: the score that ranks collisions and, for a probabilistic
model, its calibrated probabilities. The two serve different metrics:

* **ranking metrics** (PR-AUC, ROC-AUC, KSI recall and precision at each matched alert budget) use
  the score. On the validation year it is the uncalibrated score, which nothing fitted on that
  year has touched; on the test and drift years, the frozen calibrated predictions (ADR-0014).
  Every ranking metric resolves tied scores by expected value under random tie-breaking
  (:mod:`goldenhour.evaluation.metrics`);
* **probability metrics** (Brier score, log loss, calibration intercept and slope, ECE) use the
  calibrated probabilities: on the validation year, the cross-fitted ones (protocol §5). A score
  that is not a probability (the heuristic) has none (ADR-0012). For a model whose score is
  constant once clipped, as the prior's is, the slope and ECE are undefined and are reported as
  ``None`` (ADR-0013). Constancy is read from the score, never assumed.

Every interval is a percentile bootstrap over the same resamples: every task uses the same seed,
and every model scores the same collisions, so resample *k* draws the same rows for all of them
(:mod:`goldenhour.evaluation.bootstrap`). The tasks can run in parallel processes, started by
spawning on every platform; each draws from its own generator with that seed, so the number of
processes does not change any result.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial

import numpy as np
import numpy.typing as npt

from goldenhour.evaluation import metrics
from goldenhour.evaluation.bootstrap import Interval, Metric, bootstrap, paired_bootstrap
from goldenhour.evaluation.calibration import is_constant
from goldenhour.params import Params

Array = npt.NDArray[np.float64]
Results = dict[str, Interval | None]
"""Metric name to interval; ``None`` marks a metric that is undefined for the model."""
TaskKey = tuple[str, str]
"""A model's name, or a comparison's, and a metric's name."""

UNDEFINED_FOR_CONSTANT = ("calibration_slope", "ece")
"""Probability metrics that measure how calibration varies with the prediction (ADR-0013)."""


@dataclass(frozen=True, eq=False)
class Predictions:
    """One model's predictions for the collisions of one evaluation year."""

    score: Array
    """Ranks the collisions (ADR-0014): on the validation year, the uncalibrated score.

    If ``calibrated`` is given, the score must be a probability in [0, 1]: whether the model is
    constant is read from it, as the calibrator read it.
    """
    calibrated: Array | None
    """Calibrated probabilities (on the validation year, cross-fitted); ``None`` if the score
    is not a probability, as for the heuristic."""


@dataclass(frozen=True)
class Settings:
    """The protocol's settings for one evaluation (``params.yaml``, ``evaluation``)."""

    budgets: tuple[float, ...]
    calibration_bins: int
    epsilon: float
    resamples: int
    confidence: float
    seed: int

    @classmethod
    def from_params(cls, params: Params) -> Settings:
        """The settings in ``params.yaml``; the resampling seed is the first seed."""
        evaluation = params.evaluation
        return cls(
            budgets=evaluation.alert_budgets,
            calibration_bins=evaluation.calibration_bins,
            epsilon=evaluation.calibration.probability_epsilon,
            resamples=evaluation.bootstrap_resamples,
            confidence=evaluation.confidence_level,
            seed=params.seeds[0],
        )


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
    """PR-AUC, ROC-AUC, and recall and precision at each budget, in reporting order.

    Raises:
        ValueError: If two budgets have the same name, so one would hide the other.
    """
    names = [budget_name(budget) for budget in budgets]
    if len(set(names)) != len(names):
        raise ValueError(f"budgets must differ in whole percentages: {list(budgets)}")
    named: dict[str, Metric] = {"pr_auc": metrics.pr_auc, "roc_auc": metrics.roc_auc}
    for budget, name in zip(budgets, names, strict=True):
        named[f"recall_at_{name}"] = partial(recall_at, budget=budget)
        named[f"precision_at_{name}"] = partial(precision_at, budget=budget)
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


@dataclass(frozen=True, eq=False)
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


def _run(
    tasks: Mapping[TaskKey, _Task], settings: Settings, workers: int
) -> dict[TaskKey, Interval]:
    """Each task's interval, in parallel processes if ``workers`` > 1; same result either way.

    The processes are spawned on every platform, never forked. If a task fails, the error is
    raised, and ``Executor.map`` cancels the tasks not yet started.
    """
    if workers < 1:
        raise ValueError("at least one worker is needed")
    run_one: Callable[[_Task], Interval] = partial(
        _interval, resamples=settings.resamples, confidence=settings.confidence, seed=settings.seed
    )
    if workers == 1:
        return {key: run_one(task) for key, task in tasks.items()}
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=spawn) as pool:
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
        comparisons: Paired differences in ranking metrics between two of ``models``. Each
            compares the two models' ranking scores.
        workers: The number of processes for the bootstrap; results do not depend on it.

    Returns:
        Per model, its metrics in reporting order (ranking first); and per comparison, by
        :attr:`Comparison.name`, each metric's paired difference.

    Raises:
        ValueError: If a model's predictions do not match ``y`` in length, or a comparison names
            an unknown model, a metric that is not a ranking metric, or the name of a model.
    """
    outcomes = np.asarray(y, dtype=np.float64)
    ranking = ranking_metrics(settings.budgets)
    tasks: dict[TaskKey, _Task] = {}
    layout: dict[str, list[tuple[str, TaskKey | None]]] = {}
    for name, model in models.items():
        calibrated = () if model.calibrated is None else (model.calibrated.size,)
        if {model.score.size, *calibrated} != {outcomes.size}:
            raise ValueError(f"{name}: one prediction per collision is needed")
        layout[name] = []
        for metric_name, metric in ranking.items():
            tasks[name, metric_name] = _Task(metric, outcomes, model.score)
            layout[name].append((metric_name, (name, metric_name)))
        if model.calibrated is None:
            continue
        constant = is_constant(model.score, settings.epsilon)
        for metric_name, maybe in probability_metrics(settings, constant=constant).items():
            if maybe is None:
                layout[name].append((metric_name, None))
                continue
            tasks[name, metric_name] = _Task(maybe, outcomes, model.calibrated)
            layout[name].append((metric_name, (name, metric_name)))
    for comparison in comparisons:
        if not {comparison.minuend, comparison.subtrahend} <= set(models):
            raise ValueError(f"unknown model in comparison {comparison.name!r}")
        if comparison.name in models:
            raise ValueError(f"a comparison may not share a model's name: {comparison.name!r}")
        for metric_name in comparison.metrics:
            if metric_name not in ranking:
                raise ValueError(f"comparisons use ranking metrics, not {metric_name!r}")
            tasks[comparison.name, metric_name] = _Task(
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
            metric: intervals[comparison.name, metric] for metric in comparison.metrics
        }
        for comparison in comparisons
    }
    return results, paired


def point_estimates(
    y: npt.ArrayLike, probability: npt.ArrayLike, settings: Settings
) -> dict[str, float | None]:
    """The probability metrics without intervals: the before-calibration diagnostic (ADR-0014).

    The slope and ECE are ``None`` if the probabilities are constant once clipped.
    """
    outcomes = np.asarray(y, dtype=np.float64)
    values = np.asarray(probability, dtype=np.float64)
    constant = is_constant(values, settings.epsilon)
    return {
        name: (float(metric(outcomes, values)) if metric is not None else None)
        for name, metric in probability_metrics(settings, constant=constant).items()
    }
