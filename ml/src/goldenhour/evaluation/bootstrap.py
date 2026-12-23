"""Bootstrap confidence intervals (``docs/EVALUATION_PROTOCOL.md`` §7).

Collisions are resampled with replacement within one evaluation year, ``bootstrap_resamples``
times, and the interval is the percentile interval at ``confidence_level``. A metric that depends
on the year, such as the matched budget, is recomputed inside every resample, because the metric
receives the resampled arrays. Model-vs-baseline differences are **paired**: both models are
scored on the same resampled collisions.

The intervals are conditional on anything fitted on 2023 (the calibrator, the fixed thresholds),
and they ignore clustering by force and over time, so they are likely too narrow (protocol §7).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]
Metric = Callable[[Array, Array], float]
"""A metric of (outcomes, scores) for one evaluation year."""


@dataclass(frozen=True)
class Interval:
    """A point estimate on the whole year, and its bootstrap percentile interval."""

    estimate: float
    lower: float
    upper: float


def _check_settings(size: int, resamples: int, confidence: float) -> None:
    """Fail before any resampling if the settings cannot give an interval."""
    if size == 0 or resamples < 1:
        raise ValueError("the bootstrap needs at least one collision and one resample")
    if not 0.0 < confidence < 1.0:
        raise ValueError("the confidence level must be strictly between 0 and 1")


def resampled_rows(size: int, resamples: int, seed: int) -> Iterator[npt.NDArray[np.int64]]:
    """Row indices of each resample, drawn one at a time (a year has about 80,000 rows).

    One seed gives the same resamples to every caller, so an analysis that needs more than a
    metric of (outcomes, scores), such as a subgroup's, resamples the same collisions.
    """
    generator = np.random.default_rng(seed)
    for _ in range(resamples):
        yield generator.integers(0, size, size=size)


def percentile_interval(estimate: float, draws: Array, confidence: float) -> Interval:
    """``estimate`` with the percentile interval of its resampled values, ``draws``."""
    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(draws, [tail, 1.0 - tail])
    return Interval(estimate=estimate, lower=float(lower), upper=float(upper))


def bootstrap(
    metric: Metric,
    y: npt.ArrayLike,
    score: npt.ArrayLike,
    *,
    resamples: int,
    confidence: float,
    seed: int,
) -> Interval:
    """The metric on the whole year, with its percentile bootstrap interval.

    Args:
        metric: A function of (outcomes, scores).
        y: The year's outcomes.
        score: One model's scores or probabilities.
        resamples: The number of bootstrap resamples (``evaluation.bootstrap_resamples``).
        confidence: The interval's level (``evaluation.confidence_level``).
        seed: The resampling seed.
    """
    outcomes = np.asarray(y, dtype=np.float64)
    scores = np.asarray(score, dtype=np.float64)
    _check_settings(outcomes.size, resamples, confidence)
    draws = np.array(
        [
            metric(outcomes[rows], scores[rows])
            for rows in resampled_rows(outcomes.size, resamples, seed)
        ]
    )
    return percentile_interval(metric(outcomes, scores), draws, confidence)


def paired_bootstrap(
    metric: Metric,
    y: npt.ArrayLike,
    score: npt.ArrayLike,
    baseline: npt.ArrayLike,
    *,
    resamples: int,
    confidence: float,
    seed: int,
) -> Interval:
    """``metric(score) - metric(baseline)``, both scored on the same resampled collisions.

    Args:
        metric: A function of (outcomes, scores).
        y: The year's outcomes.
        score: The model's scores.
        baseline: The baseline's scores for the same collisions.
        resamples: The number of bootstrap resamples.
        confidence: The interval's level.
        seed: The resampling seed.
    """
    outcomes = np.asarray(y, dtype=np.float64)
    model = np.asarray(score, dtype=np.float64)
    reference = np.asarray(baseline, dtype=np.float64)
    if model.shape != reference.shape:
        raise ValueError("the model and the baseline must score the same collisions")
    _check_settings(outcomes.size, resamples, confidence)
    draws = np.array(
        [
            metric(outcomes[rows], model[rows]) - metric(outcomes[rows], reference[rows])
            for rows in resampled_rows(outcomes.size, resamples, seed)
        ]
    )
    estimate = metric(outcomes, model) - metric(outcomes, reference)
    return percentile_interval(estimate, draws, confidence)
