"""Variants of the frozen primary LightGBM, for the analyses of issue #17 (ADR-0023).

A variant is the primary LightGBM with one change: a feature group dropped, training years left
out, a smaller training sample, or the borderline tier added. Everything else is the primary's
frozen configuration (decision E3): the search's best trial and its rounds, the refit's weighting
choice and the first seed, with no tuning and no early stopping. This is the protocol's rule for
S2 and S4a (§3), applied to every model of #17.

* :func:`load_primary` reads that configuration from the search's and the refit's records,
  checked against each other and against LightGBM's config, before any data is read.
* :func:`fit_variant` fits one model through the gate, and :func:`variant_risk` scores one
  through the gate, both with the variant's run settings. Scores are uncalibrated (ADR-0014).
* :func:`intervals` runs bootstrap tasks on one evaluation year: a metric of one model, or the
  paired difference between two models (protocol §7), with
  :mod:`goldenhour.evaluation.bootstrap`'s functions and the protocol's settings. Every task
  resamples with the first seed, so every task on the same collisions draws the same resamples,
  the primary model's intervals among them. The tasks can run in spawned processes; each draws
  from its own generator, so the number of processes changes no result.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from goldenhour.evaluation import suite
from goldenhour.evaluation.bootstrap import Interval, Metric, bootstrap, paired_bootstrap
from goldenhour.evaluation.lightgbm_validation import Chosen, read_refit
from goldenhour.evaluation.validation import LABEL
from goldenhour.features.allowlist import Allowlist, Group
from goldenhour.features.table import select
from goldenhour.models import gate, refit
from goldenhour.models.boosting import Boosting, BoostingConfig, Setting
from goldenhour.models.gate import fit, predict_risk
from goldenhour.params import Params

Array = npt.NDArray[np.float64]


def reported_metrics(budgets: Sequence[float]) -> dict[str, Metric]:
    """What every variant reports: PR-AUC, ROC-AUC and KSI recall at each budget (ADR-0023).

    The functions are the protocol's ranking metrics (:func:`suite.ranking_metrics`), so a
    variant's numbers and the primary model's are computed alike. Recall is the matched form.
    """
    ranking = suite.ranking_metrics(budgets)
    names = ["pr_auc", "roc_auc", *(f"recall_at_{suite.budget_name(b)}" for b in budgets)]
    return {name: ranking[name] for name in names}


@dataclass(frozen=True)
class Primary:
    """The primary model's frozen configuration, which every variant reuses (decision E3)."""

    config: BoostingConfig
    chosen: Chosen
    """The refit's record: the search's best trial, the weighting choice and its PR-AUC."""
    seed: int
    """The first seed."""

    @property
    def rounds(self) -> int:
        """The best trial's number of rounds, every fit's, with no early stopping."""
        return int(self.chosen.best["rounds"])

    def settings(self) -> dict[str, Setting]:
        """LightGBM's settings, built as the refit's and the five seeds' are."""
        return refit.settings(
            self.config, self.chosen.best, seed=self.seed, weight=self.chosen.weight
        )

    def describe(self) -> dict[str, int | str]:
        """The configuration as the outputs record it."""
        return {
            "trial": int(self.chosen.best["number"]),
            "rounds": self.rounds,
            "weighting": self.chosen.weighting,
            "seed": self.seed,
        }


def load_primary(
    params: Params, config: BoostingConfig, *, record_path: Path, tuning_path: Path
) -> Primary:
    """The primary's configuration, after the checks of ``read_refit``.

    Args:
        params: The pipeline's parameters; the first seed is the primary's.
        config: LightGBM's fixed settings, which must be the search's.
        record_path: The refit's record, ``reports/metrics/lightgbm.json``.
        tuning_path: The search's record, ``reports/metrics/lightgbm_tuning.json``.

    Returns:
        The configuration every variant reuses.

    Raises:
        StageError: If the config or the first seed differs from the search's, or the refit's
            record is not of the search's best trial with the first seed.
    """
    seed = params.seeds[0]
    return Primary(config, read_refit(record_path, tuning_path, config=config, seed=seed), seed)


def fit_variant(
    train: pd.DataFrame,
    allowlist: Allowlist,
    primary: Primary,
    *,
    include_borderline: bool = False,
    drop_groups: Collection[Group] = (),
) -> Boosting:
    """Fit one variant on ``train``'s rows, through the gate, with the primary's configuration.

    Args:
        train: The variant's training rows.
        allowlist: The feature allowlist the gate checks.
        primary: The configuration to reuse.
        include_borderline: Whether the variant uses the borderline tier.
        drop_groups: The feature groups the variant leaves out.

    Returns:
        The fitted model.
    """
    features = select(
        train, allowlist, include_borderline=include_borderline, drop_groups=drop_groups
    )
    return fit(
        Boosting(primary.settings(), primary.rounds),
        features,
        train[LABEL].astype(bool),
        allowlist,
        include_borderline=include_borderline,
        drop_groups=drop_groups,
    )


def variant_risk(
    model: Boosting,
    frame: pd.DataFrame,
    allowlist: Allowlist,
    *,
    include_borderline: bool = False,
    drop_groups: Collection[Group] = (),
) -> gate.Risk:
    """One variant's uncalibrated risk for ``frame``'s collisions, through the gate.

    Args:
        model: The variant's fitted model.
        frame: The collisions to score.
        allowlist: The feature allowlist the gate checks.
        include_borderline: The variant's setting, as in its fit.
        drop_groups: The variant's dropped groups, as in its fit.

    Returns:
        The model's probability of KSI for each collision, in ``frame``'s order.
    """
    features = select(
        frame, allowlist, include_borderline=include_borderline, drop_groups=drop_groups
    )
    return predict_risk(
        model,
        features,
        allowlist,
        include_borderline=include_borderline,
        drop_groups=drop_groups,
    )


@dataclass(frozen=True, eq=False)
class Task:
    """One bootstrap: a metric of one model's scores, or of their difference from another's."""

    metric: Metric
    score: Array
    reference: Array | None = None
    """The other model's scores for the same collisions: the task is then ``score`` minus
    ``reference``, paired."""


def _interval(task: Task, *, y: Array, settings: suite.Settings) -> Interval:
    resamples, confidence, seed = settings.resamples, settings.confidence, settings.seed
    if task.reference is None:
        return bootstrap(
            task.metric, y, task.score, resamples=resamples, confidence=confidence, seed=seed
        )
    return paired_bootstrap(
        task.metric,
        y,
        task.score,
        task.reference,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )


def intervals[KeyT: Hashable](
    y: npt.ArrayLike,
    tasks: Mapping[KeyT, Task],
    settings: suite.Settings,
    *,
    workers: int = 1,
) -> dict[KeyT, Interval]:
    """Each task's estimate and percentile interval, on the same collisions and resamples.

    Args:
        y: The year's outcomes, one per collision, in the scores' order.
        tasks: The bootstrap tasks, by key.
        settings: The protocol's settings; the resampling seed is the first seed.
        workers: The number of processes; the results do not depend on it.

    Returns:
        Each task's interval, by key, in ``tasks``' order.

    Raises:
        ValueError: If a task's scores do not match ``y`` in length, or ``workers`` < 1.
    """
    outcomes = np.asarray(y, dtype=np.float64)
    for key, task in tasks.items():
        sizes = {task.score.size, *(() if task.reference is None else (task.reference.size,))}
        if sizes != {outcomes.size}:
            raise ValueError(f"{key!r}: one score per collision is needed")
    if workers < 1:
        raise ValueError("at least one worker is needed")
    run_one: Callable[[Task], Interval] = partial(_interval, y=outcomes, settings=settings)
    if workers == 1:
        return {key: run_one(task) for key, task in tasks.items()}
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=spawn) as pool:
        return dict(zip(tasks, pool.map(run_one, tasks.values()), strict=True))
