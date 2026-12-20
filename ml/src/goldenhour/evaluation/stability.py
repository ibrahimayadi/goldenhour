"""The learning curve and per-year stability: the DVC ``stability_lightgbm`` stage.

Issue #17, ADR-0023. Every model is the primary LightGBM's frozen configuration (decision E3,
:mod:`goldenhour.evaluation.variants`), refit on other training rows:

* **the learning curve** (decision E5): one model per share of the training years' collisions
  (2019-2022) in ``ml/configs/stability.yaml``. Each subsample keeps each year's and each label's
  share, is drawn with the first seed, and contains the smaller ones (:func:`subsample`). Each
  model is scored on the validation year (2023) and compared with the model on all the training
  years, the primary model, by a paired bootstrap on the same resamples (protocol §7);
* **per-year stability** (decision E4): each training year after the first is scored by a model
  trained on all the years before it (2019 to 2020, 2019-2020 to 2021, 2019-2021 to 2022), with
  bootstrap intervals on that year's collisions. The validation year's point is the primary
  model, trained on all the training years.

As in the ablation (:mod:`goldenhour.evaluation.ablation`), the primary model is refitted by the
same code, and the stage stops unless its PR-AUC is the refit record's exactly and its intervals
are ``lightgbm_validation.json``'s exactly.

Scores are uncalibrated (ADR-0014). These analyses are secondary and reported descriptively
(protocol §7); none of them changes the primary model. Only the training and validation years
are read: 2024 and 2025 are scored only in the single test run (protocol §4 and §10). The
models and their scores are not kept.

Output: ``reports/metrics/lightgbm_stability.json`` (DVC metrics). The ``report_stability``
stage draws its figure and writes its table (:mod:`goldenhour.evaluation.stability_report`).

Run with ``python -m goldenhour.evaluation.stability``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Any, Self

import numpy as np
import numpy.typing as npt
import pandas as pd
import sklearn
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from goldenhour.evaluation import suite
from goldenhour.evaluation.ablation import (
    PRIMARY,
    Variant,
    check_committed,
    check_primary_fit,
    check_primary_intervals,
    fit_and_score,
)
from goldenhour.evaluation.bootstrap import Interval, Metric
from goldenhour.evaluation.lightgbm_validation import DEFAULT_METRICS_PATH as PRIMARY_METRICS_PATH
from goldenhour.evaluation.lightgbm_validation import StageError
from goldenhour.evaluation.validation import LABEL, outcomes, read_years
from goldenhour.evaluation.variants import (
    Primary,
    Task,
    fit_variant,
    intervals,
    load_primary,
    reported_metrics,
    variant_risk,
)
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.features.table import DEFAULT_FEATURES_PATH
from goldenhour.models import refit
from goldenhour.models.boosting import BoostingConfig
from goldenhour.models.boosting import load_config as load_boosting_config
from goldenhour.params import DEFAULT_PARAMS_PATH, Params, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "stability.yaml"
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_stability.json"

STRATA = ("collision_year", LABEL)
"""Decision E5: each subsample keeps each year's and each label's share of the training rows."""

Fraction = Annotated[float, Field(gt=0.0, le=1.0)]


class StabilityConfig(BaseModel):
    """``ml/configs/stability.yaml``: the learning curve's shares of the training years."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    learning_curve_fractions: tuple[Fraction, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def _increasing_to_one(self) -> Self:
        fractions = self.learning_curve_fractions
        if any(later <= earlier for earlier, later in itertools.pairwise(fractions)):
            raise ValueError("the learning curve's fractions must increase")
        if fractions[-1] != 1.0:
            raise ValueError("the last fraction must be 1.0, the primary model (decision E5)")
        if any(not math.isclose(f * 100, round(f * 100)) for f in fractions):
            raise ValueError("each fraction must be a whole percentage, as its name in the output")
        names = [percent(fraction) for fraction in fractions]
        if len(set(names)) != len(names):
            raise ValueError("two fractions round to the same percentage")
        return self


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> StabilityConfig:
    """Load and validate ``stability.yaml``.

    Args:
        path: The configuration file.

    Returns:
        The validated configuration.
    """
    with path.open(encoding="utf-8") as handle:
        return StabilityConfig.model_validate(yaml.safe_load(handle))


def percent(fraction: float) -> str:
    """A fraction's name in the output.

    Args:
        fraction: A share of the training rows, a whole percentage (the configuration's check).

    Returns:
        The percentage: ``0.1`` gives ``"10"``.
    """
    return suite.budget_name(fraction)


def subsample(train: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """The learning curve's training rows at ``fraction`` of ``train`` (decision E5).

    Within each stratum (year and label), the rows are put in one random order, drawn with
    ``seed``, and the first ``fraction`` of them are kept, rounded to the nearest row (halves up).
    The order does not depend on the fraction, so a subsample contains every smaller one, and at
    1.0 every row is kept. The kept rows stay in ``train``'s order, as in the primary model's
    fit.

    Args:
        train: The training years' rows.
        fraction: The share of each stratum to keep, in (0, 1].
        seed: The first seed.

    Returns:
        The kept rows, in ``train``'s order.
    """
    generator = np.random.default_rng(seed)
    year_column, label_column = STRATA
    years = train[year_column].to_numpy()
    labels = train[label_column].to_numpy()
    kept = [np.empty(0, dtype=np.int64)]
    for year in np.unique(years):
        for label in np.unique(labels):
            order = generator.permutation(np.flatnonzero((years == year) & (labels == label)))
            kept.append(order[: math.floor(fraction * order.size + 0.5)])
    return train.iloc[np.sort(np.concatenate(kept))].reset_index(drop=True)


@dataclass(frozen=True)
class Window:
    """Decision E4: a scored year and the earlier training years its model trains on."""

    year: int
    train_years: tuple[int, ...]
    inner_split: bool = False
    """Whether the window is the search's inner split (protocol §4): its model is then the
    search's best trial, chosen for its PR-AUC on this very year, so its point is optimistic."""


def check_search(search: Mapping[str, Any], params: Params) -> None:
    """Check that the search's record is of the inner split that flags a window.

    The flagged window comes from ``params.yaml`` and the search's score from its record, so the
    two must be of the same split.

    Args:
        search: ``lightgbm_tuning.json``.
        params: The pipeline's parameters: the inner split.

    Raises:
        StageError: If the record is of other years than the inner split.
    """
    splits = params.splits
    expected = {
        "train": sorted(splits.inner_train_years),
        "validation": sorted(splits.inner_validation_years),
    }
    years = search.get("years", {})
    recorded = {part: sorted(years.get(part, [])) for part in expected}
    if recorded != expected:
        raise StageError("lightgbm_tuning.json is not of the inner split in params.yaml: rerun it")


def windows_of(params: Params) -> list[Window]:
    """Per-year stability's windows: each training year after the first, on all earlier ones.

    Args:
        params: The pipeline's parameters: the training and validation years.

    Returns:
        One window per training year after the first, in order, the search's inner split
        flagged. The validation year's point is the primary model and has no window.

    Raises:
        ValueError: If a training year is not before the validation year.
    """
    splits = params.splits
    years = sorted(splits.train_years)
    if years[-1] >= min(splits.validation_years):
        raise ValueError("every training year must come before the validation year")
    inner = (tuple(sorted(splits.inner_train_years)), tuple(sorted(splits.inner_validation_years)))
    return [
        Window(year, tuple(years[:index]), inner_split=(tuple(years[:index]), (year,)) == inner)
        for index, year in enumerate(years)
        if index
    ]


@dataclass(frozen=True, eq=False)
class Point:
    """One model's scores on one year, and what it was trained on."""

    name: str
    score: npt.NDArray[np.float64]
    train_years: list[int]
    train_collisions: int
    train_ksi: int


def _point(name: str, rows: pd.DataFrame, score: npt.NDArray[np.float64]) -> Point:
    """A model's point.

    Args:
        name: The point's name in the output.
        rows: The model's training rows.
        score: The model's scores on the scored year.

    Returns:
        The point, with what the model was trained on.
    """
    return Point(
        name=name,
        score=score,
        train_years=sorted(int(year) for year in rows["collision_year"].unique()),
        train_collisions=len(rows),
        train_ksi=int(rows[LABEL].sum()),
    )


def learning_curve(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    allowlist: Allowlist,
    primary: Primary,
    fractions: Sequence[float],
) -> list[Point]:
    """Fit one model per fraction below 1.0 and score the validation year, through the gate.

    Args:
        train: The training years' rows.
        validation: The validation year's rows.
        allowlist: The feature allowlist the gate checks.
        primary: The configuration every model reuses; its first seed draws the subsamples.
        fractions: The learning curve's fractions; 1.0, the primary model, is not refitted.

    Returns:
        One point per fraction below 1.0, in order.
    """
    points = []
    for fraction in fractions:
        if fraction == 1.0:
            continue
        rows = subsample(train, fraction, primary.seed)
        model = fit_variant(rows, allowlist, primary)
        points.append(
            _point(percent(fraction), rows, variant_risk(model, validation, allowlist).values)
        )
        logger.info("learning curve %s%%: fitted on %d collisions", percent(fraction), len(rows))
    return points


def per_year(
    train: pd.DataFrame, allowlist: Allowlist, primary: Primary, windows: Sequence[Window]
) -> list[tuple[Window, Point, pd.DataFrame]]:
    """Fit one model per window and score its year, through the gate.

    Args:
        train: The training years' rows.
        allowlist: The feature allowlist the gate checks.
        primary: The configuration every model reuses.
        windows: Per-year stability's windows.

    Returns:
        Each window, its point and the scored year's rows, in order.
    """
    scored = []
    for window in windows:
        rows = train[train["collision_year"].isin(window.train_years)].reset_index(drop=True)
        year = train[train["collision_year"] == window.year].reset_index(drop=True)
        model = fit_variant(rows, allowlist, primary)
        point = _point(str(window.year), rows, variant_risk(model, year, allowlist).values)
        scored.append((window, point, year))
        logger.info("per-year %d: fitted on %d collisions", window.year, len(rows))
    return scored


def _estimates(
    reported: Mapping[str, Metric], y: npt.NDArray[np.float64], score: npt.NDArray[np.float64]
) -> dict[str, float]:
    """Each reported metric's point estimate.

    Args:
        reported: The reported metrics, by name.
        y: The scored year's outcomes.
        score: A model's scores for the same collisions.

    Returns:
        Each metric's value, by name.
    """
    return {name: float(metric(y, score)) for name, metric in reported.items()}


def payload_of(
    *,
    first: Point,
    y: npt.NDArray[np.float64],
    own: Mapping[str, Interval],
    curve: Sequence[Point],
    differences: Mapping[tuple[str, str], Interval],
    years: Sequence[tuple[Window, Point, npt.NDArray[np.float64]]],
    year_intervals: Mapping[tuple[str, str], Interval],
    search_pr_auc: float,
    year: int,
    primary: Primary,
    settings: suite.Settings,
    params: Params,
    fractions: Sequence[float],
) -> dict[str, Any]:
    """The stage's output: the learning curve on the validation year, then per-year stability.

    Args:
        first: The primary model's point on the validation year.
        y: The validation year's outcomes.
        own: The primary model's intervals, checked against the committed ones.
        curve: The learning curve's points below 100%.
        differences: Each point's paired difference from the primary model, by point and metric.
        years: Each window, its point and its scored year's outcomes.
        year_intervals: Each window's intervals, by point and metric.
        search_pr_auc: The search's best PR-AUC on its inner validation year
            (``lightgbm_tuning.json``), reported beside the window that is the inner split.
        year: The validation year.
        primary: The configuration every model reuses.
        settings: The protocol's settings.
        params: The pipeline's parameters.
        fractions: The learning curve's fractions.

    Returns:
        The output, ready to write as JSON.
    """
    reported = reported_metrics(settings.budgets)
    whole = {name: asdict(interval) for name, interval in own.items()}
    points: dict[str, Any] = {}
    for item in curve:
        points[item.name] = {
            "train_collisions": item.train_collisions,
            "train_ksi": item.train_ksi,
            "metrics": _estimates(reported, y, item.score),
            "minus_primary": {name: asdict(differences[item.name, name]) for name in reported},
        }
    points[percent(1.0)] = {
        "train_collisions": first.train_collisions,
        "train_ksi": first.train_ksi,
        "metrics": whole,
    }
    stability: dict[str, Any] = {}
    for window, item, outcome in years:
        entry: dict[str, Any] = {
            "train_years": item.train_years,
            "train_collisions": item.train_collisions,
            "collisions": int(outcome.size),
            "ksi": int(outcome.sum()),
            "inner_tuning_split": window.inner_split,
            "metrics": {name: asdict(year_intervals[item.name, name]) for name in reported},
        }
        if window.inner_split:
            entry["search_pr_auc"] = search_pr_auc
        stability[item.name] = entry
    stability[str(year)] = {
        "train_years": first.train_years,
        "train_collisions": first.train_collisions,
        "collisions": int(y.size),
        "ksi": int(y.sum()),
        "inner_tuning_split": False,
        "metrics": whole,
    }
    train_years = first.train_years
    return {
        "description": (
            "The primary LightGBM's frozen configuration refit on other training rows (issue #17,"
            " ADR-0023), scored uncalibrated: the learning curve on the validation year, on"
            " nested subsamples of the training years stratified by year and label (decision"
            " E5), each compared with the model on all of them by a paired bootstrap; and"
            " per-year stability, each training year after the first scored by a model trained"
            " on the years before it, the validation year by the primary model (decision E4)."
        ),
        "year": year,
        "bootstrap": {
            "resamples": settings.resamples,
            "confidence": settings.confidence,
            "seed": settings.seed,
        },
        "budgets": list(settings.budgets),
        "primary_alert_budget": params.evaluation.primary_alert_budget,
        "configuration": primary.describe(),
        "learning_curve": {
            "train_years": train_years,
            "fractions": list(fractions),
            "stratified_by": list(STRATA),
            "seed": primary.seed,
            "collisions": int(y.size),
            "ksi": int(y.sum()),
            "points": points,
        },
        "per_year": stability,
        "versions": {"lightgbm": version("lightgbm"), "scikit-learn": sklearn.__version__},
    }


def run(
    features_path: Path = DEFAULT_FEATURES_PATH,
    *,
    params: Params,
    allowlist: Allowlist,
    config: BoostingConfig,
    stability: StabilityConfig,
    record_path: Path = refit.DEFAULT_RECORD_PATH,
    tuning_path: Path = refit.DEFAULT_TUNING_PATH,
    primary_metrics_path: Path = PRIMARY_METRICS_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    workers: int = 1,
) -> dict[str, Any]:
    """Fit the primary model, the learning curve and per-year stability's models, and write.

    The records and the windows are checked before any data is read.

    Args:
        features_path: The feature table.
        params: The pipeline's parameters.
        allowlist: The feature allowlist the gate checks.
        config: LightGBM's fixed settings, which must be the search's.
        stability: The learning curve's fractions.
        record_path: The refit's record.
        tuning_path: The search's record.
        primary_metrics_path: The primary model's metrics, ``lightgbm_validation.json``.
        metrics_path: Where to write the output.
        workers: Processes for the bootstrap; the results do not depend on it.

    Returns:
        The output written to ``metrics_path``.

    Raises:
        ValueError: If there is not exactly one validation year, or a training year is not
            before it.
        StageError: If the records disagree, or the refitted primary is not the frozen one.
    """
    splits = params.splits
    if len(splits.validation_years) != 1:
        raise ValueError("the stage scores exactly one validation year")
    (year,) = splits.validation_years
    windows = windows_of(params)
    settings = suite.Settings.from_params(params)
    primary = load_primary(params, config, record_path=record_path, tuning_path=tuning_path)
    committed = json.loads(primary_metrics_path.read_text(encoding="utf-8"))
    check_committed(committed, primary, settings, year)
    search = json.loads(tuning_path.read_text(encoding="utf-8"))
    check_search(search, params)
    frame = read_years(features_path, [*splits.train_years, year])
    in_validation = (frame["collision_year"] == year).to_numpy()
    train = frame.loc[~in_validation].reset_index(drop=True)
    validation = frame.loc[in_validation].reset_index(drop=True)
    y = outcomes(validation)
    reported = reported_metrics(settings.budgets)
    fitted = fit_and_score(train, validation, allowlist, primary, Variant(PRIMARY))
    check_primary_fit(fitted, y, primary)
    own = intervals(
        y,
        {name: Task(metric, fitted.score) for name, metric in reported.items()},
        settings,
        workers=workers,
    )
    check_primary_intervals(own, committed)
    logger.info("primary: refitted, and its intervals are the committed ones")
    first = _point(PRIMARY, train, fitted.score)
    curve = learning_curve(
        train, validation, allowlist, primary, stability.learning_curve_fractions
    )
    paired = {
        (item.name, name): Task(metric, item.score, first.score)
        for item in curve
        for name, metric in reported.items()
    }
    differences = intervals(y, paired, settings, workers=workers)
    years = []
    year_intervals: dict[tuple[str, str], Interval] = {}
    for window, point, scored in per_year(train, allowlist, primary, windows):
        outcome = outcomes(scored)
        tasks = {(point.name, name): Task(metric, point.score) for name, metric in reported.items()}
        year_intervals |= intervals(outcome, tasks, settings, workers=workers)
        years.append((window, point, outcome))
    payload = payload_of(
        first=first,
        y=y,
        own=own,
        curve=curve,
        differences=differences,
        years=years,
        year_intervals=year_intervals,
        search_pr_auc=float(search["best"]["pr_auc"]),
        year=year,
        primary=primary,
        settings=settings,
        params=params,
        fractions=stability.learning_curve_fractions,
    )
    for name, entry in payload["learning_curve"]["points"].items():
        logger.info("learning curve %s%%: PR-AUC %.4f", name, _estimate(entry["metrics"]["pr_auc"]))
    for name, entry in payload["per_year"].items():
        logger.info("per-year %s: PR-AUC %.4f", name, entry["metrics"]["pr_auc"]["estimate"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    metrics_path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Wrote %s", metrics_path)
    return payload


def _estimate(value: float | Mapping[str, float]) -> float:
    """A point estimate, whether it is reported alone or with its interval."""
    return value if isinstance(value, float) else value["estimate"]


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``stability_lightgbm`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="processes for the bootstrap; the results do not depend on it",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        args.features,
        params=load_params(),
        allowlist=load_allowlist(),
        config=load_boosting_config(),
        stability=load_config(),
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
