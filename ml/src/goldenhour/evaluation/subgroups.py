"""The primary LightGBM's subgroups on the validation year: the ``subgroups_lightgbm`` stage.

Issue #18, protocol §8, ADR-0024 (decisions K1 and K3). The frozen primary model's saved
predictions are read; no model is loaded, fitted or changed. The results describe the model and
change no development decision.

* **Groups** (``ml/configs/subgroups.yaml``): country, severity reporting, area and light, whose
  groups do not overlap, and the road users involved, which do. A group is reported only with the
  protocol's minimum numbers of collisions and KSI collisions; a smaller one is listed with its
  size.
* **Metrics:** PR-AUC, ROC-AUC and the alert rate use the uncalibrated score, and the calibration
  intercept, slope and ECE the cross-fitted probabilities (ADR-0014).
* **What the whole year sets:** the alert rate uses the year's cut-off at the primary budget, with
  its tied fraction, and ECE the year's bins of predicted risk. Neither is the group's own.
* **Estimates** come from fairlearn's ``MetricFrame``, which splits the year into groups.
* **Intervals** are the project's percentile bootstrap over the same resamples of the whole year
  as the primary model's intervals (:func:`goldenhour.evaluation.bootstrap.resampled_rows`). The
  cut-off and the bins are recomputed in each resample.

The year's own estimates are recomputed and must agree with ``validate_lightgbm``'s, or the stage
stops. Those published estimates and their intervals are the ones written.

Output: ``reports/metrics/lightgbm_subgroups.json``.

Run with ``python -m goldenhour.evaluation.subgroups``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import multiprocessing
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml
from fairlearn.metrics import MetricFrame
from pydantic import BaseModel, ConfigDict, Field, model_validator

from goldenhour.evaluation import metrics, suite
from goldenhour.evaluation.bootstrap import Interval, percentile_interval, resampled_rows
from goldenhour.evaluation.lightgbm_validation import DEFAULT_METRICS_PATH as PRIMARY_METRICS_PATH
from goldenhour.evaluation.lightgbm_validation import (
    DEFAULT_PREDICTIONS_PATH as PRIMARY_PREDICTIONS_PATH,
)
from goldenhour.evaluation.lightgbm_validation import StageError
from goldenhour.evaluation.validation import LABEL, outcomes, read_years
from goldenhour.features.table import DEFAULT_FEATURES_PATH, KEYS
from goldenhour.params import DEFAULT_PARAMS_PATH, Params, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "subgroups.yaml"
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_subgroups.json"

OTHER = "other"
"""A dimension's collisions whose code no group lists."""
OTHER_LABEL = "Other or unknown"
ROAD_USERS = "road_users"
"""The dimension whose groups overlap."""
NONE = "none"
"""The collisions that involve none of the listed road users."""
ALERT_RATE = "alert_rate"
AGREEMENT = 1e-9
"""How far a recomputed estimate may be from the published one, relative and absolute: ADR-0015's
tolerance. The last bits of a calibration fit depend on the linear algebra's number of threads."""

Array = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]


class Group(BaseModel):
    """A group of a dimension: the codes it holds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(min_length=1)
    codes: tuple[str, ...] = Field(min_length=1)


class Dimension(BaseModel):
    """A column of the feature table, split into groups that do not overlap."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(min_length=1)
    column: str = Field(min_length=1)
    groups: dict[str, Group] = Field(min_length=1)

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        codes = [code for group in self.groups.values() for code in group.codes]
        if len(set(codes)) != len(codes):
            raise ValueError(f"{self.column}: a code is listed twice")
        if OTHER in self.groups:
            raise ValueError(f"{OTHER!r} is the name of the codes that no group lists")
        return self


class Flag(BaseModel):
    """A true-or-false column of the feature table."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(min_length=1)
    column: str = Field(min_length=1)


class RoadUsers(BaseModel):
    """The road users involved: one group per flag, and the collisions with none of them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(min_length=1)
    flags: dict[str, Flag] = Field(min_length=1)
    none_label: str = Field(min_length=1)

    @model_validator(mode="after")
    def _names(self) -> Self:
        if NONE in self.flags:
            raise ValueError(f"{NONE!r} is the name of the collisions with none of the flags")
        return self


class SubgroupConfig(BaseModel):
    """``ml/configs/subgroups.yaml``: the groups of protocol §8 that exist in 2023."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dimensions: dict[str, Dimension] = Field(min_length=1)
    road_users: RoadUsers

    @model_validator(mode="after")
    def _names(self) -> Self:
        if ROAD_USERS in self.dimensions:
            raise ValueError(f"{ROAD_USERS!r} is the name of the overlapping groups")
        return self


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> SubgroupConfig:
    """Load and validate ``subgroups.yaml``."""
    with path.open(encoding="utf-8") as handle:
        return SubgroupConfig.model_validate(yaml.safe_load(handle))


@dataclass(frozen=True, eq=False)
class Split:
    """Groups that do not overlap, so that one ``MetricFrame`` can hold them.

    A dimension with overlapping groups has one split for each of them.
    """

    dimension: str
    labels: Mapping[str, str]
    """Each group's name and label, in reporting order."""
    members: npt.NDArray[np.str_]
    """Each collision's group, by name; empty if it is in no group of this split."""

    def mask(self, group: str) -> Mask:
        """Which collisions are in ``group``."""
        return np.asarray(self.members == group, dtype=np.bool_)


def splits_of(frame: pd.DataFrame, config: SubgroupConfig) -> list[Split]:
    """Every group of the configuration, for the collisions of ``frame``, in reporting order.

    Raises:
        StageError: If a road-user flag is not true or false for every collision.
    """
    splits = []
    for name, dimension in config.dimensions.items():
        group_of = {code: key for key, group in dimension.groups.items() for code in group.codes}
        codes = frame[dimension.column].astype("string")
        members = np.array([group_of.get(code, OTHER) for code in codes], dtype=np.str_)
        labels = {key: group.label for key, group in dimension.groups.items()}
        if (members == OTHER).any():
            labels[OTHER] = OTHER_LABEL
        splits.append(Split(name, labels, members))
    involved = np.zeros(len(frame), dtype=np.bool_)
    for key, flag in config.road_users.flags.items():
        if frame[flag.column].dtype != np.bool_:
            raise StageError(f"{flag.column} must be true or false for every collision")
        values = frame[flag.column].to_numpy(dtype=np.bool_)
        involved |= values
        splits.append(Split(ROAD_USERS, {key: flag.label}, np.where(values, key, "")))
    nobody = np.where(involved, "", NONE)
    splits.append(Split(ROAD_USERS, {NONE: config.road_users.none_label}, nobody))
    return splits


@dataclass(frozen=True, eq=False)
class Year:
    """One year's collisions, or one resample's, with what depends on all of them."""

    y: Array
    score: Array
    """The uncalibrated score, which ranks the collisions."""
    probability: Array
    """The cross-fitted calibrated probability."""
    alert: Array
    """The expected alert at the year's cut-off: 1 above it, the tied fraction at it, else 0."""
    bin: npt.NDArray[np.int64]
    """The year's equal-frequency bin of ``probability``."""

    @classmethod
    def of(cls, y: Array, score: Array, probability: Array, *, budget: float, bins: int) -> Year:
        """The year, with its cut-off at ``budget`` and its ``bins`` of predicted risk."""
        return cls(
            y=y,
            score=score,
            probability=probability,
            alert=metrics.alert_weights(score, metrics.budget_cutoff(score, budget)),
            bin=metrics.calibration_bins(probability, bins),
        )

    def resampled(self, rows: npt.NDArray[np.int64], *, budget: float, bins: int) -> Year:
        """The resample ``rows``, with its own cut-off and bins."""
        return Year.of(
            self.y[rows], self.score[rows], self.probability[rows], budget=budget, bins=bins
        )


def alert_rate(y: Array, score: Array, *, alert: Array) -> float:
    """The group's share of collisions flagged at the year's cut-off (``y``, ``score`` unused)."""
    del y, score
    return float(np.mean(alert))


def ece_in_year_bins(y: Array, p: Array, *, bin: npt.NDArray[np.int64]) -> float:
    """ECE of a group over the year's bins; a bin without a collision of the group is left out.

    For the whole year it is :func:`goldenhour.evaluation.metrics.ece`.
    """
    count = np.bincount(bin)
    filled = count > 0
    predicted = np.bincount(bin, weights=p)[filled] / count[filled]
    observed = np.bincount(bin, weights=y)[filled] / count[filled]
    weights = count[filled] / count.sum()
    return float(np.sum(weights * np.abs(predicted - observed)))


@dataclass(frozen=True)
class GroupMetric:
    """A metric of a group: which prediction it reads, and the year's value it needs, if any."""

    function: Callable[..., float]
    prediction: Literal["score", "probability"]
    from_year: Literal["alert", "bin"] | None = None

    def of(self, year: Year, rows: Mask) -> float:
        """The metric of the year's collisions ``rows``."""
        extra = {} if self.from_year is None else {self.from_year: getattr(year, self.from_year)}
        return self.function(
            year.y[rows],
            getattr(year, self.prediction)[rows],
            **{name: values[rows] for name, values in extra.items()},
        )


def group_metrics(epsilon: float) -> dict[str, GroupMetric]:
    """Protocol §8's metrics, in reporting order.

    Args:
        epsilon: The clipping of a probability before its log-odds are taken.
    """
    intercept = partial(metrics.calibration_intercept, epsilon=epsilon)
    slope = partial(metrics.calibration_slope, epsilon=epsilon)
    return {
        "pr_auc": GroupMetric(metrics.pr_auc, "score"),
        "roc_auc": GroupMetric(metrics.roc_auc, "score"),
        ALERT_RATE: GroupMetric(alert_rate, "score", "alert"),
        "calibration_intercept": GroupMetric(intercept, "probability"),
        "calibration_slope": GroupMetric(slope, "probability"),
        "ece": GroupMetric(ece_in_year_bins, "probability", "bin"),
    }


def estimates(
    year: Year, split: Split, reported: Sequence[str], named: Mapping[str, GroupMetric]
) -> dict[str, dict[str, float]]:
    """The metrics of the groups ``reported``, from fairlearn's ``MetricFrame`` (decision K1).

    Returns:
        Per group, each metric's estimate, in the order of ``named``.
    """
    if not reported:
        return {}
    rows = np.isin(split.members, list(reported))
    tables = []
    for prediction in ("score", "probability"):
        chosen = {name: m for name, m in named.items() if m.prediction == prediction}
        frame = MetricFrame(
            metrics={name: metric.function for name, metric in chosen.items()},
            y_true=year.y[rows],
            y_pred=getattr(year, prediction)[rows],
            sensitive_features=pd.Series(split.members[rows], name="group"),
            sample_params={
                name: {metric.from_year: getattr(year, metric.from_year)[rows]}
                for name, metric in chosen.items()
                if metric.from_year is not None
            },
        )
        tables.append(frame.by_group)
    table = pd.concat(tables, axis="columns")
    return {group: {name: float(table.loc[group, name]) for name in named} for group in reported}


@dataclass(frozen=True, eq=False)
class _Draws:
    """A share of the bootstrap: every ``step``-th resample, from ``first``."""

    year: Year
    masks: Sequence[Mask]
    settings: suite.Settings
    budget: float
    first: int
    step: int


def _draw(task: _Draws) -> Array:
    """The task's resamples: one row each, then one per group, then one per metric."""
    settings = task.settings
    named = group_metrics(settings.epsilon)
    resamples = resampled_rows(task.year.y.size, settings.resamples, settings.seed)
    draws = []
    for rows in islice(resamples, task.first, None, task.step):
        resample = task.year.resampled(rows, budget=task.budget, bins=settings.calibration_bins)
        draws.append(
            [[metric.of(resample, mask[rows]) for metric in named.values()] for mask in task.masks]
        )
    return np.array(draws)


def bootstrap_groups(
    year: Year, masks: Sequence[Mask], settings: suite.Settings, *, budget: float, workers: int
) -> Array:
    """Every group's metrics in every resample of the whole year.

    Args:
        year: The whole year.
        masks: Each group's collisions.
        settings: The protocol's settings.
        budget: The primary alert budget.
        workers: The number of processes, started by spawning; the result does not depend on it,
            because each draws every resample and keeps its own share.

    Returns:
        An array of resamples by groups by metrics, in the order of :func:`group_metrics`.
    """
    if workers < 1:
        raise ValueError("at least one worker is needed")
    share = min(workers, settings.resamples)
    tasks = [_Draws(year, masks, settings, budget, first, share) for first in range(share)]
    if share == 1:
        return _draw(tasks[0])
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=share, mp_context=spawn) as pool:
        parts = list(pool.map(_draw, tasks))
    draws = np.empty((settings.resamples, *parts[0].shape[1:]))
    for first, part in enumerate(parts):
        draws[first::share] = part
    return draws


def analyse(
    year: Year,
    splits: Sequence[Split],
    settings: suite.Settings,
    *,
    budget: float,
    min_collisions: int,
    min_ksi: int,
    workers: int = 1,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Each group's size and, if it is large enough, its metrics with their intervals.

    Args:
        year: The whole year.
        splits: The groups.
        settings: The protocol's settings.
        budget: The primary alert budget.
        min_collisions: The fewest collisions of a reported group (protocol §8).
        min_ksi: The fewest KSI collisions of a reported group.
        workers: The number of processes for the bootstrap.

    Returns:
        Per dimension and group: its label, its numbers of collisions and KSI collisions, whether
        it is ``reported`` and, if so, its KSI rate and metrics.
    """
    named = group_metrics(settings.epsilon)
    groups: dict[str, dict[str, dict[str, Any]]] = {}
    found: dict[tuple[str, str], dict[str, float]] = {}
    masks: list[Mask] = []
    for split in splits:
        reported = []
        for group, label in split.labels.items():
            mask = split.mask(group)
            collisions, ksi = int(mask.sum()), int(year.y[mask].sum())
            entry: dict[str, Any] = {"label": label, "collisions": collisions, "ksi": ksi}
            entry["reported"] = collisions >= min_collisions and ksi >= min_ksi
            groups.setdefault(split.dimension, {})[group] = entry
            if entry["reported"]:
                reported.append(group)
                masks.append(mask)
        for group, values in estimates(year, split, reported, named).items():
            found[split.dimension, group] = values
    if not masks:
        raise StageError("no group has the protocol's minimum size")
    draws = bootstrap_groups(year, masks, settings, budget=budget, workers=workers)
    for index, ((dimension, group), values) in enumerate(found.items()):
        entry = groups[dimension][group]
        entry["ksi_rate"] = entry["ksi"] / entry["collisions"]
        entry["metrics"] = {
            name: asdict(percentile_interval(value, draws[:, index, column], settings.confidence))
            for column, (name, value) in enumerate(values.items())
        }
    return groups


def read_primary(path: Path, frame: pd.DataFrame, params: Params) -> Year:
    """The primary model's saved predictions for the collisions of ``frame``, in its order.

    Raises:
        StageError: If the predictions are not for exactly these collisions and outcomes.
    """
    seed = params.seeds[0]
    score, probability = f"seed_{seed}_score", f"seed_{seed}_calibrated"
    keys = [*KEYS, LABEL]
    saved = pd.read_parquet(path, columns=[*keys, score, probability])
    if len(saved) != len(frame) or not all(
        np.array_equal(saved[key].to_numpy(), frame[key].to_numpy()) for key in keys
    ):
        raise StageError("the saved predictions are not the feature table's collisions: rerun")
    return Year.of(
        outcomes(frame),
        saved[score].to_numpy(dtype=np.float64),
        saved[probability].to_numpy(dtype=np.float64),
        budget=params.evaluation.primary_alert_budget,
        bins=params.evaluation.calibration_bins,
    )


def check_published(
    published: Mapping[str, Any], year: Year, number: int, params: Params
) -> dict[str, dict[str, float]]:
    """The whole year's metrics as ``validate_lightgbm`` published them, after checking them.

    Args:
        published: ``lightgbm_validation.json``.
        year: The year, recomputed from the saved predictions.
        number: The year's number, such as 2023.
        params: The pipeline's parameters.

    Returns:
        The published metrics that the groups also have, with their intervals. The alert rate has
        none: over the whole year it is the budget.

    Raises:
        StageError: If the file is of another year, seed or bootstrap, or an estimate is further
            than :data:`AGREEMENT` from the one recomputed here.
    """
    settings = suite.Settings.from_params(params)
    expected = {
        "year": number,
        "collisions": year.y.size,
        "ksi": int(year.y.sum()),
        "seed": params.seeds[0],
        "bootstrap": bootstrap_settings(settings),
        "primary_alert_budget": params.evaluation.primary_alert_budget,
    }
    found = {key: published[key] for key in expected if key != "seed"}
    if found | {"seed": published["primary"]["seed"]} != expected:
        raise StageError("the published metrics are not of this year and these settings: rerun")
    everyone = np.ones(year.y.size, dtype=np.bool_)
    whole = {}
    for name, metric in group_metrics(settings.epsilon).items():
        if name == ALERT_RATE:
            continue
        value = published["primary"]["metrics"][name]
        found_here = metric.of(year, everyone)
        if not math.isclose(found_here, value["estimate"], rel_tol=AGREEMENT, abs_tol=AGREEMENT):
            raise StageError(f"{name} of the whole year is not the published one: rerun")
        whole[name] = asdict(Interval(**value))
    return whole


def bootstrap_settings(settings: suite.Settings) -> dict[str, float | int]:
    """The bootstrap's settings, as every metrics file of the project records them."""
    return {
        "resamples": settings.resamples,
        "confidence": settings.confidence,
        "seed": settings.seed,
    }


def run(
    features_path: Path,
    *,
    params: Params,
    config: SubgroupConfig,
    predictions_path: Path = PRIMARY_PREDICTIONS_PATH,
    primary_metrics_path: Path = PRIMARY_METRICS_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    workers: int = 1,
) -> dict[str, Any]:
    """Analyse the validation year's subgroups and write ``metrics_path``.

    Only the validation year's rows are read, and any other year stops the stage.

    Returns:
        The metrics written.
    """
    if len(params.splits.validation_years) != 1:
        raise ValueError("the stage analyses exactly one validation year")
    (number,) = params.splits.validation_years
    evaluation = params.evaluation
    settings = suite.Settings.from_params(params)
    frame = read_years(features_path, [number])
    year = read_primary(predictions_path, frame, params)
    published = json.loads(primary_metrics_path.read_text(encoding="utf-8"))
    whole = check_published(published, year, number, params)
    groups = analyse(
        year,
        splits_of(frame, config),
        settings,
        budget=evaluation.primary_alert_budget,
        min_collisions=evaluation.subgroup_min_collisions,
        min_ksi=evaluation.subgroup_min_ksi,
        workers=workers,
    )
    labels = {name: item.label for name, item in config.dimensions.items()}
    labels[ROAD_USERS] = config.road_users.label
    payload = {
        "description": (
            "The primary LightGBM (the first seed) in the protocol's subgroups. PR-AUC, "
            "ROC-AUC and the alert rate use the uncalibrated score, and the calibration metrics "
            "the cross-fitted probabilities. The alert rate uses the year's cut-off at the primary "
            "budget and ECE the year's bins. Estimates are fairlearn's MetricFrame's; intervals "
            "are percentile bootstrap intervals over resamples of the whole year (ADR-0024)."
        ),
        "year": number,
        "collisions": int(year.y.size),
        "ksi": int(year.y.sum()),
        "ksi_rate": float(year.y.mean()),
        "seed": params.seeds[0],
        "bootstrap": bootstrap_settings(settings),
        "primary_alert_budget": evaluation.primary_alert_budget,
        "calibration_bins": evaluation.calibration_bins,
        "minimum": {
            "collisions": evaluation.subgroup_min_collisions,
            "ksi": evaluation.subgroup_min_ksi,
        },
        "metrics": whole,
        "dimensions": {
            name: {"label": labels[name], "groups": members} for name, members in groups.items()
        },
        "versions": {"fairlearn": version("fairlearn")},
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    # A NaN would be written as invalid JSON; refuse it instead.
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    metrics_path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Wrote %s", metrics_path)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``subgroups_lightgbm`` stage)."""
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
    run(args.features, params=load_params(), config=load_config(), workers=args.workers)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
