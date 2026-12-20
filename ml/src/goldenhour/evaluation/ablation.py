"""The ablation by feature group and the run without 2020: the DVC ``ablate_lightgbm`` stage.

Issue #17, ADR-0023. Each variant is the primary LightGBM refit on the training years
(2019-2022) with one change, in the primary's frozen configuration (decision E3,
:mod:`goldenhour.evaluation.variants`):

* **the ablation by feature group:** one variant per group of ``ml/configs/ablation.yaml``,
  without that group's features. The groups are the allowlist's but ``reporting``, whose removal
  is the sensitivity analysis S3 (#61);
* **the run without 2020** (protocol §4): trained without the configuration's dropped years.

The primary model is refitted by the same code. The stage stops unless its PR-AUC is the refit
record's exactly, and its intervals are ``lightgbm_validation.json``'s exactly: the same model,
scored on the same collisions with the same resamples.

Each variant is scored uncalibrated on the validation year (2023), by PR-AUC, ROC-AUC and KSI
recall at each alert budget, and compared with the primary model by a paired bootstrap on the
same resamples (protocol §7). These are secondary comparisons, reported descriptively. For the
run without 2020, the difference is called material if the 95% interval of the PR-AUC difference
excludes 0 (decision E6). Either way the primary model is unchanged, and the run is never scored
on 2024 or 2025 (§10).

Only the training and validation years are read: :func:`read_years` filters the file as it
decodes it and fails on any other year. The variants' models and scores are not kept.

Output: ``reports/metrics/lightgbm_ablation.json`` (DVC metrics). The ``report_ablation`` stage
draws its figure and writes its table (:mod:`goldenhour.evaluation.ablation_report`).

Run with ``python -m goldenhour.evaluation.ablation``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import pandas as pd
import sklearn
import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from goldenhour.evaluation import metrics, suite
from goldenhour.evaluation.bootstrap import Interval
from goldenhour.evaluation.lightgbm_validation import DEFAULT_METRICS_PATH as PRIMARY_METRICS_PATH
from goldenhour.evaluation.lightgbm_validation import StageError
from goldenhour.evaluation.validation import outcomes, read_years
from goldenhour.evaluation.variants import (
    Primary,
    Task,
    fit_variant,
    intervals,
    load_primary,
    reported_metrics,
    variant_risk,
)
from goldenhour.features.allowlist import Allowlist, Group, load_allowlist
from goldenhour.features.table import DEFAULT_FEATURES_PATH
from goldenhour.models import refit
from goldenhour.models.boosting import BoostingConfig
from goldenhour.models.boosting import load_config as load_boosting_config
from goldenhour.params import DEFAULT_PARAMS_PATH, Params, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "ablation.yaml"
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_ablation.json"

PRIMARY = "primary"
"""The primary model's key in the bootstrap tasks and the output."""
S3_GROUP: Group = "reporting"
"""Dropping this group is the sensitivity analysis S3, reported under #61, not here."""
MATERIAL_METRIC = "pr_auc"
"""Decision E6: the run without 2020 differs materially if this difference's interval excludes 0."""


class AblationConfig(BaseModel):
    """``ml/configs/ablation.yaml``: the groups ablated and the years the sensitivity run drops."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    feature_groups: tuple[Group, ...] = Field(min_length=1)
    dropped_years: tuple[StrictInt, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        if len(set(self.feature_groups)) != len(self.feature_groups):
            raise ValueError("a feature group is listed twice")
        if S3_GROUP in self.feature_groups:
            raise ValueError(f"dropping {S3_GROUP!r} is the sensitivity analysis S3 (#61)")
        if len(set(self.dropped_years)) != len(self.dropped_years):
            raise ValueError("a dropped year is listed twice")
        return self


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> AblationConfig:
    """Load and validate ``ablation.yaml``.

    Args:
        path: The configuration file.

    Returns:
        The validated configuration.
    """
    with path.open(encoding="utf-8") as handle:
        return AblationConfig.model_validate(yaml.safe_load(handle))


def check_config(config: AblationConfig, params: Params, allowlist: Allowlist) -> None:
    """Refuse a configuration that would not change the primary model in one thing.

    Args:
        config: The ablation's configuration.
        params: The pipeline's parameters: the training years.
        allowlist: The feature allowlist.

    Raises:
        ValueError: If a dropped year is not a training year, every training year is dropped, or
            a group has no permitted feature or holds them all.
    """
    train = set(params.splits.train_years)
    outside = sorted(set(config.dropped_years) - train)
    if outside:
        raise ValueError(f"the dropped years must be training years: {outside}")
    if set(config.dropped_years) == train:
        raise ValueError("the run without years needs at least one training year left")
    every = allowlist.permitted()
    for group in config.feature_groups:
        kept = allowlist.permitted(drop_groups=(group,))
        if len(kept) == len(every):
            raise ValueError(f"the group {group!r} has no permitted feature to drop")
        if not kept:
            raise ValueError(f"dropping {group!r} leaves no feature")


@dataclass(frozen=True)
class Variant:
    """One change to the primary model: groups left out of its features, or years of its rows.

    With neither, it is the primary model itself.
    """

    name: str
    drop_groups: tuple[Group, ...] = ()
    dropped_years: tuple[int, ...] = ()


def variants_of(config: AblationConfig) -> list[Variant]:
    """The variants the configuration asks for.

    Args:
        config: The ablation's configuration.

    Returns:
        One variant per ablated group, in the file's order, then the run without the dropped
        years.
    """
    groups = [Variant(f"without_{group}", drop_groups=(group,)) for group in config.feature_groups]
    years = "_".join(str(year) for year in config.dropped_years)
    return [*groups, Variant(f"without_{years}", dropped_years=config.dropped_years)]


@dataclass(frozen=True, eq=False)
class Fitted:
    """One model's validation-year scores and what it was trained on."""

    variant: Variant
    score: npt.NDArray[np.float64]
    train_years: list[int]
    train_collisions: int
    features: list[str]


def fit_and_score(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    allowlist: Allowlist,
    primary: Primary,
    variant: Variant,
) -> Fitted:
    """Fit ``variant`` on its training rows and score the validation year, through the gate.

    Args:
        train: The training years' rows.
        validation: The validation year's rows.
        allowlist: The feature allowlist the gate checks.
        primary: The configuration every model reuses.
        variant: The change to the primary model.

    Returns:
        The variant's scores and training set.
    """
    rows = train[~train["collision_year"].isin(variant.dropped_years)].reset_index(drop=True)
    model = fit_variant(rows, allowlist, primary, drop_groups=variant.drop_groups)
    risk = variant_risk(model, validation, allowlist, drop_groups=variant.drop_groups)
    return Fitted(
        variant=variant,
        score=risk.values,
        train_years=sorted(int(year) for year in rows["collision_year"].unique()),
        train_collisions=len(rows),
        features=list(allowlist.permitted(drop_groups=variant.drop_groups)),
    )


def check_committed(
    committed: Mapping[str, Any], primary: Primary, settings: suite.Settings, year: int
) -> None:
    """``lightgbm_validation.json`` must be of the same model, year, budgets and resamples.

    Args:
        committed: The primary model's metrics, as ``validate_lightgbm`` wrote them.
        primary: The configuration read from the refit's record.
        settings: The protocol's settings for this run.
        year: The validation year.

    Raises:
        StageError: If it records another configuration, year, budgets or bootstrap.
    """
    described = primary.describe()
    refitted = {key: described[key] for key in ("trial", "rounds", "weighting")}
    if committed["refit"] != refitted or committed["primary"]["seed"] != primary.seed:
        raise StageError("lightgbm_validation.json is not of the refit's model: rerun it")
    bootstrap = {
        "resamples": settings.resamples,
        "confidence": settings.confidence,
        "seed": settings.seed,
    }
    same = (committed["year"], committed["budgets"], committed["bootstrap"])
    if same != (year, list(settings.budgets), bootstrap):
        raise StageError(
            "lightgbm_validation.json is of another year, budgets or bootstrap: rerun it"
        )


def check_primary_fit(fitted: Fitted, y: npt.NDArray[np.float64], primary: Primary) -> None:
    """The refitted primary must be the frozen primary model, checked before any variant.

    Args:
        fitted: The primary model's refit by the shared code.
        y: The validation year's outcomes.
        primary: The configuration, with the refit's PR-AUC.

    Raises:
        StageError: If its PR-AUC is not the refit record's, to the last bit.
    """
    pr_auc = metrics.pr_auc(y, fitted.score)
    if pr_auc != primary.chosen.pr_auc:
        raise StageError(f"the primary's PR-AUC {pr_auc!r} is not the refit's")


def check_primary_intervals(results: Mapping[str, Interval], committed: Mapping[str, Any]) -> None:
    """The primary's intervals must be ``lightgbm_validation.json``'s exactly.

    Equal intervals show that the variants are compared on the collisions and the resamples of
    the primary model's reported intervals.

    Args:
        results: The primary model's interval for each reported metric.
        committed: The primary model's metrics, as ``validate_lightgbm`` wrote them.

    Raises:
        StageError: If an interval differs.
    """
    saved = committed["primary"]["metrics"]
    for metric, interval in results.items():
        if asdict(interval) != saved[metric]:
            raise StageError(f"the primary's {metric} interval is not lightgbm_validation.json's")


def material(difference: Interval) -> bool:
    """Decision E6: the difference's interval, at the protocol's confidence level, excludes 0."""
    return difference.lower > 0.0 or difference.upper < 0.0


def payload_of(
    fitted: Sequence[Fitted],
    y: npt.NDArray[np.float64],
    results: Mapping[tuple[str, str], Interval],
    *,
    year: int,
    primary: Primary,
    settings: suite.Settings,
    params: Params,
) -> dict[str, Any]:
    """The stage's output: the primary model with its intervals, and every variant."""
    reported = reported_metrics(settings.budgets)
    first, *others = fitted
    dropped = sorted({year for item in others for year in item.variant.dropped_years})
    variants: dict[str, Any] = {}
    for item in others:
        variant = item.variant
        entry: dict[str, Any] = {
            "dropped_groups": list(variant.drop_groups),
            "dropped_years": list(variant.dropped_years),
            "train_years": item.train_years,
            "train_collisions": item.train_collisions,
            "features": item.features,
            "metrics": {name: float(metric(y, item.score)) for name, metric in reported.items()},
            "minus_primary": {name: asdict(results[variant.name, name]) for name in reported},
        }
        if variant.dropped_years:
            entry["material"] = material(results[variant.name, MATERIAL_METRIC])
        variants[variant.name] = entry
    return {
        "description": (
            "The primary LightGBM and its variants on the validation year (issue #17, ADR-0023):"
            " one feature group dropped, or the training years without "
            + " and ".join(str(year) for year in dropped)
            + ", each refit in the primary's frozen configuration and scored uncalibrated. Each"
            " variant's difference from the primary model is a paired bootstrap on the"
            " primary's resamples."
        ),
        "year": year,
        "collisions": int(y.size),
        "ksi": int(y.sum()),
        "bootstrap": {
            "resamples": settings.resamples,
            "confidence": settings.confidence,
            "seed": settings.seed,
        },
        "budgets": list(settings.budgets),
        "primary_alert_budget": params.evaluation.primary_alert_budget,
        "configuration": primary.describe(),
        "primary": {
            "train_years": first.train_years,
            "train_collisions": first.train_collisions,
            "features": first.features,
            "metrics": {name: asdict(results[PRIMARY, name]) for name in reported},
        },
        "variants": variants,
        "versions": {"lightgbm": version("lightgbm"), "scikit-learn": sklearn.__version__},
    }


def run(
    features_path: Path = DEFAULT_FEATURES_PATH,
    *,
    params: Params,
    allowlist: Allowlist,
    config: BoostingConfig,
    ablation: AblationConfig,
    record_path: Path = refit.DEFAULT_RECORD_PATH,
    tuning_path: Path = refit.DEFAULT_TUNING_PATH,
    primary_metrics_path: Path = PRIMARY_METRICS_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    workers: int = 1,
) -> dict[str, Any]:
    """Fit the primary model and every variant, compare them on the validation year, and write.

    The records and the configuration are checked before any data is read.

    Args:
        features_path: The feature table.
        params: The pipeline's parameters.
        allowlist: The feature allowlist the gate checks.
        config: LightGBM's fixed settings, which must be the search's.
        ablation: The groups and years to drop.
        record_path: The refit's record.
        tuning_path: The search's record.
        primary_metrics_path: The primary model's metrics, ``lightgbm_validation.json``.
        metrics_path: Where to write the output.
        workers: Processes for the bootstrap; the results do not depend on it.

    Returns:
        The output written to ``metrics_path``.

    Raises:
        ValueError: If there is not exactly one validation year, or the configuration is refused.
        StageError: If the records disagree, or the refitted primary is not the frozen one.
    """
    splits = params.splits
    if len(splits.validation_years) != 1:
        raise ValueError("the stage scores exactly one validation year")
    (year,) = splits.validation_years
    settings = suite.Settings.from_params(params)
    primary = load_primary(params, config, record_path=record_path, tuning_path=tuning_path)
    committed = json.loads(primary_metrics_path.read_text(encoding="utf-8"))
    check_committed(committed, primary, settings, year)
    check_config(ablation, params, allowlist)
    frame = read_years(features_path, [*splits.train_years, year])
    in_validation = (frame["collision_year"] == year).to_numpy()
    train = frame.loc[~in_validation].reset_index(drop=True)
    validation = frame.loc[in_validation].reset_index(drop=True)
    y = outcomes(validation)
    reported = reported_metrics(settings.budgets)
    first = fit_and_score(train, validation, allowlist, primary, Variant(PRIMARY))
    check_primary_fit(first, y, primary)
    tasks = {name: Task(metric, first.score) for name, metric in reported.items()}
    own = intervals(y, tasks, settings, workers=workers)
    check_primary_intervals(own, committed)
    logger.info("primary: refitted, and its intervals are the committed ones")
    fitted = [first]
    for variant in variants_of(ablation):
        fitted.append(fit_and_score(train, validation, allowlist, primary, variant))
        logger.info("%s: fitted on %d collisions", variant.name, fitted[-1].train_collisions)
    paired = {
        (item.variant.name, name): Task(metric, item.score, first.score)
        for item in fitted[1:]
        for name, metric in reported.items()
    }
    results = {(PRIMARY, name): interval for name, interval in own.items()}
    results |= intervals(y, paired, settings, workers=workers)
    payload = payload_of(
        fitted, y, results, year=year, primary=primary, settings=settings, params=params
    )
    for name, entry in payload["variants"].items():
        difference = entry["minus_primary"][MATERIAL_METRIC]
        logger.info(
            "%s: PR-AUC %.4f, minus the primary %.4f (%.4f to %.4f)",
            name,
            entry["metrics"][MATERIAL_METRIC],
            difference["estimate"],
            difference["lower"],
            difference["upper"],
        )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    metrics_path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Wrote %s", metrics_path)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``ablate_lightgbm`` stage)."""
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
        ablation=load_config(),
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
