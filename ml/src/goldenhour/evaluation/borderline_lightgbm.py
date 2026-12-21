"""The model with the borderline tier, frozen from 2023: the DVC ``borderline_lightgbm`` stage.

Issue #17, ADR-0023 (decision E7). The model is the primary LightGBM's frozen configuration
(decision E3, :mod:`goldenhour.evaluation.variants`) fitted on the training years (2019-2022)
with the allowlist's borderline tier added to its features (ADR-0007, ADR-0022). On the
validation year (2023):

* it is compared with the primary model on the ranking metrics, from uncalibrated scores
  (ADR-0014), by a paired bootstrap on the primary's resamples (protocol §7). As in the ablation
  (:mod:`goldenhour.evaluation.ablation`), the primary model is refitted by the same code, and
  the stage stops unless its PR-AUC is the refit record's exactly and its intervals are
  ``lightgbm_validation.json``'s exactly;
* it gets its own calibrator, chosen and refit by ADR-0013's rule, and its own thresholds at the
  alert budgets, with the primary model's code (:mod:`goldenhour.evaluation.lightgbm_validation`,
  ADR-0021). Its calibrated metrics are those of the cross-fitted predictions.

The model, calibrator and thresholds are frozen for the single test run, which scores this model
with the first seed (protocol §10). Only the training and validation years are read, from the
feature table and the borderline table.

Outputs:

* ``reports/metrics/lightgbm_borderline.json``: the comparison, the calibration and the
  thresholds (DVC metrics). The ``report_borderline`` stage writes its table
  (:mod:`goldenhour.evaluation.borderline_report`);
* ``models/lightgbm_borderline_frozen.pkl``: the frozen model, a
  :class:`goldenhour.models.frozen_variant.FrozenVariant`.

Run with ``python -m goldenhour.evaluation.borderline_lightgbm``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import sklearn

from goldenhour.evaluation import metrics, suite
from goldenhour.evaluation.ablation import (
    PRIMARY,
    Variant,
    check_committed,
    check_primary_fit,
    check_primary_intervals,
    fit_and_score,
)
from goldenhour.evaluation.bootstrap import Interval
from goldenhour.evaluation.calibration import CalibrationChoice, choose_calibrator
from goldenhour.evaluation.lightgbm_validation import DEFAULT_METRICS_PATH as PRIMARY_METRICS_PATH
from goldenhour.evaluation.lightgbm_validation import (
    StageError,
    collisions_at,
    point_estimates,
    priority_levels,
    thresholds,
)
from goldenhour.evaluation.validation import check_order_preserving, outcomes, read_years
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
from goldenhour.features.borderline import DEFAULT_BORDERLINE_PATH, with_borderline
from goldenhour.features.table import DEFAULT_FEATURES_PATH
from goldenhour.models import gate, refit
from goldenhour.models.boosting import BoostingConfig
from goldenhour.models.boosting import load_config as load_boosting_config
from goldenhour.models.frozen import FrozenSeed
from goldenhour.models.frozen_variant import FrozenVariant
from goldenhour.params import DEFAULT_PARAMS_PATH, Params, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_borderline.json"
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "lightgbm_borderline_frozen.pkl"

NAME = "borderline"
"""The variant's name in the outputs and in its frozen model."""
DIFFERENCE = "minus_primary"


def choose_and_check_calibrator(
    y: npt.NDArray[np.float64],
    risk: gate.Risk,
    params: Params,
) -> CalibrationChoice:
    """The model's calibrator, chosen and refit on the validation year by ADR-0013's rule.

    The folds are drawn with the first seed, as the primary model's: they depend only on the
    outcomes, so they are the primary model's folds.

    Args:
        y: The validation year's outcomes.
        risk: The model's uncalibrated risk for the same collisions.
        params: The pipeline's parameters: the calibration settings and the first seed.

    Returns:
        The calibration choice, with its cross-fitted predictions and its refit calibrator.

    Raises:
        StageError: If the model is constant, so that its calibration is only the KSI rate.
        RuntimeError: If the refit calibrator reverses the ranking.
    """
    calibration = params.evaluation.calibration
    choice = choose_calibrator(
        y,
        risk,
        folds=calibration.cv_folds,
        seed=params.seeds[0],
        epsilon=calibration.probability_epsilon,
    )
    if choice.method == "constant":
        raise StageError("the model with the borderline tier is constant")
    check_order_preserving(NAME, choice.calibrator)
    return choice


def payload_of(
    *,
    y: npt.NDArray[np.float64],
    year: int,
    primary: Primary,
    primary_features: Sequence[str],
    own: Mapping[str, Interval],
    model_features: Sequence[str],
    train_years: Sequence[int],
    train_collisions: int,
    results: Mapping[tuple[str, str], Interval],
    point: Mapping[str, float],
    before: Mapping[str, float | None],
    choice: CalibrationChoice,
    cutoffs: Mapping[str, metrics.Cutoff],
    at_cutoff: Mapping[str, int],
    settings: suite.Settings,
    params: Params,
) -> dict[str, Any]:
    """The stage's output: the comparison with the primary model, the calibrator, the thresholds.

    Args:
        y: The validation year's outcomes.
        year: The validation year.
        primary: The configuration both models share.
        primary_features: The primary model's features.
        own: The primary model's intervals, checked against the committed ones.
        model_features: The model's features: the primary's and the borderline tier.
        train_years: The model's training years.
        train_collisions: The model's training collisions.
        results: The model's intervals, and its paired differences from the primary model, by
            (part, metric).
        point: Every metric's point estimate: the ranking metrics from the uncalibrated
            scores, the probability metrics from the cross-fitted predictions (ADR-0014).
        before: The probability metrics of the uncalibrated scores, a diagnostic of how far the
            training years' fit is off on the validation year.
        choice: The calibration choice.
        cutoffs: Each budget's cut-off on the calibrated risk, with its tied fraction.
        at_cutoff: How many collisions sit exactly at each cut-off.
        settings: The protocol's settings.
        params: The pipeline's parameters.

    Returns:
        The output, ready to write as JSON.
    """
    reported = list(reported_metrics(settings.budgets))
    added = [name for name in model_features if name not in primary_features]
    return {
        "description": (
            "LightGBM in the primary model's frozen configuration with the allowlist's "
            "borderline tier added, compared with the primary model on the validation year, "
            "then calibrated and thresholded on it and frozen for the test run (issue #17, "
            "ADR-0023, decision E7)."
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
        "train_years": list(train_years),
        "train_collisions": train_collisions,
        "features": {"primary": len(primary_features), "added": added},
        "primary": {"metrics": {name: asdict(own[name]) for name in reported}},
        NAME: {
            "metrics": {name: asdict(results[NAME, name]) for name in reported},
            DIFFERENCE: {name: asdict(results[DIFFERENCE, name]) for name in reported},
            "point_estimates": dict(point),
            "before_calibration": dict(before),
            "calibration": {
                "method": choice.method,
                "platt_log_loss": choice.platt_log_loss,
                "isotonic_log_loss": choice.isotonic_log_loss,
            },
            "thresholds": {
                name: {
                    "score": cut.score,
                    "tied_fraction": cut.tied_fraction,
                    "collisions_at_cutoff": at_cutoff[name],
                }
                for name, cut in cutoffs.items()
            },
        },
        "priority_levels": priority_levels(params),
        "versions": {"lightgbm": version("lightgbm"), "scikit-learn": sklearn.__version__},
    }


def run(
    features_path: Path = DEFAULT_FEATURES_PATH,
    *,
    params: Params,
    allowlist: Allowlist,
    config: BoostingConfig,
    borderline_path: Path = DEFAULT_BORDERLINE_PATH,
    record_path: Path = refit.DEFAULT_RECORD_PATH,
    tuning_path: Path = refit.DEFAULT_TUNING_PATH,
    primary_metrics_path: Path = PRIMARY_METRICS_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    workers: int = 1,
) -> dict[str, Any]:
    """Fit the primary model and the model with the borderline tier, freeze the latter, and write.

    The records are checked before any data is read.

    Args:
        features_path: The feature table.
        params: The pipeline's parameters.
        allowlist: The feature allowlist the gate checks.
        config: LightGBM's fixed settings, which must be the search's.
        borderline_path: The borderline table (ADR-0022).
        record_path: The refit's record.
        tuning_path: The search's record.
        primary_metrics_path: The primary model's metrics, ``lightgbm_validation.json``.
        metrics_path: Where to write the output.
        model_path: Where to pickle the frozen model.
        workers: Processes for the bootstrap; the results do not depend on it.

    Returns:
        The output written to ``metrics_path``.

    Raises:
        ValueError: If there is not exactly one validation year.
        StageError: If the records disagree, the refitted primary is not the frozen one, or the
            model is constant.
    """
    splits = params.splits
    if len(splits.validation_years) != 1:
        raise ValueError("the stage scores exactly one validation year")
    (year,) = splits.validation_years
    settings = suite.Settings.from_params(params)
    primary = load_primary(params, config, record_path=record_path, tuning_path=tuning_path)
    committed = json.loads(primary_metrics_path.read_text(encoding="utf-8"))
    check_committed(committed, primary, settings, year)
    years = [*splits.train_years, year]
    frame = with_borderline(read_years(features_path, years), read_years(borderline_path, years))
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
    model = fit_variant(train, allowlist, primary, include_borderline=True)
    risk = variant_risk(model, validation, allowlist, include_borderline=True)
    choice = choose_and_check_calibrator(y, risk, params)
    cutoffs = thresholds(choice.calibrator, risk, params.evaluation.alert_budgets)
    tasks = {(NAME, name): Task(metric, risk.values) for name, metric in reported.items()} | {
        (DIFFERENCE, name): Task(metric, risk.values, fitted.score)
        for name, metric in reported.items()
    }
    payload = payload_of(
        y=y,
        year=year,
        primary=primary,
        primary_features=fitted.features,
        own=own,
        model_features=list(allowlist.permitted(include_borderline=True)),
        train_years=fitted.train_years,
        train_collisions=fitted.train_collisions,
        results=intervals(y, tasks, settings, workers=workers),
        point=point_estimates(
            y, suite.Predictions(score=risk.values, calibrated=choice.cross_fitted), settings
        ),
        before=suite.point_estimates(y, risk.values, settings),
        choice=choice,
        cutoffs=cutoffs,
        at_cutoff=collisions_at(choice.calibrator, risk, cutoffs),
        settings=settings,
        params=params,
    )
    frozen = FrozenVariant(
        name=NAME,
        include_borderline=True,
        drop_groups=(),
        frozen=FrozenSeed(
            seed=params.seeds[0], model=model, calibrator=choice.calibrator, thresholds=cutoffs
        ),
        priority_levels=payload["priority_levels"],
        lightgbm_version=payload["versions"]["lightgbm"],
        sklearn_version=payload["versions"]["scikit-learn"],
    )
    logger.info(
        "%s: PR-AUC %.4f, calibrated by %s",
        NAME,
        payload[NAME]["metrics"]["pr_auc"]["estimate"],
        choice.method,
    )
    # Serialised before either file is written, so a payload that is not valid JSON leaves no
    # frozen model without its metrics.
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as handle:
        pickle.dump(frozen, handle, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Wrote %s", model_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Wrote %s", metrics_path)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``borderline_lightgbm`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--borderline", type=Path, default=DEFAULT_BORDERLINE_PATH)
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
        borderline_path=args.borderline,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
