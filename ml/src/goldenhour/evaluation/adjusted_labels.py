"""S2, DfT-adjusted severity, on the validation year: the DVC ``adjusted_labels_lightgbm`` stage.

Issue #61, ADR-0025, protocol §3. DfT estimates, for each collision whose severity an officer
judged, how likely it is that injury-based reporting would have recorded it as serious. S2 is the
primary LightGBM's frozen configuration (:mod:`goldenhour.evaluation.variants`) trained on
2019-2022 with these probabilities as soft labels instead of the recorded label. Both models are
then compared on 2023 against both labels.

**What every S2 result must say.** DfT revises the adjustments of every year when it adds one. The
2019-2023 adjusted labels therefore come from a model updated with 2024 and 2025 data (ADR-0006).
They carry some information from the sealed test year and from the drift year (:data:`CAVEAT`). It
stays inside S2's own result:

* the stage reads 2019-2023 only, and :func:`only_years` refuses any other row before S2's fit and
  before its predictions;
* S2 is never selected, never replaces the primary target and is never scored on 2024 or 2025. Its
  model and its predictions are not saved, and no other stage reads its output but its table's.

It runs only after the primary model, its calibrator and its thresholds are frozen on 2023. The
stage refits the primary model and stops unless it is the published one, metric by metric.

* **Against the recorded label**, the metrics are the primary model's own code. **Against the
  adjusted label**, they are the same metrics on two weighted rows per collision
  (:mod:`goldenhour.evaluation.soft_labels`).
* **Each model keeps its own calibration** (ADR-0013's rule, on the primary's folds): the primary's
  is fitted to the recorded label, S2's to the adjusted one. The calibrated metrics therefore
  favour each model on its own label by construction.
* **The decision curve's reference strategies** (protocol §6) depend on the label, so the rule
  heuristic's and treat-all's net benefits are given against both. The heuristic's scores are the
  saved ones (``validate_baselines``).
* The five metrics of ADR-0023 get intervals and paired differences from uncalibrated scores, on
  the primary's resamples; the other §6 metrics are point estimates.

Output: ``reports/metrics/lightgbm_adjusted_labels.json`` (DVC metrics). The
``report_adjusted_labels`` stage writes its table.

Run with ``python -m goldenhour.evaluation.adjusted_labels``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import sklearn

from goldenhour.evaluation import metrics, soft_labels, suite
from goldenhour.evaluation.ablation import PRIMARY, check_committed, check_primary_intervals
from goldenhour.evaluation.bootstrap import Interval, Metric
from goldenhour.evaluation.calibration import CalibrationChoice, choose_calibrator
from goldenhour.evaluation.lightgbm_validation import DEFAULT_METRICS_PATH as PRIMARY_METRICS_PATH
from goldenhour.evaluation.lightgbm_validation import StageError, baseline_scores
from goldenhour.evaluation.validation import (
    DEFAULT_PREDICTIONS_PATH as BASELINES_PREDICTIONS_PATH,
)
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
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.features.table import DEFAULT_FEATURES_PATH, select
from goldenhour.models import baselines, refit
from goldenhour.models.boosting import Boosting, BoostingConfig
from goldenhour.models.boosting import load_config as load_boosting_config
from goldenhour.models.gate import Risk, fit
from goldenhour.params import DEFAULT_PARAMS_PATH, Params, load_params

logger = logging.getLogger(__name__)

Array = npt.NDArray[np.float64]

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_adjusted_labels.json"

ADJUSTED_LABEL = "ksi_adjusted"
"""The feature table's soft label: DfT's adjusted probability of KSI (ADR-0006)."""
RECORDED, ADJUSTED = "recorded", "adjusted"
"""The two labels' names in the output."""
S2 = "adjusted_labels"
"""S2's name in the output."""
DIFFERENCE = "minus_primary"
CAVEAT = (
    "DfT revises the severity adjustments of every year when it adds one, so the 2019-2023"
    " adjusted labels come from a model updated with 2024 and 2025 data. S2's training and"
    " validation labels therefore carry some information from the sealed test year, 2024, and from"
    " the drift year, 2025, although no collision of either year is read. S2 is never selected and"
    " never scored on 2024 or 2025."
)
"""Protocol §3's caveat, stated with every S2 result."""


def only_years(frame: pd.DataFrame, years: Collection[int]) -> pd.DataFrame:
    """``frame`` itself, after checking that every row is of one of ``years``.

    Raises:
        StageError: If a row is of any other year, a sealed one among them.
    """
    others = sorted(set(frame["collision_year"].tolist()) - set(years))
    if others:
        raise StageError(f"S2 uses {sorted(years)} only, and got rows of {others}")
    return frame


@dataclass(frozen=True, eq=False)
class Label:
    """One label of the validation year, with protocol §6's metrics against it."""

    values: Array
    """One outcome (0 or 1) or probability of KSI per collision."""
    ranking: Mapping[str, Metric]
    """The metrics of uncalibrated scores, by name."""
    probability: Mapping[str, Metric]
    """The metrics of calibrated probabilities, by name."""
    curve: Callable[[npt.ArrayLike, npt.ArrayLike, int], metrics.CalibrationCurve]
    net_benefit: Callable[[npt.ArrayLike, npt.ArrayLike, Sequence[float]], Array]


def recorded_label(values: Array, settings: suite.Settings) -> Label:
    """The recorded label, with the metrics every other model is reported with."""
    named = suite.probability_metrics(settings, constant=False)
    return Label(
        values=values,
        ranking=suite.ranking_metrics(settings.budgets),
        probability={name: metric for name, metric in named.items() if metric is not None},
        curve=metrics.calibration_curve,
        net_benefit=metrics.decision_curve,
    )


def adjusted_label(values: Array, settings: suite.Settings) -> Label:
    """The adjusted label, with the same metrics on two weighted rows per collision."""
    return Label(
        values=soft_labels.soft_label(values),
        ranking=soft_labels.ranking_metrics(settings.budgets),
        probability=soft_labels.probability_metrics(settings),
        curve=soft_labels.calibration_curve,
        net_benefit=soft_labels.decision_curve,
    )


def fit_adjusted(
    train: pd.DataFrame, allowlist: Allowlist, primary: Primary, years: Collection[int]
) -> Boosting:
    """Fit S2 on the training years' adjusted labels, through the gate.

    Args:
        train: The training years' rows.
        allowlist: The feature allowlist the gate checks.
        primary: The configuration to reuse.
        years: The training years, the only ones allowed in ``train``.

    Returns:
        The fitted model.

    Raises:
        StageError: If a row is of another year, or the primary model weights its positive class:
            S2 would then need that weight computed on the expected counts (protocol §3).
    """
    if primary.chosen.weight is not None:
        raise StageError("S2 is written for an unweighted primary model (ADR-0019, ADR-0025)")
    rows = only_years(train, years)
    return fit(
        soft_labels.SoftBoosting(primary.settings(), primary.rounds),
        select(rows, allowlist),
        rows[ADJUSTED_LABEL],
        allowlist,
    )


@dataclass(frozen=True, eq=False)
class Model:
    """One model on the validation year: its uncalibrated risk and its own calibration."""

    risk: Risk
    choice: CalibrationChoice


def estimates_of(
    model: Model, label: Label, settings: suite.Settings, params: Params
) -> dict[str, Any]:
    """One model's §6 metrics against one label, as point estimates.

    Args:
        model: The model.
        label: The label, with its metrics.
        settings: The protocol's settings.
        params: The pipeline's parameters: the decision curve's grid.

    Returns:
        Every metric (``point_estimates``), the probability metrics before calibration, the
        calibration curve and the net benefit at each threshold.
    """
    y, score, calibrated = label.values, model.risk.values, model.choice.cross_fitted
    curve = label.curve(y, calibrated, settings.calibration_bins)
    grid = params.evaluation.decision_curve.thresholds()
    return {
        "point_estimates": {
            **{name: float(metric(y, score)) for name, metric in label.ranking.items()},
            **{name: float(metric(y, calibrated)) for name, metric in label.probability.items()},
        },
        "before_calibration": {
            name: float(metric(y, score)) for name, metric in label.probability.items()
        },
        "calibration_curve": {
            "count": curve.count.tolist(),
            "predicted": curve.predicted.tolist(),
            "observed": curve.observed.tolist(),
        },
        "net_benefit": label.net_benefit(y, calibrated, grid).tolist(),
    }


def score_validation(
    model: Boosting, validation: pd.DataFrame, allowlist: Allowlist, year: int
) -> Risk:
    """S2's uncalibrated risk on the validation year, through the gate.

    Raises:
        StageError: If a row is of any other year.
    """
    return variant_risk(model, only_years(validation, [year]), allowlist)


def references(
    heuristic: Array, labels: Mapping[str, Label], params: Params
) -> dict[str, dict[str, list[float]]]:
    """The decision curve's reference strategies against each label (protocol §6).

    Treating none has a net benefit of 0 against any label, so it is not listed.

    Args:
        heuristic: The rule heuristic's saved scores.
        labels: The labels, by name.
        params: The pipeline's parameters: the decision curve's grid.

    Returns:
        For each label, the net benefit of the rule heuristic (score of at least 1) and of
        treating every collision, at each threshold.
    """
    grid = params.evaluation.decision_curve.thresholds()
    strategies = {
        "heuristic": (heuristic >= baselines.DECISION_RULE_MIN_SCORE).astype(np.float64),
        "treat_all": np.ones_like(heuristic),
    }
    return {
        name: {
            strategy: label.net_benefit(label.values, treated, grid).tolist()
            for strategy, treated in strategies.items()
        }
        for name, label in labels.items()
    }


def frozen_record(committed: Mapping[str, Any], seed: int) -> Mapping[str, Any]:
    """The primary model's published record, once it is frozen.

    Args:
        committed: ``lightgbm_validation.json``, as ``validate_lightgbm`` wrote it.
        seed: The primary model's seed.

    Returns:
        The seed's entry, with its metrics, its calibration and its thresholds.

    Raises:
        StageError: If it has no calibration or thresholds: S2 runs only once the primary model is
            frozen (protocol §3).
    """
    found = [entry for entry in committed["by_seed"] if entry["seed"] == seed]
    if len(found) != 1 or not (found[0].get("calibration") and found[0].get("thresholds")):
        raise StageError("the primary model is not frozen: S2 runs only after it is")
    entry: Mapping[str, Any] = found[0]
    return entry


def check_published(estimates: Mapping[str, Any], record: Mapping[str, Any]) -> None:
    """The refitted primary's metrics against the recorded label must be the published ones.

    Args:
        estimates: The refit's :func:`estimates_of` against the recorded label.
        record: The primary model's published record.

    Raises:
        StageError: If any metric differs, before or after calibration.
    """
    published = (record["metrics"], record["before_calibration"])
    if (estimates["point_estimates"], estimates["before_calibration"]) != published:
        raise StageError("the refitted primary's metrics are not lightgbm_validation.json's")


def _calibration(choice: CalibrationChoice, label: str) -> dict[str, float | str]:
    return {
        "fitted_to": label,
        "method": choice.method,
        "platt_log_loss": choice.platt_log_loss,
        "isotonic_log_loss": choice.isotonic_log_loss,
    }


def _fractional(values: Array) -> int:
    """How many collisions have an adjusted label strictly between 0 and 1."""
    return int(np.count_nonzero((values > 0.0) & (values < 1.0)))


def run(
    features_path: Path = DEFAULT_FEATURES_PATH,
    *,
    params: Params,
    allowlist: Allowlist,
    config: BoostingConfig,
    record_path: Path = refit.DEFAULT_RECORD_PATH,
    tuning_path: Path = refit.DEFAULT_TUNING_PATH,
    primary_metrics_path: Path = PRIMARY_METRICS_PATH,
    baselines_predictions_path: Path = BASELINES_PREDICTIONS_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    workers: int = 1,
) -> dict[str, Any]:
    """Refit the primary model, fit S2, compare them against both labels, and write.

    The records are checked before any data is read.

    Args:
        features_path: The feature table.
        params: The pipeline's parameters.
        allowlist: The feature allowlist the gate checks.
        config: LightGBM's fixed settings, which must be the search's.
        record_path: The refit's record.
        tuning_path: The search's record.
        primary_metrics_path: The primary model's metrics, ``lightgbm_validation.json``.
        baselines_predictions_path: The baselines' saved predictions, for the rule heuristic.
        metrics_path: Where to write the output.
        workers: Processes for the bootstrap; the results do not depend on it.

    Returns:
        The output written to ``metrics_path``.

    Raises:
        ValueError: If there is not exactly one validation year.
        StageError: If the records disagree, the primary model is not frozen or weights its
            positive class, its refit is not the published one, a row is of another year, or the
            baselines' saved predictions are not of the same collisions, labels and folds.
    """
    splits = params.splits
    if len(splits.validation_years) != 1:
        raise ValueError("the stage scores exactly one validation year")
    (year,) = splits.validation_years
    settings = suite.Settings.from_params(params)
    primary = load_primary(params, config, record_path=record_path, tuning_path=tuning_path)
    committed = json.loads(primary_metrics_path.read_text(encoding="utf-8"))
    check_committed(committed, primary, settings, year)
    record = frozen_record(committed, primary.seed)

    frame = only_years(
        read_years(features_path, [*splits.train_years, year]), [*splits.train_years, year]
    )
    in_validation = (frame["collision_year"] == year).to_numpy()
    train = frame.loc[~in_validation].reset_index(drop=True)
    validation = frame.loc[in_validation].reset_index(drop=True)
    trained_on = soft_labels.soft_label(train[ADJUSTED_LABEL])
    labels = {
        RECORDED: recorded_label(outcomes(validation), settings),
        ADJUSTED: adjusted_label(validation[ADJUSTED_LABEL].to_numpy(dtype=np.float64), settings),
    }

    calibration = params.evaluation.calibration
    risk = variant_risk(fit_variant(train, allowlist, primary), validation, allowlist)
    choice = choose_calibrator(
        labels[RECORDED].values,
        risk,
        folds=calibration.cv_folds,
        seed=params.seeds[0],
        epsilon=calibration.probability_epsilon,
    )
    first = Model(risk, choice)
    primary_estimates = {
        name: estimates_of(first, label, settings, params) for name, label in labels.items()
    }
    check_published(primary_estimates[RECORDED], record)
    reported = list(reported_metrics(settings.budgets))
    own = intervals(
        labels[RECORDED].values,
        {name: Task(labels[RECORDED].ranking[name], risk.values) for name in reported},
        settings,
        workers=workers,
    )
    check_primary_intervals(own, committed)
    heuristic = baseline_scores(
        baselines_predictions_path, validation, labels[RECORDED].values, choice.folds
    )["heuristic"]
    logger.info("primary: refitted, and its metrics and intervals are the published ones")

    model = fit_adjusted(train, allowlist, primary, splits.train_years)
    adjusted_risk = score_validation(model, validation, allowlist, year)
    second = Model(
        adjusted_risk,
        soft_labels.choose_soft_calibrator(
            labels[ADJUSTED].values,
            adjusted_risk,
            choice.folds,
            epsilon=calibration.probability_epsilon,
        ),
    )

    results: dict[tuple[str, str], dict[str, Interval]] = {(RECORDED, PRIMARY): own}
    for name, label in labels.items():
        tasks: dict[tuple[str, str], Task] = {}
        for metric in reported:
            ranking = label.ranking[metric]
            tasks[S2, metric] = Task(ranking, adjusted_risk.values)
            tasks[DIFFERENCE, metric] = Task(ranking, adjusted_risk.values, risk.values)
            if name != RECORDED:  # the primary's against the recorded label are above
                tasks[PRIMARY, metric] = Task(ranking, risk.values)
        found = intervals(label.values, tasks, settings, workers=workers)
        for (part, metric), interval in found.items():
            results.setdefault((name, part), {})[metric] = interval

    def written(label: str, part: str) -> dict[str, dict[str, float]]:
        return {metric: asdict(value) for metric, value in results[label, part].items()}

    payload: dict[str, Any] = {
        "description": (
            "S2, a validation-only sensitivity analysis (issue #61, ADR-0025, protocol section 3):"
            " the primary LightGBM's frozen configuration trained on DfT-adjusted soft labels,"
            " against the primary model on the validation year, on the recorded and on the adjusted"
            " label. Recorded KSI reflects both injury severity and reporting practice. " + CAVEAT
        ),
        "caveat": CAVEAT,
        "year": year,
        "collisions": len(validation),
        "bootstrap": {
            "resamples": settings.resamples,
            "confidence": settings.confidence,
            "seed": settings.seed,
        },
        "budgets": list(settings.budgets),
        "primary_alert_budget": params.evaluation.primary_alert_budget,
        "decision_thresholds": list(params.evaluation.decision_curve.thresholds()),
        "configuration": primary.describe(),
        "features": len(allowlist.permitted()),
        "train_years": list(splits.train_years),
        "train_collisions": len(train),
        "train_rows": int(soft_labels.two_rows(trained_on)[0].size),
        "ksi": {
            RECORDED: {
                "train": float(outcomes(train).sum()),
                "validation": float(labels[RECORDED].values.sum()),
            },
            ADJUSTED: {
                "train": float(trained_on.sum()),
                "validation": float(labels[ADJUSTED].values.sum()),
            },
        },
        "fractional_labels": {
            "train": _fractional(trained_on),
            "validation": _fractional(labels[ADJUSTED].values),
        },
        "calibration": {
            PRIMARY: _calibration(first.choice, RECORDED),
            S2: _calibration(second.choice, ADJUSTED),
        },
        "labels": {
            name: {
                PRIMARY: {"metrics": written(name, PRIMARY), **primary_estimates[name]},
                S2: {
                    "metrics": written(name, S2),
                    DIFFERENCE: written(name, DIFFERENCE),
                    **estimates_of(second, label, settings, params),
                },
            }
            for name, label in labels.items()
        },
        "reference_net_benefit": references(heuristic, labels, params),
        "versions": {"lightgbm": version("lightgbm"), "scikit-learn": sklearn.__version__},
    }
    logger.info("%s", CAVEAT)
    for name in labels:
        difference = results[name, DIFFERENCE]["pr_auc"]
        logger.info(
            "S2 against the %s label: PR-AUC minus the primary %.4f (%.4f to %.4f)",
            name,
            difference.estimate,
            difference.lower,
            difference.upper,
        )
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Wrote %s", metrics_path)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``adjusted_labels_lightgbm`` stage)."""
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
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
