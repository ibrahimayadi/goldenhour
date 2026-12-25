"""The fatal-only secondary model on the validation year: the ``validate_fatal_lightgbm`` stage.

Issue #19, protocol §3 ("Secondary target"), ADR-0026. The question is whether a model trained on
the label fatal or not finds more fatal collisions than the primary KSI model does. ADR-0026 fixed
every choice below before any fatal-only result existed.

* The search's best trial (``tune_fatal_lightgbm``) is refitted on the training years with and
  without class weighting, and the weighting is kept only with a higher PR-AUC on the validation
  year. The model is then fitted with each seed of ``params.yaml``. The first seed's metrics have
  bootstrap intervals; the others give the spread across seeds.
* The baselines of protocol §5 are fitted on the fatal label and evaluated in the same way.
* The primary KSI model is the comparator. Its saved scores of the first seed only rank the
  collisions: its probabilities are of KSI, not of a fatality.
* The paired differences are the fatal-only model minus the heuristic, minus the logistic
  regression and minus the KSI model. KSI recall at each budget is given for both LightGBM models.
* The subgroups of protocol §8, its calibration curve and a decision curve complete it. The curve's
  range is a deviation from §6 (``ml/configs/fatal.yaml``).

The primary's own functions fit, calibrate and score every model, through the same leakage gate:
:func:`goldenhour.models.fatal_tuning.fatal_rows` puts the fatal label in the column they read. KSI
itself always comes from the original rows. In the output, "ksi" is KSI and "fatal" is fatal.

Output: ``reports/metrics/lightgbm_fatal.json``. No model and no prediction is saved, and nothing
in the primary model's development reads this output. The model is not scored on 2024 or 2025.

Only the training and validation years are read: :func:`read_years` filters the file as it
decodes it and fails on any other year.

Run with ``python -m goldenhour.evaluation.fatal_model``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import sklearn
import yaml
from pydantic import BaseModel, ConfigDict

from goldenhour.evaluation import subgroups, suite
from goldenhour.evaluation.bootstrap import Interval
from goldenhour.evaluation.calibration import CalibrationChoice
from goldenhour.evaluation.lightgbm_validation import DEFAULT_METRICS_PATH as PRIMARY_METRICS_PATH
from goldenhour.evaluation.lightgbm_validation import (
    DEFAULT_PREDICTIONS_PATH as PRIMARY_PREDICTIONS_PATH,
)
from goldenhour.evaluation.lightgbm_validation import MODEL as LIGHTGBM
from goldenhour.evaluation.lightgbm_validation import (
    Chosen,
    Seeded,
    StageError,
    across,
    curves_payload,
    fit_seeds,
    point_estimates,
)
from goldenhour.evaluation.validation import LABEL, outcomes, read_years, score_baselines
from goldenhour.evaluation.variants import Task, intervals
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.features.table import DEFAULT_FEATURES_PATH
from goldenhour.models import refit
from goldenhour.models.boosting import BoostingConfig, load_config
from goldenhour.models.fatal_tuning import DEFAULT_TUNING_PATH, FATAL, REPO_ROOT, fatal_rows
from goldenhour.params import DecisionCurve, Params, load_params

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "fatal.yaml"
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_fatal.json"

MODEL = "fatal_only"
"""The fatal-only LightGBM, first seed."""
KSI_MODEL = "ksi_model"
"""The primary LightGBM, first seed, which ranks by its risk of KSI."""
COMPARED = ("heuristic", "logistic_regression", KSI_MODEL)
"""What the fatal-only model is compared with (ADR-0026)."""
DIFFERENCE = f"{MODEL}_minus_{KSI_MODEL}"

type Array = npt.NDArray[np.float64]


class FatalConfig(BaseModel):
    """``ml/configs/fatal.yaml``: what ADR-0026 sets for this target only."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision_curve: DecisionCurve


def load_fatal_config(path: Path = DEFAULT_CONFIG_PATH) -> FatalConfig:
    """Load and validate ``fatal.yaml``."""
    with path.open(encoding="utf-8") as handle:
        return FatalConfig.model_validate(yaml.safe_load(handle))


def read_search(path: Path, *, config: BoostingConfig, seed: int) -> dict[str, Any]:
    """The fatal-only search's record, after checking which search it is.

    Args:
        path: The search's record, ``lightgbm_fatal_tuning.json``.
        config: LightGBM's fixed settings, which must be the search's.
        seed: The first seed, which must be the search's.

    Returns:
        The record. Its ``best`` trial has the ``number``, ``params`` and ``rounds`` to refit.

    Raises:
        StageError: If the record is of another target, config or seed.
    """
    search: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if search.get("target") != FATAL:
        raise StageError("the search's record is not of the fatal target")
    if search["config"] != config.model_dump(mode="json"):
        raise StageError("LightGBM's config differs from the search's: rerun the search")
    if search["seed"] != seed:
        raise StageError("the first seed differs from the search's: rerun the search")
    return search


def recall_metrics(settings: suite.Settings) -> tuple[str, ...]:
    """The names of recall at each budget, in reporting order."""
    return tuple(f"recall_at_{suite.budget_name(budget)}" for budget in settings.budgets)


def ksi_recalls(
    ksi: Array, fatal_only: Array, ksi_model: Array, settings: suite.Settings, *, workers: int = 1
) -> dict[str, dict[str, dict[str, float]]]:
    """KSI recall at each budget: both LightGBM models', and their paired difference.

    Args:
        ksi: The year's KSI outcomes, from the original rows.
        fatal_only: The fatal-only model's scores.
        ksi_model: The KSI model's scores, for the same collisions in the same order.
        settings: The protocol's settings.
        workers: The number of processes; the results do not depend on it.

    Returns:
        Per model and for the difference, the recall at each budget with its interval.
    """
    tasks = {}
    for budget, name in zip(settings.budgets, recall_metrics(settings), strict=True):
        recall = partial(suite.recall_at, budget=budget)
        tasks[MODEL, name] = Task(recall, fatal_only)
        tasks[KSI_MODEL, name] = Task(recall, ksi_model)
        tasks[DIFFERENCE, name] = Task(recall, fatal_only, ksi_model)
    found = intervals(ksi, tasks, settings, workers=workers)
    return {
        model: {name: asdict(found[model, name]) for name in recall_metrics(settings)}
        for model in (MODEL, KSI_MODEL, DIFFERENCE)
    }


def check_ksi_model(recalls: Mapping[str, Mapping[str, Any]], published: Mapping[str, Any]) -> None:
    """The KSI model's KSI recalls must be the ones ``validate_lightgbm`` published, exactly.

    Equal intervals show that the comparison uses the published model's scores, on the same
    collisions and resamples.

    Raises:
        StageError: If any recall or interval differs.
    """
    primary = published["primary"]["metrics"]
    if any(value != primary[name] for name, value in recalls[KSI_MODEL].items()):
        raise StageError("the KSI model's KSI recall is not the published one: rerun")


def _metrics(values: Mapping[str, Interval | None]) -> dict[str, dict[str, float] | None]:
    return {name: None if value is None else asdict(value) for name, value in values.items()}


def _calibration(choice: CalibrationChoice) -> dict[str, Any]:
    return {
        "method": choice.method,
        "platt_log_loss": choice.platt_log_loss,
        "isotonic_log_loss": choice.isotonic_log_loss,
    }


def fatal_subgroups(
    held_out: pd.DataFrame,
    y: Array,
    primary: Seeded,
    params: Params,
    config: subgroups.SubgroupConfig,
    *,
    workers: int = 1,
) -> dict[str, Any]:
    """The fatal-only model in protocol §8's groups, with the primary's metrics (ADR-0024).

    A group is reported with §8's minimum of collisions, and as many fatal ones as §8 asks of KSI
    ones.

    Args:
        held_out: The validation year's original rows.
        y: The year's fatal outcomes, in the same order.
        primary: The first seed's model.
        params: The pipeline's parameters.
        config: The groups.
        workers: The number of processes; the results do not depend on it.

    Returns:
        Per dimension: its label and its groups, each with its size, its fatal rate and metrics.
    """
    evaluation = params.evaluation
    year = subgroups.Year.of(
        y,
        primary.risk.values,
        primary.choice.cross_fitted,
        budget=evaluation.primary_alert_budget,
        bins=evaluation.calibration_bins,
    )
    found = subgroups.analyse(
        year,
        subgroups.splits_of(held_out, config),
        suite.Settings.from_params(params),
        budget=evaluation.primary_alert_budget,
        min_collisions=evaluation.subgroup_min_collisions,
        min_ksi=evaluation.subgroup_min_ksi,
        workers=workers,
    )
    # ``analyse`` counts the label it is given under its usual name. Here the label is fatal.
    names = {"ksi": "fatal", "ksi_rate": "fatal_rate"}
    labels = {name: item.label for name, item in config.dimensions.items()}
    labels[subgroups.ROAD_USERS] = config.road_users.label
    return {
        dimension: {
            "label": labels[dimension],
            "groups": {
                group: {names.get(key, key): value for key, value in entry.items()}
                for group, entry in groups.items()
            },
        }
        for dimension, groups in found.items()
    }


def run(
    features_path: Path,
    *,
    params: Params,
    allowlist: Allowlist,
    config: BoostingConfig,
    fatal_config: FatalConfig,
    subgroup_config: subgroups.SubgroupConfig,
    tuning_path: Path = DEFAULT_TUNING_PATH,
    primary_predictions_path: Path = PRIMARY_PREDICTIONS_PATH,
    primary_metrics_path: Path = PRIMARY_METRICS_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    workers: int = 1,
) -> dict[str, Any]:
    """Fit the fatal-only model and its baselines, compare them, and write ``metrics_path``.

    Args:
        features_path: The feature table.
        params: The pipeline's parameters.
        allowlist: The feature allowlist the gate checks.
        config: LightGBM's fixed settings, which must be the search's.
        fatal_config: The decision curve's range for this target.
        subgroup_config: Protocol §8's groups.
        tuning_path: The fatal-only search's record.
        primary_predictions_path: The primary model's saved predictions.
        primary_metrics_path: The primary model's published metrics.
        metrics_path: Where to write the output.
        workers: Processes for the bootstraps; the results do not depend on it.

    Returns:
        The output written.

    Raises:
        ValueError: If there is not exactly one validation year.
        StageError: If an input is not the one expected, or the KSI model's recall of KSI
            collisions is not the published one.
    """
    splits, evaluation = params.splits, params.evaluation
    if len(splits.validation_years) != 1:
        raise ValueError("the stage scores exactly one validation year")
    (year,) = splits.validation_years
    settings = suite.Settings.from_params(params)
    search = read_search(tuning_path, config=config, seed=params.seeds[0])
    best = search["best"]
    published = json.loads(primary_metrics_path.read_text(encoding="utf-8"))

    frame = read_years(features_path, [*splits.train_years, year])
    in_validation = (frame["collision_year"] == year).to_numpy()
    held_out = frame.loc[in_validation].reset_index(drop=True)
    ksi_model = subgroups.read_primary(primary_predictions_path, held_out, params)
    ksi = outcomes(held_out)
    rows = fatal_rows(frame)
    train = rows.loc[~in_validation].reset_index(drop=True)
    validation = rows.loc[in_validation].reset_index(drop=True)
    y = outcomes(validation)

    weighting, _ = refit.compare(
        train, validation, allowlist, config=config, best=best, seed=params.seeds[0]
    )
    chosen = Chosen(
        best=best,
        weighting=weighting["chosen"],
        weight=weighting["positive_weight"] if weighting["chosen"] == refit.WEIGHTED else None,
        pr_auc=weighting["pr_auc"][weighting["chosen"]],
    )
    seeded = fit_seeds(train, validation, allowlist, config=config, chosen=chosen, params=params)
    first = seeded[0]
    scored = score_baselines(train, validation, allowlist, params)

    recalls = ksi_recalls(ksi, first.risk.values, ksi_model.score, settings, workers=workers)
    check_ksi_model(recalls, published)
    compared = ("pr_auc", "roc_auc", *recall_metrics(settings))
    results, paired = suite.evaluate(
        y,
        {
            MODEL: first.predictions,
            **scored.predictions,
            KSI_MODEL: suite.Predictions(score=ksi_model.score, calibrated=None),
        },
        settings,
        comparisons=[suite.Comparison(MODEL, name, compared) for name in COMPARED],
        workers=workers,
    )
    dimensions = fatal_subgroups(held_out, y, first, params, subgroup_config, workers=workers)
    curves = curves_payload(
        year,
        y,
        first,
        scored.predictions["heuristic"].score,
        params.model_copy(
            update={
                "evaluation": evaluation.model_copy(
                    update={"decision_curve": fatal_config.decision_curve}
                )
            }
        ),
    )
    points = [point_estimates(y, item.predictions, settings) for item in seeded]
    befores = [suite.point_estimates(y, item.risk.values, settings) for item in seeded]
    payload = {
        "description": (
            "The fatal-only secondary model on the validation year (issue #19, ADR-0026, protocol "
            "section 3): LightGBM, the logistic regression and the prior rate trained on the label "
            "fatal or not, beside the rule heuristic and the primary KSI model, which ranks by its "
            "risk of KSI. Every metric is on the fatal "
            "label, except ksi_recall. The first seed is the fatal-only model compared. "
            "Descriptive, without a significance claim, and not scored on 2024 or 2025."
        ),
        "target": FATAL,
        "year": year,
        "collisions": int(y.size),
        "fatal": int(y.sum()),
        "fatal_rate": float(y.mean()),
        "ksi": int(ksi.sum()),
        "ksi_rate": float(ksi.mean()),
        "train": {
            "years": list(splits.train_years),
            "collisions": len(train),
            "fatal": int(train[LABEL].sum()),
        },
        "bootstrap": subgroups.bootstrap_settings(settings),
        "budgets": list(settings.budgets),
        "primary_alert_budget": evaluation.primary_alert_budget,
        "calibration_bins": evaluation.calibration_bins,
        "search": {key: search[key] for key in ("years", "collisions", "fatal")},
        "refit": {
            "trial": best["number"],
            "rounds": best["rounds"],
            "params": best["params"],
            **weighting,
        },
        "seeds": [item.seed for item in seeded],
        "models": {name: _metrics(values) for name, values in results.items()},
        "calibration": {name: _calibration(choice) for name, choice in scored.choices.items()},
        "by_seed": [
            {
                "seed": item.seed,
                "metrics": point,
                "before_calibration": before,
                "calibration": _calibration(item.choice),
            }
            for item, point, before in zip(seeded, points, befores, strict=True)
        ],
        "across_seeds": {"metrics": across(points), "before_calibration": across(befores)},
        "comparisons": {name: _metrics(values) for name, values in paired.items()},
        "ksi_recall": recalls,
        "calibration_curve": curves["calibration_curve"][LIGHTGBM],
        "decision_curve": {
            MODEL if name == LIGHTGBM else name: values
            for name, values in curves["decision_curve"].items()
        },
        "minimum": {
            "collisions": evaluation.subgroup_min_collisions,
            "fatal": evaluation.subgroup_min_ksi,
        },
        "dimensions": dimensions,
        "versions": {
            "lightgbm": version("lightgbm"),
            "scikit-learn": sklearn.__version__,
            "fairlearn": version("fairlearn"),
        },
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    # A NaN would be written as invalid JSON; refuse it instead.
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    metrics_path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Wrote %s", metrics_path)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``validate_fatal_lightgbm`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="processes for the bootstraps; the results do not depend on it",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        args.features,
        params=load_params(),
        allowlist=load_allowlist(),
        config=load_config(),
        fatal_config=load_fatal_config(),
        subgroup_config=subgroups.load_config(),
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
