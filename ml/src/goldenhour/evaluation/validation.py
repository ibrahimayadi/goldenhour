"""The three baselines on the validation year: the DVC ``validate_baselines`` stage (issue #12).

* The prior rate and the logistic regression are fitted on the training years through the gate.
  The heuristic is not fitted (ADR-0012).
* The two probabilistic baselines are calibrated on the validation year (protocol §5, ADR-0013).
* Every metric of protocol §6 is reported with its bootstrap interval (§7), following ADR-0014.
  The ranking metrics use each model's uncalibrated score. The probability metrics use the
  cross-fitted calibrated predictions.

Outputs:

* ``reports/metrics/baselines.json``: the metrics (DVC metrics);
* ``reports/tables/baselines_validation.md``: the results table, generated from that file only;
* ``reports/metrics/baselines_curves.json``: the calibration and decision curves, for the figures;
* ``data/predictions/baselines_validation.parquet``: every validation-year prediction;
* ``models/baselines.pkl``: the fitted baselines and their refit calibrators, frozen for the test
  run (protocol §10).

Only the training and validation years are read. The parquet reader applies a year filter, so
the drift year's rows are dropped as the file is decoded and never reach the stage.
No 2024 collision, vehicle or casualty record was ever stored (ADR-0005).

Run with ``python -m goldenhour.evaluation.validation``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import sklearn

from goldenhour.evaluation import metrics, suite
from goldenhour.evaluation.bootstrap import Interval
from goldenhour.evaluation.calibration import (
    CalibrationChoice,
    Calibrator,
    Platt,
    choose_calibrator,
)
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.features.table import DEFAULT_FEATURES_PATH, select
from goldenhour.models import baselines
from goldenhour.models.gate import fit, predict_risk
from goldenhour.params import DEFAULT_PARAMS_PATH, Params, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "baselines.json"
DEFAULT_CURVES_PATH = REPO_ROOT / "reports" / "metrics" / "baselines_curves.json"
DEFAULT_TABLE_PATH = REPO_ROOT / "reports" / "tables" / "baselines_validation.md"
DEFAULT_PREDICTIONS_PATH = REPO_ROOT / "data" / "predictions" / "baselines_validation.parquet"
DEFAULT_MODELS_PATH = REPO_ROOT / "models" / "baselines.pkl"

LABEL = "ksi"
"""The primary target: recorded KSI (protocol §3)."""
MODELS = {
    "prior_rate": "Prior rate",
    "heuristic": "Rule heuristic",
    "logistic_regression": "Logistic regression",
}
"""Each baseline's key and display name, in the order of every table."""
METHODS = {
    "constant": "constant (the year's KSI rate)",
    "platt": "Platt scaling",
    "isotonic": "isotonic regression",
}
"""Each calibration method's name in the results table."""
DECIMALS = 3
"""Decimals shown in the results table; the metrics file keeps full precision."""


def comparison(params: Params) -> suite.Comparison:
    """The one descriptive comparison on the validation year (ADR-0014).

    The logistic regression minus the heuristic, in recall at the primary budget and in PR-AUC.
    """
    budget = suite.budget_name(params.evaluation.primary_alert_budget)
    return suite.Comparison("logistic_regression", "heuristic", (f"recall_at_{budget}", "pr_auc"))


def read_years(path: Path, years: Collection[int]) -> pd.DataFrame:
    """The feature table's rows for ``years`` only, ordered by year and ``collision_index``.

    The calibration folds depend on the order of the rows, so the order is fixed (ADR-0013).

    Raises:
        RuntimeError: If another year is read, or one of ``years`` has no rows.
    """
    frame = pd.read_parquet(path, filters=[("collision_year", "in", sorted(years))])
    found = set(frame["collision_year"].unique().tolist())
    if found != set(years):
        raise RuntimeError(f"expected the years {sorted(years)}, read {sorted(found)}")
    ordered = frame.sort_values(["collision_year", "collision_index"], kind="stable")
    return ordered.reset_index(drop=True)


def outcomes(frame: pd.DataFrame) -> npt.NDArray[np.float64]:
    """The label as 0/1 floats."""
    return np.asarray(frame[LABEL].astype(bool), dtype=np.float64)


@dataclass(frozen=True)
class Scored:
    """Every baseline's validation-year predictions, and how each was calibrated."""

    predictions: dict[str, suite.Predictions]
    choices: dict[str, CalibrationChoice]
    iterations: int
    frozen: baselines.FrozenBaselines


def check_order_preserving(name: str, calibrator: Calibrator) -> None:
    """Refuse a calibrator that reverses the ranking.

    ADR-0014 relies on calibration keeping the order of the collisions: the refit calibrator
    ranks the test and drift years. Isotonic regression is non-decreasing by construction;
    Platt scaling keeps the order only with a positive slope.

    Raises:
        RuntimeError: If ``calibrator`` is Platt scaling with a slope that is not positive.
    """
    if isinstance(calibrator, Platt) and calibrator.slope <= 0:
        raise RuntimeError(
            f"the {name} calibrator reverses the ranking: Platt slope {calibrator.slope}"
        )


def score_baselines(
    train: pd.DataFrame, validation: pd.DataFrame, allowlist: Allowlist, params: Params
) -> Scored:
    """Fit on ``train``, predict and calibrate on ``validation``.

    Every fit and prediction goes through the gate, on the primary feature set (ADR-0014).
    """
    features, target = select(train, allowlist), train[LABEL].astype(bool)
    held_out, y = select(validation, allowlist), outcomes(validation)
    prior = fit(baselines.prior_rate(), features, target, allowlist)
    regression = fit(
        baselines.logistic_regression(
            baselines.feature_kinds(features),
            params.baselines.logistic_regression_c,
            params.baselines.logistic_regression_max_iter,
        ),
        features,
        target,
        allowlist,
    )
    settings = params.evaluation.calibration
    choices: dict[str, CalibrationChoice] = {}
    predictions: dict[str, suite.Predictions] = {}
    for name, model in (("prior_rate", prior), ("logistic_regression", regression)):
        risk = predict_risk(model, held_out, allowlist)
        choice = choose_calibrator(
            y,
            risk,
            folds=settings.cv_folds,
            seed=params.seeds[0],
            epsilon=settings.probability_epsilon,
        )
        check_order_preserving(name, choice.calibrator)
        choices[name] = choice
        predictions[name] = suite.Predictions(score=risk.values, calibrated=choice.cross_fitted)
    heuristic = baselines.heuristic_score(
        held_out, allowlist, params.baselines.heuristic_min_speed_limit_mph
    )
    predictions["heuristic"] = suite.Predictions(
        score=heuristic.astype(np.float64), calibrated=None
    )
    return Scored(
        predictions={name: predictions[name] for name in MODELS},
        choices=choices,
        iterations=int(regression[-1].n_iter_[0]),
        frozen=baselines.FrozenBaselines(
            prior_rate=prior,
            prior_rate_calibrator=choices["prior_rate"].calibrator,
            logistic_regression=regression,
            logistic_regression_calibrator=choices["logistic_regression"].calibrator,
            min_speed_limit=params.baselines.heuristic_min_speed_limit_mph,
            sklearn_version=sklearn.__version__,
        ),
    )


def score_distribution(y: npt.NDArray[np.float64], score: npt.ArrayLike) -> list[dict[str, Any]]:
    """For each heuristic score, its collisions, their share, and their KSI count and rate.

    Raises:
        RuntimeError: If a score lies outside 0 to the heuristic's maximum, which the counts
            would otherwise leave out.
    """
    scores = np.asarray(score, dtype=np.int64)
    if scores.min() < 0 or scores.max() > baselines.HEURISTIC_MAX_SCORE:
        raise RuntimeError(f"heuristic scores outside 0-{baselines.HEURISTIC_MAX_SCORE}")
    rows = []
    for value in range(baselines.HEURISTIC_MAX_SCORE + 1):
        chosen = scores == value
        count = int(chosen.sum())
        ksi = int(y[chosen].sum())
        rows.append(
            {
                "score": value,
                "collisions": count,
                "share": count / scores.size,
                "ksi": ksi,
                "ksi_rate": ksi / count if count else None,
            }
        )
    return rows


def _interval(value: Interval | None) -> dict[str, float] | None:
    return None if value is None else asdict(value)


def metrics_payload(
    year: int, y: npt.NDArray[np.float64], scored: Scored, params: Params, workers: int
) -> dict[str, Any]:
    """The metrics file: every reported number of the validation year (ADR-0014)."""
    settings = suite.Settings.from_params(params)
    results, paired = suite.evaluate(
        y, scored.predictions, settings, comparisons=(comparison(params),), workers=workers
    )
    models: dict[str, Any] = {}
    for name in MODELS:
        entry: dict[str, Any] = {
            "metrics": {metric: _interval(value) for metric, value in results[name].items()}
        }
        prediction = scored.predictions[name]
        if name in scored.choices:
            choice = scored.choices[name]
            entry["calibration"] = {
                "method": choice.method,
                "platt_log_loss": choice.platt_log_loss,
                "isotonic_log_loss": choice.isotonic_log_loss,
            }
            entry["before_calibration"] = suite.point_estimates(y, prediction.score, settings)
        models[name] = entry
    models["heuristic"]["score_distribution"] = score_distribution(
        y, scored.predictions["heuristic"].score
    )
    models["logistic_regression"]["solver"] = {
        "iterations": scored.iterations,
        "max_iterations": params.baselines.logistic_regression_max_iter,
    }
    return {
        "year": year,
        "collisions": int(y.size),
        "ksi": int(y.sum()),
        "ksi_rate": float(y.mean()),
        "bootstrap": {
            "resamples": settings.resamples,
            "confidence": settings.confidence,
            "seed": settings.seed,
        },
        "budgets": list(settings.budgets),
        "primary_alert_budget": params.evaluation.primary_alert_budget,
        "models": models,
        "comparisons": {
            name: {metric: asdict(value) for metric, value in intervals.items()}
            for name, intervals in paired.items()
        },
    }


def curves_payload(
    year: int, y: npt.NDArray[np.float64], scored: Scored, params: Params
) -> dict[str, Any]:
    """The curves behind the figures (ADR-0014): no intervals, and nothing for the prior."""
    grid = params.evaluation.decision_curve.thresholds()
    regression = scored.predictions["logistic_regression"].calibrated
    if regression is None:  # pragma: no cover - the regression is always calibrated
        raise RuntimeError("the logistic regression has no calibrated predictions")
    curve = metrics.calibration_curve(y, regression, params.evaluation.calibration_bins)
    rule = scored.predictions["heuristic"].score >= baselines.DECISION_RULE_MIN_SCORE
    return {
        "year": year,
        "calibration_curve": {
            "logistic_regression": {
                "count": curve.count.tolist(),
                "predicted": curve.predicted.tolist(),
                "observed": curve.observed.tolist(),
            }
        },
        "decision_curve": {
            "thresholds": list(grid),
            "logistic_regression": metrics.decision_curve(y, regression, grid).tolist(),
            "heuristic": [metrics.net_benefit(y, rule.astype(np.float64), t) for t in grid],
            "treat_all": [metrics.net_benefit(y, np.ones_like(y), t) for t in grid],
            "treat_none": [0.0 for _ in grid],
        },
    }


def _number(value: float) -> str:
    """``value`` to :data:`DECIMALS` places, never as a negative zero."""
    return f"{round(value, DECIMALS) + 0.0:.{DECIMALS}f}"


def _cell(value: Mapping[str, float] | None, *, constant: bool) -> str:
    if value is None:
        return "undefined (constant model)" if constant else "n/a (not a probability)"
    estimate, lower, upper = (_number(value[key]) for key in ("estimate", "lower", "upper"))
    return f"{estimate} ({lower} to {upper})"


def _table(
    payload: Mapping[str, Any], columns: Mapping[str, str], *, block: str = "metrics"
) -> list[str]:
    lines = [
        "| Model | " + " | ".join(columns.values()) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for name, display in MODELS.items():
        model = payload["models"][name]
        constant = model.get("calibration", {}).get("method") == "constant"
        values = model.get(block)
        if values is None:
            cells = ["n/a (not a probability)"] * len(columns)
        elif block == "metrics":
            cells = [_cell(values.get(key), constant=constant) for key in columns]
        else:
            cells = [
                "undefined (constant model)" if values[key] is None else _number(values[key])
                for key in columns
            ]
        lines.append(f"| {display} | " + " | ".join(cells) + " |")
    return lines


def results_table(payload: Mapping[str, Any]) -> str:
    """The results table in Markdown, generated from the metrics file alone."""
    budgets = [suite.budget_name(b) for b in payload["budgets"]]
    ranking = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC"}
    alerts = {f"recall_at_{b}": f"Recall at {b}%" for b in budgets} | {
        f"precision_at_{b}": f"Precision at {b}%" for b in budgets
    }
    probability = {
        "brier": "Brier score",
        "log_loss": "Log loss",
        "calibration_intercept": "Calibration intercept",
        "calibration_slope": "Calibration slope",
        "ece": "ECE",
    }
    bootstrap = payload["bootstrap"]
    level = round(bootstrap["confidence"] * 100)
    year = payload["year"]
    regression = payload["models"]["logistic_regression"]
    lines = [
        f"# Baselines on the validation year ({year})",
        "",
        "Generated by `python -m goldenhour.evaluation.validation` from "
        "`reports/metrics/baselines.json`; do not edit by hand.",
        "",
        f"{payload['collisions']:,} collisions, of which {payload['ksi']:,} KSI "
        f"({payload['ksi_rate']:.1%}). Each estimate comes with its {level}% percentile "
        f"bootstrap interval ({bootstrap['resamples']:,} resamples of the year's collisions, "
        f"seed {bootstrap['seed']}), except in the table before calibration, which has point "
        "estimates only, and in the score distribution, which counts collisions. ADR-0014 says "
        "which predictions each metric uses.",
        "",
        "The intervals resample collisions only. They hold the fitted models and the "
        "calibrators fixed, and ignore clustering by police force and over time, so they are "
        "likely too narrow (protocol §7).",
        "",
        "PR-AUC is the expected average precision under random tie-breaking (ADR-0014). For a "
        "score with many ties, such as the heuristic's four values, it differs from "
        "scikit-learn's `average_precision_score`, which takes each tied group's precision "
        "at its end. The prior rate ties every collision, so its ROC-AUC and its recall at "
        "each budget are the no-skill values in every resample: hence their zero-width "
        "intervals.",
        "",
        "## Ranking (each model's uncalibrated score)",
        "",
        *_table(payload, ranking),
        "",
        "## Alerts at matched budgets (each model flags its top share of the year)",
        "",
        *_table(payload, alerts),
        "",
        "## Probability and calibration (cross-fitted calibrated predictions)",
        "",
        *_table(payload, probability),
        "",
        "Calibration method: "
        + "; ".join(
            f"{MODELS[name]}, {METHODS[payload['models'][name]['calibration']['method']]}"
            for name in MODELS
            if "calibration" in payload["models"][name]
        )
        + ". Platt scaling fits an intercept and a slope on logit(p), so a Platt-calibrated "
        "model's cross-fitted intercept and slope are close to 0 and 1 by construction, and "
        "the prior's cross-fitted predictions are leave-fold-out KSI rates, so its intercept "
        "is close to 0 by construction too; the "
        "rows before calibration show how far the training years' fit was off. ECE is a mean "
        "of absolute gaps, so sampling noise only adds to it: the estimate and its interval "
        "are biased upward, and the interval can exclude 0 even for a perfectly calibrated "
        "model.",
        "",
        "## Before calibration (diagnostic, the training years' fit applied unchanged)",
        "",
        *_table(payload, probability, block="before_calibration"),
        "",
        "## Rule heuristic: score distribution",
        "",
        "| Score | Collisions | Share | KSI | KSI rate |",
        "|---|---|---|---|---|",
        *(
            f"| {row['score']} | {row['collisions']:,} | {row['share']:.1%} | {row['ksi']:,} | "
            + ("n/a" if row["ksi_rate"] is None else f"{row['ksi_rate']:.1%}")
            + " |"
            for row in payload["models"]["heuristic"]["score_distribution"]
        ),
        "",
        "## Descriptive comparison (paired bootstrap; not the protocol's primary comparison)",
        "",
        "| Difference | Metric | Estimate |",
        "|---|---|---|",
        *(
            f"| {difference.replace('_minus_', ' minus ').replace('_', ' ').capitalize()} | "
            f"{(ranking | alerts)[metric]} | {_cell(value, constant=False)} |"
            for difference, intervals in payload["comparisons"].items()
            for metric, value in intervals.items()
        ),
        "",
        f"The logistic regression's solver converged in {regression['solver']['iterations']} "
        f"iterations (limit {regression['solver']['max_iterations']}).",
        "",
    ]
    return "\n".join(lines)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Wrote %s", path)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    # A NaN would be written as invalid JSON; refuse it instead.
    _write_text(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")


def predictions_frame(validation: pd.DataFrame, scored: Scored) -> pd.DataFrame:
    """Every validation-year prediction, with the collision's key, label and calibration fold."""
    folds = {name: choice.folds for name, choice in scored.choices.items()}
    first, *others = folds.values()
    if any(not np.array_equal(first, other) for other in others):
        raise RuntimeError("the calibrators' folds differ: they depend only on the outcomes")
    frame = validation.loc[:, ["collision_index", "collision_year", LABEL]].copy()
    frame["calibration_fold"] = first
    for name, prediction in scored.predictions.items():
        frame[f"{name}_score"] = prediction.score
        if prediction.calibrated is not None:
            frame[f"{name}_calibrated"] = prediction.calibrated
    return frame


def run(
    features_path: Path,
    *,
    params: Params,
    allowlist: Allowlist,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    curves_path: Path = DEFAULT_CURVES_PATH,
    table_path: Path = DEFAULT_TABLE_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    models_path: Path = DEFAULT_MODELS_PATH,
    workers: int = 1,
) -> dict[str, Any]:
    """Fit, calibrate and score the baselines, and write every output.

    Returns:
        The metrics written to ``metrics_path``.
    """
    splits = params.splits
    if len(splits.validation_years) != 1:
        raise ValueError("the validation stage scores exactly one validation year")
    (year,) = splits.validation_years
    frame = read_years(features_path, [*splits.train_years, year])
    train = frame[frame["collision_year"] != year].reset_index(drop=True)
    validation = frame[frame["collision_year"] == year].reset_index(drop=True)
    y = outcomes(validation)
    scored = score_baselines(train, validation, allowlist, params)
    payload = metrics_payload(year, y, scored, params, workers)
    _write_json(metrics_path, payload)
    _write_json(curves_path, curves_payload(year, y, scored, params))
    _write_text(table_path, results_table(payload))
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_frame(validation, scored).to_parquet(predictions_path, index=False)
    models_path.parent.mkdir(parents=True, exist_ok=True)
    with models_path.open("wb") as handle:
        pickle.dump(scored.frozen, handle, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Wrote %s and %s", predictions_path, models_path)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``validate_baselines`` stage)."""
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
    run(args.features, params=load_params(), allowlist=load_allowlist(), workers=args.workers)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
