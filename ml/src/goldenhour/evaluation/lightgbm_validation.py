"""LightGBM's five seeds on the validation year: the DVC ``validate_lightgbm`` stage (ADR-0021).

* Each seed of ``params.yaml`` refits the search's best trial on the training years (2019-2022)
  through the gate, with the refit's rounds and weighting choice (ADR-0019). Only the seed
  differs. The first seed's model must be the refit's: its validation-year PR-AUC must equal the
  refit record's exactly, or the stage stops.
* Each seed is calibrated on the validation year (2023) by protocol §5, with ADR-0013's code:
  isotonic or Platt by cross-fitted log loss, refit on all of 2023.
* Each seed's thresholds are the cut-offs of its refit calibrator's 2023 risk at each alert
  budget, with the tied fraction (protocol §6). They use no outcome.
* The first seed, the primary model (protocol §7), gets every metric with its bootstrap interval
  (ADR-0014), and paired differences with the heuristic and the logistic regression. Every seed
  gets point estimates, summarised by their mean and sample standard deviation.

Outputs:

* ``reports/metrics/lightgbm_validation.json``: the metrics and thresholds (DVC metrics);
* ``reports/tables/lightgbm_validation.md``: the results table, generated from that file only;
* ``reports/metrics/lightgbm_curves.json``: the first seed's calibration and decision curves;
* ``data/predictions/lightgbm_validation.parquet``: every seed's validation-year predictions;
* ``models/lightgbm_frozen.pkl``: the five models, calibrators and thresholds, frozen for the
  test run (protocol §10).

Only the training and validation years are read: :func:`read_years` filters the file as it
decodes it and fails on any other year.

Run with ``python -m goldenhour.evaluation.lightgbm_validation``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import sklearn

from goldenhour.evaluation import metrics, suite
from goldenhour.evaluation.calibration import CalibrationChoice, Calibrator, choose_calibrator
from goldenhour.evaluation.validation import (
    DECIMALS,
    LABEL,
    METHODS,
    MODELS,
    check_order_preserving,
    outcomes,
    read_years,
)
from goldenhour.evaluation.validation import DEFAULT_METRICS_PATH as BASELINES_METRICS_PATH
from goldenhour.evaluation.validation import (
    DEFAULT_PREDICTIONS_PATH as BASELINES_PREDICTIONS_PATH,
)
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.features.table import DEFAULT_FEATURES_PATH, select
from goldenhour.models import baselines, gate, refit
from goldenhour.models.boosting import Boosting, BoostingConfig, load_config
from goldenhour.models.frozen import FrozenLightGBM, FrozenSeed
from goldenhour.models.gate import fit, predict_risk
from goldenhour.params import DEFAULT_PARAMS_PATH, Params, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_validation.json"
DEFAULT_CURVES_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_curves.json"
DEFAULT_TABLE_PATH = REPO_ROOT / "reports" / "tables" / "lightgbm_validation.md"
DEFAULT_PREDICTIONS_PATH = REPO_ROOT / "data" / "predictions" / "lightgbm_validation.parquet"
DEFAULT_MODELS_PATH = REPO_ROOT / "models" / "lightgbm_frozen.pkl"

MODEL = "lightgbm"
"""The first seed's model in the bootstrap and the comparisons."""
COMPARED = ("heuristic", "logistic_regression")
"""The baselines the first seed is compared with (ADR-0021)."""
SD_DECIMALS = 4
"""Decimals of a standard deviation across seeds in the table, one more than :data:`DECIMALS`,
because the spread due to the seed alone is small. A spread that is near zero by construction,
such as that of a Platt-calibrated model's cross-fitted calibration slope, still shows as zero;
the table says why."""
LOG_LOSS_DECIMALS = 5
"""Decimals of the two calibrators' log losses in the table, so that their gap is visible."""


class StageError(RuntimeError):
    """An input or a result contradicts what the stage was built on: work stops (ADR-0021)."""


@dataclass(frozen=True)
class Chosen:
    """The refit's best trial and weighting, which every seed's fit reuses (ADR-0019)."""

    best: Mapping[str, Any]
    """The search's best trial: its ``number``, ``params`` and ``rounds``."""
    weighting: str
    weight: float | None
    """The positive class's weight if weighting was chosen; ``None`` otherwise."""
    pr_auc: float
    """The refit model's PR-AUC on the validation year, which the first seed must reproduce."""


def read_refit(
    record_path: Path, tuning_path: Path, *, config: BoostingConfig, seed: int
) -> Chosen:
    """The refit's choice, after checking it against the search and the current config.

    Raises:
        StageError: If the config or the first seed differs from the search's, or the refit's
            record is not of the search's best trial with the first seed.
    """
    search = json.loads(tuning_path.read_text(encoding="utf-8"))
    if search["config"] != config.model_dump(mode="json"):
        raise StageError("LightGBM's config differs from the search's: rerun the search")
    if search["seed"] != seed:
        raise StageError("the first seed differs from the search's: rerun the search")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    best = search["best"]
    refitted = (record["seed"], record["trial"], record["rounds"], record["params"])
    if refitted != (seed, best["number"], best["rounds"], best["params"]):
        raise StageError("the refit's record is not the search's best trial: rerun the refit")
    chosen = str(record["chosen"])
    weight = float(record["positive_weight"]) if chosen == refit.WEIGHTED else None
    return Chosen(best=best, weighting=chosen, weight=weight, pr_auc=record["pr_auc"][chosen])


def priority_levels(params: Params) -> dict[str, str]:
    """P1 and P2, each by the budget whose cut-off bounds it from below (ADR-0021, D2).

    P1 is the smallest alert budget (10%), P2 the primary budget (20%), and P3 the rest.

    Raises:
        ValueError: Unless the smallest budget is below the primary one.
    """
    evaluation = params.evaluation
    smallest, primary = min(evaluation.alert_budgets), evaluation.primary_alert_budget
    if not smallest < primary:
        raise ValueError("P1's budget must be below the primary budget, P2's")
    return {"P1": suite.budget_name(smallest), "P2": suite.budget_name(primary)}


def thresholds(
    calibrator: Calibrator, risk: gate.Risk, budgets: Sequence[float]
) -> dict[str, metrics.Cutoff]:
    """Each budget's cut-off on the refit calibrator's risk, and its tied fraction (§6).

    No outcome is used: the cut-offs are quantiles of the calibrated risk.
    """
    calibrated = gate.calibrate(calibrator, risk).values
    return {
        suite.budget_name(budget): metrics.budget_cutoff(calibrated, budget) for budget in budgets
    }


def collisions_at(
    calibrator: Calibrator, risk: gate.Risk, cutoffs: Mapping[str, metrics.Cutoff]
) -> dict[str, int]:
    """How many collisions sit exactly at each cut-off: the group its tied fraction splits.

    With a single collision there, the tied fraction is only the non-whole part of the budget's
    share of the year's collisions.
    """
    calibrated = gate.calibrate(calibrator, risk).values
    return {name: int(np.count_nonzero(calibrated == cut.score)) for name, cut in cutoffs.items()}


@dataclass(frozen=True, eq=False)
class Seeded:
    """One seed's model, its validation-year risk, its calibration and its thresholds."""

    seed: int
    model: Boosting
    risk: gate.Risk
    choice: CalibrationChoice
    thresholds: dict[str, metrics.Cutoff]
    at_cutoff: dict[str, int]
    """How many collisions sit exactly at each cut-off."""

    @property
    def predictions(self) -> suite.Predictions:
        """The uncalibrated score ranks; the cross-fitted predictions are the probabilities."""
        return suite.Predictions(score=self.risk.values, calibrated=self.choice.cross_fitted)


def fit_seeds(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    allowlist: Allowlist,
    *,
    config: BoostingConfig,
    chosen: Chosen,
    params: Params,
) -> list[Seeded]:
    """Fit, score, calibrate and threshold each seed's model, in ``params.yaml``'s order.

    Every fit and prediction goes through the gate, on the primary feature set.

    Raises:
        StageError: If the first seed's PR-AUC differs from the refit's, or a seed's model is
            constant, so that its calibration is only the year's KSI rate.
    """
    features, target = select(train, allowlist), train[LABEL].astype(bool)
    held_out, y = select(validation, allowlist), outcomes(validation)
    calibration = params.evaluation.calibration
    seeded: list[Seeded] = []
    for seed in params.seeds:
        settings = refit.settings(config, chosen.best, seed=seed, weight=chosen.weight)
        model = fit(Boosting(settings, int(chosen.best["rounds"])), features, target, allowlist)
        risk = predict_risk(model, held_out, allowlist)
        pr_auc = metrics.pr_auc(y, risk.values)
        if seed == params.seeds[0] and pr_auc != chosen.pr_auc:
            raise StageError(
                f"the first seed's PR-AUC {pr_auc!r} is not the refit's {chosen.pr_auc!r}"
            )
        choice = choose_calibrator(
            y,
            risk,
            folds=calibration.cv_folds,
            seed=params.seeds[0],
            epsilon=calibration.probability_epsilon,
        )
        if choice.method == "constant":
            raise StageError(f"seed {seed}'s model is constant")
        check_order_preserving(f"seed {seed}", choice.calibrator)
        cutoffs = thresholds(choice.calibrator, risk, params.evaluation.alert_budgets)
        at_cutoff = collisions_at(choice.calibrator, risk, cutoffs)
        seeded.append(Seeded(seed, model, risk, choice, cutoffs, at_cutoff))
        logger.info("seed %d: PR-AUC %.4f, calibrated by %s", seed, pr_auc, choice.method)
    return seeded


def common_folds(seeded: Sequence[Seeded]) -> npt.NDArray[np.int64]:
    """The calibration folds, which every seed shares: they depend only on the outcomes.

    Raises:
        StageError: If two seeds' folds differ.
    """
    first, *others = (item.choice.folds for item in seeded)
    if any(not np.array_equal(first, other) for other in others):
        raise StageError("the seeds' calibration folds differ: they depend only on the outcomes")
    return first


def baseline_scores(
    path: Path, validation: pd.DataFrame, y: npt.NDArray[np.float64], folds: npt.ArrayLike
) -> dict[str, npt.NDArray[np.float64]]:
    """The compared baselines' saved scores, matched to ``validation`` by ``collision_index``.

    Raises:
        StageError: Unless every collision is found once, with the same label and fold.
    """
    columns = ["collision_index", LABEL, "calibration_fold", *(f"{n}_score" for n in COMPARED)]
    saved = pd.read_parquet(path, columns=columns)
    matched = validation[["collision_index"]].merge(
        saved, on="collision_index", how="left", validate="one_to_one", indicator=True
    )
    if (matched.pop("_merge") != "both").any():
        raise StageError("a validation collision has no saved baseline prediction")
    if len(saved) != len(validation) or not np.array_equal(outcomes(matched), y):
        raise StageError("the baselines' saved predictions are not of the same collisions")
    if not np.array_equal(matched["calibration_fold"].to_numpy(), np.asarray(folds)):
        raise StageError("the baselines' calibration folds differ from LightGBM's")
    return {name: matched[f"{name}_score"].to_numpy(dtype=np.float64) for name in COMPARED}


def check_baseline_intervals(
    results: Mapping[str, suite.Results], saved: Mapping[str, Any]
) -> None:
    """The baselines' recomputed ranking intervals must be ``baselines.json``'s, exactly.

    Equal intervals show that the comparisons use the same collisions and resamples as the
    baselines' table (ADR-0021).

    Raises:
        StageError: If any interval differs.
    """
    for name in COMPARED:
        recomputed = {
            metric: asdict(value) for metric, value in results[name].items() if value is not None
        }
        stored = {metric: saved["models"][name]["metrics"][metric] for metric in recomputed}
        if recomputed != stored:
            raise StageError(f"{name}: the recomputed intervals differ from baselines.json's")


def point_estimates(
    y: npt.NDArray[np.float64], prediction: suite.Predictions, settings: suite.Settings
) -> dict[str, float]:
    """Every metric of one seed without an interval, in reporting order.

    The model is not constant: :func:`fit_seeds` refuses one, so every metric is defined.
    """
    if prediction.calibrated is None:  # pragma: no cover - every seed is calibrated
        raise StageError("a seed has no calibrated predictions")
    values = {
        name: float(metric(y, prediction.score))
        for name, metric in suite.ranking_metrics(settings.budgets).items()
    }
    for name, maybe in suite.probability_metrics(settings, constant=False).items():
        if maybe is None:  # pragma: no cover - constant=False defines every metric
            raise StageError(f"{name} is undefined")
        values[name] = float(maybe(y, prediction.calibrated))
    return values


def spread(values: Sequence[float]) -> dict[str, float]:
    """The mean and the sample standard deviation (n - 1) across seeds.

    Raises:
        ValueError: With fewer than two values.
    """
    if len(values) < 2:
        raise ValueError("a spread across seeds needs at least two seeds")
    array = np.asarray(values, dtype=np.float64)
    return {"mean": float(array.mean()), "sd": float(array.std(ddof=1))}


def across(per_seed: Sequence[Mapping[str, float | None]]) -> dict[str, dict[str, float]]:
    """Each metric's spread across seeds.

    Raises:
        StageError: If a metric is undefined for some seed.
    """
    spreads: dict[str, dict[str, float]] = {}
    for name in per_seed[0]:
        values = [entry[name] for entry in per_seed]
        defined = [value for value in values if value is not None]
        if len(defined) != len(values):
            raise StageError(f"{name} is undefined for a seed: is a model constant?")
        spreads[name] = spread(defined)
    return spreads


def _cutoff(value: metrics.Cutoff, at_cutoff: int) -> dict[str, float | int]:
    return {
        "score": value.score,
        "tied_fraction": value.tied_fraction,
        "collisions_at_cutoff": at_cutoff,
    }


def metrics_payload(
    year: int,
    y: npt.NDArray[np.float64],
    seeded: Sequence[Seeded],
    compared: Mapping[str, npt.NDArray[np.float64]],
    *,
    chosen: Chosen,
    params: Params,
    saved: Mapping[str, Any],
    workers: int,
) -> dict[str, Any]:
    """The metrics file: every reported number of the validation year (ADR-0021)."""
    settings = suite.Settings.from_params(params)
    primary = seeded[0]
    models = {MODEL: primary.predictions} | {
        name: suite.Predictions(score=score, calibrated=None) for name, score in compared.items()
    }
    budget = suite.budget_name(params.evaluation.primary_alert_budget)
    comparisons = tuple(
        suite.Comparison(MODEL, name, (f"recall_at_{budget}", "pr_auc")) for name in COMPARED
    )
    results, paired = suite.evaluate(y, models, settings, comparisons=comparisons, workers=workers)
    check_baseline_intervals(results, saved)
    points = [point_estimates(y, item.predictions, settings) for item in seeded]
    befores = [suite.point_estimates(y, item.risk.values, settings) for item in seeded]
    by_seed = [
        {
            "seed": item.seed,
            "metrics": point,
            "before_calibration": before,
            "calibration": {
                "method": item.choice.method,
                "platt_log_loss": item.choice.platt_log_loss,
                "isotonic_log_loss": item.choice.isotonic_log_loss,
            },
            "thresholds": {
                name: _cutoff(cut, item.at_cutoff[name]) for name, cut in item.thresholds.items()
            },
        }
        for item, point, before in zip(seeded, points, befores, strict=True)
    ]
    return {
        "description": (
            "LightGBM refit on the training years once per seed with the search's best trial, "
            "calibrated and thresholded on the validation year (protocol sections 5 to 7, "
            "ADR-0021). The first seed is the primary model."
        ),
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
        "refit": {
            "trial": chosen.best["number"],
            "rounds": chosen.best["rounds"],
            "weighting": chosen.weighting,
        },
        "seeds": [item.seed for item in seeded],
        "primary": {
            "seed": primary.seed,
            "metrics": {
                metric: None if value is None else asdict(value)
                for metric, value in results[MODEL].items()
            },
        },
        "by_seed": by_seed,
        "across_seeds": {
            "metrics": across(points),
            "before_calibration": across(befores),
        },
        "comparisons": {
            name: {metric: asdict(value) for metric, value in intervals.items()}
            for name, intervals in paired.items()
        },
        "priority_levels": priority_levels(params),
        "versions": {"lightgbm": version("lightgbm"), "scikit-learn": sklearn.__version__},
    }


def curves_payload(
    year: int,
    y: npt.NDArray[np.float64],
    primary: Seeded,
    heuristic: npt.NDArray[np.float64],
    params: Params,
) -> dict[str, Any]:
    """The first seed's curves (its cross-fitted predictions), for the figures of #18."""
    grid = params.evaluation.decision_curve.thresholds()
    calibrated = primary.choice.cross_fitted
    curve = metrics.calibration_curve(y, calibrated, params.evaluation.calibration_bins)
    rule = heuristic >= baselines.DECISION_RULE_MIN_SCORE
    return {
        "year": year,
        "seed": primary.seed,
        "calibration_curve": {
            MODEL: {
                "count": curve.count.tolist(),
                "predicted": curve.predicted.tolist(),
                "observed": curve.observed.tolist(),
            }
        },
        "decision_curve": {
            "thresholds": list(grid),
            MODEL: metrics.decision_curve(y, calibrated, grid).tolist(),
            "heuristic": [metrics.net_benefit(y, rule.astype(np.float64), t) for t in grid],
            "treat_all": [metrics.net_benefit(y, np.ones_like(y), t) for t in grid],
            "treat_none": [0.0 for _ in grid],
        },
    }


def _number(value: float, decimals: int = DECIMALS) -> str:
    """``value`` to ``decimals`` places, never as a negative zero."""
    return f"{round(value, decimals) + 0.0:.{decimals}f}"


def _interval(value: Mapping[str, float]) -> str:
    estimate, lower, upper = (_number(value[key]) for key in ("estimate", "lower", "upper"))
    return f"{estimate} ({lower} to {upper})"


def _spread(value: Mapping[str, float]) -> str:
    return f"{_number(value['mean'])} ± {_number(value['sd'], SD_DECIMALS)}"


def _rows(payload: Mapping[str, Any], columns: Mapping[str, str]) -> list[str]:
    primary = payload["primary"]["metrics"]
    spreads = payload["across_seeds"]["metrics"]
    return [
        f"| Metric | First seed (95% CI) | {len(payload['seeds'])} seeds, mean ± sd |",
        "|---|---|---|",
        *(
            f"| {label} | {_interval(primary[key])} | {_spread(spreads[key])} |"
            for key, label in columns.items()
        ),
    ]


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
    refit_ = payload["refit"]
    seeds = payload["seeds"]
    levels = payload["priority_levels"]
    before = payload["across_seeds"]["before_calibration"]
    first = payload["by_seed"][0]
    rank = 1 + sum(
        entry["metrics"]["pr_auc"] > first["metrics"]["pr_auc"] for entry in payload["by_seed"]
    )
    methods = {entry["calibration"]["method"] for entry in payload["by_seed"]}
    spread_too = (
        ", and so is their spread across seeds, since every seed is Platt-calibrated"
        if methods == {"platt"}
        else ""
    )
    lines = [
        f"# LightGBM on the validation year ({payload['year']})",
        "",
        "Generated by `python -m goldenhour.evaluation.lightgbm_validation` from "
        "`reports/metrics/lightgbm_validation.json`; do not edit by hand.",
        "",
        f"{payload['collisions']:,} collisions, of which {payload['ksi']:,} KSI "
        f"({payload['ksi_rate']:.1%}). LightGBM is refit on the training years with the "
        f"search's best trial (trial {refit_['trial']}, {refit_['rounds']} rounds, "
        f"{refit_['weighting']}) once per seed ({', '.join(str(s) for s in seeds)}); only the "
        "seed differs. The first seed's model is the primary model (protocol §7). Its "
        f"estimates come with their {level}% percentile bootstrap intervals "
        f"({bootstrap['resamples']:,} resamples of the year's collisions, seed "
        f"{bootstrap['seed']}), the same resamples as the baselines' table. Next to them is "
        f"the mean ± sd of the {len(seeds)} seeds' estimates: the sd is the spread due to the "
        "seed alone, not a sampling interval. ADR-0014 says which predictions each metric uses.",
        "",
        "The search (on 2022) and the refit used the first seed, so the hyperparameters and the "
        "number of rounds were chosen with that seed's fits; the other seeds reuse them. On this "
        f"year the first seed's PR-AUC ranks {rank} of {len(seeds)} (1 is the highest).",
        "",
        "These results are slightly optimistic: the class weighting (ADR-0019) and each seed's "
        "calibration method were chosen on this year. The intervals resample collisions only. "
        "They hold the fitted models and the calibrators fixed, and ignore clustering by police "
        "force and over time, so they are likely too narrow (protocol §7).",
        "",
        "## Ranking (uncalibrated score)",
        "",
        *_rows(payload, ranking),
        "",
        "## Alerts at matched budgets (the model flags its top share of the year)",
        "",
        *_rows(payload, alerts),
        "",
        "## Probability and calibration (cross-fitted calibrated predictions)",
        "",
        *_rows(payload, probability),
        "",
        "Platt scaling fits an intercept and a slope on logit(p), so a Platt-calibrated seed's "
        "cross-fitted calibration intercept and slope are close to 0 and 1 by construction"
        f"{spread_too}: there they do not measure how well the model is calibrated. The table "
        "before calibration shows how far the training years' fit was off. ECE is a mean of "
        "absolute gaps, so sampling noise only adds to it: the estimate and its interval are "
        "biased upward.",
        "",
        "## Calibration method per seed (pooled cross-fitted log loss)",
        "",
        "| Seed | Method | Platt scaling | Isotonic regression |",
        "|---|---|---|---|",
        *(
            f"| {entry['seed']} | {METHODS[entry['calibration']['method']]} | "
            f"{_number(entry['calibration']['platt_log_loss'], LOG_LOSS_DECIMALS)} | "
            f"{_number(entry['calibration']['isotonic_log_loss'], LOG_LOSS_DECIMALS)} |"
            for entry in payload["by_seed"]
        ),
        "",
        "## Before calibration (diagnostic, the training years' fit applied unchanged)",
        "",
        f"| Metric | First seed | {len(seeds)} seeds, mean ± sd |",
        "|---|---|---|",
        *(
            f"| {label} | {_number(first['before_calibration'][key])} | {_spread(before[key])} |"
            for key, label in probability.items()
        ),
        "",
        "## Descriptive comparisons with the baselines (first seed, paired bootstrap)",
        "",
        "Not the protocol's primary comparison, which is on the test year (§7); no significance "
        "claim is made. The baselines' own results are in `baselines_validation.md`.",
        "",
        "| Difference | Metric | Estimate |",
        "|---|---|---|",
        *(
            f"| LightGBM minus {MODELS[difference.split('_minus_')[1]].lower()} | "
            f"{(ranking | alerts)[metric]} | {_interval(value)} |"
            for difference, intervals in payload["comparisons"].items()
            for metric, value in intervals.items()
        ),
        "",
        "## Thresholds frozen for later years (refit calibrator's risk)",
        "",
        "Each cut-off flags its budget's share of the year by construction, so no metric is "
        "reported at it here (ADR-0014). The collisions at a cut-off are flagged with the tied "
        "fraction, the share of them the budget still needs. With one collision there, the "
        "fraction is only the non-whole part of the budget's share of the year's collisions. "
        f"Priority levels (ADR-0021): P1 above the {levels['P1']}% cut-off, P2 above the "
        f"{levels['P2']}% cut-off and not P1, P3 the rest.",
        "",
        "| Seed | "
        + " | ".join(f"{b}% cut-off (collisions at it; tied fraction)" for b in budgets)
        + " |",
        "|---|" + "---|" * len(budgets),
        *(
            f"| {entry['seed']} | "
            + " | ".join(
                f"{_number(entry['thresholds'][b]['score'])} "
                f"({entry['thresholds'][b]['collisions_at_cutoff']:,}; "
                f"{_number(entry['thresholds'][b]['tied_fraction'])})"
                for b in budgets
            )
            + " |"
            for entry in payload["by_seed"]
        ),
        "",
    ]
    return "\n".join(lines)


def predictions_frame(
    validation: pd.DataFrame, seeded: Sequence[Seeded], folds: npt.ArrayLike
) -> pd.DataFrame:
    """Every seed's validation-year predictions, with the collision's key, label and fold."""
    frame = validation.loc[:, ["collision_index", "collision_year", LABEL]].copy()
    frame["calibration_fold"] = np.asarray(folds)
    for item in seeded:
        frame[f"seed_{item.seed}_score"] = item.risk.values
        frame[f"seed_{item.seed}_calibrated"] = item.choice.cross_fitted
    return frame


def frozen(seeded: Sequence[Seeded], params: Params) -> FrozenLightGBM:
    """The five seeds' models, refit calibrators and thresholds, for the test run (§10)."""
    return FrozenLightGBM(
        seeds=tuple(
            FrozenSeed(
                seed=item.seed,
                model=item.model,
                calibrator=item.choice.calibrator,
                thresholds=dict(item.thresholds),
            )
            for item in seeded
        ),
        priority_levels=priority_levels(params),
        lightgbm_version=version("lightgbm"),
        sklearn_version=sklearn.__version__,
    )


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Wrote %s", path)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    # A NaN would be written as invalid JSON; refuse it instead.
    _write_text(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")


def run(
    features_path: Path,
    *,
    params: Params,
    allowlist: Allowlist,
    config: BoostingConfig,
    record_path: Path = refit.DEFAULT_RECORD_PATH,
    tuning_path: Path = refit.DEFAULT_TUNING_PATH,
    baselines_predictions_path: Path = BASELINES_PREDICTIONS_PATH,
    baselines_metrics_path: Path = BASELINES_METRICS_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    curves_path: Path = DEFAULT_CURVES_PATH,
    table_path: Path = DEFAULT_TABLE_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    models_path: Path = DEFAULT_MODELS_PATH,
    workers: int = 1,
) -> dict[str, Any]:
    """Fit, calibrate, threshold and score the five seeds, and write every output.

    The records are checked before any data is read.

    Returns:
        The metrics written to ``metrics_path``.
    """
    splits = params.splits
    if len(splits.validation_years) != 1:
        raise ValueError("the stage scores exactly one validation year")
    (year,) = splits.validation_years
    chosen = read_refit(record_path, tuning_path, config=config, seed=params.seeds[0])
    saved = json.loads(baselines_metrics_path.read_text(encoding="utf-8"))
    frame = read_years(features_path, [*splits.train_years, year])
    train = frame[frame["collision_year"] != year].reset_index(drop=True)
    validation = frame[frame["collision_year"] == year].reset_index(drop=True)
    y = outcomes(validation)
    seeded = fit_seeds(train, validation, allowlist, config=config, chosen=chosen, params=params)
    folds = common_folds(seeded)
    compared = baseline_scores(baselines_predictions_path, validation, y, folds)
    payload = metrics_payload(
        year, y, seeded, compared, chosen=chosen, params=params, saved=saved, workers=workers
    )
    _write_json(metrics_path, payload)
    _write_json(curves_path, curves_payload(year, y, seeded[0], compared["heuristic"], params))
    _write_text(table_path, results_table(payload))
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_frame(validation, seeded, folds).to_parquet(predictions_path, index=False)
    models_path.parent.mkdir(parents=True, exist_ok=True)
    with models_path.open("wb") as handle:
        pickle.dump(frozen(seeded, params), handle, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Wrote %s and %s", predictions_path, models_path)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``validate_lightgbm`` stage)."""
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
        config=load_config(),
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
