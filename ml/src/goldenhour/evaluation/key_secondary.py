"""The key secondary analysis on the validation year: the ``key_secondary_lightgbm`` stage.

Issue #61, ADR-0025, protocol §3. It repeats the protocol's primary comparison (§7), LightGBM minus
the rule heuristic in KSI recall at the primary alert budget, among the collisions in injury-based
periods only. There the recorded label is almost exactly DfT's adjusted one, so an advantage of the
model cannot come from telling the two kinds of recording system apart.

* **Injury-based periods** are the ``reporting_regime`` feature: DfT's adoption dates, as
  published (decision J). They are S1's group.
* **The budget and the resamples are the group's own.** Each model flags the top share of the
  group, whatever share of the year's alerts falls in it, and the bootstrap resamples the group.
* **Saved predictions are read.** No model is loaded, fitted or changed. Both models are ranked by
  their uncalibrated scores (ADR-0014).

The same function first repeats the comparison on the whole year, which must give the published
estimates and intervals exactly, or the stage stops. The result is descriptive (§7) and changes no
development decision.

Output: ``reports/metrics/lightgbm_key_secondary.json``.

Run with ``python -m goldenhour.evaluation.key_secondary``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from goldenhour.evaluation import suite
from goldenhour.evaluation.lightgbm_validation import DEFAULT_METRICS_PATH as PRIMARY_METRICS_PATH
from goldenhour.evaluation.lightgbm_validation import (
    DEFAULT_PREDICTIONS_PATH as PRIMARY_PREDICTIONS_PATH,
)
from goldenhour.evaluation.lightgbm_validation import StageError, baseline_scores
from goldenhour.evaluation.subgroups import bootstrap_settings, read_primary
from goldenhour.evaluation.validation import DEFAULT_METRICS_PATH as BASELINES_METRICS_PATH
from goldenhour.evaluation.validation import (
    DEFAULT_PREDICTIONS_PATH as BASELINES_PREDICTIONS_PATH,
)
from goldenhour.evaluation.validation import read_years
from goldenhour.evaluation.variants import Task, intervals
from goldenhour.features.table import DEFAULT_FEATURES_PATH
from goldenhour.params import DEFAULT_PARAMS_PATH, Params, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_key_secondary.json"

REGIME = "reporting_regime"
"""The feature that is true in a force's injury-based period, by DfT's dates (ADR-0010)."""
MODEL = "lightgbm"
BASELINE = "heuristic"
DIFFERENCE = suite.Comparison(MODEL, BASELINE, ()).name
INJURY_BASED = "injury_based"
WHOLE_YEAR = "whole_year"

Array = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]


@dataclass(frozen=True, eq=False)
class Scores:
    """The outcomes of some collisions, with both models' ranking scores."""

    y: Array
    model: Array
    baseline: Array

    def among(self, rows: Mask) -> Scores:
        """The collisions ``rows`` only."""
        return Scores(self.y[rows], self.model[rows], self.baseline[rows])


def injury_based(frame: pd.DataFrame) -> Mask:
    """Which collisions happened in their force's injury-based period.

    Raises:
        StageError: If the regime is not true or false for every collision.
    """
    if frame[REGIME].dtype != np.bool_:
        raise StageError(f"{REGIME} must be true or false for every collision")
    return frame[REGIME].to_numpy(dtype=np.bool_)


def read_scores(
    frame: pd.DataFrame, params: Params, *, predictions_path: Path, baselines_path: Path
) -> Scores:
    """Both models' saved scores for the collisions of ``frame``, in its order.

    Raises:
        StageError: If either file is not of exactly these collisions and outcomes, or the two
            models were calibrated on different folds.
    """
    primary = read_primary(predictions_path, frame, params)
    folds = pd.read_parquet(predictions_path, columns=["calibration_fold"])["calibration_fold"]
    saved = baseline_scores(baselines_path, frame, primary.y, folds.to_numpy())
    return Scores(primary.y, primary.score, saved[BASELINE])


def compare(
    scores: Scores, settings: suite.Settings, *, budget: float, workers: int = 1
) -> dict[str, dict[str, float]]:
    """The primary comparison (protocol §7) on the collisions of ``scores`` alone.

    Args:
        scores: The collisions compared. The budget is a share of them, and the bootstrap
            resamples them.
        settings: The protocol's settings.
        budget: The share of the collisions that each model flags.
        workers: The number of processes; the results do not depend on it.

    Returns:
        Each model's KSI recall and their paired difference, with their intervals.
    """
    recall = partial(suite.recall_at, budget=budget)
    tasks = {
        MODEL: Task(recall, scores.model),
        BASELINE: Task(recall, scores.baseline),
        DIFFERENCE: Task(recall, scores.model, scores.baseline),
    }
    found = intervals(scores.y, tasks, settings, workers=workers)
    return {name: asdict(interval) for name, interval in found.items()}


def published_comparison(
    primary: Mapping[str, Any], baselines: Mapping[str, Any], metric: str
) -> dict[str, dict[str, float]]:
    """The whole year's comparison, as the two validation stages published it.

    Args:
        primary: ``lightgbm_validation.json``.
        baselines: ``baselines.json``.
        metric: The compared metric's name, such as ``recall_at_20``.

    Returns:
        What :func:`compare` gives for the whole year.
    """
    return {
        MODEL: primary["primary"]["metrics"][metric],
        BASELINE: baselines["models"][BASELINE]["metrics"][metric],
        DIFFERENCE: primary["comparisons"][DIFFERENCE][metric],
    }


def _entry(scores: Scores, comparison: Mapping[str, Any]) -> dict[str, Any]:
    """A comparison in the output, with the collisions it is about."""
    return {
        "collisions": int(scores.y.size),
        "ksi": int(scores.y.sum()),
        "ksi_rate": float(scores.y.mean()),
        **comparison,
    }


def run(
    features_path: Path,
    *,
    params: Params,
    predictions_path: Path = PRIMARY_PREDICTIONS_PATH,
    baselines_predictions_path: Path = BASELINES_PREDICTIONS_PATH,
    primary_metrics_path: Path = PRIMARY_METRICS_PATH,
    baselines_metrics_path: Path = BASELINES_METRICS_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    workers: int = 1,
) -> dict[str, Any]:
    """Compare the two models among injury-based collisions and write ``metrics_path``.

    Only the validation year's rows are read, and any other year stops the stage.

    Args:
        features_path: The feature table, for the collisions and their regime.
        params: The pipeline's parameters.
        predictions_path: The primary model's saved predictions.
        baselines_predictions_path: The baselines' saved predictions.
        primary_metrics_path: The primary model's published metrics.
        baselines_metrics_path: The baselines' published metrics.
        metrics_path: Where to write the output.
        workers: Processes for the bootstrap; the results do not depend on it.

    Returns:
        The output written.

    Raises:
        ValueError: If there is not exactly one validation year.
        StageError: If the saved predictions are not of the table's collisions, or the whole
            year's comparison is not the published one.
    """
    if len(params.splits.validation_years) != 1:
        raise ValueError("the stage analyses exactly one validation year")
    (year,) = params.splits.validation_years
    settings = suite.Settings.from_params(params)
    budget = params.evaluation.primary_alert_budget
    metric = f"recall_at_{suite.budget_name(budget)}"
    frame = read_years(features_path, [year])
    everyone = read_scores(
        frame,
        params,
        predictions_path=predictions_path,
        baselines_path=baselines_predictions_path,
    )
    whole = compare(everyone, settings, budget=budget, workers=workers)
    published = published_comparison(
        json.loads(primary_metrics_path.read_text(encoding="utf-8")),
        json.loads(baselines_metrics_path.read_text(encoding="utf-8")),
        metric,
    )
    if whole != published:
        raise StageError("the whole year's comparison is not the published one: rerun")
    group = everyone.among(injury_based(frame))
    payload = {
        "description": (
            "The key secondary analysis (issue #61, ADR-0025, protocol section 3): the primary "
            "comparison, LightGBM minus the rule heuristic in KSI recall at the primary alert "
            "budget, among the validation year's collisions in injury-based periods by DfT's "
            "dates. The budget and the bootstrap are recomputed within them. The whole year's "
            "comparison is the published one. Both models rank by their uncalibrated scores. "
            "Descriptive, without a significance claim. Recorded KSI reflects both injury "
            "severity and reporting practice."
        ),
        "year": year,
        "seed": params.seeds[0],
        "bootstrap": bootstrap_settings(settings),
        "primary_alert_budget": budget,
        "metric": metric,
        INJURY_BASED: _entry(group, compare(group, settings, budget=budget, workers=workers)),
        WHOLE_YEAR: _entry(everyone, whole),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    # A NaN would be written as invalid JSON; refuse it instead.
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    metrics_path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Wrote %s", metrics_path)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``key_secondary_lightgbm`` stage)."""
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
    run(args.features, params=load_params(), workers=args.workers)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
