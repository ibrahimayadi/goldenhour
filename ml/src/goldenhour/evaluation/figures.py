"""The protocol's evaluation figures for the baselines on the validation year (issue #11).

Four figures, drawn from the ``validate_baselines`` stage's outputs only: its saved predictions,
its curves and its metrics file. Nothing is refitted, and every ranking uses each model's
uncalibrated score (ADR-0014):

1. precision against recall of each model's ranking score. Tied scores are counted by expected
   value under random tie-breaking, PR-AUC's tie rule (ADR-0014): at every depth of the ranking,
   a tied group contributes its KSI rate per collision taken. The curve is the expected precision
   at each depth. The legend's PR-AUC, read from the metrics file, is the expected average
   precision, which exceeds the area under this curve slightly where a tied group mixes KSI
   and non-KSI collisions, and equals it otherwise. The prior's curve is the no-skill level,
   the year's KSI rate;
2. the logistic regression's calibration curve, before calibration and cross-fitted after it.
   The prior is constant (ADR-0013) and the heuristic gives no probability (ADR-0012), so
   neither has one;
3. KSI recall against the alert budget (matched form), with the protocol's budgets and their
   bootstrap intervals from the metrics file. The intervals are often narrower than the dots,
   so the legend states the widest one, rounded up;
4. the decision curve from the curves file: the logistic regression, the heuristic as
   "score >= 1", treat-all and treat-none (ADR-0014).

Every figure is drawn with matplotlib's default style, whatever the user's ``matplotlibrc``.
The same inputs and locked package versions give the same bytes.

Run with ``python -m goldenhour.evaluation.figures`` (the DVC ``plot_baselines`` stage).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from pydantic import BaseModel, ConfigDict, Field

from goldenhour.evaluation import metrics, suite, validation
from goldenhour.params import Params, load_params

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = validation.REPO_ROOT / "ml" / "configs" / "figures.yaml"
DEFAULT_FIGURES_DIR = validation.REPO_ROOT / "reports" / "figures"
FIGURES = (
    "baselines_1_precision_recall.png",
    "baselines_2_calibration.png",
    "baselines_3_recall_at_budget.png",
    "baselines_4_decision_curve.png",
)
"""The figures' file names, in the order of the module docstring."""
FIGURE_SIZE = (6.0, 5.0)
"""Width and height in inches, the same for every figure: each legend's place was chosen at it."""
NOISE_DIGITS = 6
"""Digits kept below the last shown one before a width is rounded up, so that float noise in a
width of 0.030 (such as 0.030000000000000027) does not show as 0.031."""

Array = npt.NDArray[np.float64]


class FigureConfig(BaseModel):
    """``ml/configs/figures.yaml``: presentation only; no setting changes a reported number."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    figure_dpi: int = Field(gt=0)
    budget_grid_points: int = Field(ge=2)
    """Budgets at which the recall curve is drawn, evenly spaced strictly between 0 and 1."""
    decision_curve_floor: float = Field(lt=0)
    """Lowest net benefit shown, so that treat-all's steep fall does not flatten the models."""


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> FigureConfig:
    """Load and validate the figure settings."""
    with path.open(encoding="utf-8") as handle:
        return FigureConfig.model_validate(yaml.safe_load(handle))


def expected_precision_recall(y: npt.ArrayLike, score: npt.ArrayLike) -> tuple[Array, Array]:
    """Recall and precision at every depth of the ranking, ties by expected value.

    The collisions are taken in decreasing order of score. Inside a group of ``n`` tied scores
    holding ``m`` KSI collisions, every order is equally likely, so each collision taken adds
    ``m / n`` expected KSI. Depth ``k`` has expected precision ``E[KSI in the top k] / k``.
    Without ties these are the usual precision and recall at each depth.

    Returns:
        ``recall`` and ``precision``, one entry per depth from 1 to the number of collisions.
    """
    outcomes, scores = metrics.checked(y, score)
    metrics.require_both_classes(outcomes)
    order = np.argsort(-scores, kind="stable")
    ranked, hits = scores[order], outcomes[order]
    starts = np.flatnonzero(np.r_[True, ranked[1:] != ranked[:-1]])
    sizes = np.diff(np.r_[starts, ranked.size])
    rate = np.add.reduceat(hits, starts) / sizes
    found = np.cumsum(np.repeat(rate, sizes))
    depth = np.arange(1, ranked.size + 1)
    return found / outcomes.sum(), found / depth


def rounded_up(value: float) -> str:
    """``value`` rounded up to the results table's decimals, ignoring float noise."""
    scale = 10**validation.DECIMALS
    return f"{math.ceil(round(value * scale, NOISE_DIGITS)) / scale:.{validation.DECIMALS}f}"


def check_inputs(
    predictions: pd.DataFrame, payload: Mapping[str, Any], curves: Mapping[str, Any]
) -> None:
    """Refuse inputs from different runs: one year, and one set of collisions, throughout.

    Raises:
        ValueError: if the predictions, the metrics file and the curves file disagree.
    """
    years = sorted(predictions["collision_year"].unique().tolist())
    if years != [payload["year"]] or curves["year"] != payload["year"]:
        raise ValueError(
            f"the inputs disagree on the year: predictions {years}, metrics {payload['year']}, "
            f"curves {curves['year']}"
        )
    if len(predictions) != payload["collisions"]:
        raise ValueError(
            f"{len(predictions):,} predictions, but the metrics file counts "
            f"{payload['collisions']:,} collisions"
        )


def _new_figure() -> tuple[Figure, Axes]:
    figure = plt.figure(figsize=FIGURE_SIZE)
    return figure, figure.add_subplot()


def precision_recall(predictions: pd.DataFrame, payload: Mapping[str, Any]) -> Figure:
    """Precision against recall of each model's ranking score, with its reported PR-AUC."""
    y = predictions[validation.LABEL].to_numpy(dtype=np.float64)
    figure, axis = _new_figure()
    for name, display in validation.MODELS.items():
        recall, precision = expected_precision_recall(y, predictions[f"{name}_score"])
        estimate = payload["models"][name]["metrics"]["pr_auc"]["estimate"]
        axis.plot(recall, precision, label=f"{display} (PR-AUC {estimate:.{validation.DECIMALS}f})")
    axis.set(
        xlabel="KSI recall",
        ylabel="Expected precision (ties in random order)",
        xlim=(0, 1),
        ylim=(0, 1),
        title=f"Ranking on {payload['year']}",
    )
    axis.legend(loc="upper right")
    figure.tight_layout()
    return figure


def calibration(predictions: pd.DataFrame, bins: int, year: int) -> Figure:
    """The logistic regression's calibration curve, before calibration and cross-fitted after."""
    y = predictions[validation.LABEL].to_numpy(dtype=np.float64)
    figure, axis = _new_figure()
    axis.plot([0, 1], [0, 1], color="grey", linestyle=":", label="Perfect calibration")
    columns = {
        "logistic_regression_score": "Before calibration (training years' fit)",
        "logistic_regression_calibrated": f"Calibrated (cross-fitted on {year})",
    }
    for column, label in columns.items():
        curve = metrics.calibration_curve(y, predictions[column], bins)
        axis.plot(curve.predicted, curve.observed, marker="o", label=label)
    axis.set(
        xlabel=f"Mean predicted KSI risk ({bins} equal-frequency bins)",
        ylabel="Observed KSI rate",
        xlim=(0, 1),
        ylim=(0, 1),
        title=f"Logistic regression on {year}",
    )
    axis.legend(loc="upper left")
    figure.tight_layout()
    return figure


def recall_at_budget(predictions: pd.DataFrame, payload: Mapping[str, Any], points: int) -> Figure:
    """KSI recall when each model flags its top share of the year, with the protocol's budgets."""
    y = predictions[validation.LABEL].to_numpy(dtype=np.float64)
    grid = np.linspace(0.0, 1.0, points + 2)[1:-1]
    budgets = payload["budgets"]
    figure, axis = _new_figure()
    widest = 0.0
    for name, display in validation.MODELS.items():
        score = predictions[f"{name}_score"].to_numpy(dtype=np.float64)
        recall = [metrics.matched_budget(y, score, float(b)).recall for b in grid]
        (line,) = axis.plot(grid, recall, label=display)
        intervals = [
            payload["models"][name]["metrics"][f"recall_at_{suite.budget_name(b)}"] for b in budgets
        ]
        widest = max(widest, *(value["upper"] - value["lower"] for value in intervals))
        # Segments from each limit to the other: a percentile interval need not contain its
        # estimate, and error bars would refuse one that misses it by a rounding error.
        axis.vlines(
            budgets,
            [value["lower"] for value in intervals],
            [value["upper"] for value in intervals],
            color=line.get_color(),
        )
        estimates = [value["estimate"] for value in intervals]
        axis.plot(budgets, estimates, marker="o", linestyle="none", color=line.get_color())
    axis.set(
        xlabel="Alert budget (share of the year's collisions flagged)",
        ylabel="KSI recall",
        xlim=(0, 1),
        ylim=(0, 1),
        title=f"Matched budgets on {payload['year']}",
    )
    level = round(payload["bootstrap"]["confidence"] * 100)
    dots = Line2D(
        [],
        [],
        marker="o",
        linestyle="none",
        color="grey",
        label=f"The protocol's budgets\n({level}% intervals at most {rounded_up(widest)} wide)",
    )
    handles, _ = axis.get_legend_handles_labels()
    axis.legend(handles=[*handles, dots], loc="upper left", fontsize="small")
    figure.tight_layout()
    return figure


def decision_curve(curves: Mapping[str, Any], floor: float) -> Figure:
    """Net benefit against threshold probability, from the stage's curves file."""
    decision = curves["decision_curve"]
    grid = decision["thresholds"]
    figure, axis = _new_figure()
    axis.plot(grid, decision["logistic_regression"], label="Logistic regression (calibrated)")
    axis.plot(grid, decision["heuristic"], label='Rule heuristic ("score >= 1")')
    axis.plot(grid, decision["treat_all"], color="grey", linestyle="--", label="Treat all")
    axis.plot(grid, decision["treat_none"], color="grey", linestyle=":", label="Treat none")
    axis.set(
        xlabel="Threshold probability",
        ylabel="Net benefit",
        title=f"Decision curve on {curves['year']}",
    )
    axis.set_ylim(bottom=floor)
    axis.legend(loc="upper right")
    figure.tight_layout()
    return figure


def _save(figure: Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # No software version in the file: the same inputs give the same bytes, which DVC records.
    figure.savefig(path, dpi=dpi, metadata={"Software": None})
    plt.close(figure)
    logger.info("Wrote %s", path)


def run(
    *,
    params: Params,
    config: FigureConfig,
    predictions_path: Path = validation.DEFAULT_PREDICTIONS_PATH,
    metrics_path: Path = validation.DEFAULT_METRICS_PATH,
    curves_path: Path = validation.DEFAULT_CURVES_PATH,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
) -> list[Path]:
    """Draw the four figures from the validation stage's outputs.

    Returns:
        The paths written, in the order of :data:`FIGURES`.
    """
    predictions = pd.read_parquet(predictions_path)
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    curves = json.loads(curves_path.read_text(encoding="utf-8"))
    check_inputs(predictions, payload, curves)
    paths = [figures_dir / name for name in FIGURES]
    with plt.style.context("default"):
        figures = (
            precision_recall(predictions, payload),
            calibration(predictions, params.evaluation.calibration_bins, payload["year"]),
            recall_at_budget(predictions, payload, config.budget_grid_points),
            decision_curve(curves, config.decision_curve_floor),
        )
        for figure, path in zip(figures, paths, strict=True):
            _save(figure, path, config.figure_dpi)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``plot_baselines`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(params=load_params(), config=load_config())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
