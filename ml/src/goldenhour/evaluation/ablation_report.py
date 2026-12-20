"""The ablation's figure and table: the DVC ``report_ablation`` stage (issue #17, ADR-0023).

Both are drawn from ``reports/metrics/lightgbm_ablation.json`` alone, so a change here refits
nothing:

* ``reports/figures/lightgbm_ablation.png``: each variant's paired difference from the primary
  model in PR-AUC and in KSI recall at the primary alert budget, with its 95% interval;
* ``reports/tables/lightgbm_ablation.md``: every model's estimates on the validation year, each
  variant's paired differences, and the verdict on the run without 2020 (decision E6).

The figure is drawn with matplotlib's default style, whatever the user's ``matplotlibrc``, and
saved without a software version, so the same file gives the same bytes.

Run with ``python -m goldenhour.evaluation.ablation_report``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from goldenhour.evaluation import figures, suite
from goldenhour.evaluation.ablation import DEFAULT_METRICS_PATH, REPO_ROOT
from goldenhour.evaluation.validation import DECIMALS

logger = logging.getLogger(__name__)

DEFAULT_FIGURE_PATH = REPO_ROOT / "reports" / "figures" / "lightgbm_ablation.png"
DEFAULT_TABLE_PATH = REPO_ROOT / "reports" / "tables" / "lightgbm_ablation.md"
FIGURE_SIZE = (9.0, 4.5)
"""Width and height in inches: two panels side by side, one row per variant."""
DIFFERENCE_DECIMALS = 4
"""Decimals of a difference from the primary model: one more, because most are small."""
X_TICKS = 5
"""The most ticks on a panel's x-axis, so that their labels do not run into each other."""


def label(name: str, entry: Mapping[str, Any]) -> str:
    """A variant's name for people: ``Without temporal`` or ``Without 2020``."""
    dropped = [*entry["dropped_groups"], *(str(year) for year in entry["dropped_years"])]
    if not dropped:
        raise ValueError(f"{name}: a variant drops a group or a year")
    return "Without " + " and ".join(dropped)


def plotted_metrics(payload: Mapping[str, Any]) -> dict[str, str]:
    """The figure's two metrics: PR-AUC, and recall at the primary alert budget."""
    budget = suite.budget_name(payload["primary_alert_budget"])
    return {"pr_auc": "PR-AUC", f"recall_at_{budget}": f"KSI recall at {budget}% of collisions"}


def figure_of(payload: Mapping[str, Any]) -> Figure:
    """Each variant's difference from the primary model, with its 95% paired interval."""
    variants = payload["variants"]
    labels = [label(name, entry) for name, entry in variants.items()]
    rows = list(range(len(labels)))
    figure, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, sharey=True)
    for axis, (metric, title) in zip(axes, plotted_metrics(payload).items(), strict=True):
        differences = [entry["minus_primary"][metric] for entry in variants.values()]
        # The interval and the estimate are drawn apart, because a percentile interval need not
        # contain its estimate, and error bars cannot be negative.
        axis.axvline(0.0, color="grey", linestyle="--", linewidth=1)
        axis.hlines(
            rows, [item["lower"] for item in differences], [item["upper"] for item in differences]
        )
        axis.plot([item["estimate"] for item in differences], rows, "o")
        axis.set(title=title, xlabel="Variant minus primary model")
        axis.xaxis.set_major_locator(MaxNLocator(nbins=X_TICKS))
    axes[0].set_yticks(rows, labels)
    axes[0].invert_yaxis()
    level = round(payload["bootstrap"]["confidence"] * 100)
    figure.suptitle(
        f"LightGBM variants on {payload['year']}: difference from the primary model "
        f"({level}% paired bootstrap intervals)"
    )
    figure.tight_layout()
    return figure


def _number(value: float, decimals: int = DECIMALS) -> str:
    """``value`` to ``decimals`` places, never as a negative zero."""
    return f"{round(value, decimals) + 0.0:.{decimals}f}"


def _interval(value: Mapping[str, float], decimals: int = DECIMALS) -> str:
    estimate, lower, upper = (
        _number(value[key], decimals) for key in ("estimate", "lower", "upper")
    )
    return f"{estimate} ({lower} to {upper})"


def dropped_years(payload: Mapping[str, Any]) -> str:
    """The years the run without years leaves out, for people: ``2020``."""
    years = sorted(
        {year for entry in payload["variants"].values() for year in entry["dropped_years"]}
    )
    return " and ".join(str(year) for year in years)


def _years(years: Sequence[int]) -> str:
    """``2019 to 2022`` for consecutive years; otherwise ``2019, 2021 and 2022``."""
    if list(years) == list(range(years[0], years[-1] + 1)):
        return f"{years[0]} to {years[-1]}"
    return ", ".join(str(year) for year in years[:-1]) + f" and {years[-1]}"


def table_of(payload: Mapping[str, Any]) -> str:
    """The results table in Markdown, generated from the metrics file alone."""
    budgets = [suite.budget_name(budget) for budget in payload["budgets"]]
    columns = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC"} | {
        f"recall_at_{budget}": f"Recall at {budget}%" for budget in budgets
    }
    primary, variants = payload["primary"], payload["variants"]
    configuration = payload["configuration"]
    bootstrap = payload["bootstrap"]
    level = round(bootstrap["confidence"] * 100)
    without = dropped_years(payload)
    header = " | ".join(columns.values())
    lines = [
        f"# LightGBM ablation and the run without {without} on the validation year "
        f"({payload['year']})",
        "",
        "Generated by `python -m goldenhour.evaluation.ablation_report` from "
        "`reports/metrics/lightgbm_ablation.json`; do not edit by hand.",
        "",
        f"{payload['collisions']:,} collisions, of which {payload['ksi']:,} KSI "
        f"({payload['ksi'] / payload['collisions']:.1%}). Each variant is the primary LightGBM "
        "refit with one change: one feature group left out, or the training years without "
        f"{without}. Every model has the primary's frozen configuration (trial "
        f"{configuration['trial']}, {configuration['rounds']} rounds, "
        f"{configuration['weighting']}, seed {configuration['seed']}; ADR-0023): nothing was "
        "tuned again. Every metric uses the uncalibrated score. The primary model's estimates "
        f"come with their {level}% percentile bootstrap intervals ({bootstrap['resamples']:,} "
        f"resamples of the year's collisions, seed {bootstrap['seed']}), the same as in the "
        "LightGBM table; each difference is a paired bootstrap on the same resamples.",
        "",
        f"## Each model on {payload['year']}",
        "",
        f"| Model | Training years | Training collisions | Features | {header} |",
        "|---|---|---|---|" + "---|" * len(columns),
        f"| Primary | {_years(primary['train_years'])} | {primary['train_collisions']:,} | "
        f"{len(primary['features'])} | "
        + " | ".join(_interval(primary["metrics"][key]) for key in columns)
        + " |",
    ]
    for name, entry in variants.items():
        lines.append(
            f"| {label(name, entry)} | {_years(entry['train_years'])} | "
            f"{entry['train_collisions']:,} | {len(entry['features'])} | "
            + " | ".join(_number(entry["metrics"][key]) for key in columns)
            + " |"
        )
    lines += [
        "",
        f"## Difference from the primary model (variant minus primary, {level}% paired interval)",
        "",
        f"| Variant | {header} |",
        "|---|" + "---|" * len(columns),
    ]
    for name, entry in variants.items():
        cells = (_interval(entry["minus_primary"][key], DIFFERENCE_DECIMALS) for key in columns)
        lines.append(f"| {label(name, entry)} | " + " | ".join(cells) + " |")
    lines += ["", f"## The run without {without} (protocol §4)", ""]
    for name, entry in variants.items():
        if "material" not in entry:
            continue
        verdict = (
            "excludes 0, so by decision E6 the two models differ materially"
            if entry["material"]
            else "includes 0, so by decision E6 the two models do not differ materially"
        )
        lines.append(
            f"{label(name, entry)}: the {level}% interval of the PR-AUC difference {verdict}. "
            "Both are reported either way, the primary model is unchanged, and this model is "
            "never scored on the test or drift years (protocol §10). It trains on "
            f"{entry['train_collisions']:,} collisions against the primary's "
            f"{primary['train_collisions']:,}, so its difference mixes the absence of those "
            "years with a smaller training set."
        )
        lines.append("")
    lines += [
        "Apart from decision E6's verdict above, these comparisons are secondary and "
        "descriptive, without significance claims (protocol §7). The rounds are the "
        "primary's, so a difference measures the change at the primary's configuration, not "
        "what a model tuned without that group or those years could reach. The intervals "
        "resample collisions only, hold the fitted models fixed, and ignore clustering by "
        "police force and over time, so they are likely too narrow (protocol §7).",
    ]
    return "\n".join(lines) + "\n"


def run(
    *,
    config: figures.FigureConfig,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    figure_path: Path = DEFAULT_FIGURE_PATH,
    table_path: Path = DEFAULT_TABLE_PATH,
) -> tuple[Path, Path]:
    """Draw the figure and write the table from the ablation's metrics file.

    Args:
        config: The figures' presentation settings: the resolution.
        metrics_path: The ``ablate_lightgbm`` stage's output.
        figure_path: Where to save the figure.
        table_path: Where to write the table.

    Returns:
        The figure's and the table's paths.
    """
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    with plt.style.context("default"):
        figure = figure_of(payload)
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        # No software version in the file: the same inputs give the same bytes.
        figure.savefig(figure_path, dpi=config.figure_dpi, metadata={"Software": None})
        plt.close(figure)
    logger.info("Wrote %s", figure_path)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(table_of(payload), encoding="utf-8", newline="\n")
    logger.info("Wrote %s", table_path)
    return figure_path, table_path


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``report_ablation`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(config=figures.load_config())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
