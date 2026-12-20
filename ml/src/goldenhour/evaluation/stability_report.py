"""The learning curve's and per-year stability's figure and table: the ``report_stability`` stage.

Issue #17, ADR-0023. Both are drawn from ``reports/metrics/lightgbm_stability.json`` alone, so a
change here refits nothing:

* ``reports/figures/lightgbm_stability.png``: the learning curve, as each subsample model's
  paired PR-AUC difference from the model on all the training years, and per-year stability, as
  each year's PR-AUC with its interval beside the year's KSI rate;
* ``reports/tables/lightgbm_stability.md``: every model's estimates, the learning curve's paired
  differences, and the caveats.

The figure is drawn with matplotlib's default style, whatever the user's ``matplotlibrc``, and
saved without a software version, so the same file gives the same bytes.

Run with ``python -m goldenhour.evaluation.stability_report``.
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

from goldenhour.evaluation import figures, suite
from goldenhour.evaluation.stability import DEFAULT_METRICS_PATH, REPO_ROOT
from goldenhour.evaluation.validation import DECIMALS

logger = logging.getLogger(__name__)

DEFAULT_FIGURE_PATH = REPO_ROOT / "reports" / "figures" / "lightgbm_stability.png"
DEFAULT_TABLE_PATH = REPO_ROOT / "reports" / "tables" / "lightgbm_stability.md"
FIGURE_SIZE = (10.0, 4.5)
"""Width and height in inches: the learning curve and per-year stability side by side."""
DIFFERENCE_DECIMALS = 4
"""Decimals of a difference from the primary model: one more, because most are small."""
THOUSAND = 1000
UNWEIGHTED = "unweighted"
"""The primary's weighting when no class weight is set: the search's own setting (ADR-0019)."""
"""The learning curve's x-axis counts training collisions in thousands."""


def _years(years: Sequence[int]) -> str:
    """``2019 to 2022`` for consecutive years, ``2019`` for one; otherwise ``2019 and 2021``."""
    if len(years) == 1:
        return str(years[0])
    if list(years) == list(range(years[0], years[-1] + 1)):
        return f"{years[0]} to {years[-1]}"
    return ", ".join(str(year) for year in years[:-1]) + f" and {years[-1]}"


def _number(value: float, decimals: int = DECIMALS) -> str:
    """``value`` to ``decimals`` places, never as a negative zero."""
    return f"{round(value, decimals) + 0.0:.{decimals}f}"


def _interval(value: Mapping[str, float], decimals: int = DECIMALS) -> str:
    estimate, lower, upper = (
        _number(value[key], decimals) for key in ("estimate", "lower", "upper")
    )
    return f"{estimate} ({lower} to {upper})"


def _cell(value: float | Mapping[str, float]) -> str:
    """An estimate alone, or with its interval."""
    return _number(value) if isinstance(value, float) else _interval(value)


def _columns(payload: Mapping[str, Any]) -> dict[str, str]:
    budgets = [suite.budget_name(budget) for budget in payload["budgets"]]
    return {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC"} | {
        f"recall_at_{budget}": f"Recall at {budget}%" for budget in budgets
    }


def figure_of(payload: Mapping[str, Any]) -> Figure:
    """The learning curve's PR-AUC differences, and per-year PR-AUC beside the KSI rate."""
    level = round(payload["bootstrap"]["confidence"] * 100)
    curve = payload["learning_curve"]
    figure, (left, right) = plt.subplots(1, 2, figsize=FIGURE_SIZE)
    sizes, estimates, lowers, uppers = [], [], [], []
    whole = 0.0
    for entry in curve["points"].values():
        if "minus_primary" not in entry:
            whole = entry["train_collisions"] / THOUSAND
            continue
        difference = entry["minus_primary"]["pr_auc"]
        sizes.append(entry["train_collisions"] / THOUSAND)
        estimates.append(difference["estimate"])
        lowers.append(difference["lower"])
        uppers.append(difference["upper"])
    left.axhline(0.0, color="grey", linestyle="--", linewidth=1)
    # The interval and the estimate are drawn apart, because a percentile interval need not
    # contain its estimate, and error bars cannot be negative.
    left.vlines(sizes, lowers, uppers)
    left.plot([*sizes, whole], [*estimates, 0.0], "o-")
    left.set(
        title=f"Learning curve on {payload['year']}",
        xlabel="Training collisions (thousands)",
        ylabel="PR-AUC minus the model on all training years",
    )
    stability = payload["per_year"]
    years = [int(year) for year in stability]
    pr_auc = [entry["metrics"]["pr_auc"] for entry in stability.values()]
    right.vlines(years, [item["lower"] for item in pr_auc], [item["upper"] for item in pr_auc])
    right.plot(years, [item["estimate"] for item in pr_auc], "o-", label="PR-AUC")
    inner = [year for year, entry in stability.items() if entry["inner_tuning_split"]]
    if inner:
        right.plot(
            [int(year) for year in inner],
            [stability[year]["metrics"]["pr_auc"]["estimate"] for year in inner],
            "o",
            color="C0",
            markerfacecolor="white",
            label="The search's own validation year (optimistic)",
        )
    rates = [entry["ksi"] / entry["collisions"] for entry in stability.values()]
    right.plot(
        years, rates, "s--", color="grey", label="KSI rate (about a random ranking's PR-AUC)"
    )
    right.set_xticks(years, [str(year) for year in years])
    right.set_ylim(bottom=0.0)
    right.set(
        title="Per-year stability",
        xlabel="Scored year (by a model trained on the years before it)",
        ylabel="PR-AUC",
    )
    right.legend(loc="lower right")
    figure.suptitle(
        "LightGBM in the primary model's configuration, uncalibrated "
        f"({level}% bootstrap intervals)"
    )
    figure.tight_layout()
    return figure


def table_of(payload: Mapping[str, Any]) -> str:
    """The results table in Markdown, generated from the metrics file alone."""
    columns = _columns(payload)
    header = " | ".join(columns.values())
    configuration = payload["configuration"]
    bootstrap = payload["bootstrap"]
    level = round(bootstrap["confidence"] * 100)
    curve = payload["learning_curve"]
    points = curve["points"]
    stability = payload["per_year"]
    full = points[suite.budget_name(1.0)]
    year = payload["year"]
    lines = [
        f"# LightGBM learning curve and per-year stability ({_years(list(map(int, stability)))})",
        "",
        "Generated by `python -m goldenhour.evaluation.stability_report` from "
        "`reports/metrics/lightgbm_stability.json`; do not edit by hand.",
        "",
        "Every model has the primary LightGBM's frozen configuration (trial "
        f"{configuration['trial']}, {configuration['rounds']} rounds, "
        f"{configuration['weighting']}, seed {configuration['seed']}; ADR-0023), refit on other "
        "training rows: nothing was tuned again. Every metric uses the uncalibrated score. "
        f"Intervals are {level}% percentile bootstrap intervals ({bootstrap['resamples']:,} "
        f"resamples of the scored year's collisions, seed {bootstrap['seed']}).",
        "",
        f"## Learning curve on {year} (decision E5)",
        "",
        f"Each model trains on a share of {_years(curve['train_years'])}'s "
        f"{full['train_collisions']:,} collisions that keeps each year's and each label's share, "
        f"drawn with seed {curve['seed']}; each subsample contains the smaller ones, and 100% is "
        f"the primary model. Each is scored on {year}'s {curve['collisions']:,} collisions, of "
        f"which {curve['ksi']:,} KSI ({curve['ksi'] / curve['collisions']:.1%}). The primary "
        "model's row gives its intervals; the other rows give point estimates, and their "
        "uncertainty is in the paired differences below.",
        "",
        f"| Training share | Training collisions | KSI rate in training | {header} |",
        "|---|---|---|" + "---|" * len(columns),
    ]
    for name, entry in points.items():
        model = f"{name}% (the primary model)" if "minus_primary" not in entry else f"{name}%"
        lines.append(
            f"| {model} | {entry['train_collisions']:,} | "
            f"{entry['train_ksi'] / entry['train_collisions']:.1%} | "
            + " | ".join(_cell(entry["metrics"][key]) for key in columns)
            + " |"
        )
    lines += [
        "",
        f"### Difference from the model on all training years ({level}% paired interval)",
        "",
        f"| Training share | {header} |",
        "|---|" + "---|" * len(columns),
    ]
    for name, entry in points.items():
        if "minus_primary" not in entry:
            continue
        cells = (_interval(entry["minus_primary"][key], DIFFERENCE_DECIMALS) for key in columns)
        lines.append(f"| {name}% | " + " | ".join(cells) + " |")
    first_year = next(iter(stability))
    first, last = stability[first_year], stability[str(year)]
    lines += [
        "",
        f"## Per-year stability, {_years(list(map(int, stability)))} (decision E4)",
        "",
        "Each year is scored by a model trained on all the training years before it; "
        f"{year}'s model, trained on all of them, is the primary model. "
        f"{_years(curve['train_years'][:1])} has no point: no training year comes before it.",
        "",
        "| Scored year | Training years | Training collisions | Collisions | KSI rate | "
        f"{header} |",
        "|---|---|---|---|---|" + "---|" * len(columns),
    ]
    for name, entry in stability.items():
        scored = f"{name} (the search's validation year)" if entry["inner_tuning_split"] else name
        lines.append(
            f"| {scored} | {_years(entry['train_years'])} | {entry['train_collisions']:,} | "
            f"{entry['collisions']:,} | {entry['ksi'] / entry['collisions']:.1%} | "
            + " | ".join(_interval(entry["metrics"][key]) for key in columns)
            + " |"
        )
    for name, entry in stability.items():
        if not entry["inner_tuning_split"]:
            continue
        trained = _years(entry["train_years"])
        weighting = configuration["weighting"]
        settings = (
            "that trial's settings"
            if weighting == UNWEIGHTED
            else f"that trial's settings with the primary's weighting ({weighting})"
        )
        lines += [
            "",
            f"{name}'s point is optimistic and not comparable with the other years. Its window, "
            f"training on {trained} and scoring {name}, is the search's inner split "
            f"(protocol §4): the search fitted each of its trials on {trained}, stopped it early "
            f"on {name}, and chose trial {configuration['trial']} for its PR-AUC on {name}, "
            f"{_number(entry['search_pr_auc'])}, at the {configuration['rounds']} rounds that "
            f"early stopping on {name} picked (`lightgbm_tuning.json`). This point's model has "
            f"{settings}, training rows and rounds, and its PR-AUC here is "
            f"{_number(entry['metrics']['pr_auc']['estimate'])}: it measures the search's "
            "choice on the year it was made on, not a fresh estimate.",
        ]
    searched = [
        f"The search's trials trained on {_years(entry['train_years'])}, and the best was "
        f"chosen on {name}; the"
        for name, entry in stability.items()
        if entry["inner_tuning_split"]
    ]
    chosen = (
        f"* The configuration was chosen with these years. {searched[0] if searched else 'The'} "
        f"weighting ({configuration['weighting']}) was chosen on {year} (ADR-0019), so the "
        f"{year} results carry that choice too."
    )
    lines += [
        "",
        "How to read these results:",
        "",
        "* They are secondary and descriptive, without significance claims (protocol §7), and "
        "none of them changes the primary model.",
        "* The rounds are the primary's, so a smaller training set, a subsample or an earlier "
        "window, is fitted with as many rounds as the whole: each point shows the change at the "
        "primary's configuration, not what a model tuned for that size could reach.",
        "* Each share of the learning curve is one subsample, drawn once, and one fit with the "
        f"first seed. Its paired interval resamples {year}'s collisions only, so it leaves out "
        "the variation from drawing another subsample, which matters most at the smallest share.",
        chosen,
        "* In per-year stability, the scored year is confounded with the training size, since "
        "each later year's model trains on more years.",
        "* It is confounded with the base rate too: the KSI rate went from "
        f"{first['ksi'] / first['collisions']:.1%} in {first_year} to "
        f"{last['ksi'] / last['collisions']:.1%} in {year}. A random ranking's PR-AUC is about "
        "the KSI rate, so a year's PR-AUC is best read against it. A random ranking's recall "
        "at a budget is the budget, whatever the rate, but the best possible recall is the "
        "budget divided by the KSI rate (at most 1), which falls as the rate rises. ROC-AUC is "
        "not mechanically affected by the rate.",
        "* 2024 and 2025 are scored only in the single test run (protocol §4).",
        "* The intervals resample collisions only, hold the fitted models fixed, and ignore "
        "clustering by police force and over time, so they are likely too narrow (protocol §7).",
    ]
    return "\n".join(lines) + "\n"


def run(
    *,
    config: figures.FigureConfig,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    figure_path: Path = DEFAULT_FIGURE_PATH,
    table_path: Path = DEFAULT_TABLE_PATH,
) -> tuple[Path, Path]:
    """Draw the figure and write the table from the stage's metrics file.

    Args:
        config: The figures' presentation settings: the resolution.
        metrics_path: The ``stability_lightgbm`` stage's output.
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
    """Command-line entry point (the DVC ``report_stability`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(config=figures.load_config())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
