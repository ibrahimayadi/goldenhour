"""The missed KSI collisions' figures and table: the DVC ``report_missed_ksi`` stage (#18).

All are drawn from ``reports/metrics/lightgbm_missed_ksi.json`` alone, so a change here computes
no result again:

* ``reports/figures/lightgbm_missed_1_groups.png``: the share of KSI collisions missed in each
  group, with its interval;
* ``reports/figures/lightgbm_missed_2_contributions.png``: each group of features' and each
  feature's mean contribution over the missed and over the caught KSI collisions;
* ``reports/tables/lightgbm_missed_ksi.md``: the same numbers, and how to read them.

As the subgroups' figure, they are drawn with matplotlib's default style and from rounded values,
so that a rerun on another machine gives the same pixels (ADR-0015).

Run with ``python -m goldenhour.evaluation.missed_ksi_report``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from goldenhour.evaluation import figures, suite
from goldenhour.evaluation.missed_ksi import DEFAULT_METRICS_PATH, REPO_ROOT
from goldenhour.evaluation.subgroup_report import PERCENT, rounded
from goldenhour.evaluation.validation import DECIMALS

logger = logging.getLogger(__name__)

DEFAULT_FIGURES_DIR = REPO_ROOT / "reports" / "figures"
DEFAULT_TABLE_PATH = REPO_ROOT / "reports" / "tables" / "lightgbm_missed_ksi.md"
GROUPS_SIZE = (13.0, 7.0)
CONTRIBUTIONS_SIZE = (13.0, 7.5)
"""The figures' widths and heights in inches."""
DIMENSION_GAP = 0.7
"""Extra space between two dimensions in a panel, in rows."""
MARGIN = 0.8
"""Space above the first and below the last row of a panel, in rows."""
LEGEND_SHARE = 0.05
"""The share of a figure's height kept for the legend under its panels."""
KINDS = {"missed": "Missed (P3)", "caught": "Caught (P1 or P2)"}
"""The two sets of KSI collisions compared, in the order drawn."""

Items = Mapping[str, Mapping[str, Any]]


def _number(value: float) -> str:
    """``value`` with its sign, to the results tables' decimals, never as a negative zero."""
    return f"{round(value, DECIMALS) + 0.0:+.{DECIMALS}f}"


def _share(value: Mapping[str, float]) -> str:
    """A share as a percentage, with its interval."""
    estimate, lower, upper = (value[key] * PERCENT for key in ("estimate", "lower", "upper"))
    return f"{estimate:.1f}% ({lower:.1f} to {upper:.1f})"


def _gap(item: Mapping[str, Any]) -> float:
    """The missed collisions' mean contribution minus the caught ones': below 0 if lower."""
    return float(item["missed"] - item["caught"])


def _by_gap(items: Items) -> list[Mapping[str, Any]]:
    """The items from the largest difference, in either direction, to the smallest."""
    return sorted(items.values(), key=lambda item: -abs(_gap(item)))


def _finish(figure: Figure, axis: Axes) -> None:
    """Put ``axis``'s legend under the panels, where it hides nothing, and fit the rest above."""
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=len(labels), fontsize="small")
    figure.tight_layout(rect=(0.0, LEGEND_SHARE, 1.0, 1.0))


def _halves(dimensions: Items) -> tuple[list[str], list[str]]:
    """The dimensions in two panels, in order, cut where their numbers of rows differ least."""
    sizes: dict[str, int] = {
        name: 1 + sum(group["reported"] for group in dimension["groups"].values())
        for name, dimension in dimensions.items()
    }
    names, total = list(sizes), sum(sizes.values())

    def difference(cut: int) -> int:
        left: int = sum(sizes[name] for name in names[:cut])
        return abs(total - 2 * left)

    cut = min(range(1, len(names)), key=difference)
    return names[:cut], names[cut:]


def groups_figure(payload: Mapping[str, Any]) -> Figure:
    """Each reported group's missed share, with its interval, under its dimension's name."""
    payload = rounded(payload)
    level = round(payload["bootstrap"]["confidence"] * PERCENT)
    dimensions = payload["dimensions"]
    figure, axes = plt.subplots(1, 2, figsize=GROUPS_SIZE, sharex=True)
    for axis, names in zip(axes, _halves(dimensions), strict=True):
        titles, heights, labels, shares = [], [], [], []
        height = 0.0
        for name in names:
            titles.append((height, dimensions[name]["label"]))
            height += 1.0
            for group in dimensions[name]["groups"].values():
                if group["reported"]:
                    heights.append(height)
                    labels.append(f"{group['label']} ({group['ksi']:,})")
                    shares.append({k: v * PERCENT for k, v in group["missed_share"].items()})
                    height += 1.0
            height += DIMENSION_GAP
        axis.axvline(
            payload["missed_share"]["estimate"] * PERCENT,
            color="grey",
            linestyle="--",
            linewidth=1,
            label=f"All KSI collisions of {payload['year']}",
        )
        # The interval and the estimate are drawn apart, because a percentile interval need not
        # contain its estimate, and error bars cannot be negative.
        axis.hlines(heights, [s["lower"] for s in shares], [s["upper"] for s in shares])
        axis.plot(
            [share["estimate"] for share in shares],
            heights,
            "o",
            label=f"Group ({level}% interval)",
        )
        axis.set_yticks([*heights, *(top for top, _ in titles)], [*labels, *(t for _, t in titles)])
        for text in axis.get_yticklabels()[len(labels) :]:
            text.set_fontweight("bold")
        axis.set_ylim(heights[-1] + MARGIN, titles[0][0] - MARGIN)
        axis.set_xlabel("Share of KSI collisions missed (%)")
        axis.grid(axis="x", alpha=0.3)
    budget = suite.budget_name(payload["primary_alert_budget"])
    figure.suptitle(
        f"KSI collisions outside the {budget}% with the highest risk, {payload['year']} "
        "(number of KSI collisions in brackets)"
    )
    _finish(figure, axes[0])
    return figure


def contributions_figure(payload: Mapping[str, Any]) -> Figure:
    """The mean contributions over missed and caught KSI collisions, from the largest gap."""
    payload = rounded(payload)
    compared = payload["contributions"]
    figure, axes = plt.subplots(1, 2, figsize=CONTRIBUTIONS_SIZE)
    titles = {"groups": "By group of features", "features": "By feature"}
    for axis, (kind, title) in zip(axes, titles.items(), strict=True):
        items = _by_gap(compared[kind])
        heights = range(len(items))
        axis.axvline(0.0, color="grey", linestyle="--", linewidth=1)
        ends = [sorted((item["missed"], item["caught"])) for item in items]
        axis.hlines(heights, [low for low, _ in ends], [high for _, high in ends], color="grey")
        for name, marker in zip(KINDS, ("o", "s"), strict=True):
            axis.plot([item[name] for item in items], heights, marker, label=KINDS[name])
        axis.set_yticks(heights, [item["label"] for item in items])
        axis.set_ylim(len(items) - 1 + MARGIN, -MARGIN)
        axis.set_title(title, fontsize="medium")
        axis.set_xlabel("Mean contribution to the log-odds of KSI, before calibration")
        axis.grid(axis="x", alpha=0.3)
    sizes = compared["collisions"]
    figure.suptitle(
        "What sets the missed KSI collisions apart, in the primary LightGBM\n"
        f"({sizes['missed']:,.0f} missed and {sizes['caught']:,.0f} caught, in a sample of "
        f"{compared['sample']['collisions']:,} collisions of {payload['year']})",
        fontsize="medium",
    )
    _finish(figure, axes[0])
    return figure


FIGURES: Mapping[str, Callable[[Mapping[str, Any]], Figure]] = {
    "lightgbm_missed_1_groups.png": groups_figure,
    "lightgbm_missed_2_contributions.png": contributions_figure,
}
"""Each figure's file name and how it is drawn."""


def _group_lines(payload: Mapping[str, Any]) -> list[str]:
    """One row for the year, then one per reported group, then the groups that are too small."""
    lines = [
        "| Group | KSI collisions | Share missed |",
        "|---|---|---|",
        f"| All of {payload['year']} | {payload['ksi']:,} | {_share(payload['missed_share'])} |",
    ]
    small = []
    for dimension in payload["dimensions"].values():
        for group in dimension["groups"].values():
            name = f"{dimension['label']}: {group['label']}"
            if group["reported"]:
                lines.append(f"| {name} | {group['ksi']:,} | {_share(group['missed_share'])} |")
            else:
                small.append(f"{name} ({group['collisions']:,} collisions, {group['ksi']:,} KSI)")
    minimum = payload["minimum"]
    return [
        *lines,
        "",
        f"**Too small to report** (fewer than {minimum['collisions']:,} collisions or "
        f"{minimum['ksi']:,} KSI): {'; '.join(small) or 'none'}.",
    ]


def _contribution_lines(items: Items, header: str) -> list[str]:
    return [
        f"| {header} | {KINDS['missed']} | {KINDS['caught']} | Missed minus caught |",
        "|---|---|---|---|",
        *(
            f"| {item['label']} | {_number(item['missed'])} | {_number(item['caught'])} | "
            f"{_number(_gap(item))} |"
            for item in _by_gap(items)
        ),
    ]


def table_of(payload: Mapping[str, Any]) -> str:
    """The results table in Markdown, generated from the metrics file alone."""
    year, bootstrap, compared = payload["year"], payload["bootstrap"], payload["contributions"]
    budget = suite.budget_name(payload["primary_alert_budget"])
    level = round(bootstrap["confidence"] * PERCENT)
    alerts = payload["primary_alert_budget"] * payload["collisions"]
    best = 1.0 - alerts / payload["ksi"]
    perfect = (
        f"Even a perfect ranking would miss {best:.1%} of the KSI collisions at this budget, "
        f"because {year} has more KSI collisions ({payload['ksi']:,}) than the {budget}% budget "
        f"has alerts ({alerts:,.0f})."
        if best > 0.0
        else "A perfect ranking would miss no KSI collision at this budget."
    )
    sizes, odds = compared["collisions"], compared["log_odds"]
    lines = [
        f"# The KSI collisions LightGBM misses on {year}",
        "",
        "Generated by `python -m goldenhour.evaluation.missed_ksi_report` from "
        "`reports/metrics/lightgbm_missed_ksi.json`; do not edit by hand.",
        "",
        f"A missed KSI collision is a fatal or serious collision that the frozen primary model "
        f"(seed {payload['seed']}) would give priority level P3: it is outside the {budget}% of "
        f"{year}'s {payload['collisions']:,} collisions with the highest risk (ADR-0024). "
        f"Intervals are {level}% percentile bootstrap intervals ({bootstrap['resamples']:,} "
        f"resamples of the whole year, seed {bootstrap['seed']}).",
        "",
        "## How many are missed",
        "",
        *_group_lines(payload),
        "",
        "## What sets them apart (SHAP values)",
        "",
        f"Mean contributions to the log-odds, before calibration, over the KSI collisions among "
        f"{compared['sample']['collisions']:,} of {year}'s collisions drawn at random (seed "
        f"{compared['sample']['seed']}): {sizes['missed']:,.0f} missed and "
        f"{sizes['caught']:,.0f} caught. With the model's base value "
        f"({_number(compared['base'])}), the contributions add up to mean log-odds of "
        f"{_number(odds['missed'])} for the missed collisions and {_number(odds['caught'])} for "
        "the caught ones.",
        "",
        *_contribution_lines(compared["groups"], "Group of features"),
        "",
        *_contribution_lines(compared["features"], "Feature"),
        "",
        "How to read these results:",
        "",
        f"* {perfect} A random ranking would miss {1.0 - payload['primary_alert_budget']:.0%} on "
        "average.",
        f"* {payload['missed']:,.0f} KSI collisions were missed in all. The share missed is 1 "
        "minus the recall. A group's share depends on where its KSI collisions fall against the "
        "whole year's cut-off. A group the model rates low overall gets few alerts and tends to "
        "miss more: read the shares beside the alert rates in `lightgbm_subgroups.md`.",
        "* The groups' numbers of missed collisions are not given, and their shares are rounded, "
        "so that the number missed in a group too small to report cannot be worked out exactly "
        "from the others.",
        "* The missed collisions have the lower scores by definition, so their contributions add "
        "up to less. The comparison shows how that difference splits between the features, in this "
        "model. It does not say why the collisions were severe, and any reason given for a pattern "
        "is a hypothesis.",
        "* Features that carry the same information share the credit, such as the police force, "
        "the local authority and the coordinates, so read the groups of features first. Their "
        "values are the sums of their features'.",
        "* Recorded KSI reflects both how severe collisions are and how a police force records "
        "them (protocol §3). A difference between countries or between severity reporting groups "
        "may come from recording, not from severity.",
        "* The groups under 'road users involved' overlap: a collision with a pedestrian and a "
        "motorcycle is in both. A pedestrian counts if injured; a cyclist or motorcycle counts if "
        "involved, whether or not its rider was injured.",
        "* A collision tied at the cut-off counts as partly missed, so the numbers of missed and "
        "caught collisions are rounded expected values.",
        f"* These results are secondary and descriptive, without significance claims (protocol "
        f"§7), and change neither the model nor its thresholds. They are slightly optimistic: the "
        f"model's class weighting (ADR-0019) was chosen on {year}.",
        "* The intervals resample collisions only, hold the model fixed and ignore clustering by "
        "police force and over time, so they are likely too narrow (protocol §7). The "
        "contributions have no interval, and the sample adds a little noise.",
        "* No single collision is described (ADR-0024).",
    ]
    return "\n".join(lines) + "\n"


def run(
    *,
    config: figures.FigureConfig,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    table_path: Path = DEFAULT_TABLE_PATH,
) -> list[Path]:
    """Draw the figures and write the table from the stage's metrics file.

    Args:
        config: The figures' presentation settings: the resolution.
        metrics_path: The ``missed_ksi_lightgbm`` stage's output.
        figures_dir: Where to save the figures.
        table_path: Where to write the table.

    Returns:
        The figures' paths, then the table's.
    """
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    figures_dir.mkdir(parents=True, exist_ok=True)
    written = []
    with plt.style.context("default"):
        for name, draw in FIGURES.items():
            figure = draw(payload)
            path = figures_dir / name
            # No software version in the file: the same inputs give the same bytes.
            figure.savefig(path, dpi=config.figure_dpi, metadata={"Software": None})
            plt.close(figure)
            written.append(path)
            logger.info("Wrote %s", path)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(table_of(payload), encoding="utf-8", newline="\n")
    logger.info("Wrote %s", table_path)
    return [*written, table_path]


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``report_missed_ksi`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(config=figures.load_config())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
