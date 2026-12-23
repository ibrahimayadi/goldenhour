"""The explanations' figures and table: the DVC ``report_explanations`` stage (#18, ADR-0024).

All are drawn from ``reports/metrics/lightgbm_shap.json`` alone, so a change here explains nothing
again:

* ``reports/figures/lightgbm_shap_1_importance.png``: each feature group's and each feature's mean
  absolute contribution;
* ``reports/figures/lightgbm_shap_2_dependence.png``: the contributions at each value of the
  features the spec names;
* ``reports/figures/lightgbm_shap_3_age.png``: the same for age, from the model with the borderline
  tier (K4);
* ``reports/figures/lightgbm_shap_4_examples.png``: what moved the risk of three example
  collisions (K7);
* ``reports/tables/lightgbm_shap.md``: the same numbers, and how to read them.

As the subgroups' figure, they are drawn with matplotlib's default style and from rounded values,
so that a rerun on another machine gives the same pixels (ADR-0015).

Run with ``python -m goldenhour.evaluation.explanation_report``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from textwrap import fill
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from goldenhour.evaluation import figures
from goldenhour.evaluation.explanations import BORDERLINE, DEFAULT_METRICS_PATH, PRIMARY, REPO_ROOT
from goldenhour.evaluation.subgroup_report import rounded
from goldenhour.evaluation.validation import DECIMALS

logger = logging.getLogger(__name__)

DEFAULT_FIGURES_DIR = REPO_ROOT / "reports" / "figures"
DEFAULT_TABLE_PATH = REPO_ROOT / "reports" / "tables" / "lightgbm_shap.md"
IMPORTANCE_SIZE = (12.0, 7.0)
DEPENDENCE_SIZE = (13.0, 7.5)
AGE_SIZE = (8.0, 3.6)
EXAMPLES_SIZE = (10.0, 12.5)
"""The figures' widths and heights in inches."""
SHOWN = 8
"""The features named in each example's panel; the others are added into one bar."""
FEATURE_GAP = 0.6
"""Extra space between two features in one dependence panel, in rows."""
MARGIN = 0.6
"""Space above the first and below the last row of a dependence panel, in rows."""
LEGEND_SHARE = 0.05
"""The share of a figure's height kept for the legend under its panels."""
LABEL_WIDTH = 50
"""The most characters on one line of a label: DfT's longest needs two."""
RAISES, LOWERS = "C1", "C0"
"""matplotlib's orange and blue, which colour-blind readers can tell apart."""
LOG_ODDS = "Contribution to the log-odds of KSI, before calibration"
HIDDEN = "not shown"

Levels = Mapping[str, Mapping[str, Any]]


def _number(value: float) -> str:
    """``value`` with its sign, to the results tables' decimals, never as a negative zero."""
    return f"{round(value, DECIMALS) + 0.0:+.{DECIMALS}f}"


def _middle(low: str, high: str) -> str:
    """The share of collisions between two of the file's quantiles, such as ``p5`` and ``p95``."""
    return f"Middle {float(high[1:]) - float(low[1:]):g}% of collisions"


def _levels(payload: Mapping[str, Any]) -> str:
    """What the priority levels mean, by the alert budgets that bound them (ADR-0021)."""
    budgets = payload[PRIMARY]["priority_levels"]
    return (
        f"P1 is the top {budgets['P1']}% by risk, P2 the rest of the top {budgets['P2']}%, "
        "P3 all others."
    )


def _place_legend(figure: Figure, axis: Axes) -> None:
    """Put ``axis``'s legend under the panels, where it hides nothing, and fit the rest above."""
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=len(labels), fontsize="small")
    figure.tight_layout(rect=(0.0, LEGEND_SHARE, 1.0, 1.0))


def _by_size(items: Mapping[str, Mapping[str, Any]], key: str) -> list[Mapping[str, Any]]:
    """The items from the largest absolute ``key`` to the smallest; ties keep their order."""
    return sorted(items.values(), key=lambda item: -abs(item[key]))


def importance_figure(payload: Mapping[str, Any]) -> Figure:
    """Each group's and each feature's mean absolute contribution, from the largest."""
    payload = rounded(payload)
    figure, axes = plt.subplots(1, 2, figsize=IMPORTANCE_SIZE)
    titles = {"groups": "By group of features", "features": "By feature"}
    for axis, (kind, title) in zip(axes, titles.items(), strict=True):
        items = _by_size(payload[PRIMARY]["importance"][kind], "mean_absolute")
        axis.barh([item["label"] for item in items], [item["mean_absolute"] for item in items])
        axis.invert_yaxis()
        axis.set_title(title, fontsize="medium")
        axis.set_xlabel("Mean absolute contribution to the\nlog-odds of KSI, before calibration")
        axis.grid(axis="x", alpha=0.3)
    figure.suptitle(
        f"What moves the primary LightGBM's risk most ({payload['sample']['collisions']:,} "
        f"collisions of {payload['year']})"
    )
    figure.tight_layout()
    return figure


def _rows(features: Mapping[str, Mapping[str, Any]]) -> Iterator[tuple[float, str, Any]]:
    """Each described value's height, label and numbers in a dependence panel."""
    height = 0.0
    for feature in features.values():
        for level in feature["values"].values():
            if level["reported"]:
                name = f"{feature['label']}: {level['label']}" if len(features) > 1 else None
                yield height, f"{name or level['label']} ({level['collisions']:,})", level
                height += 1.0
        height += FEATURE_GAP


def _draw_panel(axis: Axes, panel: Mapping[str, Any]) -> None:
    """One panel: each value's mean contribution, over its middle half and its wider range."""
    rows = list(_rows(panel["features"]))
    heights = [height for height, _, _ in rows]
    levels = [level for _, _, level in rows]
    lowest, lower, upper, highest = levels[0]["quantiles"]
    axis.axvline(0.0, color="grey", linestyle="--", linewidth=1)
    for (low, high), width in (((lowest, highest), 1.0), ((lower, upper), 5.0)):
        left = [level["quantiles"][low] for level in levels]
        right = [level["quantiles"][high] for level in levels]
        axis.hlines(
            heights, left, right, color="C0", linewidth=width, alpha=0.6, label=_middle(low, high)
        )
    axis.plot([level["mean"] for level in levels], heights, "o", color="black", label="Mean")
    axis.set_yticks(heights, [label for _, label, _ in rows])
    axis.set_ylim(heights[-1] + MARGIN, heights[0] - MARGIN)
    axis.set_title(panel["title"], fontsize="medium")
    axis.grid(axis="x", alpha=0.3)


def dependence_figure(payload: Mapping[str, Any]) -> Figure:
    """The primary model's contributions at each value of the features the spec names."""
    payload = rounded(payload)
    panels = payload[PRIMARY]["dependence"]
    figure, axes = plt.subplots(2, math.ceil(len(panels) / 2), figsize=DEPENDENCE_SIZE, sharex=True)
    for axis, panel in zip(axes.flat, panels.values(), strict=True):
        _draw_panel(axis, panel)
    for axis in axes[-1]:
        axis.set_xlabel(LOG_ODDS)
    figure.suptitle(
        "How each value moves the primary LightGBM's risk (number of collisions in brackets)"
    )
    _place_legend(figure, axes[0][0])
    return figure


def age_figure(payload: Mapping[str, Any]) -> Figure:
    """The contributions of age, from the model with the borderline tier."""
    payload = rounded(payload)
    (panel,) = payload[BORDERLINE]["dependence"].values()
    figure, axis = plt.subplots(figsize=AGE_SIZE)
    _draw_panel(axis, panel)
    axis.set_xlabel(LOG_ODDS)
    figure.suptitle("Age, in the model with the borderline tier (not the primary model)")
    _place_legend(figure, axis)
    return figure


def _example_bars(example: Mapping[str, Any]) -> list[tuple[str, float]]:
    """The largest contributions with their features' values, then the sum of the others."""
    ordered = _by_size(example["features"], "contribution")
    bars = [
        (f"{item['label']}: {item['value'] or HIDDEN}", item["contribution"])
        for item in ordered[:SHOWN]
    ]
    others = ordered[SHOWN:]
    if others:
        total = sum(item["contribution"] for item in others)
        bars.append((f"The {len(others)} other features together", total))
    return bars


def examples_figure(payload: Mapping[str, Any]) -> Figure:
    """What raised and lowered the risk of the example at each priority level."""
    payload = rounded(payload)
    examples = payload[PRIMARY]["examples"]
    figure, axes = plt.subplots(len(examples), 1, figsize=EXAMPLES_SIZE, sharex=True)
    for axis, (level, example) in zip(axes, examples.items(), strict=True):
        bars = _example_bars(example)
        for (raises, colour), label in zip(
            ((True, RAISES), (False, LOWERS)), ("Raises the risk", "Lowers the risk"), strict=True
        ):
            widths = [value if (value > 0.0) == raises else 0.0 for _, value in bars]
            axis.barh(range(len(bars)), widths, color=colour, label=label)
        labels = [fill(label, LABEL_WIDTH) for label, _ in bars]
        axis.set_yticks(range(len(bars)), labels, fontsize="small")
        axis.invert_yaxis()
        axis.axvline(0.0, color="grey", linewidth=1)
        axis.set_title(
            f"{level}: risk {example['risk']:.1%} "
            f"({example['risk_before_calibration']:.1%} before calibration)",
            fontsize="medium",
        )
        axis.grid(axis="x", alpha=0.3)
    axes[-1].set_xlabel(LOG_ODDS)
    figure.suptitle(
        "What moves the primary LightGBM's risk for one collision per priority level: "
        f"the one\nat the level's median risk in {payload['year']}. {_levels(payload)}"
    )
    _place_legend(figure, axes[0])
    return figure


FIGURES: Mapping[str, Callable[[Mapping[str, Any]], Figure]] = {
    "lightgbm_shap_1_importance.png": importance_figure,
    "lightgbm_shap_2_dependence.png": dependence_figure,
    "lightgbm_shap_3_age.png": age_figure,
    "lightgbm_shap_4_examples.png": examples_figure,
}
"""Each figure's file name and how it is drawn."""


def _importance_lines(items: Levels, header: str) -> list[str]:
    return [
        f"| {header} | Mean absolute contribution |",
        "|---|---|",
        *(
            f"| {item['label']} | {item['mean_absolute']:.{DECIMALS}f} |"
            for item in _by_size(items, "mean_absolute")
        ),
    ]


def _dependence_lines(panels: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """One row per described value, then the values with too few collisions."""
    features = [item for panel in panels.values() for item in panel["features"].values()]
    levels = [(item["label"], level) for item in features for level in item["values"].values()]
    low, *_, high = next(level["quantiles"] for _, level in levels if level["reported"])
    lines = [
        f"| Feature | Value | Collisions | Mean | {_middle(low, high)} | Odds multiplied by |",
        "|---|---|---|---|---|---|",
        *(
            f"| {name} | {level['label']} | {level['collisions']:,} | {_number(level['mean'])} | "
            f"{_number(level['quantiles'][low])} to {_number(level['quantiles'][high])} | "
            f"{math.exp(level['mean']):.2f} |"
            for name, level in levels
            if level["reported"]
        ),
    ]
    few = [
        f"{name}: {level['label']} ({level['collisions']:,})"
        for name, level in levels
        if not level["reported"]
    ]
    return [*lines, "", f"**Too few collisions to describe:** {'; '.join(few) or 'none'}."]


def _example_lines(level: str, example: Mapping[str, Any]) -> list[str]:
    return [
        f"### {level}",
        "",
        f"Risk {example['risk']:.1%} after calibration, {example['risk_before_calibration']:.1%} "
        f"before. The level has {example['collisions']:,} collisions.",
        "",
        "| Feature | Value | Contribution |",
        "|---|---|---|",
        *(
            f"| {item['label']} | {item['value'] or HIDDEN} | {_number(item['contribution'])} |"
            for item in _by_size(example["features"], "contribution")
        ),
        "",
    ]


def table_of(payload: Mapping[str, Any]) -> str:
    """The results table in Markdown, generated from the metrics file alone."""
    year, sample = payload["year"], payload["sample"]
    primary, borderline = payload[PRIMARY], payload[BORDERLINE]
    lines = [
        f"# What moves LightGBM's risk on {year} (SHAP values)",
        "",
        "Generated by `python -m goldenhour.evaluation.explanation_report` from "
        "`reports/metrics/lightgbm_shap.json`; do not edit by hand.",
        "",
        f"Importance and dependence describe {sample['collisions']:,} of {year}'s "
        f"{payload['collisions']:,} collisions, drawn at random (seed {sample['seed']}). "
        "Contributions are in log-odds, before calibration (ADR-0024).",
        "",
        "## Importance (primary model)",
        "",
        *_importance_lines(primary["importance"]["groups"], "Group of features"),
        "",
        *_importance_lines(primary["importance"]["features"], "Feature"),
        "",
        "## By value (primary model)",
        "",
        *_dependence_lines(primary["dependence"]),
        "",
        "## Age (the model with the borderline tier, not the primary model)",
        "",
        "Age is not known reliably at the first call, so the primary model does not use it "
        "(ADR-0007).",
        "",
        *_dependence_lines(borderline["dependence"]),
        "",
        "## Three examples (primary model)",
        "",
        f"The collision at the median risk of each priority level, over all of {year}. "
        f"{_levels(payload)}",
        "",
        "The hour, day, month, coordinates, police force and local authority are not shown, nor "
        "are three values that would point to them. The lighting, the weather and the kind of area "
        "are shown, and still say something about when and where.",
        "",
        *(
            line
            for level, item in primary["examples"].items()
            for line in _example_lines(level, item)
        ),
        "How to read these results:",
        "",
        "* They explain what the model does, not what causes a severe collision. The model learned "
        "associations in recorded data.",
        "* A contribution is how far a feature moved the prediction up (above 0) or down (below 0) "
        "from the model's base value, about its average over its training collisions. A "
        "contribution of 0.693 doubles the odds of KSI that the model gives before calibration, "
        "and -0.693 halves them. 'Odds multiplied by' converts the mean. Calibration then changes "
        "the risk again: with the base value, contributions add up to the log-odds of the risk "
        "before calibration.",
        "* The mean absolute contribution says how much a feature moves the risk, not in which "
        "direction.",
        "* Features that carry the same information share the credit, such as the police force, "
        "the local authority and the coordinates. So a single feature can look less important "
        "than what it stands for; read the groups first. Groups may share credit too, for example "
        "the hour of day with the lighting, so a small value does not prove that a group does not "
        "matter. A group's features are added within each collision before the mean, so the "
        "groups' values are not sums of their features'.",
        "* Recorded KSI reflects both how severe collisions are and how a police force records "
        "them (protocol §3). The place and the severity reporting system may carry part of that "
        "difference in recording.",
        "* A value's contribution varies between collisions because their other features change "
        "how much it matters. 'Middle 90%' leaves out the lowest and the highest 5%.",
        "* The model with the borderline tier is another model, with more features. Its "
        "contributions are not comparable one by one with the primary model's.",
        "* A pedestrian counts if injured; a cyclist or motorcycle counts if involved, whether or "
        "not its rider was injured. A child is aged 0 to 15 and an older person 66 or over, among "
        "the injured only.",
        "* In the examples, the contribution of a value that is not shown can still hint at it.",
        "* The examples are typical of their level's risk, not of its reasons: another collision "
        "with the same risk can have other reasons.",
        "* The sample adds a little noise. No interval is given, and no significance is claimed "
        "(protocol §7).",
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
        metrics_path: The ``explain_lightgbm`` stage's output.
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
    """Command-line entry point (the DVC ``report_explanations`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(config=figures.load_config())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
