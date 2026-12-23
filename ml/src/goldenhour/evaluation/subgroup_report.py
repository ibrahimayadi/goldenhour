"""The subgroups' figure and table: the DVC ``report_subgroups`` stage (issue #18, ADR-0024).

Both are drawn from ``reports/metrics/lightgbm_subgroups.json`` alone, so a change here computes
no result again:

* ``reports/figures/lightgbm_subgroups.png``: each group's PR-AUC beside its KSI rate, its
  ROC-AUC, its calibration intercept and its alert rate, with their intervals;
* ``reports/tables/lightgbm_subgroups.md``: every group's size and metrics, the groups that are
  too small, and how to read them.

The figure is drawn with matplotlib's default style, whatever the user's ``matplotlibrc``, and
saved without a software version, so the same file gives the same bytes. It is drawn from rounded
values, so that a rerun on another machine, whose floats differ in their last bits, gives the
same pixels (ADR-0015).

Run with ``python -m goldenhour.evaluation.subgroup_report``.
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
from goldenhour.evaluation.subgroups import ALERT_RATE, DEFAULT_METRICS_PATH, REPO_ROOT, ROAD_USERS
from goldenhour.evaluation.validation import DECIMALS

logger = logging.getLogger(__name__)

DEFAULT_FIGURE_PATH = REPO_ROOT / "reports" / "figures" / "lightgbm_subgroups.png"
DEFAULT_TABLE_PATH = REPO_ROOT / "reports" / "tables" / "lightgbm_subgroups.md"
FIGURE_SIZE = (13.0, 6.0)
"""Width and height in inches: four panels side by side, one row per group."""
DIMENSION_GAP = 0.6
"""Extra space between two dimensions in the figure, in rows."""
MAX_INTERVALS = 4
"""The most intervals between ticks on a panel's axis, so that its labels stand apart."""
RANKING = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC"}
CALIBRATION = {
    "calibration_intercept": "Calibration intercept",
    "calibration_slope": "Calibration slope",
    "ece": "ECE",
}
PERCENT = 100
DRAWN_DECIMALS = 9
"""The decimals the figure is drawn from: far finer than a pixel, and coarser than the float noise
between machines. That noise can move a panel's title by a fraction of a pixel, the likely cause
of CI's first failed check on #150."""


def _number(value: float) -> str:
    """``value`` to the results tables' decimals, never as a negative zero."""
    return f"{round(value, DECIMALS) + 0.0:.{DECIMALS}f}"


def _interval(value: Mapping[str, float]) -> str:
    estimate, lower, upper = (_number(value[key]) for key in ("estimate", "lower", "upper"))
    return f"{estimate} ({lower} to {upper})"


def _share(value: Mapping[str, float]) -> str:
    """A share as a percentage, with its interval."""
    estimate, lower, upper = (value[key] * PERCENT for key in ("estimate", "lower", "upper"))
    return f"{estimate:.1f}% ({lower:.1f} to {upper:.1f})"


def _reported(dimension: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [group for group in dimension["groups"].values() if group["reported"]]


def _too_small(payload: Mapping[str, Any]) -> list[str]:
    """Every group below the minimum size, with its size."""
    return [
        f"{dimension['label']}: {group['label']} ({group['collisions']:,} collisions, "
        f"{group['ksi']:,} KSI)"
        for dimension in payload["dimensions"].values()
        for group in dimension["groups"].values()
        if not group["reported"]
    ]


def rounded(value: Any) -> Any:
    """``value`` with every float in its dictionaries rounded to :data:`DRAWN_DECIMALS`."""
    if isinstance(value, Mapping):
        return {key: rounded(item) for key, item in value.items()}
    return round(value, DRAWN_DECIMALS) if isinstance(value, float) else value


def figure_of(payload: Mapping[str, Any]) -> Figure:
    """Each reported group's PR-AUC and KSI rate, ROC-AUC, calibration intercept and alert rate."""
    payload = rounded(payload)
    level = round(payload["bootstrap"]["confidence"] * PERCENT)
    budget = suite.budget_name(payload["primary_alert_budget"])
    whole = payload["metrics"]
    rows: list[Mapping[str, Any]] = []
    heights: list[float] = []
    height = 0.0
    for dimension in payload["dimensions"].values():
        for group in _reported(dimension):
            rows.append(group)
            heights.append(height)
            height += 1.0
        height += DIMENSION_GAP
    panels = {
        "pr_auc": ("PR-AUC, beside the KSI rate", None),
        "roc_auc": ("ROC-AUC", whole["roc_auc"]["estimate"]),
        "calibration_intercept": (
            "Calibration intercept\n(above 0: risk predicted too low)",
            whole["calibration_intercept"]["estimate"],
        ),
        ALERT_RATE: (
            f"Alert rate at the {budget}% budget",
            payload["primary_alert_budget"],
        ),
    }
    figure, axes = plt.subplots(1, len(panels), figsize=FIGURE_SIZE, sharey=True)
    for axis, (name, (title, reference)) in zip(axes, panels.items(), strict=True):
        values = [group["metrics"][name] for group in rows]
        if reference is not None:
            label = f"All of {payload['year']}"
            axis.axvline(reference, color="grey", linestyle="--", linewidth=1, label=label)
        # The interval and the estimate are drawn apart, because a percentile interval need not
        # contain its estimate, and error bars cannot be negative.
        axis.hlines(heights, [v["lower"] for v in values], [v["upper"] for v in values])
        axis.plot([v["estimate"] for v in values], heights, "o", label=f"Group ({level}% interval)")
        if name == "pr_auc":
            rates = [group["ksi_rate"] for group in rows]
            axis.plot(rates, heights, "|", color="grey", markersize=12, label="KSI rate")
        axis.set_title(title, fontsize="medium")
        axis.locator_params(axis="x", nbins=MAX_INTERVALS)
        axis.grid(axis="x", alpha=0.3)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), fontsize="small")
    axes[0].set_yticks(heights, [f"{group['label']} ({group['collisions']:,})" for group in rows])
    axes[0].invert_yaxis()
    figure.suptitle(f"The primary LightGBM in subgroups of {payload['year']}'s collisions")
    figure.tight_layout()
    return figure


def _table(payload: Mapping[str, Any], header: Sequence[str], whole: Sequence[str]) -> list[str]:
    """A table's first lines: its header and the whole year's row."""
    return [
        "| " + " | ".join(["Group", *header]) + " |",
        "|---|" + "---|" * len(header),
        "| " + " | ".join([f"All of {payload['year']}", *whole]) + " |",
    ]


def table_of(payload: Mapping[str, Any]) -> str:
    """The results table in Markdown, generated from the metrics file alone."""
    year, bootstrap, minimum = payload["year"], payload["bootstrap"], payload["minimum"]
    level = round(bootstrap["confidence"] * PERCENT)
    budget = suite.budget_name(payload["primary_alert_budget"])
    whole = payload["metrics"]
    lines = [
        f"# LightGBM in subgroups of {year}",
        "",
        "Generated by `python -m goldenhour.evaluation.subgroup_report` from "
        "`reports/metrics/lightgbm_subgroups.json`; do not edit by hand.",
        "",
        f"The frozen primary model (seed {payload['seed']}) on {year}'s "
        f"{payload['collisions']:,} collisions, of which {payload['ksi']:,} KSI "
        f"({payload['ksi_rate']:.1%}), in the protocol's subgroups (§8, ADR-0024). Intervals are "
        f"{level}% percentile bootstrap intervals ({bootstrap['resamples']:,} resamples of the "
        f"whole year, seed {bootstrap['seed']}).",
        "",
        "## Ranking and alerts (uncalibrated score)",
        "",
        *_table(
            payload,
            ["Collisions", "KSI rate", *RANKING.values(), f"Alert rate at {budget}%"],
            [
                f"{payload['collisions']:,}",
                f"{payload['ksi_rate']:.1%}",
                *(_interval(whole[name]) for name in RANKING),
                f"{payload['primary_alert_budget']:.1%} (the budget)",
            ],
        ),
    ]
    for dimension in payload["dimensions"].values():
        for group in _reported(dimension):
            measured = group["metrics"]
            cells = [
                f"{dimension['label']}: {group['label']}",
                f"{group['collisions']:,}",
                f"{group['ksi_rate']:.1%}",
                *(_interval(measured[name]) for name in RANKING),
                _share(measured[ALERT_RATE]),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Calibration (cross-fitted calibrated predictions)",
        "",
        *_table(payload, list(CALIBRATION.values()), [_interval(whole[n]) for n in CALIBRATION]),
    ]
    for dimension in payload["dimensions"].values():
        for group in _reported(dimension):
            cells = [
                f"{dimension['label']}: {group['label']}",
                *(_interval(group["metrics"][name]) for name in CALIBRATION),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    small = _too_small(payload)
    lines += [
        "",
        f"**Too small to report** (fewer than {minimum['collisions']:,} collisions or "
        f"{minimum['ksi']:,} KSI): " + ("; ".join(small) if small else "none") + ".",
        "",
        "How to read these results:",
        "",
        "* They are secondary and descriptive, without significance claims (protocol §7), and none "
        "of them changes the model, its calibrator or its thresholds.",
        "* PR-AUC depends on the group's KSI rate, which is about a random ranking's PR-AUC. "
        "Compare a group's PR-AUC with its own KSI rate, not with another group's PR-AUC. ROC-AUC "
        "is not mechanically affected by the rate.",
        "* The ranking metrics compare collisions within one group. They do not say how the group "
        "ranks against the others; the alert rate does. The whole year's ROC-AUC also "
        "counts ranking between groups, so a group can be below it for that reason alone.",
        f"* The alert rate is the share of the group's collisions among the {budget}% of the "
        "year with the highest risk. Read it beside the KSI rate: where severity is recorded in "
        "the same way, a group with a higher KSI rate usually gets more alerts, but not always: "
        "alerts go to the highest risks, not to the highest average.",
        "* Recorded KSI reflects both how severe collisions are and how a police force records "
        "them (protocol §3). In an injury-based system the officer records the injury and the "
        "system derives the severity; otherwise the officer judges it. So a difference in KSI "
        "rate or alert rate between the two severity reporting groups, or between countries, may "
        "come from recording, not from severity: a force without an injury-based system may get "
        "fewer alerts because it records fewer injuries as serious (ADR-0006).",
        "* Read the results by country and by severity reporting together, because the forces' "
        "systems differ between regions. The groups follow DfT's adoption dates, which DfT "
        "calls indicative (ADR-0010).",
        "* A calibration intercept above 0 means that the group had more KSI collisions than "
        "predicted, and below 0 fewer. A slope below 1 means that its predictions are too spread "
        f"out, and above 1 too close together. Over all of {year} they are near 0 and 1 by "
        "construction, because the calibrator was fitted on that year (cross-fitted).",
        f"* ECE uses the year's {payload['calibration_bins']} bins of predicted risk, the same "
        "for every group. Sampling noise tends to raise it, more in a small group, so do not "
        "compare ECE between groups of very different sizes.",
        f"* The groups under {payload['dimensions'][ROAD_USERS]['label'].lower()!r} overlap: a "
        "collision with a pedestrian and a motorcycle is in both. A pedestrian counts if injured; "
        "a cyclist or motorcycle counts if involved, whether or not its rider was injured.",
        f"* The {year} results are slightly optimistic: the model's class weighting (ADR-0019) and "
        "its calibration method were chosen on this year.",
        "* The intervals resample collisions only, hold the model and its calibrator fixed, and "
        "ignore clustering by police force and over time, so they are likely too narrow "
        "(protocol §7).",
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
        metrics_path: The ``subgroups_lightgbm`` stage's output.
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
    """Command-line entry point (the DVC ``report_subgroups`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(config=figures.load_config())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
