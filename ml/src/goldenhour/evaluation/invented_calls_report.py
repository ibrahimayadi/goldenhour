"""The invented calls' figure and table: the DVC ``report_calls`` stage (#18, ADR-0024).

Both are drawn from ``reports/metrics/lightgbm_calls.json`` alone, so a change here scores nothing
again:

* ``reports/figures/lightgbm_calls.png``: for each call, what raises and what lowers its risk;
* ``reports/tables/lightgbm_calls.md``: each call's story, risk and priority level, every feature's
  value and contribution, and how to read them.

As the other SHAP figures, it is drawn with matplotlib's default style and from rounded values, so
that a rerun on another machine gives the same pixels (ADR-0015).

Run with ``python -m goldenhour.evaluation.invented_calls_report``.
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
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from goldenhour.evaluation import figures
from goldenhour.evaluation.invented_calls import DEFAULT_METRICS_PATH
from goldenhour.evaluation.lightgbm_validation import REPO_ROOT
from goldenhour.evaluation.subgroup_report import rounded
from goldenhour.evaluation.validation import DECIMALS

logger = logging.getLogger(__name__)

DEFAULT_FIGURE_PATH = REPO_ROOT / "reports" / "figures" / "lightgbm_calls.png"
DEFAULT_TABLE_PATH = REPO_ROOT / "reports" / "tables" / "lightgbm_calls.md"
FIGURE_SIZE = (10.0, 11.0)
"""The figure's width and height in inches."""
LEGEND_SHARE = 0.03
"""The share of the figure's height kept for the legend under its panels."""
RAISES, LOWERS = "C1", "C0"
"""The colours of a contribution above and below 0."""


def _number(value: float) -> str:
    """``value`` with its sign, to the results tables' decimals, never as a negative zero."""
    return f"{round(value, DECIMALS) + 0.0:+.{DECIMALS}f}"


def _by_size(items: Mapping[str, Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The items from the contribution furthest from 0 to the closest."""
    return sorted(items.values(), key=lambda item: -abs(item["contribution"]))


def bars_of(call: Mapping[str, Any], shown: int) -> list[tuple[str, float]]:
    """Each bar's label and length: the ``shown`` largest contributions, then the rest's sum."""
    features = _by_size(call["features"])
    bars = [(f"{item['label']}: {item['value']}", item["contribution"]) for item in features]
    rest = [length for _, length in bars[shown:]]
    return [*bars[:shown], (f"The other {len(rest)} features together", sum(rest))]


def _draw(axis: Axes, call: Mapping[str, Any], shown: int) -> None:
    """One call's bars, the largest contribution first."""
    bars = bars_of(call, shown)
    lengths = [length for _, length in bars]
    axis.barh(
        range(len(bars)), lengths, color=[RAISES if length > 0 else LOWERS for length in lengths]
    )
    axis.set_yticks(range(len(bars)), [label for label, _ in bars])
    axis.invert_yaxis()
    axis.axvline(0.0, color="grey", linewidth=1)
    axis.set_title(
        f"{call['title']}: {call['level']}, estimated risk {call['risk']:.0%}", fontsize="medium"
    )
    axis.grid(axis="x", alpha=0.3)


def calls_figure(payload: Mapping[str, Any]) -> Figure:
    """One panel per call: what raises its risk and what lowers it."""
    payload = rounded(payload)
    calls = list(payload["calls"].values())
    figure, axes = plt.subplots(len(calls), 1, figsize=FIGURE_SIZE, sharex=True, squeeze=False)
    for axis, call in zip(axes[:, 0], calls, strict=True):
        _draw(axis, call, payload["shown"])
    axes[-1, 0].set_xlabel("Contribution to the log-odds of KSI, before calibration")
    figure.suptitle("Why the primary LightGBM gives three invented calls their risk")
    names = {RAISES: "Raises the risk", LOWERS: "Lowers the risk"}
    handles = [Patch(color=color, label=label) for color, label in names.items()]
    figure.legend(handles=handles, loc="lower center", ncols=len(handles), fontsize="small")
    figure.tight_layout(rect=(0.0, LEGEND_SHARE, 1.0, 1.0))
    return figure


def _call_lines(call: Mapping[str, Any], base: float) -> list[str]:
    """One call's section of the table."""
    total = sum(item["contribution"] for item in call["features"].values())
    return [
        f"## {call['title']}",
        "",
        call["story"],
        "",
        f"**Priority {call['level']}, estimated risk {call['risk']:.1%}** (calibrated). Before "
        f"calibration, the model's risk is {call['risk_before_calibration']:.1%}: the base value "
        f"({_number(base)}) and the contributions ({_number(total)}) add up to log-odds of "
        f"{_number(call['log_odds'])}.",
        "",
        "| Group of features | Contribution |",
        "|---|---|",
        *(
            f"| {item['label']} | {_number(item['contribution'])} |"
            for item in _by_size(call["groups"])
        ),
        "",
        "| Feature | Value | Contribution |",
        "|---|---|---|",
        *(
            f"| {item['label']} | {item['value']} | {_number(item['contribution'])} |"
            for item in _by_size(call["features"])
        ),
        "",
    ]


def table_of(payload: Mapping[str, Any]) -> str:
    """The results table in Markdown, generated from the metrics file alone."""
    first, second = payload["cutoffs"].items()
    lines = [
        "# Three invented calls, explained",
        "",
        "Generated by `python -m goldenhour.evaluation.invented_calls_report` from "
        "`reports/metrics/lightgbm_calls.json`; do not edit by hand.",
        "",
        "**No call below is a real collision.** They were written, and committed in "
        "`ml/configs/invented_calls.yaml`, before the model scored them, without reading a "
        "collision record. Any resemblance to a real collision is chance (ADR-0024).",
        "",
        *(
            line
            for call in payload["calls"].values()
            for line in _call_lines(call, payload["base"])
        ),
        "How to read these results:",
        "",
        "* The estimated risk is the model's probability that a collision reported like this one "
        "is recorded as fatal or serious (KSI). It describes no particular collision, and does "
        "not say how the invented one would have ended.",
        f"* {first[0]} is an estimated risk above {first[1]:.1%}, and {second[0]} one above "
        f"{second[1]:.1%} that is not {first[0]}. These cut-offs flag the 10% and the 20% of the "
        "validation year's collisions with the highest risk (ADR-0021). The rest are P3.",
        "* A contribution is how far a feature moved this prediction up (above 0) or down (below "
        "0) from the model's base value. It is in log-odds, before calibration: 0.693 doubles the "
        "odds, and -0.693 halves them.",
        "* The contributions explain what the model does, not what causes a severe collision. The "
        "model learned associations in recorded data, and its place features may carry part of "
        "how a police force records severity (protocol §3).",
        "* Features that carry the same information share the credit, such as the police force, "
        "the local authority and the coordinates, so read the groups first. A group's value is "
        "the sum of its features'.",
        "* A feature also counts when it says no: 'Motorcycle involved: No' can move the risk, "
        "because the model starts from an average over collisions with and without one.",
        "* The model uses only the features listed. It does not know, for example, how fast the "
        "vehicles were going, how old the people are, or that one car ran into the back of "
        "another.",
        "* Three calls are examples, not evidence of how well the model works. That is measured "
        "on the whole validation year (`lightgbm_validation.md`), and what it misses is in "
        "`lightgbm_missed_ksi.md`.",
    ]
    return "\n".join(lines) + "\n"


def run(
    *,
    config: figures.FigureConfig,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    figure_path: Path = DEFAULT_FIGURE_PATH,
    table_path: Path = DEFAULT_TABLE_PATH,
) -> list[Path]:
    """Draw the figure and write the table from the stage's metrics file.

    Args:
        config: The figures' presentation settings: the resolution.
        metrics_path: The ``explain_calls`` stage's output.
        figure_path: Where to save the figure.
        table_path: Where to write the table.

    Returns:
        The figure's path, then the table's.
    """
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    for path in (figure_path, table_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    with plt.style.context("default"):
        figure = calls_figure(payload)
        # No software version in the file: the same inputs give the same bytes.
        figure.savefig(figure_path, dpi=config.figure_dpi, metadata={"Software": None})
        plt.close(figure)
    table_path.write_text(table_of(payload), encoding="utf-8", newline="\n")
    for path in (figure_path, table_path):
        logger.info("Wrote %s", path)
    return [figure_path, table_path]


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``report_calls`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(config=figures.load_config())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
