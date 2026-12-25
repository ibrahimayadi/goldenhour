"""The authorities' table and funnel plot: the DVC ``report_excess_by_authority`` stage (issue #20).

ADR-0027. Both are made from the metrics files of ``expected_risk_lightgbm`` and
``excess_by_authority`` alone; nothing is scored or aggregated here.

* ``reports/tables/excess_by_authority.md``: the results. Its conclusion is written by
  :func:`conclusion`, with the rule and the wording that ADR-0027 fixed before any excess, and any
  severity by authority, was computed. The authorities are in the order of their codes, not ranked;
* ``reports/figures/excess_by_authority.png``: the funnel plot.

As the project's other figures, it is drawn with matplotlib's default style, so that a rerun on
another machine gives the same pixels (ADR-0015).

Run with ``python -m goldenhour.spatial.authority_report``.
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
import numpy as np
from matplotlib.figure import Figure

from goldenhour.evaluation import figures
from goldenhour.spatial.excess import DEFAULT_METRICS_PATH, two_sided
from goldenhour.spatial.expected_risk import DEFAULT_METRICS_PATH as RISK_METRICS_PATH
from goldenhour.spatial.expected_risk import REPO_ROOT

logger = logging.getLogger(__name__)

DEFAULT_FIGURE_PATH = REPO_ROOT / "reports" / "figures" / "excess_by_authority.png"
DEFAULT_TABLE_PATH = REPO_ROOT / "reports" / "tables" / "excess_by_authority.md"
FIGURE_SIZE = (10.0, 6.0)
"""Width and height in inches."""
PERCENT = 100.0
DRAWN_DECIMALS = 6
"""A percentage-point bound that is 0 to this many decimals is floating-point noise."""
CURVE_POINTS = 200
MARGIN = 1.15
"""How far the funnel's curves reach beyond the smallest and the largest place."""

MORE = "More severe than expected"
BELOW = "Interval entirely below 0"
OTHER = "Not shown to be more severe than expected"
STYLES: Mapping[str, Mapping[str, Any]] = {
    OTHER: {"color": "#8a8f98", "marker": "o"},
    BELOW: {"color": "#257de0", "marker": "v"},
    MORE: {"color": "#f47230", "marker": "^"},
}
"""A colour and a marker per result, so that no result is told apart by its colour alone."""
LINES = ("--", ":")
"""The funnel limits' line styles, from the narrowest to the widest."""
REGIME_NAMES = {
    "injury_based": "Injury-based system",
    "severity_based": "No injury-based system",
}


def result_of(place: Mapping[str, Any]) -> str:
    """The place's result, by ADR-0027's rule on its shrunk interval."""
    if place["shrunk"]["lower"] > 0:
        return MORE
    return BELOW if place["shrunk"]["upper"] < 0 else OTHER


def _points(value: float, decimals: int = 1) -> str:
    """A rate difference in signed percentage points, never as a signed zero."""
    rounded = round(PERCENT * value, decimals)
    return f"{rounded:+.{decimals}f}" if rounded else f"{0.0:.{decimals}f}"


def _percent(value: float) -> str:
    return f"{PERCENT * value:.1f}%"


def _shrunk(value: Mapping[str, float]) -> str:
    """The shrunk excess and its interval, with more decimals if one would hide a bound's sign.

    The result depends on which side of 0 a bound is, so a bound that is not 0 is never shown as 0.
    """
    bounds = [
        PERCENT * bound
        for bound in (value["lower"], value["upper"])
        if round(PERCENT * bound, DRAWN_DECIMALS)
    ]
    decimals = 1
    while decimals < DRAWN_DECIMALS and any(round(bound, decimals) == 0 for bound in bounds):
        decimals += 1
    estimate, lower, upper = (
        _points(value[key], decimals) for key in ("estimate", "lower", "upper")
    )
    return f"{estimate} ({lower} to {upper})"


def _funnel(place: Mapping[str, Any]) -> str:
    if place["beyond"] is None:
        return "inside"
    side = "above" if place["z"] > 0 else "below"
    return f"{side} {_level(place['beyond'])}"


def _level(level: float) -> str:
    """``95%`` for 0.95 and ``99.8%`` for 0.998."""
    return f"{round(PERCENT * level, 1):g}%"


def _row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return [_row(header), "|---|" + "---|" * (len(header) - 1), *(_row(row) for row in rows)]


def _span(payload: Mapping[str, Any]) -> str:
    return f"{payload['years'][0]} to {payload['years'][-1]}"


def _spread(between_sd: float) -> str:
    """What the estimated spread of the true excess means, with a warning if it is 0."""
    if between_sd == 0.0:
        return (
            "Chance alone explains the spread between authorities, so every shrunk excess is 0 "
            "and its interval has no width. That does not show that the authorities are alike: the "
            "data cannot tell them apart."
        )
    return (
        "The true excess varies between authorities with an estimated standard deviation of "
        f"{PERCENT * between_sd:.1f} percentage points."
    )


def conclusion(payload: Mapping[str, Any]) -> str:
    """The conclusion, by the rule and the wording that ADR-0027 fixed in advance.

    Args:
        payload: The ``excess_by_authority`` stage's output.

    Returns:
        One paragraph.
    """
    counts, level = payload["counts"], _level(payload["confidence"])
    rest = counts["shown"] - counts["more_severe"]
    return (
        f"**{counts['more_severe']} of the {counts['shown']} authorities with at least "
        f"{payload['min_collisions']} collisions are more severe than expected**: their recorded "
        f"collisions of {_span(payload)} were more severe than expected given their conditions "
        f"(shrunk {level} interval entirely above 0). The other {rest} are not shown to be more "
        f"severe than expected; {counts['entirely_below_0']} of these have an interval entirely "
        "below 0. In either direction, a difference can come from how severity is recorded, and "
        f"not only from the places. {_spread(payload['between_sd'])}"
    )


def figure_of(payload: Mapping[str, Any]) -> Figure:
    """The funnel plot: each authority's excess against its effective number of collisions."""
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    places = list(payload["places"].values())
    sizes = [place["effective_collisions"] for place in places]
    grid = np.geomspace(min(sizes) / MARGIN, max(sizes) * MARGIN, CURVE_POINTS)
    error = PERCENT * np.sqrt(payload["mean_variance"] / grid)
    for level, line in zip(payload["funnel_levels"], LINES, strict=True):
        limit = two_sided(level) * error
        axis.plot(grid, limit, line, color="black", linewidth=1, label=f"{_level(level)} limits")
        axis.plot(grid, -limit, line, color="black", linewidth=1)
    axis.axhline(0.0, color="grey", linewidth=1)
    for result, style in STYLES.items():
        chosen = [place for place in places if result_of(place) == result]
        axis.plot(
            [place["effective_collisions"] for place in chosen],
            [PERCENT * place["excess"] for place in chosen],
            linestyle="none",
            markersize=5,
            label=f"{result} ({len(chosen)})",
            **style,
        )
    axis.set_xscale("log")
    axis.set(
        title=f"Excess KSI by local highway authority, {_span(payload)}",
        xlabel="Effective number of collisions (log scale)",
        ylabel="Observed minus expected KSI rate (percentage points)",
    )
    axis.grid(alpha=0.3)
    # Below the plot, so that it covers no authority.
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize="small")
    figure.tight_layout()
    return figure


def _checks(risk: Mapping[str, Any]) -> list[str]:
    return _table(
        [
            "Year",
            "Collisions",
            "Recorded KSI rate",
            "Mean risk before matching",
            "Constant added (logit)",
            "Calibration slope",
            "ROC-AUC",
        ],
        [
            [
                year,
                f"{entry['collisions']:,}",
                _percent(entry["ksi_rate"]),
                _percent(entry["mean_risk_before_matching"]),
                f"{entry['shift']:+.3f}",
                f"{entry['calibration_slope']:.3f}",
                f"{entry['roc_auc']:.3f}",
            ]
            for year, entry in risk["years"].items()
        ],
    )


def table_of(payload: Mapping[str, Any], risk: Mapping[str, Any]) -> str:
    """The results table, in Markdown.

    Args:
        payload: The ``excess_by_authority`` stage's output.
        risk: The ``expected_risk_lightgbm`` stage's metrics.

    Returns:
        The file's text.
    """
    counts, level = payload["counts"], _level(payload["confidence"])
    trained = f"{risk['train_years'][0]} to {risk['train_years'][-1]}"
    outside = "; ".join(
        f"{counts['outside_funnel'][str(one)]} are outside the {_level(one)} limits, where chance "
        f"alone would put about {counts['outside_funnel_by_chance'][str(one)]:.1f}"
        for one in payload["funnel_levels"]
    )
    small = ", ".join(f"{code} ({count})" for code, count in payload["too_small"].items())
    lines = [
        f"# Where collisions are more severe than expected: local authorities, {_span(payload)}",
        "",
        "Generated by `python -m goldenhour.spatial.authority_report` from",
        "`reports/metrics/excess_by_authority.json` and",
        "`reports/metrics/lightgbm_expected_risk.json`. The rules are in ADR-0027.",
        "",
        conclusion(payload),
        "",
        "## How to read it",
        "",
        "* **Expected** is what the KSI model's configuration predicts from a collision's",
        "  conditions, without its location and without the trunk road flag. That flag is",
        "  missing for all of Scotland and Wales, so it would tell the model the country. No",
        "  authority is scored by a model that saw its outcomes, and each year's total matches the",
        "  recorded KSI.",
        "* **Excess** is the observed minus the expected KSI rate, in percentage points.",
        f"* **Shrunk excess** pulls small authorities towards 0. Its {level} interval decides the",
        "  result.",
        f"* **Funnel:** of the {counts['shown']} authorities, {outside}.",
        "* **It is not a ranking.** The authorities are in the order of their codes (Office for",
        "  National Statistics).",
        "* **An excess is not a cause.** It can come from the roads, from the people and vehicles",
        "  on them, or from how a police force records severity.",
        "* **It is not a collision risk.** There is no traffic data: this is severity once a",
        "  collision has happened.",
        "* **An excess that many authorities share can be hidden,** because the model can learn it",
        "  from the others.",
        "* An authority here is an area. It includes motorways and trunk roads that the council",
        "  does not manage. Without the flag, the model adjusts for them only through the road's",
        "  class, its speed limit and similar conditions, so an authority with many trunk roads",
        "  can look more severe partly for that reason.",
        "* The intervals take the expected risks as known, so they are somewhat too narrow.",
        "",
        "## By reporting regime",
        "",
        "An excess in one regime can come from the recording or from the places that use it. This",
        "table cannot tell which, and no conclusion is drawn from it. The regime is one of the",
        "model's inputs, so it also absorbs any genuine place effect that the forces without an",
        "injury-based system share.",
        "",
        *_table(
            ["Regime", "Collisions", "Observed", "Expected", "Excess (points)"],
            [
                [
                    REGIME_NAMES[name],
                    f"{entry['collisions']:,}",
                    _percent(entry["observed_rate"]),
                    _percent(entry["expected_rate"]),
                    _points(entry["excess"], 2),
                ]
                for name, entry in payload["by_regime"].items()
            ],
        ),
        "",
        "## Checks of the expected risks",
        "",
        f"Every model is trained on {trained}, without the authorities it scores. By year, before",
        "matching:",
        "",
        *_checks(risk),
        "",
        "By fold of authorities, after matching. A fold's own total is not matched:",
        "",
        *_table(
            ["Fold", "Authorities", "Collisions", "Recorded KSI rate", "Expected KSI rate"],
            [
                [
                    str(number),
                    str(fold["authorities"]),
                    f"{fold['collisions']:,}",
                    _percent(fold["ksi"] / fold["collisions"]),
                    _percent(fold["expected_ksi"] / fold["collisions"]),
                ]
                for number, fold in enumerate(risk["folds"], start=1)
            ],
        ),
        "",
        "## Every authority",
        "",
        *_table(
            [
                "Authority code",
                "Collisions",
                "Injury-based system",
                "Observed KSI rate",
                "Expected KSI rate",
                "Excess (points)",
                f"Shrunk excess (points, {level} interval)",
                "Funnel",
                "Result",
            ],
            [
                [
                    code,
                    f"{place['collisions']:,}",
                    f"{PERCENT * place['injury_based_share']:.0f}%",
                    _percent(place["observed_rate"]),
                    _percent(place["expected_rate"]),
                    _points(place["excess"]),
                    _shrunk(place["shrunk"]),
                    _funnel(place),
                    result_of(place),
                ]
                for code, place in payload["places"].items()
            ],
        ),
        "",
        f"Too small, with fewer than {payload['min_collisions']} collisions (collisions in "
        f"brackets): {small or 'none'}.",
        f"Without an authority in the data, so not shown: {payload['without_authority']:,} of "
        f"{payload['collisions']:,} collisions.",
    ]
    return "\n".join(lines) + "\n"


def run(
    *,
    config: figures.FigureConfig,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    risk_metrics_path: Path = RISK_METRICS_PATH,
    figure_path: Path = DEFAULT_FIGURE_PATH,
    table_path: Path = DEFAULT_TABLE_PATH,
) -> tuple[Path, Path]:
    """Draw the funnel plot and write the table from the two stages' metrics files.

    Args:
        config: The figures' presentation settings: the resolution.
        metrics_path: The ``excess_by_authority`` stage's output.
        risk_metrics_path: The ``expected_risk_lightgbm`` stage's metrics.
        figure_path: Where to save the figure.
        table_path: Where to write the table.

    Returns:
        The figure's and the table's paths.
    """
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    risk = json.loads(risk_metrics_path.read_text(encoding="utf-8"))
    with plt.style.context("default"):
        figure = figure_of(payload)
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        # No software version in the file: the same inputs give the same bytes.
        figure.savefig(figure_path, dpi=config.figure_dpi, metadata={"Software": None})
        plt.close(figure)
    logger.info("Wrote %s", figure_path)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(table_of(payload, risk), encoding="utf-8", newline="\n")
    logger.info("Wrote %s", table_path)
    return figure_path, table_path


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``report_excess_by_authority`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(config=figures.load_config())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
