"""The hexagons' maps, funnel plot and write-up (issue #20).

ADR-0027. All are made from ``excess_by_hexagon.json`` alone and the hexagons' corners; nothing is
scored or aggregated here.

* ``reports/figures/excess_by_hexagon_maps.png``: two maps side by side, of the shrunk excess and of
  the reporting regime (protocol §9). A dot marks a hexagon that is more severe than expected;
* ``reports/figures/excess_by_hexagon_funnel.png``: the authorities' funnel plot, for the hexagons;
* ``reports/tables/excess_by_hexagon.md``: the conclusion, in the authorities' wording, how to read
  the maps, and the authorities' results by police force.

The classes of both maps were set before any severity by hexagon was computed.
As the project's other figures, they are drawn with matplotlib's default style, so that a rerun on
another machine gives the same pixels (ADR-0015).
"""

from __future__ import annotations

import argparse
import json
import logging
import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from goldenhour.evaluation import figures
from goldenhour.spatial import authority_report
from goldenhour.spatial.authority_report import (
    MORE,
    PERCENT,
    _level,
    _percent,
    _span,
    _spread,
    _table,
)
from goldenhour.spatial.expected_risk import REPO_ROOT
from goldenhour.spatial.grid import Grid, H3Grid
from goldenhour.spatial.hexagons import DEFAULT_METRICS_PATH, load_hexagon_config, places_of

logger = logging.getLogger(__name__)

DEFAULT_MAPS_PATH = REPO_ROOT / "reports" / "figures" / "excess_by_hexagon_maps.png"
DEFAULT_FUNNEL_PATH = REPO_ROOT / "reports" / "figures" / "excess_by_hexagon_funnel.png"
DEFAULT_TABLE_PATH = REPO_ROOT / "reports" / "tables" / "excess_by_hexagon.md"
MAPS_SIZE = (11.0, 12.5)
"""Width and height in inches: Great Britain is about twice as tall as it is wide."""
MARGINS = {"left": 0.0, "right": 1.0, "bottom": 0.12, "top": 0.97, "wspace": 0.0}
"""Where the maps are in the figure. The legends take the space below them."""
FUNNEL_MARKER = 2.5
"""Smaller than the authorities' markers: there are many more hexagons."""
LINE = 100
"""The longest line of the write-up's lists."""
CENTRAL_MERIDIAN = -2.0
"""The longitude drawn vertical, in degrees: the British National Grid's."""
CORNER_DECIMALS = 9
"""The corners' decimals, in degrees: about 0.1 mm. Two machines can differ in the last digit of a
cosine, and the titles are centred on the outermost corners. Without rounding, that digit can change
the shade of a letter's edge, and the reproduction check allows no difference (ADR-0015)."""


class Classes(NamedTuple):
    """How a map divides a value: class i starts at ``edges[i - 1]``, which belongs to it."""

    edges: tuple[float, ...]
    names: tuple[str, ...]
    colours: tuple[str, ...]


EXCESS = Classes(
    edges=(-10.0, -5.0, -2.0, 2.0, 5.0, 10.0),
    names=(
        "More than 10 below",
        "5 to 10 below",
        "2 to 5 below",
        "Within 2 of 0",
        "2 to 5 above",
        "5 to 10 above",
        "More than 10 above",
    ),
    colours=("#0e3d7e", "#2370cd", "#84b9f3", "#c9c9c9", "#f09a8a", "#d14a3f", "#7f1512"),
)
"""The shrunk excess, in percentage points: a grey middle, and one hue on each side."""
SHARE = Classes(
    # Any share above 0 is out of the first class, and only a share of 1 is in the last.
    edges=(float(np.nextafter(0.0, 1.0)), 0.25, 0.5, 0.75, 1.0),
    names=("None", "Under 25%", "25% to 50%", "50% to 75%", "75% to 100%", "All"),
    colours=("#b9abf0", "#9c88e6", "#7e67da", "#6248c6", "#482ea3", "#2d1a70"),
)
"""The share of a hexagon's collisions under injury-based reporting. No class is grey: on the other
map, grey is a result."""
NO_RATE: Mapping[str, Any] = {"facecolor": "#ececec", "edgecolor": "#ececec", "linewidth": 0.3}
"""A hexagon below the minimum."""
EMPTY: Mapping[str, Any] = {"facecolor": "white", "edgecolor": "#8a8f98", "linewidth": 0.5}
"""The legend's entry for a hexagon without any collision analysed, which is not drawn."""
DOT: Mapping[str, Any] = {
    "color": "black",
    "markeredgecolor": "white",
    "markeredgewidth": 0.4,
    "markersize": 2.0,
}
"""Black with a white edge, to be seen on the lightest and on the darkest class."""

type Array = npt.NDArray[np.float64]


def class_of(value: float, classes: Classes) -> int:
    """The number of the class that holds ``value``, from 0."""
    return int(np.digitize(value, classes.edges))


def plane(latitude: float, longitude: float) -> tuple[float, float]:
    """A point's position on the maps, in degrees of latitude.

    The sinusoidal projection: every hexagon gets the area it has on the ground.
    """
    return (longitude - CENTRAL_MERIDIAN) * float(np.cos(np.radians(latitude))), latitude


def corners(cell: str, grid: Grid) -> Array:
    """A hexagon's corners on the maps, one per row."""
    exact = [plane(latitude, longitude) for latitude, longitude in grid.boundary(cell)]
    return np.round(np.array(exact), CORNER_DECIMALS)


def _key(classes: Classes, chosen: Sequence[int]) -> list[Patch]:
    """The legend's entry of each class, with its number of hexagons."""
    return [
        Patch(facecolor=colour, label=f"{name} ({chosen.count(number):,})")
        for number, (name, colour) in enumerate(zip(classes.names, classes.colours, strict=True))
    ]


def _legend(axis: Axes, title: str, handles: Sequence[Patch | Line2D]) -> None:
    # Below the map, so that it covers no hexagon.
    axis.legend(
        handles=handles,
        title=title,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=2,
        markerscale=2,
        frameon=False,
        fontsize="small",
        title_fontsize="small",
    )


def maps_of(payload: Mapping[str, Any], grid: Grid) -> Figure:
    """The map of the shrunk excess, and beside it the map of the recording system.

    Args:
        payload: The content of ``excess_by_hexagon.json``.
        grid: The hexagons it was made with.

    Returns:
        A figure with two maps of the same hexagons.
    """
    places = places_of(payload)
    shapes = [corners(code, grid) for code in places]
    small = [corners(code, grid) for code in payload["too_small"]["hexagon"]]
    excess = [class_of(PERCENT * place["shrunk"]["estimate"], EXCESS) for place in places.values()]
    share = [class_of(place["injury_based_share"], SHARE) for place in places.values()]
    dots = [
        shape.mean(axis=0)
        for shape, place in zip(shapes, places.values(), strict=True)
        if place["more_severe"]
    ]
    figure, axes = plt.subplots(1, 2, figsize=MAPS_SIZE, sharex=True, sharey=True)
    for axis, classes, chosen in zip(axes, (EXCESS, SHARE), (excess, share), strict=True):
        colours = [classes.colours[number] for number in chosen]
        # Without smoothed edges, so that each pixel has a colour of the legend. The file is also
        # three times smaller.
        axis.add_collection(PolyCollection(small, **NO_RATE, antialiased=False))
        axis.add_collection(
            PolyCollection(shapes, facecolor=colours, linewidth=0, antialiased=False)
        )
        axis.set_aspect("equal")
        axis.set_axis_off()
    left, right = axes
    left.autoscale_view()
    left.plot(*np.reshape(dots, (-1, 2)).T, "o", **DOT)
    left.set_title(f"Shrunk excess KSI, {_span(payload)}")
    right.set_title(f"Share under injury-based reporting, {_span(payload)}")
    grey = Patch(
        **NO_RATE,
        label=f"Fewer than {payload['min_collisions']} collisions, no rate ({len(small):,})",
    )
    white = Patch(**EMPTY, label="No collision analysed")
    meaning = (
        f"Dot: {MORE.lower()} ({len(dots):,})\n"
        f"No dot: not shown to be ({len(shapes) - len(dots):,})"
    )
    dot = Line2D([], [], linestyle="none", marker="o", label=meaning, **DOT)
    _legend(left, "Shrunk excess, percentage points", [*_key(EXCESS, excess), grey, white, dot])
    _legend(
        right,
        "Share of the hexagon's collisions, by DfT's adoption dates",
        [*_key(SHARE, share), grey, white],
    )
    figure.subplots_adjust(**MARGINS)
    return figure


def funnel_of(payload: Mapping[str, Any]) -> Figure:
    """The funnel plot: the authorities', drawn with the hexagons."""
    figure = authority_report.figure_of({**payload, "places": places_of(payload)})
    (axis,) = figure.axes
    axis.set_title(f"Excess KSI by hexagon, {_span(payload)}")
    for line in axis.lines:
        line.set_markersize(FUNNEL_MARKER)
    return figure


def conclusion(payload: Mapping[str, Any]) -> str:
    """The conclusion, in the authorities' words: ADR-0027 gives both the same rule and wording."""
    counts, level = payload["counts"], _level(payload["confidence"])
    rest = counts["shown"] - counts["more_severe"]
    return (
        f"**{counts['more_severe']:,} of the {counts['shown']:,} hexagons with at least "
        f"{payload['min_collisions']} collisions are more severe than expected**: their recorded "
        f"collisions of {_span(payload)} were more severe than expected given their conditions "
        f"(shrunk {level} interval entirely above 0). The other {rest:,} are not shown to be more "
        f"severe than expected; {counts['entirely_below_0']:,} of these have an interval entirely "
        "below 0. In either direction, a difference can come from how severity is recorded, and "
        "not only from the places. "
        + _spread(payload["between_sd"]).replace("authorities", "hexagons")
    )


def force_pattern(forces: Mapping[str, Mapping[str, int]]) -> dict[str, int]:
    """How many police forces with two or more authorities show each pattern of results.

    Args:
        forces: The ``authorities_by_force`` of ``excess_by_hexagon.json``.

    Returns:
        The number of forces per pattern. Every such force is in one pattern.
    """
    found = dict.fromkeys(("all_above", "all_below", "one_side", "none", "both_sides"), 0)
    for force in forces.values():
        total, above, below = (
            force[name] for name in ("authorities", "more_severe", "entirely_below_0")
        )
        if total < 2:
            continue
        if above and below:
            found["both_sides"] += 1
        elif total in (above, below):
            found["all_above" if above else "all_below"] += 1
        else:
            found["one_side" if above or below else "none"] += 1
    return found


def _bullets(texts: Sequence[str]) -> list[str]:
    """Each text as an item of a Markdown list, wrapped between words."""
    return [
        line
        for text in texts
        for line in textwrap.wrap(
            text,
            LINE,
            initial_indent="* ",
            subsequent_indent="  ",
            break_long_words=False,
            break_on_hyphens=False,
        )
    ]


def _forces(payload: Mapping[str, Any]) -> list[str]:
    forces = payload["authorities_by_force"]
    pattern = force_pattern(forces)
    return [
        "## The authorities' results by police force",
        "",
        "Read the maps with this pattern in mind. What the authorities of a police force share is",
        "how it records severity, and also their region, its roads and its emergency care. These",
        "data cannot tell which of these explains a pattern. **So do not read an authority's or a",
        "hexagon's result as local danger.**",
        "",
        f"{sum(pattern.values())} forces have two or more of the authorities shown:",
        "",
        *_bullets(
            [
                f"in {pattern['all_above']}, every authority is more severe than expected;",
                f"in {pattern['all_below']}, every authority has an interval entirely below 0;",
                f"in {pattern['one_side']}, some are on one side of 0 and the rest are not shown "
                "to differ;",
                f"in {pattern['none']}, none is shown to differ;",
                f"in {pattern['both_sides']}, some are above 0 and others below it.",
            ]
        ),
        "",
        "An authority is counted in the force that recorded most of its collisions. The forces are",
        "in the order of their names, not ranked.",
        "",
        *_table(
            [
                "Police force",
                "Authorities shown",
                "More severe than expected",
                "Not shown to differ",
                "Interval entirely below 0",
            ],
            [
                [
                    name,
                    str(force["authorities"]),
                    str(force["more_severe"]),
                    str(force["authorities"] - force["more_severe"] - force["entirely_below_0"]),
                    str(force["entirely_below_0"]),
                ]
                for name, force in forces.items()
            ],
        ),
    ]


def _reading(payload: Mapping[str, Any]) -> list[str]:
    """How to read the maps, and what they cannot show."""
    counts, level = payload["counts"], _level(payload["confidence"])
    area = payload["area_km2"]
    mapped = payload["collisions"] - payload["without_coordinates"]
    held = sum(payload["hexagons"]["collisions"])
    outside = "; ".join(
        f"{counts['outside_funnel'][str(one)]:,} are outside the {_level(one)} limits, where "
        f"chance alone would put about {counts['outside_funnel_by_chance'][str(one)]:.1f}"
        for one in payload["funnel_levels"]
    )
    return [
        f"**The hexagons** are H3's at resolution {payload['resolution']}, of "
        f"{area['smallest']} to {area['largest']} km² each. The {counts['shown']:,} shown with a "
        f"rate hold "
        f"{held:,} of the {mapped:,} collisions mapped ({_percent(held / mapped)}). The other "
        f"{counts['too_small']:,} have fewer than {payload['min_collisions']} collisions and get "
        "no rate. A white one inside the land has no collision analysed.",
        "**The collisions analysed** are those that the KSI model is about. The ones that a member "
        "of the public reported later are left out (ADR-0008), so a hexagon can have more "
        "collisions on record than are counted here.",
        "**Left:** the shrunk excess, the observed minus the expected KSI rate, pulled towards 0 "
        "where there are few collisions. A dot marks a hexagon that is more severe than expected: "
        f"its {level} interval is entirely above 0. **Without a dot, a hexagon is not shown to be "
        "more severe than expected, whatever its colour.** Grey can mean close to expected, or "
        "too few collisions to tell. An interval entirely below 0 has no mark here; the funnel "
        "plot shows it.",
        "**Right:** the share of the hexagon's collisions under injury-based reporting. It "
        "follows the dates that DfT publishes for each police force, not the records. DfT calls "
        "them indicative, and some are known to be off by a month or more (ADR-0006). A share "
        "between none and all can mean that the force changed system during these years, or that "
        "more than one force recorded collisions in the hexagon. The expected "
        "risk uses the same dates, so an excess can still come from how severity is recorded.",
        "**The maps show land, not collisions.** A city's many collisions fill only a few "
        "hexagons.",
        "**It is not a ranking.** No hexagon is ranked, and the file is in the order of their "
        "codes.",
        "**An excess is not a cause.** It can come from the roads, from the people and vehicles "
        "on them, or from how a police force records severity.",
        "**It is not a collision risk.** There is no traffic data: this is severity once a "
        "collision has happened.",
        "**Neighbouring hexagons are not separate findings.** A country or a police force can "
        "share an excess. It then shows on many hexagons at once, and is one difference, recorded "
        "or real.",
        "**Some excess can be hidden.** A hexagon can cross an authority's border, so part of it "
        "may have trained the model that scores the rest. The model can also learn part of a "
        "shared excess from other places, and count it as expected.",
        "**Trunk roads.** Without the trunk road flag, the model adjusts for them only through "
        "the road's class, its speed limit and similar conditions. One trunk road can dominate a "
        "hexagon, which can then look more severe partly for that reason.",
        "**Small hexagons** are pulled towards the national level. If small places as a group "
        "differ from it, they are pulled too far.",
        f"**Funnel:** of the {counts['shown']:,} hexagons, {outside} "
        f"(`reports/figures/{DEFAULT_FUNNEL_PATH.name}`).",
        "The intervals take the expected risks as known, so they are somewhat too narrow. The "
        "normal approximation behind them, and behind the funnel's limits, is rough for hexagons "
        f"with few more than {payload['min_collisions']} collisions.",
    ]


def table_of(payload: Mapping[str, Any]) -> str:
    """The write-up, in Markdown.

    Args:
        payload: The content of ``excess_by_hexagon.json``.

    Returns:
        The file's text.
    """
    lines = [
        f"# Where collisions are more severe than expected: hexagons, {_span(payload)}",
        "",
        "Generated by `goldenhour.spatial.hexagon_report` from",
        "`reports/metrics/excess_by_hexagon.json`, which holds every hexagon's values. The rules",
        "are in ADR-0027.",
        "",
        conclusion(payload),
        "",
        f"![Two maps of the same hexagons: the shrunk excess KSI, and the share of collisions "
        f"under injury-based reporting](../figures/{DEFAULT_MAPS_PATH.name})",
        "",
        "## How to read the maps",
        "",
        *_bullets(_reading(payload)),
        "",
        *_forces(payload),
        "",
        f"Without coordinates in the data, so not mapped: {payload['without_coordinates']:,} of "
        f"{payload['collisions']:,} collisions.",
    ]
    return "\n".join(lines) + "\n"


def _save(figure: Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # No software version in the file: the same inputs give the same bytes.
    figure.savefig(path, dpi=dpi, metadata={"Software": None})
    plt.close(figure)
    logger.info("Wrote %s", path)


def run(
    *,
    grid: Grid,
    maps_dpi: int,
    config: figures.FigureConfig,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    maps_path: Path = DEFAULT_MAPS_PATH,
    funnel_path: Path = DEFAULT_FUNNEL_PATH,
    table_path: Path = DEFAULT_TABLE_PATH,
) -> tuple[Path, Path, Path]:
    """Draw the maps and the funnel plot, and write the table, from the hexagons' file.

    Args:
        grid: The hexagons the file was made with.
        maps_dpi: The maps' resolution.
        config: The funnel plot's presentation settings: its resolution.
        metrics_path: The hexagons' file.
        maps_path: Where to save the maps.
        funnel_path: Where to save the funnel plot.
        table_path: Where to write the table.

    Returns:
        The paths of the maps, the funnel plot and the table.
    """
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    with plt.style.context("default"):
        _save(maps_of(payload, grid), maps_path, maps_dpi)
        _save(funnel_of(payload), funnel_path, config.figure_dpi)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(table_of(payload), encoding="utf-8", newline="\n")
    logger.info("Wrote %s", table_path)
    return maps_path, funnel_path, table_path


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``report_excess_by_hexagon`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_hexagon_config()
    run(grid=H3Grid(config.resolution), maps_dpi=config.maps_dpi, config=figures.load_config())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
