"""Observed, expected and excess KSI by hexagon, with the recording system there (issue #20).

Protocol §9, ADR-0027, which fixed every rule here before any severity by hexagon was computed. The
hexagons use the authorities' expected risks, minimum, statistics and rule, from the same functions
(:mod:`goldenhour.spatial.excess`), with a between-place variance of their own.

* **Place:** a collision belongs to the hexagon that contains its coordinates (:func:`with_places`,
  :func:`cells`). Collisions without coordinates are counted, not mapped.
* **Recording system:** each hexagon's number of collisions under injury-based reporting. It is the
  model's ``reporting_regime``, so it follows the dates DfT publishes for each police force, not the
  records (ADR-0006). Their share is what the regime map shows beside the excess map.
* **Too small:** a hexagon below the minimum keeps its number of collisions and nothing else.
* **Police forces:** :func:`by_force` counts the authorities' results by force, for the write-up. An
  authority's result does not change.

Output: ``reports/metrics/excess_by_hexagon.json``, which is also the website's map layer. It holds
one list per value, in the order of the hexagons' codes, and no collision. What follows exactly from
other values is left out: the rates and the excess (:func:`places_of` gives them back), and the
hexagons' corners, which a code determines. :func:`checked_size` keeps it within the spec's limit.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from goldenhour.data.codebook import read_codebook
from goldenhour.evaluation.validation import LABEL, read_years
from goldenhour.features.table import DEFAULT_FEATURES_PATH
from goldenhour.params import Params, load_params
from goldenhour.spatial.excess import DEFAULT_METRICS_PATH as AUTHORITIES_PATH
from goldenhour.spatial.excess import MATCHED, analyse, totals
from goldenhour.spatial.expected_risk import (
    AUTHORITY,
    DEFAULT_PREDICTIONS_PATH,
    REPO_ROOT,
    SpatialConfig,
    load_spatial_config,
)
from goldenhour.spatial.grid import Grid, H3Grid

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "hexagons.yaml"
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "excess_by_hexagon.json"

COLLISION = ["collision_year", "collision_index"]
"""What identifies a collision in both files."""
COORDINATES = ["latitude", "longitude"]
FORCE = "police_force"
COUNTS = ("collisions", "injury_based", "observed")
VALUES = ("expected", "effective_collisions")
SHRUNK = ("estimate", "lower", "upper")
AREA_DECIMALS = 1
DECIMALS = 10
"""How the file's numbers are rounded, to keep it small. A rerun on another machine can round a last
bit the other way: that changes a number by a tenth of what the reproduction check tolerates."""


class HexagonConfig(BaseModel):
    """``ml/configs/hexagons.yaml``: the resolution, the largest file and the maps' dpi."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    resolution: int = Field(ge=0, le=15)
    max_gzip_bytes: int = Field(ge=1)
    maps_dpi: int = Field(ge=1)


def load_hexagon_config(path: Path = DEFAULT_CONFIG_PATH) -> HexagonConfig:
    """Load and validate ``hexagons.yaml``."""
    with path.open(encoding="utf-8") as handle:
        return HexagonConfig.model_validate(yaml.safe_load(handle))


def check_matched(frame: pd.DataFrame) -> None:
    """Check that each year's expected KSI is its recorded KSI, as the authorities' stage does.

    Raises:
        RuntimeError: If it is not: every hexagon's excess would then be off by the national gap.
    """
    counts = frame.assign(ksi=frame[LABEL].astype(float)).groupby("collision_year")
    sums = counts[["ksi", "expected"]].sum()
    if not np.allclose(sums["ksi"], sums["expected"], rtol=MATCHED, atol=0.0):
        raise RuntimeError("a year's expected KSI is not its recorded KSI")


def with_places(risks: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """The expected risks with each collision's coordinates and police force.

    Args:
        risks: The ``expected_risk_lightgbm`` stage's predictions.
        features: The feature table's rows of the same years.

    Returns:
        ``risks``, in its order, with the three columns added.

    Raises:
        RuntimeError: If the two do not hold the same collisions, once each.
    """
    keys = [pd.MultiIndex.from_frame(frame[COLLISION]) for frame in (risks, features)]
    if any(key.has_duplicates for key in keys) or not keys[0].sort_values().equals(
        keys[1].sort_values()
    ):
        raise RuntimeError("the expected risks and the feature table hold different collisions")
    return risks.merge(features[[*COLLISION, *COORDINATES, FORCE]], on=COLLISION, how="left")


def cells(frame: pd.DataFrame, grid: Grid) -> pd.Series:
    """The code of the hexagon that contains each collision, in ``frame``'s order."""
    points = zip(frame["latitude"], frame["longitude"], strict=True)
    codes = [grid.cell(float(latitude), float(longitude)) for latitude, longitude in points]
    return pd.Series(codes, index=frame.index, dtype="string")


def areas(codes: Iterable[str], grid: Grid) -> dict[str, float]:
    """The smallest and the largest hexagon's area on the ground, in km².

    H3's hexagons are not all of one size, and Great Britain's are smaller than the world's average.
    """
    found = [grid.area_km2(code) for code in codes]
    return {
        "smallest": round(min(found), AREA_DECIMALS),
        "largest": round(max(found), AREA_DECIMALS),
    }


def by_force(
    frame: pd.DataFrame, authorities: Mapping[str, Any], names: Mapping[str, str]
) -> dict[str, dict[str, int]]:
    """How many authorities of each police force are above 0, and how many below it.

    An authority is counted in the force that recorded most of its collisions, the first by name if
    two recorded as many. Authorities that are too small have no result and are left out.

    Args:
        frame: Each collision's authority and police force.
        authorities: The ``excess_by_authority`` stage's ``places``, by code.
        names: Each police force code's name. Codes that share a name are one force.

    Returns:
        Per force, in the order of the names: the ``authorities`` shown, those ``more_severe`` than
        expected and those whose interval is ``entirely_below_0``.

    Raises:
        RuntimeError: If a police force has no name, or an authority shown has no collision.
    """
    shown = frame.loc[frame[AUTHORITY].astype(str).isin(list(authorities)), [AUTHORITY, FORCE]]
    force = shown[FORCE].astype(str)
    if unnamed := sorted(set(force) - set(names)):
        raise RuntimeError(f"police forces without a name: {unnamed}")
    counts = pd.crosstab(shown[AUTHORITY].astype(str), force.map(names))
    if missing := sorted(set(authorities) - set(counts.index)):
        raise RuntimeError(f"authorities with a result but no collision: {missing}")
    force_of = counts.idxmax(axis="columns")
    found: dict[str, dict[str, int]] = {}
    for name in sorted(set(force_of)):
        places = [authorities[str(code)] for code in force_of.index[force_of == name]]
        found[str(name)] = {
            "authorities": len(places),
            "more_severe": sum(place["more_severe"] for place in places),
            "entirely_below_0": sum(place["shrunk"]["upper"] < 0.0 for place in places),
        }
    return found


def _columns(counts: pd.DataFrame, places: Mapping[str, Mapping[str, Any]]) -> dict[str, list[Any]]:
    """One list per value, in the order of the hexagons' codes."""
    columns: dict[str, list[Any]] = {"hexagon": list(places)}
    for name in COUNTS:
        columns[name] = counts.loc[list(places), name].tolist()
    for name in VALUES:
        columns[name] = [round(place[name], DECIMALS) for place in places.values()]
    for name in SHRUNK:
        columns[f"shrunk_{name}"] = [
            round(place["shrunk"][name], DECIMALS) for place in places.values()
        ]
    columns["more_severe"] = [place["more_severe"] for place in places.values()]
    return columns


def places_of(payload: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Each hexagon's values by its code, as :func:`~goldenhour.spatial.excess.analyse` has them.

    Args:
        payload: The content of ``excess_by_hexagon.json``.

    Returns:
        Per hexagon, its counts, rates, excess, effective number of collisions and shrunk excess.
    """
    columns = payload["hexagons"]
    places = {}
    for i, code in enumerate(columns["hexagon"]):
        place = {name: columns[name][i] for name in (*COUNTS, *VALUES, "more_severe")}
        count = place["collisions"]
        observed_rate, expected_rate = place["observed"] / count, place["expected"] / count
        places[code] = place | {
            "injury_based_share": place["injury_based"] / count,
            "observed_rate": observed_rate,
            "expected_rate": expected_rate,
            "excess": observed_rate - expected_rate,
            "shrunk": {name: columns[f"shrunk_{name}"][i] for name in SHRUNK},
        }
    return places


def checked_size(text: str, limit: int) -> int:
    """The file's size in bytes once compressed with gzip.

    Raises:
        RuntimeError: If it is above ``limit``: the spec then asks for another format (PMTiles).
    """
    size = len(gzip.compress(text.encode("utf-8"), mtime=0))
    if size > limit:
        raise RuntimeError(f"the map layer takes {size:,} bytes with gzip, above {limit:,}")
    return size


def _text(payload: Mapping[str, Any]) -> str:
    """The payload as JSON, one line per entry. A NaN, which JSON does not have, is refused."""
    entries = (
        f"{json.dumps(name)}: {json.dumps(value, separators=(',', ':'), allow_nan=False)}"
        for name, value in payload.items()
    )
    return "{\n" + ",\n".join(entries) + "\n}\n"


def run(
    predictions_path: Path,
    features_path: Path,
    *,
    grid: Grid,
    force_names: Mapping[str, str],
    params: Params,
    spatial: SpatialConfig,
    hexagons: HexagonConfig,
    authorities_path: Path = AUTHORITIES_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> dict[str, Any]:
    """Aggregate the expected risks by hexagon and write ``metrics_path``.

    Args:
        predictions_path: The ``expected_risk_lightgbm`` stage's predictions.
        features_path: The feature table, for the coordinates and the police force.
        grid: The hexagons, at ``hexagons.resolution``.
        force_names: Each police force code's name.
        params: The pipeline's parameters: the years and the confidence level.
        spatial: The minimum number of collisions and the funnel's levels.
        hexagons: The resolution and the largest file allowed.
        authorities_path: The ``excess_by_authority`` stage's output.
        metrics_path: Where to write the output.

    Returns:
        The output written.

    Raises:
        RuntimeError: If the predictions are not of exactly the training and validation years or
            not matched to the recorded KSI, the inputs are not of the same collisions, or the file
            is too large.
    """
    years = sorted([*params.splits.train_years, *params.splits.validation_years])
    risks = pd.read_parquet(predictions_path)
    found = sorted(risks["collision_year"].unique().tolist())
    if found != years:
        raise RuntimeError(f"expected the years {years}, read {found}")
    check_matched(risks)
    frame = with_places(risks, read_years(features_path, years))
    whole = {"years": years, "collisions": len(frame), "ksi": int(frame[LABEL].astype(bool).sum())}
    authorities = json.loads(authorities_path.read_text(encoding="utf-8"))
    if any(authorities[name] != value for name, value in whole.items()):
        raise RuntimeError("the authorities' results are of other collisions: rerun them")
    mapped = frame[COORDINATES].notna().all(axis="columns").to_numpy()
    located = frame.loc[mapped].reset_index(drop=True)
    confidence = params.evaluation.confidence_level
    counts = totals(located, cells(located, grid))
    analysis = analyse(counts, spatial, confidence=confidence)
    places, small = analysis.pop("places"), analysis.pop("too_small")
    payload = {
        "description": (
            "Observed, expected and excess KSI by H3 hexagon (issue #20, ADR-0027, protocol "
            "section 9). The excess is the observed minus the expected KSI rate. The shrunk excess "
            "is the empirical-Bayes estimate. More severe than expected means that its interval is "
            "entirely above 0. The injury-based collisions are those under injury-based reporting "
            "by DfT's adoption dates. Collisions that a member of the public reported later are "
            "left out (ADR-0008). Ordered by code, not ranked. It measures recorded severity once "
            "a collision has happened, not how likely one is."
        ),
        **whole,
        "without_coordinates": int((~mapped).sum()),
        "resolution": hexagons.resolution,
        "area_km2": areas([*places, *small], grid),
        "min_collisions": spatial.min_collisions,
        "confidence": confidence,
        "funnel_levels": list(spatial.funnel_levels),
        **analysis,
        "authorities_by_force": by_force(frame, authorities["places"], force_names),
        "hexagons": _columns(counts, places),
        "too_small": {"hexagon": list(small), "collisions": list(small.values())},
    }
    text = _text(payload)
    size = checked_size(text, hexagons.max_gzip_bytes)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Wrote %s (%d bytes with gzip)", metrics_path, size)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``excess_by_hexagon`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_hexagon_config()
    run(
        DEFAULT_PREDICTIONS_PATH,
        DEFAULT_FEATURES_PATH,
        grid=H3Grid(config.resolution),
        force_names=read_codebook().field("collision", FORCE).codes,
        params=load_params(),
        spatial=load_spatial_config(),
        hexagons=config,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
