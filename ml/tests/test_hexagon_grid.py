"""H3's hexagons, as the spatial layer uses them (goldenhour.spatial.grid, issue #20, ADR-0027)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from goldenhour import reproduction
from goldenhour.evaluation import figures
from goldenhour.spatial import excess, hexagon_report, hexagons
from goldenhour.spatial.expected_risk import load_spatial_config
from goldenhour.spatial.grid import H3Grid
from hexagon_fixtures import FORCES, PARAMS, collisions

CONFIG = hexagons.load_hexagon_config()
SPATIAL = load_spatial_config()
GRID = H3Grid(CONFIG.resolution)
KM = 6371.0088 * np.pi / 180.0
"""Kilometres per degree of latitude, on the sphere that H3 uses."""


@pytest.mark.parametrize(
    ("latitude", "longitude", "resolution", "code"),
    [
        # The example of H3's Python documentation (github.com/uber/h3-py, readme.md).
        (37.769377, -122.388903, 9, "89283082e73ffff"),
        # The Statue of Liberty, in the documentation of its C library (github.com/uber/h3).
        (40.689167, -74.044444, 10, "8a2a1072b59ffff"),
    ],
)
def test_the_codes_are_those_that_h3_publishes(
    latitude: float, longitude: float, resolution: int, code: str
) -> None:
    assert H3Grid(resolution).cell(latitude, longitude) == code


@given(st.floats(49.8, 60.9), st.floats(-8.7, 1.8))
def test_a_point_is_inside_the_hexagon_that_holds_it(latitude: float, longitude: float) -> None:
    """Over all of Great Britain. It fails if latitude and longitude are swapped anywhere."""
    code = GRID.cell(latitude, longitude)
    corners = np.array(GRID.boundary(code))
    assert corners.shape == (6, 2)
    ahead = np.roll(corners, -1, axis=0) - corners
    towards = np.array([latitude, longitude]) - corners
    side = ahead[:, 0] * towards[:, 1] - ahead[:, 1] * towards[:, 0]
    # The real sides are arcs of great circles, which straight lines follow to within metres.
    assert (side <= 1e-5).all() or (side >= -1e-5).all()
    # The second character of a code is its resolution.
    assert code[1] == str(CONFIG.resolution)


@pytest.mark.parametrize("place", [(50.07, -5.71), (52.48, -1.90), (55.95, -3.19), (60.80, -0.80)])
def test_the_maps_give_a_hexagon_the_area_that_h3_gives_it(place: tuple[float, float]) -> None:
    code = GRID.cell(*place)
    x, y = hexagon_report.corners(code, GRID).T * KM
    drawn = abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2.0
    assert GRID.area_km2(code) == pytest.approx(drawn, rel=0.001)


def test_the_hexagons_of_great_britain_are_smaller_than_the_world_s_average() -> None:
    """H3's own table gives 36.1 km² for resolution 6. The write-up must not state that."""
    points = [(50.07, -5.71), (51.51, -0.13), (55.95, -3.19), (60.80, -0.80)]
    found = hexagons.areas([GRID.cell(*point) for point in points], GRID)
    assert 27.0 < found["smallest"] < found["largest"] < 36.0


class NoisyGrid(H3Grid):
    """H3's hexagons, with corners off by one unit in their last digit, as on another machine."""

    def __init__(self, seed: int) -> None:
        super().__init__(CONFIG.resolution)
        self._random = np.random.default_rng(seed)

    def boundary(self, cell: str) -> list[tuple[float, float]]:
        exact = np.array(super().boundary(cell))
        noisy = np.nextafter(exact, exact + self._random.integers(-1, 2, exact.shape))
        return [(float(latitude), float(longitude)) for latitude, longitude in noisy]


# Before the corners were rounded, these two seeds changed the titles' and the legends' pixels.
@pytest.mark.parametrize("grid", [GRID, NoisyGrid(3), NoisyGrid(4)], ids=["exact", "3", "4"])
def test_the_committed_figures_are_the_committed_file_s_on_any_machine(
    grid: H3Grid, tmp_path: Path
) -> None:
    """CI compares the figures pixel by pixel, on another system than theirs (ADR-0015)."""
    made = hexagon_report.run(
        grid=grid,
        maps_dpi=CONFIG.maps_dpi,
        config=figures.load_config(),
        maps_path=tmp_path / "maps.png",
        funnel_path=tmp_path / "funnel.png",
        table_path=tmp_path / "table.md",
    )
    committed = (hexagon_report.DEFAULT_MAPS_PATH, hexagon_report.DEFAULT_FUNNEL_PATH)
    for path, drawn in zip(committed, made, strict=False):
        assert reproduction.same_pixels(path.read_bytes(), drawn.read_bytes()), path.name


def test_the_layer_runs_on_h3_s_hexagons(tmp_path: Path) -> None:
    """Every stage of the layer, on invented collisions around one point."""
    centre = GRID.cell(54.5, -2.0)
    latitude, longitude = np.array(GRID.boundary(centre)).mean(axis=0)
    frame = collisions({"hex005000005000": 600}, seed=3)
    frame["latitude"] += latitude - frame["latitude"].mean()
    frame["longitude"] += longitude - frame["longitude"].mean()
    frame["local_authority"], frame["police_force"] = "E00000001", "1"
    for year in frame["collision_year"].unique():
        rows = frame["collision_year"] == year
        scale = frame.loc[rows, "ksi"].sum() / frame.loc[rows, "expected"].sum()
        frame.loc[rows, "expected"] *= scale
    predictions, features = tmp_path / "predictions.parquet", tmp_path / "features.parquet"
    risk = ["ksi", "local_authority", "reporting_regime", "expected"]
    frame[[*hexagons.COLLISION, *risk]].to_parquet(predictions, index=False)
    place = [*hexagons.COORDINATES, hexagons.FORCE]
    frame[[*hexagons.COLLISION, *place]].to_parquet(features, index=False)
    excess.run(
        predictions, params=PARAMS, spatial=SPATIAL, metrics_path=tmp_path / "authorities.json"
    )
    payload = hexagons.run(
        predictions,
        features,
        grid=GRID,
        force_names=FORCES,
        params=PARAMS,
        spatial=SPATIAL,
        hexagons=CONFIG,
        authorities_path=tmp_path / "authorities.json",
        metrics_path=tmp_path / "hexagons.json",
    )
    counts = dict(
        zip(payload["hexagons"]["hexagon"], payload["hexagons"]["collisions"], strict=True)
    )
    counts |= dict(
        zip(payload["too_small"]["hexagon"], payload["too_small"]["collisions"], strict=True)
    )
    assert sum(counts.values()) == len(frame)
    assert max(counts, key=lambda code: counts[code]) == centre
    maps, funnel, table = hexagon_report.run(
        grid=GRID,
        maps_dpi=CONFIG.maps_dpi,
        config=figures.load_config(),
        metrics_path=tmp_path / "hexagons.json",
        maps_path=tmp_path / "maps.png",
        funnel_path=tmp_path / "funnel.png",
        table_path=tmp_path / "table.md",
    )
    assert maps.stat().st_size > 0 < funnel.stat().st_size
    area = GRID.area_km2(centre)
    assert payload["area_km2"]["smallest"] <= area + 0.05
    assert payload["area_km2"]["largest"] >= area - 0.05
    assert f"to {payload['area_km2']['largest']} km² each" in table.read_text(encoding="utf-8")
