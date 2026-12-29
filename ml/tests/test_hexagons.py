"""Tests for the hexagons' excess, their maps and their write-up (issue #20, ADR-0027).

Invented data on an invented grid only, but for the tests of the committed outputs."""

from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from pydantic import ValidationError

from goldenhour import reproduction
from goldenhour.evaluation import figures
from goldenhour.evaluation.validation import read_years
from goldenhour.spatial import authority_report, excess, hexagon_report, hexagons
from goldenhour.spatial.expected_risk import load_spatial_config
from goldenhour.spatial.hexagon_report import EXCESS, NO_RATE, SHARE, class_of, force_pattern
from hexagon_fixtures import FORCES, GRID, PARAMS, YEARS, InventedGrid, collisions

SPATIAL = load_spatial_config()
CONFIG = hexagons.load_hexagon_config()
LEVEL = PARAMS.evaluation.confidence_level
CELLS = [
    GRID.code(column - row // 2 - 520, row + 1000)
    for row in range(10)
    for column in range(10 - row // 2)
]
"""Around 50.4° north and 2° west."""
HIGH, LOW, NO_COORDINATES = CELLS[3], CELLS[40], 7
SMALL = {CELLS[10]: 29, CELLS[11]: 1}
"""The minimum is 30 collisions."""


def _world(directory: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    """Both files that the stage reads, the authorities' results from them, and the collisions."""
    sizes = dict.fromkeys(CELLS, 200) | {HIGH: 900, LOW: 900, CELLS[5]: 30} | SMALL
    frame = collisions(
        sizes,
        true_excess={HIGH: 0.25, LOW: -0.14},
        regime={CELLS[0]: 0.0, CELLS[1]: 1.0},
        seed=11,
    )
    unplaced = frame.index[frame["hexagon"] == HIGH][:NO_COORDINATES]
    frame.loc[unplaced[1:], ["latitude", "longitude"]] = np.nan
    frame.loc[unplaced[0], "longitude"] = np.nan  # one coordinate alone gives no place
    row = frame["hexagon"].str[9:].astype(int) - 6000
    frame["local_authority"] = "E" + (row // 2).astype(str).str.zfill(8)
    frame["police_force"] = (row // 4 + 1).astype(str)
    for year in YEARS:
        rows = frame["collision_year"] == year
        scale = frame.loc[rows, "ksi"].sum() / frame.loc[rows, "expected"].sum()
        frame.loc[rows, "expected"] *= scale
    risk = ["ksi", "local_authority", "reporting_regime", "expected"]
    place = ["latitude", "longitude", "police_force"]
    directory.mkdir(parents=True, exist_ok=True)
    paths = {name: directory / f"{name}.parquet" for name in ("predictions", "features")}
    frame[[*hexagons.COLLISION, *risk]].to_parquet(paths["predictions"], index=False)
    # In another order, and with a year that the layer must not read.
    other = frame.iloc[:50].assign(collision_year=max(YEARS) + 2)
    features = pd.concat([other, frame.iloc[::-1]])
    features[[*hexagons.COLLISION, *place]].to_parquet(paths["features"], index=False)
    authorities = directory / "authorities.json"
    excess.run(paths["predictions"], params=PARAMS, spatial=SPATIAL, metrics_path=authorities)
    return {**paths, "authorities": authorities}, frame


def _run(paths: dict[str, Any], directory: Path, **changes: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "grid": GRID,
        "force_names": FORCES,
        "params": PARAMS,
        "spatial": SPATIAL,
        "hexagons": CONFIG,
        "authorities_path": paths["authorities"],
        "metrics_path": directory / "new" / "hexagons.json",
    } | changes
    predictions = arguments.pop("predictions", paths["predictions"])
    features = arguments.pop("features", paths["features"])
    return hexagons.run(predictions, features, **arguments)


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], pd.DataFrame]:
    return _world(tmp_path_factory.mktemp("world"))


@pytest.fixture(scope="module")
def paths(inputs: tuple[dict[str, Any], pd.DataFrame]) -> dict[str, Any]:
    return inputs[0]


@pytest.fixture(scope="module")
def invented(inputs: tuple[dict[str, Any], pd.DataFrame]) -> pd.DataFrame:
    return inputs[1]


@pytest.fixture(scope="module")
def payload(paths: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return _run(paths, tmp_path_factory.mktemp("hexagons"))


# --- the rules fixed in advance ------------------------------------------------------------------


def test_the_hexagons_follow_the_rules_fixed_in_advance() -> None:
    """ADR-0027: H3 resolution 6. Spec §6: at most 2 MB with gzip."""
    assert CONFIG.resolution == 6
    assert CONFIG.max_gzip_bytes == 2_000_000
    # The minimum, the funnel and the interval are the authorities': there is no second setting.
    assert set(hexagons.HexagonConfig.model_fields) == {"resolution", "max_gzip_bytes", "maps_dpi"}


@pytest.mark.parametrize(
    "change", [{"resolution": 16}, {"max_gzip_bytes": 0}, {"min_collisions": 10}]
)
def test_a_wrong_setting_is_refused(change: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        hexagons.HexagonConfig.model_validate(CONFIG.model_dump() | change)


# --- the invented grid ---------------------------------------------------------------------------


@given(st.floats(50.0, 60.0), st.floats(-7.0, 2.0))
def test_the_invented_grid_puts_a_point_in_the_hexagon_around_it(
    latitude: float, longitude: float
) -> None:
    """Otherwise the tests below would show nothing about a real grid."""
    corners = np.array(GRID.boundary(GRID.cell(latitude, longitude)))
    ahead = np.roll(corners, -1, axis=0) - corners
    towards = np.array([latitude, longitude]) - corners
    side = ahead[:, 0] * towards[:, 1] - ahead[:, 1] * towards[:, 0]
    assert (side <= 1e-9).all() or (side >= -1e-9).all()


@pytest.mark.parametrize("latitude", [50.0, 54.5, 60.0])
def test_the_invented_areas_are_those_of_the_invented_corners(latitude: float) -> None:
    cell = GRID.cell(latitude, -2.0)
    x, y = np.array([hexagon_report.plane(*point) for point in GRID.boundary(cell)]).T * 111.2
    area = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0
    assert GRID.area_km2(cell) == pytest.approx(area, rel=0.01)


# --- the hexagons' values ------------------------------------------------------------------------


def test_every_collision_counts_in_the_hexagon_of_its_coordinates(
    payload: dict[str, Any], invented: pd.DataFrame
) -> None:
    located = invented.dropna(subset=["latitude", "longitude"])
    sizes = located["hexagon"].value_counts()
    ksi = located.loc[located["ksi"], "hexagon"].value_counts()
    injury = located.loc[located["reporting_regime"], "hexagon"].value_counts()
    places = hexagons.places_of(payload)
    small = dict(zip(*payload["too_small"].values(), strict=True))
    assert set(places) | set(small) == set(sizes.index)
    assert {code: place["collisions"] for code, place in places.items()} | small == sizes.to_dict()
    for code, place in places.items():
        assert place["observed"] == ksi.get(code, 0)
        assert place["injury_based"] == injury.get(code, 0)
        assert place["expected"] == pytest.approx(
            located.loc[located["hexagon"] == code, "expected"].sum()
        )


def test_collisions_without_coordinates_are_counted_and_not_mapped(
    payload: dict[str, Any], invented: pd.DataFrame
) -> None:
    assert payload["without_coordinates"] == NO_COORDINATES
    assert payload["collisions"] == len(invented)
    mapped = sum(payload["hexagons"]["collisions"]) + sum(payload["too_small"]["collisions"])
    assert mapped == len(invented) - NO_COORDINATES


def test_the_statistics_are_the_authorities_functions(
    payload: dict[str, Any], invented: pd.DataFrame
) -> None:
    """The same rule and the same shrinkage, with a between-place variance of their own."""
    located = invented.dropna(subset=["latitude", "longitude"])
    direct = excess.analyse(excess.totals(located, located["hexagon"]), SPATIAL, confidence=LEVEL)
    assert payload["counts"] == direct["counts"]
    assert payload["between_sd"] == pytest.approx(direct["between_sd"], rel=1e-9)
    places = hexagons.places_of(payload)
    assert list(places) == list(direct["places"])
    for code, place in places.items():
        expected = direct["places"][code]
        assert place["more_severe"] == expected["more_severe"]
        assert place["shrunk"] == pytest.approx(expected["shrunk"], abs=1e-10)
        for name in ("excess", "observed_rate", "expected_rate", "injury_based_share"):
            assert place[name] == pytest.approx(expected[name], abs=1e-10), name
        assert place["effective_collisions"] == pytest.approx(expected["effective_collisions"])


def test_a_known_excess_is_found_where_it_was_put(payload: dict[str, Any]) -> None:
    places = hexagons.places_of(payload)
    assert places[HIGH]["more_severe"]
    assert places[HIGH]["shrunk"]["lower"] > 0.1
    assert places[LOW]["shrunk"]["upper"] < 0.0
    assert not places[LOW]["more_severe"]
    others = [place["more_severe"] for code, place in places.items() if code != HIGH]
    assert sum(others) <= 0.1 * len(others)


def test_a_hexagon_below_the_minimum_has_a_count_and_no_rate(payload: dict[str, Any]) -> None:
    assert payload["too_small"] == {
        "hexagon": sorted(SMALL),
        "collisions": [SMALL[code] for code in sorted(SMALL)],
    }
    assert min(payload["hexagons"]["collisions"]) == SPATIAL.min_collisions == 30
    assert not set(SMALL) & set(payload["hexagons"]["hexagon"])


def test_a_hexagon_at_the_minimum_is_shown(tmp_path: Path) -> None:
    sizes = {CELLS[0]: 29, CELLS[1]: 30, CELLS[2]: 31}
    frame = collisions(sizes)
    counts = excess.totals(frame, hexagons.cells(frame, GRID))
    assert counts["collisions"].to_dict() == sizes
    found = excess.analyse(counts, SPATIAL, confidence=LEVEL)
    assert list(found["places"]) == [CELLS[1], CELLS[2]]


def test_the_area_stated_covers_every_hexagon_with_a_collision(
    paths: dict[str, Any], tmp_path: Path
) -> None:
    """One below the minimum is on the map too. Here it is the largest."""

    class Uneven(InventedGrid):
        def area_km2(self, cell: str) -> float:
            return {HIGH: 21.04, next(iter(SMALL)): 43.21}.get(cell, 32.0)

    payload = _run(paths, tmp_path, grid=Uneven())
    assert payload["area_km2"] == {"smallest": 21.0, "largest": 43.2}


def test_the_share_of_injury_based_records_is_per_hexagon(payload: dict[str, Any]) -> None:
    places = hexagons.places_of(payload)
    assert places[CELLS[0]]["injury_based_share"] == 0.0
    assert places[CELLS[1]]["injury_based_share"] == 1.0
    assert 0.3 < places[CELLS[2]]["injury_based_share"] < 0.7


def test_the_file_holds_no_collision_and_ranks_nothing(
    payload: dict[str, Any], paths: dict[str, Any], tmp_path: Path
) -> None:
    _run(paths, tmp_path)
    text = (tmp_path / "new" / "hexagons.json").read_text(encoding="utf-8")
    assert "invented" not in text  # the start of every invented collision's identifier
    for group in ("hexagons", "too_small"):
        assert payload[group]["hexagon"] == sorted(payload[group]["hexagon"])
        assert len({len(values) for values in payload[group].values()}) == 1
    assert "not ranked" in payload["description"]


# --- what is read --------------------------------------------------------------------------------


def test_another_year_in_the_feature_table_is_not_read(
    payload: dict[str, Any],
    paths: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The invented table has 50 collisions of a later year, which must not even be loaded."""
    assert max(pd.read_parquet(paths["features"])["collision_year"]) > max(YEARS)
    assert payload["years"] == YEARS == [2019, 2020, 2021, 2022, 2023]
    asked = []

    def record(path: Path, years: list[int]) -> pd.DataFrame:
        asked.append((path, years))
        return read_years(path, years)

    monkeypatch.setattr(hexagons, "read_years", record)
    _run(paths, tmp_path)
    assert asked == [(paths["features"], YEARS)]


@pytest.mark.parametrize("year", [max(YEARS) + 2, None])
def test_risks_of_other_years_are_refused(
    paths: dict[str, Any], tmp_path: Path, year: int | None
) -> None:
    risks = pd.read_parquet(paths["predictions"])
    if year is None:
        risks = risks.loc[risks["collision_year"] != YEARS[0]]
    else:
        risks.loc[0, "collision_year"] = year
    risks.to_parquet(tmp_path / "risks.parquet", index=False)
    with pytest.raises(RuntimeError, match="expected the years"):
        _run(paths, tmp_path, predictions=tmp_path / "risks.parquet")
    assert not (tmp_path / "new").exists()


def test_risks_that_do_not_match_the_recorded_ksi_are_refused(
    paths: dict[str, Any], tmp_path: Path
) -> None:
    """The unmatched risks are in the same file, under another name."""
    risks = pd.read_parquet(paths["predictions"])
    one_year = risks["collision_year"] == YEARS[2]
    risks.loc[one_year, "expected"] *= 1.0001
    risks.to_parquet(tmp_path / "risks.parquet", index=False)
    with pytest.raises(RuntimeError, match="not its recorded KSI"):
        _run(paths, tmp_path, predictions=tmp_path / "risks.parquet")


@pytest.mark.parametrize("change", ["missing", "added", "twice"])
def test_inputs_of_different_collisions_are_refused(
    paths: dict[str, Any], tmp_path: Path, change: str
) -> None:
    features = pd.read_parquet(paths["features"])
    row = features.index[features["collision_year"] == YEARS[0]][0]
    changed = {
        "missing": features.drop(index=row),
        "added": pd.concat([features, features.loc[[row]].assign(collision_index="another")]),
        "twice": pd.concat([features, features.loc[[row]]]),
    }[change]
    changed.to_parquet(tmp_path / "features.parquet", index=False)
    with pytest.raises(RuntimeError, match="different collisions"):
        _run(paths, tmp_path, features=tmp_path / "features.parquet")


@pytest.mark.parametrize("name", ["years", "collisions", "ksi"])
def test_authorities_results_of_other_collisions_are_refused(
    paths: dict[str, Any], tmp_path: Path, name: str
) -> None:
    authorities = json.loads(paths["authorities"].read_text(encoding="utf-8"))
    authorities[name] = [2019] if name == "years" else authorities[name] + 1
    changed = tmp_path / "authorities.json"
    changed.write_text(json.dumps(authorities), encoding="utf-8")
    with pytest.raises(RuntimeError, match="of other collisions"):
        _run(paths, tmp_path, authorities_path=changed)


# --- the file ------------------------------------------------------------------------------------


def test_the_file_is_the_payload_and_the_same_twice(
    payload: dict[str, Any], paths: dict[str, Any], tmp_path: Path
) -> None:
    written = []
    for name in ("one", "two"):
        _run(paths, tmp_path, metrics_path=tmp_path / name / "hexagons.json")
        written.append((tmp_path / name / "hexagons.json").read_bytes())
    assert written[0] == written[1]
    assert json.loads(written[0]) == payload
    assert b"\r" not in written[0]
    assert written[0].endswith(b"\n}\n")


def test_the_rounding_is_finer_than_what_a_rerun_may_differ_by(payload: dict[str, Any]) -> None:
    """Else a last bit that differs between two machines could fail the reproduction check."""
    tolerance = reproduction.load_config().numbers
    one = 0.1234567891
    other = one + 10.0**-hexagons.DECIMALS
    differences, _ = reproduction.json_differences({"a": one}, {"a": other}, tolerance)
    assert one != other
    assert differences == []
    floats = [
        value
        for values in payload["hexagons"].values()
        for value in values
        if isinstance(value, float)
    ]
    assert len(floats) == 5 * payload["counts"]["shown"]
    assert all(value == round(value, hexagons.DECIMALS) for value in floats)
    assert all(isinstance(value, bool) for value in payload["hexagons"]["more_severe"])


def test_a_file_above_the_limit_is_refused_and_not_written(
    paths: dict[str, Any], tmp_path: Path
) -> None:
    text = "{}\n"
    size = len(gzip.compress(text.encode(), mtime=0))
    assert hexagons.checked_size(text, size) == size
    with pytest.raises(RuntimeError, match="above"):
        hexagons.checked_size(text, size - 1)
    small = CONFIG.model_copy(update={"max_gzip_bytes": 100})
    with pytest.raises(RuntimeError, match="the map layer takes"):
        _run(paths, tmp_path, hexagons=small)
    assert not (tmp_path / "new").exists()


def test_the_whole_country_would_fit_the_limit() -> None:
    """With some to spare: Great Britain's 230,000 km² or so are about 8,000 hexagons of 28 km²."""
    rng = np.random.default_rng(0)
    count = 10_000
    places = {
        GRID.code(number // 100, number % 100): {
            "expected": float(rng.uniform(5, 500)),
            "effective_collisions": float(rng.uniform(30, 3000)),
            "more_severe": bool(rng.random() < 0.3),
            "shrunk": {name: float(rng.normal(0, 0.1)) for name in hexagons.SHRUNK},
        }
        for number in range(count)
    }
    counts = pd.DataFrame(
        rng.integers(30, 9000, (count, 3)), index=list(places), columns=list(hexagons.COUNTS)
    )
    text = hexagons._text({"hexagons": hexagons._columns(counts, places)})
    assert hexagons.checked_size(text, CONFIG.max_gzip_bytes) < CONFIG.max_gzip_bytes / 2


# --- the authorities by police force -------------------------------------------------------------


def _result(estimate: float) -> dict[str, Any]:
    return {
        "more_severe": estimate - 0.1 > 0,
        "shrunk": {"estimate": estimate, "lower": estimate - 0.1, "upper": estimate + 0.1},
    }


def test_an_authority_is_counted_in_the_force_that_recorded_most_of_it() -> None:
    recorded = {
        "A": {"1": 5, "2": 4, "3": 3},  # Northshire has 7, under two codes
        "B": {"1": 5, "4": 5},  # as many: the first by name
        "C": {"4": 6},
        "D": {"1": 9},  # too small: no result
    }
    rows = [
        (authority, code)
        for authority, forces in recorded.items()
        for code, count in forces.items()
        for _ in range(count)
    ]
    frame = pd.DataFrame(rows, columns=["local_authority", "police_force"])
    results = {"A": _result(0.2), "B": _result(0.0), "C": _result(-0.2)}
    found = hexagons.by_force(frame, results, FORCES)
    assert list(found) == ["Eastshire", "Northshire", "Westshire"]
    assert found["Northshire"] == {"authorities": 1, "more_severe": 1, "entirely_below_0": 0}
    assert found["Eastshire"] == {"authorities": 1, "more_severe": 0, "entirely_below_0": 0}
    assert found["Westshire"] == {"authorities": 1, "more_severe": 0, "entirely_below_0": 1}


def test_a_force_or_an_authority_that_cannot_be_placed_is_refused() -> None:
    frame = pd.DataFrame({"local_authority": ["A", "A"], "police_force": ["1", "9"]})
    with pytest.raises(RuntimeError, match=r"without a name: \['9'\]"):
        hexagons.by_force(frame, {"A": _result(0.0)}, FORCES)
    with pytest.raises(RuntimeError, match=r"no collision: \['B'\]"):
        hexagons.by_force(frame.iloc[:1], {"A": _result(0.0), "B": _result(0.0)}, FORCES)


def test_an_authority_without_coordinates_still_counts_in_its_force(
    payload: dict[str, Any], paths: dict[str, Any], invented: pd.DataFrame, tmp_path: Path
) -> None:
    """The authorities' results include the collisions that no hexagon can take."""
    lost = invented["local_authority"].iloc[0]
    features = pd.read_parquet(paths["features"])
    rows = features["collision_index"].isin(
        invented.loc[invented["local_authority"] == lost, "collision_index"]
    )
    features.loc[rows, hexagons.COORDINATES] = np.nan
    features.to_parquet(tmp_path / "features.parquet", index=False)
    found = _run(paths, tmp_path, features=tmp_path / "features.parquet")
    assert found["without_coordinates"] > payload["without_coordinates"]
    assert found["authorities_by_force"] == payload["authorities_by_force"]


def test_every_authority_shown_is_in_one_force(
    payload: dict[str, Any], paths: dict[str, Any]
) -> None:
    authorities = json.loads(paths["authorities"].read_text(encoding="utf-8"))["counts"]
    forces = payload["authorities_by_force"].values()
    assert sum(force["authorities"] for force in forces) == authorities["shown"]
    for name in ("more_severe", "entirely_below_0"):
        assert sum(force[name] for force in forces) == authorities[name]


@pytest.mark.parametrize(
    ("authorities", "above", "below", "pattern"),
    [
        (3, 3, 0, "all_above"),
        (3, 0, 3, "all_below"),
        (3, 1, 0, "one_side"),
        (3, 0, 2, "one_side"),
        (3, 0, 0, "none"),
        (3, 1, 1, "both_sides"),
        (2, 1, 1, "both_sides"),
        (1, 1, 0, None),
    ],
)
def test_the_pattern_of_a_force(
    authorities: int, above: int, below: int, pattern: str | None
) -> None:
    force = {"authorities": authorities, "more_severe": above, "entirely_below_0": below}
    found = force_pattern({"Eastshire": force})
    assert {name for name, count in found.items() if count} == ({pattern} if pattern else set())


# --- the classes ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("points", "name"),
    [
        (-10.1, "More than 10 below"),
        (-7.0, "5 to 10 below"),
        (-3.0, "2 to 5 below"),
        (-1.9, "Within 2 of 0"),
        (0.0, "Within 2 of 0"),
        (1.9, "Within 2 of 0"),
        (3.0, "2 to 5 above"),
        (7.0, "5 to 10 above"),
        (10.1, "More than 10 above"),
    ],
)
def test_the_classes_of_the_excess(points: float, name: str) -> None:
    assert EXCESS.names[class_of(points, EXCESS)] == name


@pytest.mark.parametrize(
    ("share", "name"),
    [
        (0.0, "None"),
        (1e-9, "Under 25%"),
        (0.25, "25% to 50%"),
        (0.5, "50% to 75%"),
        (0.75, "75% to 100%"),
        (1.0 - 1e-9, "75% to 100%"),
        (1.0, "All"),
    ],
)
def test_the_classes_of_the_share(share: float, name: str) -> None:
    assert SHARE.names[class_of(share, SHARE)] == name


@pytest.mark.parametrize("classes", [EXCESS, SHARE])
def test_each_class_has_a_name_and_a_colour_of_its_own(classes: hexagon_report.Classes) -> None:
    assert len(classes.names) == len(classes.colours) == len(classes.edges) + 1
    assert len({*classes.colours, NO_RATE["facecolor"], "#ffffff"}) == len(classes.colours) + 2
    assert list(classes.edges) == sorted(classes.edges)


def test_the_excess_scale_treats_both_sides_alike() -> None:
    assert list(EXCESS.edges) == [-edge for edge in reversed(EXCESS.edges)]


# --- the maps ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def maps(payload: dict[str, Any]) -> Any:
    with plt.style.context("default"):
        figure = hexagon_report.maps_of(payload, GRID)
        figure.set_dpi(CONFIG.maps_dpi)
        figure.canvas.draw()
        yield figure
    plt.close(figure)


def _pixel(
    figure: Figure, panel: int, cell: str, *, towards_corner: float = 0.5
) -> tuple[int, ...]:
    """The colour drawn in a hexagon, on the way from its centre to its first corner."""
    corners = hexagon_report.corners(cell, GRID)
    centre = corners.mean(axis=0)
    point = centre + towards_corner * (corners[0] - centre)
    x, y = figure.axes[panel].transData.transform(point)
    image = np.asarray(figure.canvas.buffer_rgba())  # type: ignore[attr-defined]
    return tuple(int(value) for value in image[image.shape[0] - 1 - int(y), int(x)])


def _rgba(colour: str) -> tuple[int, ...]:
    return tuple(round(255 * value) for value in to_rgba(colour))


def test_every_hexagon_is_drawn_in_its_place_with_its_colour(
    maps: Figure, payload: dict[str, Any]
) -> None:
    """Read from the pixels: the position, the class and the colour together."""
    for code, place in hexagons.places_of(payload).items():
        wanted = EXCESS.colours[class_of(100 * place["shrunk"]["estimate"], EXCESS)]
        assert _pixel(maps, 0, code) == _rgba(wanted), code
        wanted = SHARE.colours[class_of(place["injury_based_share"], SHARE)]
        assert _pixel(maps, 1, code) == _rgba(wanted), code
    assert payload["too_small"]["hexagon"]
    for code in payload["too_small"]["hexagon"]:
        assert _pixel(maps, 0, code) == _pixel(maps, 1, code) == _rgba(NO_RATE["facecolor"])


@pytest.mark.parametrize(
    ("latitude", "longitude", "x"), [(54.0, -2.0, 0.0), (60.0, 0.0, 1.0), (60.0, -8.0, -3.0)]
)
def test_the_projection_against_points_worked_out_by_hand(
    latitude: float, longitude: float, x: float
) -> None:
    """At 60° north, a degree of longitude is half as long as one of latitude."""
    assert hexagon_report.plane(latitude, longitude) == pytest.approx((x, latitude))


def test_north_is_up_and_east_is_right(maps: Figure) -> None:
    for axis in maps.axes:
        middle, north, east = (
            axis.transData.transform(hexagon_report.plane(*point))
            for point in ((54.0, -2.0), (55.0, -2.0), (54.0, -1.0))
        )
        assert north[1] > middle[1] + 1
        assert east[0] > middle[0] + 1


def test_a_place_without_collisions_stays_blank(maps: Figure) -> None:
    beyond = GRID.code(-510 - 2, 1004)
    assert beyond not in CELLS
    assert _pixel(maps, 0, beyond) == (255, 255, 255, 255)


def test_the_map_of_the_recording_system_has_only_the_legend_s_colours(maps: Figure) -> None:
    axis = maps.axes[1]
    box = axis.get_window_extent()
    image = np.asarray(maps.canvas.buffer_rgba())  # type: ignore[attr-defined]
    height = image.shape[0]
    area = image[height - int(box.y1) + 1 : height - int(box.y0) - 1, int(box.x0) + 1 :]
    found = {tuple(map(int, colour)) for colour in np.unique(area.reshape(-1, 4), axis=0)}
    allowed = {_rgba(colour) for colour in (*SHARE.colours, NO_RATE["facecolor"], "white")}
    assert found <= allowed


def test_the_two_maps_show_the_same_hexagons_side_by_side(maps: Figure) -> None:
    left, right = maps.axes
    assert left.get_xlim() == right.get_xlim()
    assert left.get_ylim() == right.get_ylim()
    assert left.get_window_extent().x1 <= right.get_window_extent().x0 + 1
    for one, other in zip(left.collections, right.collections, strict=True):
        drawn = [[path.vertices for path in item.get_paths()] for item in (one, other)]
        assert np.array_equal(drawn[0], drawn[1])
    assert left.get_title() == "Shrunk excess KSI, 2019 to 2023"
    assert right.get_title() == "Share under injury-based reporting, 2019 to 2023"
    titles = [axis.get_legend().get_title().get_text() for axis in maps.axes]
    assert titles == [
        "Shrunk excess, percentage points",
        "Share of the hexagon's collisions, by DfT's adoption dates",
    ]


def test_a_dot_marks_each_hexagon_that_meets_the_rule_and_no_other(
    maps: Figure, payload: dict[str, Any]
) -> None:
    left, right = maps.axes
    (dots,) = left.lines
    drawn = sorted(zip(*dots.get_data(), strict=True))
    marked = [code for code, place in hexagons.places_of(payload).items() if place["more_severe"]]
    assert HIGH in marked
    assert LOW not in marked
    assert drawn == sorted(tuple(hexagon_report.corners(c, GRID).mean(axis=0)) for c in marked)
    assert not right.lines
    for code, place in hexagons.places_of(payload).items():
        colour = EXCESS.colours[class_of(100 * place["shrunk"]["estimate"], EXCESS)]
        wanted = "black" if place["more_severe"] else colour
        assert _pixel(maps, 0, code, towards_corner=0.0) == _rgba(wanted), code


def test_the_legends_are_inside_the_figure_and_cover_no_map(maps: Figure) -> None:
    boxes = []
    for axis in maps.axes:
        box = axis.get_legend().get_window_extent()
        assert box.y1 <= axis.get_window_extent().y0 + 1
        assert min(box.x0, box.y0) >= 0
        boxes.append(box)
    assert boxes[0].x1 <= boxes[1].x0
    assert boxes[1].x1 <= maps.bbox.x1


def test_the_legends_give_each_class_its_colour_and_its_count(
    maps: Figure, payload: dict[str, Any]
) -> None:
    places = hexagons.places_of(payload).values()
    found = (
        Counter(class_of(100 * place["shrunk"]["estimate"], EXCESS) for place in places),
        Counter(class_of(place["injury_based_share"], SHARE) for place in places),
    )
    small, marked = len(SMALL), payload["counts"]["more_severe"]
    for axis, classes, counts in zip(maps.axes, (EXCESS, SHARE), found, strict=True):
        legend = axis.get_legend()
        texts = [text.get_text() for text in legend.get_texts()]
        expected = [f"{name} ({counts[i]})" for i, name in enumerate(classes.names)]
        expected += [f"Fewer than 30 collisions, no rate ({small})", "No collision analysed"]
        colours = [*classes.colours, NO_RATE["facecolor"], "white"]
        assert texts[: len(expected)] == expected
        drawn = [patch.get_facecolor() for patch in legend.get_patches()]
        assert drawn == [to_rgba(colour) for colour in colours]
        rest = payload["counts"]["shown"] - marked
        meaning = f"Dot: more severe than expected ({marked})\nNo dot: not shown to be ({rest})"
        assert texts[len(expected) :] == ([meaning] if classes is EXCESS else [])


def test_a_map_without_any_marked_or_small_hexagon_is_drawn(payload: dict[str, Any]) -> None:
    columns = payload["hexagons"]
    changed = payload | {
        "hexagons": columns | {"more_severe": [False] * len(columns["hexagon"])},
        "too_small": {"hexagon": [], "collisions": []},
    }
    figure = hexagon_report.maps_of(changed, GRID)
    assert [len(line.get_xdata()) for line in figure.axes[0].lines] == [0]
    plt.close(figure)


def test_a_hexagon_takes_the_area_it_has_on_the_ground() -> None:
    """At any latitude, so that the north does not look larger."""

    def area(cell: str) -> float:
        x, y = hexagon_report.corners(cell, GRID).T
        return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2.0

    south, north = GRID.cell(50.0, -2.0), GRID.cell(60.0, -2.0)
    # The invented grid keeps the longitudes' width of one latitude, so its own areas shrink by
    # the cosine. A map that ignored it would give them equal areas.
    ratio = np.cos(np.radians(60.0)) / np.cos(np.radians(50.0))
    assert area(north) / area(south) == pytest.approx(ratio, rel=0.01)


# --- the funnel and the write-up -----------------------------------------------------------------


def test_the_funnel_is_the_authorities_with_every_hexagon(payload: dict[str, Any]) -> None:
    figure = hexagon_report.funnel_of(payload)
    (axis,) = figure.axes
    points = [line for line in axis.lines if line.get_linestyle() == "None"]
    drawn = sorted(
        (float(x), float(y))
        for line in points
        for x, y in zip(line.get_xdata(), line.get_ydata(), strict=True)
    )
    places = hexagons.places_of(payload).values()
    assert drawn == sorted((p["effective_collisions"], 100 * p["excess"]) for p in places)
    assert axis.get_title() == "Excess KSI by hexagon, 2019 to 2023"
    assert "authorit" not in " ".join(text.get_text() for text in axis.get_legend().get_texts())
    plt.close(figure)


def test_the_conclusion_has_the_authorities_wording(
    payload: dict[str, Any], paths: dict[str, Any]
) -> None:
    """ADR-0027 fixed one rule and one wording for both."""
    authorities = json.loads(paths["authorities"].read_text(encoding="utf-8"))
    said = authority_report.conclusion(authorities).replace("authorities", "hexagons")
    assert hexagon_report.conclusion(authorities) == said
    chance = payload | {"between_sd": 0.0}
    assert "does not show that the hexagons are alike" in hexagon_report.conclusion(chance)


def test_the_write_up_says_what_the_maps_show(payload: dict[str, Any]) -> None:
    text = hexagon_report.table_of(payload)
    words, counts = " ".join(text.split()), payload["counts"]
    assert hexagon_report.conclusion(payload) in text
    assert f"(../figures/{hexagon_report.DEFAULT_MAPS_PATH.name})" in text
    held, mapped = sum(payload["hexagons"]["collisions"]), payload["collisions"] - NO_COORDINATES
    area = payload["area_km2"]
    for said in (
        f"H3's at resolution 6, of {area['smallest']} to {area['largest']} km² each",
        f"The {counts['shown']} shown with a rate hold {held:,} of the {mapped:,} collisions",
        f"collisions mapped ({held / mapped:.1%})",
        f"The other {len(SMALL)} have fewer than 30 collisions and get no rate",
        "A dot marks a hexagon that is more severe than expected: its 95% interval is entirely "
        "above 0. **Without a dot, a hexagon is not shown to be more severe than expected",
        f"of the {counts['shown']} hexagons, {counts['outside_funnel']['0.95']} are outside the "
        f"95% limits, where chance alone would put about {0.05 * counts['shown']:.1f}; "
        f"{counts['outside_funnel']['0.998']} are outside the 99.8% limits, where chance alone "
        f"would put about {0.002 * counts['shown']:.1f}",
        f"not mapped: {NO_COORDINATES} of {payload['collisions']:,} collisions",
    ):
        assert said in words
    assert counts["outside_funnel"]["0.95"] < counts["shown"]


def test_the_write_up_says_what_the_maps_cannot_show(payload: dict[str, Any]) -> None:
    words = " ".join(hexagon_report.table_of(payload).split())
    for said in (
        # ADR-0006: the regime follows DfT's dates, which are known to be wrong for some forces.
        "follows the dates that DfT publishes for each police force, not the records",
        "some are known to be off by a month or more",
        "can mean that the force changed system during these years, or that more than one force",
        # ADR-0008: the counts are of the modelling population.
        "a member of the public reported later are left out",
        "is rough for hexagons with few more than 30 collisions",
        # ADR-0027's limits.
        "can cross an authority's border",
        "Neighbouring hexagons are not separate findings",
        "Without the trunk road flag",
        "they are pulled too far",
        "It is not a ranking",
        "An excess is not a cause",
        "It is not a collision risk",
        "do not read an authority's or a hexagon's result as local danger",
        "somewhat too narrow",
    ):
        assert said in words


def test_the_write_up_gives_the_authorities_by_police_force(payload: dict[str, Any]) -> None:
    results = {"all_above": (2, 2, 0), "all_below": (2, 0, 2), "one_side": (2, 1, 0)}
    results |= {"none": (2, 0, 0), "both_sides": (2, 1, 1), "alone": (1, 1, 0)}
    copies = {"all_above": 5, "all_below": 4, "one_side": 3, "none": 2, "both_sides": 1, "alone": 6}
    forces = {
        f"{name} {number}": dict(
            zip(("authorities", "more_severe", "entirely_below_0"), result, strict=True)
        )
        for name, result in results.items()
        for number in range(copies[name])
    }
    text = hexagon_report.table_of(payload | {"authorities_by_force": forces})
    words = " ".join(text.split())
    assert "15 forces have two or more of the authorities shown:" in words
    assert "in 5, every authority is more severe than expected;" in words
    assert "in 4, every authority has an interval entirely below 0;" in words
    assert "in 3, some are on one side of 0 and the rest are not shown to differ;" in words
    assert "in 2, none is shown to differ;" in words
    assert "in 1, some are above 0 and others below it." in words
    assert "| Police force | Authorities shown | More severe than expected |" in text
    assert "| all_below 0 | 2 | 0 | 0 | 2 |" in text
    assert "| one_side 0 | 2 | 1 | 1 | 0 |" in text
    assert "| alone 5 | 1 | 1 | 0 | 0 |" in text


def test_the_report_writes_the_same_files_twice(
    payload: dict[str, Any], paths: dict[str, Any], tmp_path: Path
) -> None:
    _run(paths, tmp_path)
    written = []
    for name in ("one", "two"):
        made = hexagon_report.run(
            grid=GRID,
            maps_dpi=CONFIG.maps_dpi,
            config=figures.load_config(),
            metrics_path=tmp_path / "new" / "hexagons.json",
            maps_path=tmp_path / name / "maps.png",
            funnel_path=tmp_path / name / "funnel.png",
            table_path=tmp_path / name / "table.md",
        )
        written.append([path.read_bytes() for path in made])
    assert written[0] == written[1]
    assert written[0][2].decode("utf-8") == hexagon_report.table_of(payload)
    width, height = (round(side * CONFIG.maps_dpi) for side in hexagon_report.MAPS_SIZE)
    assert plt.imread(tmp_path / "one" / "maps.png").shape[:2] == (height, width)


# --- the committed outputs ----------------------------------------------------------------------


def _committed(path: Path) -> dict[str, Any]:
    content: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return content


def test_the_committed_write_up_is_the_committed_file() -> None:
    payload = _committed(hexagons.DEFAULT_METRICS_PATH)
    text = hexagon_report.DEFAULT_TABLE_PATH.read_text(encoding="utf-8")
    assert text == hexagon_report.table_of(payload)


def test_the_committed_hexagons_follow_the_rules_fixed_in_advance() -> None:
    payload = _committed(hexagons.DEFAULT_METRICS_PATH)
    assert payload["years"] == YEARS
    assert payload["resolution"] == CONFIG.resolution
    assert payload["min_collisions"] == SPATIAL.min_collisions
    assert payload["funnel_levels"] == list(SPATIAL.funnel_levels)
    assert payload["confidence"] == LEVEL
    places, small = hexagons.places_of(payload), payload["too_small"]
    for codes in (list(places), small["hexagon"]):
        assert codes == sorted(set(codes))
        assert all(len(code) == 15 and code[1] == str(CONFIG.resolution) for code in codes)
    assert not set(places) & set(small["hexagon"])
    for place in places.values():
        assert place["collisions"] >= SPATIAL.min_collisions
        assert place["more_severe"] == (place["shrunk"]["lower"] > 0)
    assert 0 < max(small["collisions"]) < SPATIAL.min_collisions
    size = len(gzip.compress(hexagons.DEFAULT_METRICS_PATH.read_bytes(), mtime=0))
    assert size <= CONFIG.max_gzip_bytes


def test_the_committed_hexagons_hold_the_authorities_collisions() -> None:
    payload, authorities = (
        _committed(path) for path in (hexagons.DEFAULT_METRICS_PATH, hexagons.AUTHORITIES_PATH)
    )
    for name in ("years", "collisions", "ksi"):
        assert payload[name] == authorities[name]
    mapped = sum(payload["hexagons"]["collisions"]) + sum(payload["too_small"]["collisions"])
    assert mapped + payload["without_coordinates"] == payload["collisions"]
    # ADR-0027: 90 collisions have neither coordinates nor an authority.
    assert payload["without_coordinates"] == authorities["without_authority"] == 90
    shown = [force["authorities"] for force in payload["authorities_by_force"].values()]
    assert sum(shown) == authorities["counts"]["shown"]


def test_the_committed_pattern_by_force_is_the_one_first_counted_by_hand() -> None:
    """ADR-0027's counts of 2026-12-25, made outside the pipeline and before this code."""
    forces = _committed(hexagons.DEFAULT_METRICS_PATH)["authorities_by_force"]
    pattern = force_pattern(forces)
    assert sum(pattern.values()) == 36
    assert pattern == {"all_above": 9, "all_below": 7, "one_side": 16, "none": 3, "both_sides": 1}
    assert forces["Gwent"] == {"authorities": 5, "more_severe": 5, "entirely_below_0": 0}
    assert forces["South Wales"] == {"authorities": 7, "more_severe": 0, "entirely_below_0": 7}
