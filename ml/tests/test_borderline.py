from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import yaml
from hypothesis import assume, given
from hypothesis import strategies as st

from goldenhour.data.build import load_involvement
from goldenhour.data.codebook import DEFAULT_GUIDE_PATH, read_codebook
from goldenhour.data.contracts import load_raw_columns
from goldenhour.data.download import DATA_GUIDE_FILENAME, Manifest, Shard, TableRecord
from goldenhour.features import borderline
from goldenhour.features import table as features
from goldenhour.features.allowlist import load_allowlist
from goldenhour.params import load_params
from stats19_fixtures import write_guide

ALLOWLIST = load_allowlist()
CONFIG = borderline.load_config()
SPECS = borderline.borderline_specs(CONFIG, ALLOWLIST)
TIER = [f.name for f in ALLOWLIST.features if f.status == "borderline"]
IMPACT = CONFIG["vehicle_impact_circumstances"]

COLLISION: Mapping[str, object] = {
    "collision_year": 2023,
    "ksi": False,
    "fatal": False,
    "ksi_adjusted": 0.0,
    "in_population": True,
    "carriageway_hazards": "0",
    "carriageway_hazards_historic": "0",
    "special_conditions_at_site": "0",
    "number_of_casualties": "1",
}
VEHICLE: Mapping[str, str] = {
    "vehicle_manoeuvre": "19",
    "vehicle_manoeuvre_historic": "18",
    "skidding_and_overturning": "0",
    "vehicle_leaving_carriageway": "0",
    "hit_object_off_carriageway": "0",
    "hit_object_in_carriageway": "0",
}


def _processed(*overrides: Mapping[str, object]) -> pd.DataFrame:
    rows = []
    for number, override in enumerate(overrides or ({},)):
        row = dict(COLLISION, collision_index=f"2023{number:09d}")
        row.update(override)
        rows.append(row)
    return pd.DataFrame(rows)


def _rows(base: Mapping[str, str], *rows: tuple[int, Mapping[str, str]]) -> pd.DataFrame:
    """Raw rows of the collisions numbered as in ``_processed``."""
    return pd.DataFrame(
        [dict(base, collision_index=f"2023{number:09d}", **values) for number, values in rows]
    )


def _build(
    processed: pd.DataFrame,
    vehicles: pd.DataFrame,
    casualties: pd.DataFrame | None = None,
    self_reported: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    if casualties is None:
        casualties = _rows({"age_band_of_casualty": "6"}, *[(n, {}) for n in range(len(processed))])
    return borderline.build_borderline(
        processed, {"vehicle": vehicles, "casualty": casualties}, self_reported or {}, SPECS
    )


# --- the features and their sources -----------------------------------------------------------


def test_the_builder_makes_exactly_the_allowlists_borderline_tier_in_its_order() -> None:
    assert list(SPECS) == TIER
    assert len(TIER) == 5


def test_every_column_a_feature_reads_comes_from_its_allowlisted_sources() -> None:
    raw_columns = load_raw_columns()
    sources = {feature.name: set(feature.sources) for feature in ALLOWLIST.features}
    for name, spec in SPECS.items():
        table = spec.table if isinstance(spec, borderline.RowSpec) else "collision"
        for column in spec.reads:
            assert column in raw_columns[table], (name, column)
            assert f"{table}.{column}" in sources[name], (name, column)


def test_a_row_feature_sees_only_the_columns_it_declares() -> None:
    sneaky = {
        "vehicle_manoeuvres": borderline.RowSpec(
            "categorical",
            ("vehicle_manoeuvre",),
            lambda rows: rows.set_index("collision_index")["vehicle_type"],
            table="vehicle",
        )
    }
    vehicles = _rows(dict(VEHICLE, vehicle_type="9"), (0, {}))
    with pytest.raises(KeyError, match="vehicle_type"):
        borderline.build_borderline(_processed(), {"vehicle": vehicles}, {}, sneaky)


def test_a_config_that_is_not_the_tier_is_refused() -> None:
    config = {name: f for name, f in CONFIG.items() if name != "child_or_older_casualty"}
    with pytest.raises(features.FeatureBuildError, match="not the allowlist's"):
        borderline.borderline_specs(config, ALLOWLIST)


# --- the configuration -------------------------------------------------------------------------


def _feature(**changes: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "table": "vehicle",
        "complete": False,
        "historic": {},
        "groups": {"a": {"x": [1]}, "b": {"x": [2]}},
    }
    body.update(changes)
    return body


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"groups": {}}, "at least one group"),
        ({"groups": {"a": {"x": [1], "y": [2]}}}, "exactly one column"),
        ({"groups": {"a": {"x": []}}}, "no code"),
        ({"groups": {"a": {"x": [1, -1]}}}, "missing-data code -1"),
        ({"groups": {"a": {"x": [1]}, "b": {"x": [1]}}}, "is in a and b"),
        ({"groups": {"none": {"x": [1]}}}, "not 'none'"),
        ({"groups": {"A+b": {"x": [1]}}}, "lower-case"),
        ({"complete": True, "groups": {"a": {"x": [1]}, "b": {"y": [2]}}}, "one column"),
        ({"historic": {"y": ["y_historic"]}}, "historic check"),
    ],
)
def test_a_malformed_set_feature_is_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        borderline.SetFeature.model_validate(_feature(**changes))


def test_reads_lists_the_groups_columns_then_the_historic_ones() -> None:
    feature = borderline.SetFeature.model_validate(
        _feature(historic={"x": ["x_historic"]}, groups={"a": {"x": [1]}, "b": {"y": [2]}})
    )
    assert feature.reads() == ("x", "y", "x_historic")


def _guide(codes: Mapping[tuple[str, str], Mapping[str, str]]) -> Any:
    """A stand-in codebook: only ``field(table, column).codes`` is read."""
    return SimpleNamespace(
        field=lambda table, column: SimpleNamespace(codes=codes.get((table, column), {}))
    )


def test_a_code_the_guide_does_not_list_is_refused() -> None:
    config = {"f": borderline.SetFeature.model_validate(_feature())}
    with pytest.raises(features.FeatureBuildError, match=r"not in the data guide: \['2'\]"):
        borderline.check_groups(config, _guide({("vehicle", "x"): {"1": "One"}}))


def test_a_self_reported_code_in_a_group_is_refused() -> None:
    config = {"f": borderline.SetFeature.model_validate(_feature())}
    labels = {"1": "One", "2": "unknown (self reported)"}
    with pytest.raises(
        features.FeatureBuildError, match=r"self-reported codes in a group: \['2'\]"
    ):
        borderline.check_groups(config, _guide({("vehicle", "x"): labels}))


def test_a_config_that_redefines_a_collision_feature_is_refused() -> None:
    config = dict(CONFIG, number_of_casualties=borderline.SetFeature.model_validate(_feature()))
    with pytest.raises(features.FeatureBuildError, match="redefines"):
        borderline.borderline_specs(config, ALLOWLIST)


def test_a_complete_feature_must_group_every_code_but_missing_and_self_reported() -> None:
    config = {"f": borderline.SetFeature.model_validate(_feature(complete=True))}
    labels = {"1": "One", "2": "Two", "-1": "Data missing", "99": "unknown (self reported)"}
    borderline.check_groups(config, _guide({("vehicle", "x"): labels}))
    with pytest.raises(features.FeatureBuildError, match=r"in no group: \['3'\]"):
        borderline.check_groups(config, _guide({("vehicle", "x"): dict(labels, **{"3": "Three"})}))


GROUP_LABELS = {
    "reversing": r"^Reversing$",
    "parked_or_parking": r"^(Parked|Parking)$",
    "waiting_or_slowing": (
        r"^(Waiting to go ahead|Slowing or stopping|Waiting to turn (left|right))$"
    ),
    "moving_off": r"^Moving off$",
    "turning": r"^(U-turn|Turning (left|right))$",
    "changing_lane": r"^Changing lane to (left|right)$",
    "overtaking": r"^Over ?taking",
    "going_ahead": r"^Going ahead$",
    "overturned": r"[Oo]verturned",
    "left_carriageway": r"^(Nearside|Offside|Straight ahead)",
    "hit_object_off_carriageway": r"^(?!None$|Data missing|unknown)[A-Z]",
    "hit_object_in_carriageway": r"^(?!None$|Data missing|unknown)[A-Z]",
    "child": r"^(0 - 5|6 - 10|11 - 15)$",
    "older": r"^(66 - 75|Over 75)$",
}


@pytest.mark.skipif(not DEFAULT_GUIDE_PATH.is_file(), reason="needs the downloaded data guide")
def test_the_groups_have_the_expected_labels_in_the_real_guide() -> None:
    """Checked against DfT's guide itself: each code exists with the right label."""
    guide = read_codebook()
    borderline.check_groups(CONFIG, guide)
    for feature in CONFIG.values():
        for group, mapping in feature.groups.items():
            for column, codes in mapping.items():
                labels = guide.field(feature.table, column).codes
                for code in codes:
                    assert re.search(GROUP_LABELS[group], labels[str(code)]), (group, code)
    assert set(GROUP_LABELS) == {g for f in CONFIG.values() for g in f.groups}


def test_the_groups_shared_with_the_eda_flags_use_the_same_codes() -> None:
    involvement = load_involvement()
    pairs = {
        "overturned": involvement.vehicle["skidding_and_overturning"]["vehicle_overturned"],
        "left_carriageway": involvement.vehicle["vehicle_leaving_carriageway"][
            "vehicle_left_carriageway"
        ],
        "hit_object_off_carriageway": involvement.vehicle["hit_object_off_carriageway"][
            "vehicle_hit_object_off_carriageway"
        ],
    }
    for group, codes in pairs.items():
        (impact_codes,) = IMPACT.groups[group].values()
        assert impact_codes == codes, group
    ages = involvement.casualty["age_band_of_casualty"]
    child_or_older = CONFIG["child_or_older_casualty"].groups
    assert child_or_older["child"]["age_band_of_casualty"] == ages["child_casualty"]
    assert child_or_older["older"]["age_band_of_casualty"] == ages["older_casualty"]


# --- the set coding ----------------------------------------------------------------------------


def test_manoeuvres_list_each_vehicle_s_group_once_in_the_config_s_order() -> None:
    vehicles = _rows(
        VEHICLE,
        (0, {"vehicle_manoeuvre": "7", "vehicle_manoeuvre_historic": "7"}),
        (0, {}),
        (0, {"vehicle_manoeuvre": "9", "vehicle_manoeuvre_historic": "9"}),
        (1, {"vehicle_manoeuvre": "20", "vehicle_manoeuvre_historic": "-1"}),
        (2, {"vehicle_manoeuvre": "-1", "vehicle_manoeuvre_historic": "-1"}),
    )
    table = _build(_processed({}, {}, {}), vehicles)
    assert table["vehicle_manoeuvres"].tolist() == [
        "turning+going_ahead",
        "parked_or_parking",
        "-1",
    ]


@pytest.mark.parametrize("table", ["vehicle", "casualty"])
def test_a_population_collision_without_a_row_stops_the_build(table: str) -> None:
    """The build requires both rows, so a missing one means the rows given are not the table's."""
    vehicles = _rows(VEHICLE, (0, {}), *([] if table == "vehicle" else [(1, {})]))
    casualties = _rows(
        {"age_band_of_casualty": "6"}, (0, {}), *([] if table == "casualty" else [(1, {})])
    )
    with pytest.raises(
        features.FeatureBuildError, match=f"1 population collisions have no {table} row"
    ):
        _build(_processed({}, {}), vehicles, casualties)


def test_every_categorical_borderline_column_is_text_like_the_feature_table_s() -> None:
    table = _build(_processed({}, {}), _rows(VEHICLE, (0, {}), (1, {})))
    for name in ("carriageway_hazards", *CONFIG):
        assert table[name].dtype == "string", name
        assert table[name].dtype == table["carriageway_hazards"].dtype, name
    assert table["number_of_casualties"].dtype == "float64"


def test_a_vehicle_with_a_historic_code_but_no_2024_code_stops_the_build() -> None:
    vehicles = _rows(VEHICLE, (0, {"vehicle_manoeuvre": "-1", "vehicle_manoeuvre_historic": "16"}))
    with pytest.raises(features.FeatureBuildError, match="1 vehicle rows have a historic code"):
        _build(_processed(), vehicles)


def test_impact_circumstances_are_none_when_known_and_missing_when_not() -> None:
    unknown = dict.fromkeys(IMPACT.columns(), "-1")
    vehicles = _rows(
        VEHICLE,
        (0, {"skidding_and_overturning": "5", "hit_object_in_carriageway": "10"}),
        (1, {}),
        (2, unknown),
        (3, dict(unknown, vehicle_leaving_carriageway="0")),
    )
    table = _build(_processed({}, {}, {}, {}), vehicles)
    assert table["vehicle_impact_circumstances"].tolist() == [
        "overturned+hit_object_in_carriageway",
        "none",
        "-1",
        "none",
    ]


def test_child_or_older_reads_the_casualties_age_bands() -> None:
    casualties = _rows(
        {"age_band_of_casualty": "6"},
        (0, {"age_band_of_casualty": "11"}),
        (0, {"age_band_of_casualty": "2"}),
        (1, {}),
        (2, {"age_band_of_casualty": "-1"}),
    )
    vehicles = _rows(VEHICLE, (0, {}), (1, {}), (2, {}))
    table = _build(_processed({}, {}, {}), vehicles, casualties)
    assert table["child_or_older_casualty"].tolist() == ["child+older", "none", "-1"]


CODES = st.sampled_from(["-1", "0", "1", "2", "3", "5", "10", "12"])
IMPACT_ROW = st.fixed_dictionaries(
    {"collision_index": st.sampled_from(["a", "b", "c"])}
    | {column: CODES for column in IMPACT.columns()}
)


@given(rows=st.lists(IMPACT_ROW, min_size=1, max_size=12))
def test_the_set_coding_equals_a_direct_computation(rows: list[dict[str, str]]) -> None:
    spec = SPECS["vehicle_impact_circumstances"]
    got = spec.derive(pd.DataFrame(rows)).to_dict()
    expected = {}
    for key in {row["collision_index"] for row in rows}:
        mine = [row for row in rows if row["collision_index"] == key]
        present = [
            group
            for group, mapping in IMPACT.groups.items()
            for column, codes in mapping.items()
            if any(row[column] in {str(c) for c in codes} for row in mine)
        ]
        known = any(row[c] != "-1" for row in mine for c in IMPACT.columns())
        expected[key] = "+".join(present) if present else ("none" if known else "-1")
    assert got == expected


@given(codes=st.lists(st.sampled_from(["1", "5", "7", "13", "19", "20", "-1"]), min_size=1))
def test_one_collision_s_manoeuvres_are_the_set_of_its_vehicles_groups(codes: list[str]) -> None:
    rows = pd.DataFrame(
        {
            "collision_index": "a",
            "vehicle_manoeuvre": codes,
            "vehicle_manoeuvre_historic": ["-1"] * len(codes),
        }
    )
    (value,) = SPECS["vehicle_manoeuvres"].derive(rows).tolist()
    groups = CONFIG["vehicle_manoeuvres"].groups
    present = [
        g for g, m in groups.items() if {str(c) for c in m["vehicle_manoeuvre"]} & set(codes)
    ]
    assert value == ("+".join(present) if present else "-1")


@given(data=st.data())
def test_each_collision_gets_its_own_rows_whatever_their_order(data: st.DataObject) -> None:
    """Rows are matched by key: shuffled rows and a random population change nothing."""
    population = data.draw(st.lists(st.booleans(), min_size=1, max_size=6))
    assume(any(population))
    codes = st.sampled_from(["1", "5", "7", "13", "19", "20", "-1"])
    vehicles = [
        (number, {"vehicle_manoeuvre": code, "vehicle_manoeuvre_historic": "-1"})
        for number in range(len(population))
        for code in data.draw(st.lists(codes, min_size=1, max_size=3))
    ]
    shuffled = data.draw(st.permutations(vehicles))
    processed = _processed(*[{"in_population": member} for member in population])
    table = _build(processed, _rows(VEHICLE, *shuffled))
    groups = CONFIG["vehicle_manoeuvres"].groups
    expected = []
    for number, member in enumerate(population):
        mine = {values["vehicle_manoeuvre"] for owner, values in vehicles if owner == number}
        present = [g for g, m in groups.items() if {str(c) for c in m["vehicle_manoeuvre"]} & mine]
        if member:
            expected.append("+".join(present) if present else "-1")
    kept = [f"2023{number:09d}" for number, member in enumerate(population) if member]
    assert table["collision_index"].tolist() == kept
    assert table["vehicle_manoeuvres"].tolist() == expected


# --- the collision features and the table ------------------------------------------------------


def test_the_collision_features_follow_the_feature_table_s_rules() -> None:
    processed = _processed(
        {
            "carriageway_hazards": "17",
            "carriageway_hazards_historic": "2",
            "number_of_casualties": "3",
        },
        {"number_of_casualties": "-1"},
    )
    vehicles = _rows(VEHICLE, (0, {}), (1, {}))
    table = _build(processed, vehicles)
    assert table["carriageway_hazards"].tolist() == ["17", "0"]
    assert table["number_of_casualties"].iloc[0] == 3.0
    assert pd.isna(table["number_of_casualties"].iloc[1])


@pytest.mark.parametrize("historic", ["carriageway_hazards_historic", "special_conditions_at_site"])
def test_a_hazard_conversion_gap_stops_the_build(historic: str) -> None:
    processed = _processed(
        {
            "carriageway_hazards": "-1",
            "carriageway_hazards_historic": "-1",
            "special_conditions_at_site": "-1",
            historic: "4",
        }
    )
    with pytest.raises(features.FeatureBuildError, match="historic code but no 2024-format"):
        _build(processed, _rows(VEHICLE, (0, {})))


def test_the_table_keeps_the_population_in_the_feature_table_s_order() -> None:
    processed = _processed({}, {"in_population": False}, {})
    vehicles = _rows(VEHICLE, (0, {}), (1, {}), (2, {}))
    table = _build(processed, vehicles)
    assert list(table.columns) == [*features.KEYS, *TIER]
    assert table["collision_index"].tolist() == ["2023000000000", "2023000000002"]


def test_a_self_reported_code_in_a_row_column_is_refused() -> None:
    vehicles = _rows(VEHICLE, (0, {"vehicle_manoeuvre": "99"}))
    with pytest.raises(
        features.FeatureBuildError, match=r"vehicle\.vehicle_manoeuvre: 1 population"
    ):
        _build(_processed(), vehicles, self_reported={"vehicle.vehicle_manoeuvre": ["99"]})


def test_rows_of_collisions_outside_the_population_are_ignored() -> None:
    processed = _processed({}, {"in_population": False})
    vehicles = _rows(VEHICLE, (0, {}), (1, {"vehicle_manoeuvre": "99"}))
    table = _build(processed, vehicles, self_reported={"vehicle.vehicle_manoeuvre": ["99"]})
    assert table["vehicle_manoeuvres"].tolist() == ["going_ahead"]


# --- the sensitivity run's input ---------------------------------------------------------------

FORCES = features.Forces(codes={"1": "1"}, adoption={"1": ("Alpha", date(2015, 11, 1))})
ALLOWED_ROW: Mapping[str, object] = {
    "time": "14:05",
    "date": "16/05/2023",
    "day_of_week": "3",
    "latitude": "51.5",
    "longitude": "-0.1",
    "police_force": "1",
    "local_authority_highway_current": "E09000007",
    "urban_or_rural_area": "1",
    "first_road_class": "3",
    "road_type": "6",
    "speed_limit": "30",
    "junction_detail": "0",
    "junction_detail_historic": "0",
    "junction_control": "-1",
    "second_road_class": "-1",
    "pedestrian_crossing": "0",
    "pedestrian_crossing_physical_facilities_historic": "0",
    "pedestrian_crossing_human_control_historic": "0",
    "trunk_road_flag": "2",
    "light_conditions": "1",
    "weather_conditions": "1",
    "road_surface_conditions": "1",
    "number_of_vehicles": "2",
    "pedestrian_casualty": False,
    "cyclist_involved": False,
    "motorcycle_involved": True,
    "hgv_involved": False,
    "bus_or_coach_involved": False,
}


def _both_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    processed = _processed(ALLOWED_ROW, dict(ALLOWED_ROW, in_population=False), ALLOWED_ROW)
    allowed = features.build_table(processed, {}, features.feature_specs(FORCES))
    vehicles = _rows(VEHICLE, (0, {}), (1, {}), (2, {}))
    return allowed, _build(processed, vehicles)


def test_select_returns_every_borderline_feature_from_the_joined_tables() -> None:
    allowed, extra = _both_tables()
    joined = borderline.with_borderline(allowed, extra)
    model_input = features.select(joined, ALLOWLIST, include_borderline=True)
    assert tuple(model_input.columns) == ALLOWLIST.permitted(include_borderline=True)
    assert set(TIER) <= set(model_input.columns)
    assert tuple(features.select(joined, ALLOWLIST).columns) == ALLOWLIST.permitted()


def test_joining_tables_of_other_collisions_or_order_is_refused() -> None:
    allowed, extra = _both_tables()
    with pytest.raises(features.FeatureBuildError, match="same order"):
        borderline.with_borderline(allowed, extra.iloc[::-1])
    with pytest.raises(features.FeatureBuildError, match="same order"):
        borderline.with_borderline(allowed, extra.iloc[:1])
    with pytest.raises(features.FeatureBuildError, match="in both tables"):
        borderline.with_borderline(allowed.assign(number_of_casualties=1.0), extra)


# --- the stage ---------------------------------------------------------------------------------

STAGE_LABELS = {
    ("vehicle", "vehicle_manoeuvre"): {
        **{code: f"label {code}" for code in [*range(1, 16), 19, 20]},
        99: "unknown (self reported)",
        -1: "Data missing or out of range",
    },
    ("vehicle", "vehicle_manoeuvre_historic"): {
        **{code: f"label {code}" for code in range(1, 19)},
        99: "unknown (self reported)",
        -1: "Data missing or out of range",
    },
    ("vehicle", "hit_object_in_carriageway"): {
        **{code: f"label {code}" for code in [0, 1, 2, *range(4, 13)]},
        -1: "Data missing or out of range",
    },
}


def _stage(tmp_path: Path, processed: pd.DataFrame) -> dict[str, Any]:
    """Write the stage's inputs: raw shards, their manifest, a guide and the processed table."""
    raw = tmp_path / "raw"
    raw.mkdir()
    write_guide(raw / DATA_GUIDE_FILENAME, labelled=STAGE_LABELS)
    records = []
    for table, base in (("vehicle", VEHICLE), ("casualty", {"age_band_of_casualty": "6"})):
        shards = []
        for year, rows in processed.groupby("collision_year"):
            frame = pd.DataFrame(
                [dict(base, collision_index=key) for key in rows["collision_index"]]
            )
            path = raw / table / f"{year}.csv"
            path.parent.mkdir(exist_ok=True)
            data = frame.to_csv(index=False).encode("utf-8")
            path.write_bytes(data)
            sha = hashlib.sha256(data).hexdigest()
            shards.append(
                Shard(year=int(year), path=f"{table}/{year}.csv", rows=len(rows), sha256=sha)
            )
        now = datetime(2026, 12, 20, tzinfo=UTC)
        records.append(
            TableRecord(
                name=table, url="u", retrieved_at=now, sha256="0", bytes=0, shards=tuple(shards)
            )
        )
    manifest = Manifest(
        manifest_version=1,
        sources_page="p",
        sources_verified_on=date(2026, 12, 20),
        kept_years=tuple(sorted(int(y) for y in processed["collision_year"].unique())),
        tables=tuple(records),
        files=(),
    )
    (tmp_path / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
    processed.to_parquet(tmp_path / "processed.parquet", index=False)
    return {
        "processed_path": tmp_path / "processed.parquet",
        "raw_dir": raw,
        "manifest_path": tmp_path / "manifest.json",
        "config_path": borderline.DEFAULT_CONFIG_PATH,
        "output": tmp_path / "out" / "borderline.parquet",
        "report": tmp_path / "out" / "borderline_features.json",
        "splits": load_params().splits,
        "allowlist": ALLOWLIST,
    }


def _years(*years: int) -> pd.DataFrame:
    rows = [
        dict(COLLISION, collision_index=f"{year}{n:09d}", collision_year=year)
        for year in years
        for n in range(2)
    ]
    return pd.DataFrame(rows)


def test_the_stage_writes_the_table_and_its_report(tmp_path: Path) -> None:
    outside = dict(COLLISION, collision_index="2023000000009", in_population=False)
    paths = _stage(tmp_path, pd.concat([_years(2019, 2023), pd.DataFrame([outside])]))
    table = borderline.run(**paths)
    written = pd.read_parquet(paths["output"])
    pd.testing.assert_frame_equal(written, table)
    assert list(written.columns) == [*features.KEYS, *TIER]
    assert written["vehicle_manoeuvres"].eq("going_ahead").all()
    report = json.loads(paths["report"].read_text(encoding="utf-8"))
    assert report["features"] == TIER
    assert report["shift_reference_years"] == [2019, 2020, 2021, 2022]
    assert set(report["years"]) == {"2019", "2023"}
    assert report["years"]["2023"]["rows"] == 2
    assert set(report["years"]["2023"]["missing_share"]) == set(TIER)
    assert "number_of_casualties" not in report["years"]["2023"]["category_shift"]
    assert report["population_rows"] == {
        "vehicle": {"2019": 2, "2023": 2},
        "casualty": {"2019": 2, "2023": 2},
    }


def test_a_manifest_without_the_table_stops_the_stage(tmp_path: Path) -> None:
    paths = _stage(tmp_path, _years(2019, 2023))
    manifest = Manifest.model_validate_json(paths["manifest_path"].read_text(encoding="utf-8"))
    kept = tuple(record for record in manifest.tables if record.name != "casualty")
    paths["manifest_path"].write_text(
        manifest.model_copy(update={"tables": kept}).model_dump_json(), encoding="utf-8"
    )
    with pytest.raises(features.FeatureBuildError, match="no casualty table"):
        borderline.run(**paths)


def test_a_shard_that_is_not_the_manifest_s_stops_the_stage(tmp_path: Path) -> None:
    paths = _stage(tmp_path, _years(2019, 2023))
    shard = paths["raw_dir"] / "vehicle" / "2023.csv"
    shard.write_bytes(shard.read_bytes() + b"\n")
    with pytest.raises(features.FeatureBuildError, match="not the file the manifest records"):
        borderline.run(**paths)
    assert not paths["output"].exists()


def test_a_year_without_a_shard_in_the_manifest_stops_the_stage(tmp_path: Path) -> None:
    paths = _stage(tmp_path, _years(2019))
    _years(2019, 2023).to_parquet(paths["processed_path"], index=False)
    with pytest.raises(features.FeatureBuildError, match="no vehicle shard for 2023"):
        borderline.run(**paths)


def test_a_sealed_year_in_the_processed_table_stops_the_stage_before_any_shard(
    tmp_path: Path,
) -> None:
    paths = _stage(tmp_path, _years(2019))
    _years(2019, 2024).to_parquet(paths["processed_path"], index=False)
    with pytest.raises(features.FeatureBuildError, match=r"not unsealed: \[2024\]"):
        borderline.run(**paths)


def test_the_config_file_is_the_one_the_stage_reads() -> None:
    dvc = borderline.REPO_ROOT / "dvc.yaml"
    stage = yaml.safe_load(dvc.read_text(encoding="utf-8"))["stages"]["borderline_features"]
    assert "ml/configs/borderline.yaml" in stage["deps"]
    assert borderline.DEFAULT_CONFIG_PATH.relative_to(borderline.REPO_ROOT).as_posix() == (
        "ml/configs/borderline.yaml"
    )


def test_a_failed_write_leaves_no_partial_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _stage(tmp_path, _years(2019, 2023))

    def fail(self: pd.DataFrame, path: Path, **_: object) -> None:
        Path(path).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail)
    with pytest.raises(OSError, match="disk full"):
        borderline.run(**paths)
    assert list(paths["output"].parent.iterdir()) == []


def test_the_command_line_runs_the_stage(tmp_path: Path) -> None:
    paths = _stage(tmp_path, _years(2019, 2023))
    argv = [
        "--processed", str(paths["processed_path"]),
        "--raw-dir", str(paths["raw_dir"]),
        "--manifest", str(paths["manifest_path"]),
        "--output", str(paths["output"]),
        "--report", str(paths["report"]),
    ]  # fmt: skip
    assert borderline.main(argv) == 0
    assert pd.read_parquet(paths["output"])["collision_year"].tolist() == [2019, 2019, 2023, 2023]


def test_a_row_feature_that_leaves_a_collision_without_a_value_is_refused() -> None:
    silent = {
        "vehicle_manoeuvres": borderline.RowSpec(
            "categorical",
            ("vehicle_manoeuvre",),
            lambda rows: pd.Series(dtype="string", index=pd.Index([], name="collision_index")),
            table="vehicle",
        )
    }
    with pytest.raises(features.FeatureBuildError, match="no value for 1 collisions"):
        borderline.build_borderline(_processed(), {"vehicle": _rows(VEHICLE, (0, {}))}, {}, silent)
