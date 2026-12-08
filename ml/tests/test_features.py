from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from goldenhour.data.build import load_involvement
from goldenhour.data.contracts import load_raw_columns
from goldenhour.features import table as features
from goldenhour.features.allowlist import LeakageError, load_allowlist
from goldenhour.models import gate
from stats19_fixtures import write_guide

ALLOWLIST = load_allowlist()
DEFAULTS: Mapping[str, object] = {
    "collision_index": "2023000000001",
    "collision_year": 2023,
    "ksi": False,
    "fatal": False,
    "ksi_adjusted": 0.0,
    "in_population": True,
    "time": "14:05",
    "date": "16/05/2023",
    "day_of_week": "3",
    "latitude": "51.536216",
    "longitude": "-0.138686",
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


def _processed(*overrides: Mapping[str, object]) -> pd.DataFrame:
    rows = []
    for number, override in enumerate(overrides or ({},)):
        row = dict(DEFAULTS, collision_index=f"2023{number:09d}")
        row.update(override)
        rows.append(row)
    return pd.DataFrame(rows)


class StubModel:
    """Records what it was fitted on; predicts a constant risk."""

    def __init__(self) -> None:
        self.fitted_on: list[str] | None = None

    def fit(self, frame: pd.DataFrame, target: pd.Series, /) -> StubModel:
        self.fitted_on = list(frame.columns)
        return self

    def predict_proba(self, frame: pd.DataFrame, /) -> npt.NDArray[np.float64]:
        return np.tile([0.75, 0.25], (len(frame), 1))


def test_the_builder_makes_every_allowed_feature_and_no_unlisted_one() -> None:
    names = {feature.name for feature in ALLOWLIST.features}
    assert set(features.SPECS) <= names
    assert set(ALLOWLIST.permitted()) <= set(features.SPECS)


def test_every_column_a_feature_reads_comes_from_its_allowlisted_sources() -> None:
    raw_columns = load_raw_columns()
    involvement = load_involvement()
    sources = {feature.name: set(feature.sources) for feature in ALLOWLIST.features}
    for name, spec in features.SPECS.items():
        read = set().union(
            *(features.processed_sources(c, raw_columns, involvement) for c in spec.reads)
        )
        assert read <= sources[name], name


def test_a_feature_sees_only_the_columns_it_declares() -> None:
    """Declared reads are what the source test checks, so they must be all a feature can use."""
    sneaky = {"ksi_copy": features.Spec("binary", ("time",), lambda frame: frame["ksi"])}
    with pytest.raises(KeyError, match="ksi"):
        features.build_table(_processed(), {}, sneaky)
    with pytest.raises(ValueError, match="at least one"):
        features.Spec("binary", (), lambda frame: frame["ksi"])


def test_a_flag_that_is_not_boolean_is_refused() -> None:
    processed = _processed({"hgv_involved": None})
    with pytest.raises(features.FeatureBuildError, match="must be boolean"):
        features.build_table(processed, {})


def test_no_model_is_fitted_or_asked_for_predictions_outside_the_gate() -> None:
    """Every model call goes through goldenhour.models.gate (a new exemption needs review)."""
    package = Path(features.__file__).parents[1]
    gate = package / "models" / "gate.py"
    repo = package.parents[2]
    roots = [package, *(root for root in [repo / "api"] if root.is_dir())]
    call = re.compile(r"\.(fit|predict|predict_proba|train)\(")
    offenders = [
        str(path.relative_to(repo))
        for root in roots
        for path in sorted(root.rglob("*.py"))
        if path != gate and call.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_processed_sources_refuses_a_column_it_cannot_trace() -> None:
    with pytest.raises(KeyError, match="not a raw collision column"):
        features.processed_sources("ksi", load_raw_columns(), load_involvement())


def test_the_builder_keeps_only_the_population() -> None:
    processed = _processed({}, {"in_population": False}, {"speed_limit": "60"})
    table = features.build_table(processed, {})
    assert table["collision_index"].tolist() == ["2023000000000", "2023000000002"]
    assert table["speed_limit"].tolist() == [30.0, 60.0]


def test_the_builder_refuses_a_population_flag_that_is_not_boolean() -> None:
    processed = _processed().astype({"in_population": "string"})
    with pytest.raises(features.FeatureBuildError, match="must be boolean"):
        features.build_table(processed, {})


def test_no_self_reported_code_reaches_a_model_input() -> None:
    """Defence in depth: the build removes these collisions; the builder refuses them too."""
    processed = _processed({"junction_detail": "99"}, {"light_conditions": "9"})
    codes = {"collision.junction_detail": {"99"}, "collision.light_conditions": {"9"}}
    with pytest.raises(features.FeatureBuildError, match="self-reported code"):
        features.build_table(processed, codes)
    outside = _processed({"light_conditions": "9", "in_population": False})
    assert features.build_table(outside, codes).empty


def test_a_recoded_feature_uses_the_2024_column_and_refuses_a_conversion_gap() -> None:
    table = features.build_table(_processed({"junction_detail": "13"}), {})
    assert table["junction_detail"].tolist() == ["13"]
    both_missing = {"junction_detail": "-1", "junction_detail_historic": "-1"}
    assert features.build_table(_processed(both_missing), {})["junction_detail"].tolist() == ["-1"]
    gap = {"pedestrian_crossing": "-1", "pedestrian_crossing_human_control_historic": "1"}
    with pytest.raises(features.FeatureBuildError, match="historic code but no 2024-format"):
        features.build_table(_processed(gap), {})


def test_numeric_features_read_blank_and_minus_one_as_missing() -> None:
    table = features.build_table(_processed({"latitude": ""}, {"speed_limit": "-1"}), {})
    assert np.isnan(table.loc[0, "latitude"])
    assert np.isnan(table.loc[1, "speed_limit"])
    with pytest.raises(features.FeatureBuildError, match="not numbers"):
        features.build_table(_processed({"number_of_vehicles": "two"}), {})


@pytest.mark.parametrize(
    ("column", "value"), [("time", "24:00"), ("time", ""), ("date", "2023-05-16")]
)
def test_time_and_date_in_another_format_are_refused(column: str, value: str) -> None:
    with pytest.raises(features.FeatureBuildError, match="expected format"):
        features.build_table(_processed({column: value}), {})


@given(hour=st.integers(0, 23), minute=st.integers(0, 59))
def test_hour_of_day_is_the_hour_of_the_reported_time(hour: int, minute: int) -> None:
    table = features.build_table(_processed({"time": f"{hour:02d}:{minute:02d}"}), {})
    assert table["hour_of_day"].tolist() == [str(hour)]


@given(day=st.integers(1, 28), month=st.integers(1, 12), year=st.integers(2019, 2025))
def test_month_is_the_month_of_the_date(day: int, month: int, year: int) -> None:
    table = features.build_table(_processed({"date": f"{day:02d}/{month:02d}/{year}"}), {})
    assert table["month"].tolist() == [str(month)]


def test_select_builds_the_model_input_through_the_gate() -> None:
    table = features.build_table(_processed({}, {"ksi": True}), {})
    table["collision_severity"] = ["3", "2"]
    model_input = features.select(table, ALLOWLIST)
    assert tuple(model_input.columns) == ALLOWLIST.permitted()
    assert not {"ksi", "fatal", "ksi_adjusted", "collision_severity"} & set(model_input.columns)
    without_location = features.select(table, ALLOWLIST, drop_groups=["location"])
    assert "latitude" not in without_location.columns


def test_select_refuses_a_run_whose_features_are_not_built() -> None:
    table = features.build_table(_processed(), {})
    with pytest.raises(features.FeatureBuildError, match="missing from the table"):
        features.select(table, ALLOWLIST, include_borderline=True)


def test_a_model_fitted_on_a_frame_with_the_label_raises_before_it_sees_it() -> None:
    table = features.build_table(_processed({}, {"ksi": True}), {})
    leaky = features.select(table, ALLOWLIST).assign(collision_severity=["3", "2"])
    model = StubModel()
    with pytest.raises(LeakageError, match="collision_severity"):
        gate.fit(model, leaky, table["ksi"], ALLOWLIST)
    assert model.fitted_on is None
    with pytest.raises(LeakageError, match="collision_severity"):
        gate.predict_risk(model, leaky, ALLOWLIST)


def test_the_gate_fits_and_predicts_on_the_permitted_features() -> None:
    table = features.build_table(_processed({}, {"ksi": True}), {})
    model_input = features.select(table, ALLOWLIST)
    model = gate.fit(StubModel(), model_input, table["ksi"], ALLOWLIST)
    assert model.fitted_on == list(ALLOWLIST.permitted())
    assert gate.predict_risk(model, model_input, ALLOWLIST).tolist() == [0.25, 0.25]


def test_read_processed_reads_only_what_the_features_need(tmp_path: Path) -> None:
    path = tmp_path / "collisions.parquet"
    _processed().assign(
        collision_severity="3", did_police_officer_attend_scene_of_accident="1"
    ).to_parquet(path, index=False)
    read = features.read_processed(path)
    assert set(read.columns) == set(DEFAULTS)


def _stage(tmp_path: Path, *rows: Mapping[str, object]) -> tuple[list[str], Path, Path]:
    processed = tmp_path / "collisions.parquet"
    _processed(*rows).to_parquet(processed, index=False)
    guide = write_guide(tmp_path / "data-guide.xlsx")
    output = tmp_path / "features" / "collisions.parquet"
    report = tmp_path / "features.json"
    args = ["--processed", str(processed), "--guide", str(guide)]
    return [*args, "--output", str(output), "--report", str(report)], output, report


def test_the_stage_writes_the_table_and_its_report(tmp_path: Path) -> None:
    args, output, report = _stage(
        tmp_path,
        {"collision_year": 2019},
        {"collision_year": 2023, "road_type": "3"},
        {"collision_year": 2025, "latitude": ""},
    )
    assert features.main(args) == 0
    written = pd.read_parquet(output)
    assert list(written.columns) == [*features.KEYS, *features.LABELS, *features.SPECS]
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["shift_reference_years"] == [2019, 2020, 2021, 2022]
    years = payload["years"]
    assert years["2023"]["rows"] == 1
    assert years["2025"]["missing_share"]["latitude"] == 1.0
    assert years["2019"]["category_shift"]["road_type"] == 0.0
    assert years["2023"]["category_shift"]["road_type"] == 1.0
    assert "latitude" not in years["2023"]["category_shift"]
    assert [p.name for p in output.parent.iterdir()] == ["collisions.parquet"]


def test_the_stage_refuses_a_self_reported_code_with_the_guide_s_labels(tmp_path: Path) -> None:
    """The fixture guide labels light_conditions 9 as self-reported, as DfT's guide does."""
    args, output, _ = _stage(tmp_path, {"collision_year": 2019, "light_conditions": "9"})
    with pytest.raises(features.FeatureBuildError, match="light_conditions"):
        features.main(args)
    assert not output.exists()


def test_the_stage_needs_rows_in_the_reference_years(tmp_path: Path) -> None:
    args, output, report = _stage(tmp_path, {"collision_year": 2023})
    with pytest.raises(features.FeatureBuildError, match="reference years"):
        features.main(args)
    assert not output.exists()
    assert not report.exists()


def test_a_failed_write_leaves_no_partial_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(features.os, "replace", fail)
    args, output, _ = _stage(tmp_path, {"collision_year": 2019})
    with pytest.raises(OSError, match="disk full"):
        features.main(args)
    assert list(output.parent.iterdir()) == []
