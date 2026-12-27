"""Tests for goldenhour.features.checks on a synthetic processed table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from goldenhour.features import checks
from goldenhour.features.table import FeatureBuildError
from goldenhour.params import Splits

REPO_ROOT = Path(__file__).parents[2]
REPORTS = REPO_ROOT / "reports"
SPLITS = Splits(
    train_years=(2019, 2020),
    validation_years=(2021,),
    test_years=(2022,),
    drift_years=(2023,),
    inner_train_years=(2019,),
    inner_validation_years=(2020,),
)
CONFIG = checks.ChecksConfig(late_months=(11, 12))
COORDINATES = ("latitude", "longitude", "location_easting_osgr", "location_northing_osgr")


def _row(year: int, month: int = 6, force: str = "1", **extra: object) -> dict[str, object]:
    return {
        "collision_year": year,
        "date": f"15/{month:02d}/{year}",
        "police_force": force,
        "latitude": "51.5",
        "longitude": "-0.1",
        "location_easting_osgr": "530000",
        "location_northing_osgr": "180000",
        "pedestrian_crossing": "0",
        "carriageway_hazards": "0",
        "self_report_coded": False,
        "self_completion_report": False,
        "in_population": True,
        **extra,
    }


NOWHERE = dict.fromkeys(COORDINATES, "")
NO_CROSSING = {"pedestrian_crossing": "-1"}
CODED = {"self_report_coded": True, "in_population": False}


def _rows() -> list[dict[str, object]]:
    """Every year has one collision without coordinates. The other counts are for 2021 only."""
    everywhere = [row for year in range(2019, 2024) for row in (_row(year), _row(year, **NOWHERE))]
    return [
        *everywhere,
        # Missing crossing codes in the population: three late ones from two forces, one early.
        _row(2021, 11, "1", **NO_CROSSING, carriageway_hazards="-1"),
        _row(2021, 12, "2", **NO_CROSSING, carriageway_hazards="-1"),
        _row(2021, 12, "2", **NO_CROSSING),
        _row(2021, 10, "3", **NO_CROSSING, carriageway_hazards="-1"),
        # A missing hazard alone, and a missing crossing code outside the population: not counted.
        _row(2021, 12, "4", carriageway_hazards="-1"),
        _row(2021, 12, "5", **NO_CROSSING, self_completion_report=True, in_population=False),
        # Excluded for a self-reported code: one late, two early. The self-completion report with
        # such a code is excluded on its own.
        _row(2021, 11, "6", **CODED),
        _row(2021, 1, "6", **CODED),
        _row(2021, 2, "7", **CODED),
        _row(2021, 12, "8", **CODED, self_completion_report=True),
    ]


def _run(tmp_path: Path, rows: list[dict[str, object]]) -> dict[str, Any]:
    processed, output = tmp_path / "processed.parquet", tmp_path / "out" / "checks.json"
    pd.DataFrame(rows).to_parquet(processed, index=False)
    payload = checks.run(processed, output, SPLITS, CONFIG)
    assert json.loads(output.read_text(encoding="utf-8")) == payload
    assert b"\r" not in output.read_bytes()
    return payload


def test_the_coordinates_are_counted_in_every_unsealed_year(tmp_path: Path) -> None:
    found = _run(tmp_path, _rows())["coordinates"]
    assert list(found) == ["2019", "2020", "2021", "2023"], "the test year is not read"
    for year, counts in found.items():
        assert (counts["all_missing"], counts["only_some_missing"]) == (1, 0), year
    assert found["2019"]["collisions"] == 2
    assert found["2021"]["collisions"] == 12, "outside the population too"


@pytest.mark.parametrize("column", COORDINATES)
@pytest.mark.parametrize("value", ["", "-1"])
def test_a_coordinate_missing_alone_is_found(tmp_path: Path, column: str, value: str) -> None:
    alone = _row(2020, **{column: value})
    counts = _run(tmp_path, [*_rows(), alone])["coordinates"]["2020"]
    assert counts == {"collisions": 3, "all_missing": 1, "only_some_missing": 1}


def test_the_recording_change_is_counted_in_the_validation_year(tmp_path: Path) -> None:
    # The same rows in another year change nothing: only the validation year is read.
    other = [{**row, "collision_year": 2023} for row in _rows() if row["collision_year"] == 2021]
    assert _run(tmp_path, [*_rows(), *other])["recording_change"] == {
        "late_months": [11, 12],
        "years": {
            "2021": {
                "population": 7,
                "pedestrian_crossing_missing": {
                    "share_of_population": 0.571429,
                    "collisions": 4,
                    "in_late_months": 3,
                    "late_share": 0.75,
                    "forces": 3,
                    "forces_in_late_months": 2,
                    "carriageway_hazards_missing_too": 3,
                    "carriageway_hazards_missing_too_share": 0.75,
                },
                "self_report_coded": {
                    "collisions": 3,
                    "in_late_months": 1,
                    "late_share": 0.333333,
                    "forces": 2,
                    "forces_in_late_months": 1,
                },
            }
        },
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda rows: [r for r in rows if r["collision_year"] != 2023], r"no rows in \[2023\]"),
        (lambda rows: [*rows, _row(2021) | {"date": "2021-06-15"}], "1 values have no month"),
        (lambda rows: [r for r in rows if r["pedestrian_crossing"] != "-1"], "2021: no missing"),
        (lambda rows: [r for r in rows if not r["self_report_coded"]], "2021: no missing"),
    ],
)
def test_a_table_that_cannot_be_checked_stops_the_stage(
    tmp_path: Path, change: Any, message: str
) -> None:
    with pytest.raises(FeatureBuildError, match=message):
        _run(tmp_path, change(_rows()))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("months", [[], [0], [13], ["November"]])
def test_the_config_accepts_calendar_months_only(tmp_path: Path, months: list[object]) -> None:
    path = tmp_path / "feature_checks.yaml"
    path.write_text(yaml.safe_dump({"late_months": months}), encoding="utf-8")
    with pytest.raises(ValidationError):
        checks.load_config(path)


def test_the_stage_reads_no_outcome_and_no_stage_depends_on_it() -> None:
    outcomes = {"collision_severity", "fatal", "ksi", "ksi_adjusted", "injury_based"}
    assert not outcomes & {*checks.COORDINATES, *checks.RECORDING}
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    ours = {
        checks.DEFAULT_CHECKS_PATH.relative_to(REPO_ROOT).as_posix(),
        "ml/src/goldenhour/features/checks.py",
        checks.DEFAULT_CONFIG_PATH.relative_to(REPO_ROOT).as_posix(),
    }
    readers = {name for name, body in stages.items() if ours & set(body.get("deps", []))}
    assert readers == {"feature_checks"}


def test_main_writes_the_checks_of_the_real_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(checks, "load_params", lambda: type("Params", (), {"splits": SPLITS}))
    processed, output = tmp_path / "processed.parquet", tmp_path / "checks.json"
    pd.DataFrame(_rows()).to_parquet(processed, index=False)
    assert checks.main(["--processed", str(processed), "--output", str(output)]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["recording_change"]["late_months"] == [11, 12]


def test_the_committed_checks_agree_with_the_other_reports() -> None:
    """The counts that ``eda.json`` and ``features.json`` also publish are the same here."""
    ours = json.loads(checks.DEFAULT_CHECKS_PATH.read_text(encoding="utf-8"))
    eda = json.loads((REPORTS / "metrics" / "eda.json").read_text(encoding="utf-8"))
    features = json.loads((REPORTS / "data_quality" / "features.json").read_text(encoding="utf-8"))
    assert list(ours["coordinates"]) == list(features["years"])
    for row in eda["rows_per_year"]:
        assert ours["coordinates"][str(row["collision_year"])]["collisions"] == row["all"]
    (validation,) = [row for row in eda["rows_per_year"] if row["collision_year"] == 2023]
    change = ours["recording_change"]["years"]["2023"]
    assert change["population"] == validation["population"]
    assert change["self_report_coded"]["collisions"] == validation["self_report_coded"]
    share = features["years"]["2023"]["missing_share"]["pedestrian_crossing"]
    assert change["pedestrian_crossing_missing"]["share_of_population"] == share


def test_the_committed_checks_are_the_ones_adr_0011_quotes() -> None:
    """If a new release or a code change moves one of these, ADR-0011 has to be corrected too."""
    ours = json.loads(checks.DEFAULT_CHECKS_PATH.read_text(encoding="utf-8"))
    assert {counts["only_some_missing"] for counts in ours["coordinates"].values()} == {0}
    change = ours["recording_change"]["years"]["2023"]
    crossing, coded = change["pedestrian_crossing_missing"], change["self_report_coded"]
    assert crossing["collisions"] == 2098
    assert round(crossing["share_of_population"], 3) == 0.025
    assert round(crossing["late_share"], 2) == 0.81
    assert round(crossing["carriageway_hazards_missing_too_share"], 2) == 0.98
    assert (coded["in_late_months"], coded["collisions"]) == (467, 557)
    assert (crossing["forces_in_late_months"], coded["forces_in_late_months"]) == (26, 25)
