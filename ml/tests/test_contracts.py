"""Tests for the raw data contracts (goldenhour.data.contracts)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import stats19_fixtures as fx
from goldenhour.data import contracts
from goldenhour.data.codebook import Codebook, read_codebook
from goldenhour.data.contracts import ContractsConfig, Failure

YEAR = 2019


@pytest.fixture(scope="module")
def codebook(tmp_path_factory: pytest.TempPathFactory) -> Codebook:
    return read_codebook(fx.write_guide(tmp_path_factory.mktemp("guide") / "guide.xlsx"))


@pytest.fixture(scope="module")
def config() -> ContractsConfig:
    return contracts.load_contracts()


def _check(
    table: str,
    frame: pd.DataFrame,
    codebook: Codebook,
    config: ContractsConfig,
    *,
    year: int = YEAR,
) -> list[Failure]:
    schema = contracts.raw_schema(
        table, year, columns=fx.COLUMNS[table], codebook=codebook, config=config
    )
    return contracts.validate(frame, schema, table=table, year=year)


def _valid_tables() -> dict[str, pd.DataFrame]:
    c1 = fx.collision_row(YEAR, 1, vehicles=2, casualties=1)
    c2 = fx.collision_row(YEAR, 2, severity=1)
    return {
        "collision": fx.frame("collision", [c1, c2]),
        "vehicle": fx.frame(
            "vehicle", [fx.vehicle_row(c1, 1), fx.vehicle_row(c1, 2), fx.vehicle_row(c2, 1)]
        ),
        "casualty": fx.frame("casualty", [fx.casualty_row(c1, 1), fx.casualty_row(c2, 1)]),
    }


def test_valid_tables_pass(codebook: Codebook, config: ContractsConfig) -> None:
    tables = _valid_tables()
    for table, frame in tables.items():
        assert _check(table, frame, codebook, config) == [], table
    assert (
        contracts.referential_failures(
            tables["collision"], tables["vehicle"], tables["casualty"], year=YEAR
        )
        == []
    )


@pytest.mark.parametrize(
    ("column", "value", "check"),
    [
        ("collision_severity", "4", "code_in_data_guide"),
        ("light_conditions", "", "code_in_data_guide"),
        ("speed_limit", "35", "integer_in_range"),
        ("number_of_vehicles", "0", "integer_in_range"),
        ("number_of_casualties", "2.5", "integer_in_range"),
        ("latitude", "40.1", "float_in_range"),
        ("collision_adjusted_severity_serious", "1.2", "float_in_range"),
        ("time", "25:00", "hh_mm"),
        ("time", "", "hh_mm"),
        ("date", "01/02/2018", "dd_mm_yyyy_of_year"),
        ("date", "31/02/2019", "real_calendar_date"),
        ("date", "00/13/2019", "real_calendar_date"),
        ("collision_year", "2018", "year_of_shard"),
    ],
)
def test_each_column_contract_is_enforced(
    codebook: Codebook, config: ContractsConfig, column: str, value: str, check: str
) -> None:
    frame = _valid_tables()["collision"]
    frame.loc[0, column] = value
    failures = _check("collision", frame, codebook, config)
    assert any(f.column == column and f.check == check for f in failures), failures
    assert all(f.year == YEAR and f.table == "collision" for f in failures)


@pytest.mark.parametrize("value", ["31/02/2019", "00/13/2019"])
def test_an_impossible_date_also_fails_the_day_of_week_check(
    codebook: Codebook, config: ContractsConfig, value: str
) -> None:
    """An unparseable date must not pass the day-of-week check as missing (pandera skips NA)."""
    frame = _valid_tables()["collision"]
    frame.loc[0, "date"] = value
    checks = {f.check for f in _check("collision", frame, codebook, config)}
    assert "day_of_week_matches_date" in checks


def test_frame_level_contracts(codebook: Codebook, config: ContractsConfig) -> None:
    frame = _valid_tables()["collision"]
    frame.loc[0, "day_of_week"] = "1" if frame.loc[0, "day_of_week"] != "1" else "2"
    frame.loc[1, "collision_ref_no"] = "999999999"
    checks = {f.check for f in _check("collision", frame, codebook, config)}
    assert {"day_of_week_matches_date", "index_is_year_plus_reference"} <= checks


def test_duplicate_keys_are_rejected(codebook: Codebook, config: ContractsConfig) -> None:
    vehicles = _valid_tables()["vehicle"]
    vehicles.loc[1, "vehicle_reference"] = "1"
    failures = _check("vehicle", vehicles, codebook, config)
    assert any("unique" in f.check or "duplicate" in f.check.lower() for f in failures), failures


def test_header_must_match_exactly(codebook: Codebook, config: ContractsConfig) -> None:
    frame = _valid_tables()["collision"]
    extra = frame.assign(new_column="x")
    assert _check("collision", extra, codebook, config)
    reordered = frame[list(reversed(frame.columns))]
    assert _check("collision", reordered, codebook, config)


def test_accepted_unlisted_codes_pass_and_only_those(
    codebook: Codebook, config: ContractsConfig
) -> None:
    frame = _valid_tables()["collision"]
    frame.loc[0, "collision_severity"] = "8"
    accepting = config.model_copy(
        update={"accepted_unlisted_codes": {"collision": {"collision_severity": {"8": "reviewed"}}}}
    )
    assert _check("collision", frame, codebook, accepting) == []
    frame.loc[1, "collision_severity"] = "9"
    assert _check("collision", frame, codebook, accepting)


def test_referential_integrity(codebook: Codebook, config: ContractsConfig) -> None:
    tables = _valid_tables()
    orphan_collision = fx.collision_row(YEAR, 77)
    vehicles = pd.concat(
        [tables["vehicle"], fx.frame("vehicle", [fx.vehicle_row(orphan_collision, 1)])],
        ignore_index=True,
    )
    casualties = tables["casualty"].copy()
    casualties.loc[0, "vehicle_reference"] = "9"
    failures = contracts.referential_failures(tables["collision"], vehicles, casualties, year=YEAR)
    assert {(f.table, f.check) for f in failures} == {
        ("vehicle", "joins_to_collision"),
        ("casualty", "joins_to_vehicle"),
    }


def test_report_lists_every_failure() -> None:
    report = contracts.ContractReport()
    assert report.ok
    report.raise_if_failed()
    report.add(Failure("collision", YEAR, "time", "hh_mm", 3, ("25:00",)))
    with pytest.raises(contracts.ContractError, match="time: hh_mm"):
        report.raise_if_failed()
    assert contracts.failure_records(report.failures)[0]["count"] == 3


def test_read_shard_keeps_text_exactly(tmp_path: Path) -> None:
    path = tmp_path / "s.csv"
    path.write_text("a,b\n007,\n", encoding="utf-8")
    frame = contracts.read_shard(path)
    assert frame.loc[0, "a"] == "007"
    assert frame.loc[0, "b"] == ""


def test_integer_range_needs_one_form() -> None:
    with pytest.raises(ValueError, match="either"):
        contracts.IntegerRange(min=1)
    with pytest.raises(ValueError, match="either"):
        contracts.IntegerRange(min=1, max=2, values=(1,))


@pytest.mark.parametrize(
    ("value", "ok"),
    [
        ("E06000065", True),
        ("E09000007", True),
        ("E10000023", True),
        ("S12000033", True),
        ("W06000001", True),
        ("-1", True),
        ("0", False),
        ("E0600006", False),
        ("E01000959", False),  # an LSOA, not an authority
        ("N09000003", False),  # Northern Ireland is outside STATS19
        ("EHEATHROW", False),
    ],
)
def test_highway_authority_codes_are_checked_by_pattern(
    codebook: Codebook, config: ContractsConfig, value: str, ok: bool
) -> None:
    """The guide gives no code list for local_authority_highway_current; the pattern is narrow."""
    frame = _valid_tables()["collision"]
    frame.loc[0, "local_authority_highway_current"] = value
    failures = _check("collision", frame, codebook, config)
    assert (not any(f.column == "local_authority_highway_current" for f in failures)) == ok


def test_repository_config_lists_each_unlisted_ons_code_with_a_reason(
    config: ContractsConfig,
) -> None:
    accepted = config.accepted_unlisted_codes["collision"]
    assert set(accepted["local_authority_ons_district"]) == {"E07000246", "E08000038", "E08000039"}
    assert set(accepted["local_authority_highway"]) == {
        "E06000063",
        "E06000064",
        "E06000065",
        "E06000066",
        "E08000038",
        "E08000039",
    }
    assert all(reason.strip() for codes in accepted.values() for reason in codes.values())
    assert set(config.code_patterns["collision"]) == {"local_authority_highway_current"}


def test_accepted_exceptions_are_counted(codebook: Codebook, config: ContractsConfig) -> None:
    frame = _valid_tables()["collision"]
    frame.loc[0, "collision_severity"] = "8"
    accepting = config.model_copy(
        update={"accepted_unlisted_codes": {"collision": {"collision_severity": {"8": "reviewed"}}}}
    )
    counts = contracts.accepted_exceptions(frame, "collision", codebook=codebook, config=accepting)
    assert counts["collision.collision_severity"] == {"8": 1}
    # The fixture guide lists no highway codes, so every value passes by pattern only.
    assert counts["collision.local_authority_highway_current"] == {"rows": 2, "distinct": 1}


# --- a reviewed value outside its range (ADR-0031) ----------------------------------------------


def _one_vehicle(year: int, **values: str) -> pd.DataFrame:
    row = fx.vehicle_row(fx.collision_row(year, 1), 1)
    return fx.frame("vehicle", [{**row, **values}])


def test_the_repository_accepts_one_out_of_range_value_in_one_year(config: ContractsConfig) -> None:
    accepted = config.accepted_out_of_range_values
    assert {
        (table, column, value, rule.years)
        for table, columns in accepted.items()
        for column, values in columns.items()
        for value, rule in values.items()
    } == {("vehicle", "age_of_vehicle", "2023", (2024,))}
    assert accepted["vehicle"]["age_of_vehicle"]["2023"].reason.strip()
    # The range itself is the one in force before the exception.
    age = config.integer_ranges["vehicle"]["age_of_vehicle"]
    assert (age.min, age.max, age.nullable) == (-1, 150, False)


@pytest.mark.parametrize(
    ("year", "column", "value", "ok"),
    [
        (2024, "age_of_vehicle", "2023", True),
        (2024, "age_of_vehicle", "2023.0", False),
        (2024, "age_of_vehicle", " 2023", False),
        (2024, "age_of_vehicle", "2022", False),
        (2024, "age_of_vehicle", "2024", False),
        (2024, "age_of_vehicle", "151", False),
        (2024, "age_of_vehicle", "-2", False),
        (2024, "age_of_vehicle", "", False),
        (2024, "age_of_driver", "2023", False),
        (2019, "age_of_vehicle", "2023", False),
        (2022, "age_of_vehicle", "2023", False),
        (2023, "age_of_vehicle", "2023", False),
        (2025, "age_of_vehicle", "2023", False),
    ],
)
def test_the_exception_covers_nothing_else(
    codebook: Codebook, config: ContractsConfig, year: int, column: str, value: str, ok: bool
) -> None:
    failures = _check("vehicle", _one_vehicle(year, **{column: value}), codebook, config, year=year)
    expected = set() if ok else {(column, "integer_in_range")}
    assert {(f.column, f.check) for f in failures} == expected


def test_an_accepted_value_is_counted_in_its_year_only(
    codebook: Codebook, config: ContractsConfig
) -> None:
    def counted(year: int) -> dict[str, dict[str, int]]:
        frame = _one_vehicle(year, age_of_vehicle="2023")
        return contracts.accepted_exceptions(frame, "vehicle", codebook=codebook, config=config)

    assert counted(2024) == {"vehicle.age_of_vehicle": {"2023": 1}}
    assert counted(2023) == {}


def test_an_exception_needs_a_range_a_year_and_a_reason() -> None:
    value = {"years": [2024], "reason": "reviewed"}
    ranges = {"vehicle": {"age_of_vehicle": {"min": -1, "max": 150}}}
    good = {"vehicle": {"age_of_vehicle": {"2023": value}}}
    contracts.ContractsConfig.model_validate(
        {"integer_ranges": ranges, "accepted_out_of_range_values": good}
    )
    with pytest.raises(ValueError, match="no integer range"):
        contracts.ContractsConfig.model_validate({"accepted_out_of_range_values": good})
    for incomplete in ({**value, "years": []}, {**value, "reason": ""}):
        with pytest.raises(ValueError, match="at least 1"):
            contracts.AcceptedValue.model_validate(incomplete)


# --- cross-table invariants ----------------------------------------------------------------------


def _cross(tables: dict[str, pd.DataFrame], config: ContractsConfig) -> set[tuple[str, str]]:
    failures = contracts.cross_table_failures(
        tables["collision"], tables["vehicle"], tables["casualty"], config=config, year=YEAR
    )
    return {(f.column, f.check) for f in failures}


def test_cross_table_invariants_hold_on_valid_tables(config: ContractsConfig) -> None:
    assert _cross(_valid_tables(), config) == set()


def test_declared_counts_must_equal_the_joined_rows(config: ContractsConfig) -> None:
    tables = _valid_tables()
    tables["collision"].loc[0, "number_of_vehicles"] = "3"
    tables["collision"].loc[1, "number_of_casualties"] = "2"
    assert _cross(tables, config) == {
        ("number_of_vehicles", "equals_vehicle_rows"),
        ("number_of_casualties", "equals_casualty_rows"),
    }


def test_collision_severity_is_the_worst_casualty_severity(config: ContractsConfig) -> None:
    tables = _valid_tables()
    tables["casualty"].loc[1, "casualty_severity"] = "2"  # the collision is fatal
    assert _cross(tables, config) == {("collision_severity", "is_worst_casualty_severity")}


def test_a_ppt_rider_casualty_must_belong_to_a_ppt_vehicle(config: ContractsConfig) -> None:
    tables = _valid_tables()
    tables["casualty"].loc[0, "casualty_type"] = "33"
    assert _cross(tables, config) == {("casualty_type", "linked_vehicle_type")}
    tables["vehicle"].loc[0, "vehicle_type"] = "33"
    assert _cross(tables, config) == set()
