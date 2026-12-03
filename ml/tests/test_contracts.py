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
    table: str, frame: pd.DataFrame, codebook: Codebook, config: ContractsConfig
) -> list[Failure]:
    schema = contracts.raw_schema(
        table, YEAR, columns=fx.COLUMNS[table], codebook=codebook, config=config
    )
    return contracts.validate(frame, schema, table=table, year=YEAR)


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
        ("date", "01/02/2018", "dd_mm_yyyy_of_year"),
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
        ("W06000001", True),
        ("-1", True),
        ("0", False),
        ("E0600006", False),
        ("EHEATHROW", False),
    ],
)
def test_ons_code_columns_are_checked_by_format(
    codebook: Codebook, config: ContractsConfig, value: str, ok: bool
) -> None:
    """New authorities (2023 reorganisations) are missing from the guide's snapshot of ONS codes."""
    frame = _valid_tables()["collision"]
    frame.loc[0, "local_authority_highway"] = value
    failures = _check("collision", frame, codebook, config)
    assert (not any(f.column == "local_authority_highway" for f in failures)) == ok
