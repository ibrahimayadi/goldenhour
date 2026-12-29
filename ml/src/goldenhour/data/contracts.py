"""Pandera data contracts for the raw STATS19 tables (issue #5, spec §2 "Data contracts").

Raw shards are read as text, exactly as DfT published them, and checked before anything is derived:

* the header is exactly the verified one (``ml/configs/raw_columns.yaml``), in order;
* every categorical field holds only codes listed in the data guide (plus reviewed exceptions);
* value fields parse and fall in their valid range (``ml/configs/contracts.yaml``);
* keys are unique, dates are real calendar dates of the shard's year, the day of week matches the
  date, and ``collision_index`` is year + reference number;
* every vehicle and casualty joins to a collision, and every casualty to a vehicle;
* cross-table invariants hold: the declared vehicle and casualty counts equal the joined rows, the
  collision's severity is its worst casualty's, and reviewed code links hold (for example a PPT
  rider casualty belongs to a PPT vehicle).

Failures are collected in full (pandera lazy validation) and summarised per column and check, so
a report shows *every* problem instead of stopping at the first one.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.pandas as pa
import yaml
from pandera.errors import SchemaErrors
from pydantic import BaseModel, ConfigDict, Field, model_validator

from goldenhour.data.codebook import Codebook
from goldenhour.params import DEFAULT_PARAMS_PATH

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_RAW_COLUMNS_PATH = REPO_ROOT / "ml" / "configs" / "raw_columns.yaml"
DEFAULT_CONTRACTS_PATH = REPO_ROOT / "ml" / "configs" / "contracts.yaml"
TABLES = ("collision", "vehicle", "casualty")
KEYS: Mapping[str, tuple[str, ...]] = {
    "collision": ("collision_index",),
    "vehicle": ("collision_index", "vehicle_reference"),
    "casualty": ("collision_index", "casualty_reference"),
}
MAX_EXAMPLES = 5
"""Failure values listed per check in a report (the counts are always complete)."""
DAY_OF_WEEK_SUNDAY_FIRST = {6: 1, 0: 2, 1: 3, 2: 4, 3: 5, 4: 6, 5: 7}
"""pandas weekday (Monday=0) -> STATS19 day_of_week code (Sunday=1), as the data guide lists it."""


class ContractError(RuntimeError):
    """The data broke at least one contract; the report lists every failure."""


class IntegerRange(BaseModel):
    """Valid integers for a value field: a range or an explicit set."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min: int | None = None
    max: int | None = None
    values: tuple[int, ...] | None = None
    nullable: bool = False

    @model_validator(mode="after")
    def _one_kind(self) -> IntegerRange:
        if (self.values is None) == (self.min is None or self.max is None):
            raise ValueError("give either min and max, or values")
        return self


class FloatRange(BaseModel):
    """Valid closed interval for a decimal value field."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min: float
    max: float
    nullable: bool = False


class AcceptedValue(BaseModel):
    """A reviewed exception to an integer range (ADR-0031)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    years: tuple[int, ...] = Field(min_length=1)
    """The only years in which the value passes."""
    reason: str = Field(min_length=1)


class ContractsConfig(BaseModel):
    """``ml/configs/contracts.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    integer_ranges: dict[str, dict[str, IntegerRange]] = Field(default_factory=dict)
    float_ranges: dict[str, dict[str, FloatRange]] = Field(default_factory=dict)
    accepted_unlisted_codes: dict[str, dict[str, dict[str, str]]] = Field(default_factory=dict)
    """table -> column -> code -> reason it is accepted although the guide omits it."""
    accepted_out_of_range_values: dict[str, dict[str, dict[str, AcceptedValue]]] = Field(
        default_factory=dict
    )
    """table -> column -> exact text -> the years in which it passes although it is out of range."""
    code_patterns: dict[str, dict[str, str]] = Field(default_factory=dict)
    """table -> column -> regex, for coded columns the guide gives no code list for: a value
    passes if the guide lists it or it matches the pattern."""
    casualty_type_requires_vehicle_type: dict[str, str] = Field(default_factory=dict)
    """casualty_type code -> the vehicle_type its casualty's vehicle must have."""

    @model_validator(mode="after")
    def _exceptions_have_a_range(self) -> ContractsConfig:
        for table, columns in self.accepted_out_of_range_values.items():
            if unknown := sorted(set(columns) - set(self.integer_ranges.get(table, {}))):
                raise ValueError(f"{table}: {unknown} have no integer range to be an exception to")
        return self


@dataclass(frozen=True)
class Failure:
    """All failures of one check on one column."""

    table: str
    year: int
    column: str
    check: str
    count: int
    examples: tuple[str, ...]


@dataclass
class ContractReport:
    """Every contract failure found, plus counts for the data-quality report."""

    failures: list[Failure] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when no contract failed."""
        return not self.failures

    def add(self, failure: Failure) -> None:
        """Record a failure."""
        self.failures.append(failure)

    def raise_if_failed(self) -> None:
        """Raise :class:`ContractError` listing every failure, if any."""
        if self.failures:
            lines = [
                f"{f.table} {f.year} {f.column}: {f.check} "
                f"({f.count} rows, e.g. {list(f.examples)})"
                for f in self.failures
            ]
            raise ContractError("data contracts failed:\n" + "\n".join(lines))


def load_raw_columns(path: Path = DEFAULT_RAW_COLUMNS_PATH) -> dict[str, list[str]]:
    """Load the verified raw headers."""
    with path.open(encoding="utf-8") as handle:
        columns: dict[str, list[str]] = yaml.safe_load(handle)
    return columns


def load_contracts(path: Path = DEFAULT_CONTRACTS_PATH) -> ContractsConfig:
    """Load ``contracts.yaml``."""
    with path.open(encoding="utf-8") as handle:
        return ContractsConfig.model_validate(yaml.safe_load(handle))


def read_shard(path: Path) -> pd.DataFrame:
    """Read a raw shard as text, without converting or dropping anything."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)


def _integers_in(rule: IntegerRange, accepted: frozenset[str]) -> pa.Check:
    def check(series: pd.Series) -> pd.Series:
        empty = series == ""
        number = pd.to_numeric(series, errors="coerce")
        whole = number.notna() & (number == number.round())
        if rule.values is not None:
            valid = whole & number.isin(rule.values)
        elif rule.min is not None and rule.max is not None:
            valid = whole & number.between(rule.min, rule.max)
        else:  # pragma: no cover - IntegerRange's validator requires one of the two forms
            raise ValueError("integer range without bounds")
        return valid | (empty & rule.nullable) | series.isin(accepted)

    return pa.Check(check, name="integer_in_range")


def _floats_in(rule: FloatRange) -> pa.Check:
    def check(series: pd.Series) -> pd.Series:
        number = pd.to_numeric(series, errors="coerce")
        valid = number.between(rule.min, rule.max)
        return valid | ((series == "") & rule.nullable)

    return pa.Check(check, name="float_in_range")


def _matches(pattern: str, name: str) -> pa.Check:
    regex = re.compile(pattern)
    return pa.Check(
        lambda series: series.map(lambda v: bool(regex.match(v))).astype(bool), name=name
    )


def _code_or_format(listed: frozenset[str], pattern: str) -> pa.Check:
    regex = re.compile(pattern)

    def check(series: pd.Series) -> pd.Series:
        return series.isin(listed) | series.map(lambda v: bool(regex.match(v))).astype(bool)

    return pa.Check(check, name="code_in_guide_or_code_format")


def _codes_in(allowed: frozenset[str]) -> pa.Check:
    return pa.Check(lambda series: series.isin(allowed), name="code_in_data_guide")


def raw_schema(
    table: str,
    year: int,
    *,
    columns: Sequence[str],
    codebook: Codebook,
    config: ContractsConfig,
) -> pa.DataFrameSchema:
    """Build the contract for one raw table of one year.

    Args:
        table: ``collision``, ``vehicle`` or ``casualty``.
        year: Calendar year of the shard.
        columns: The verified header of the table.
        codebook: Codes from the data guide.
        config: Value ranges and reviewed exceptions.

    Returns:
        A strict, ordered pandera schema over text columns.
    """
    integer_rules = config.integer_ranges.get(table, {})
    float_rules = config.float_ranges.get(table, {})
    accepted = config.accepted_unlisted_codes.get(table, {})
    out_of_range = config.accepted_out_of_range_values.get(table, {})
    patterns = config.code_patterns.get(table, {})
    schema_columns: dict[str, pa.Column] = {}
    for name in columns:
        checks: list[pa.Check] = []
        spec = codebook.field(table, name)
        if name in patterns:
            checks.append(_code_or_format(frozenset(spec.codes), patterns[name]))
        elif spec.kind == "categorical":
            checks.append(_codes_in(frozenset(spec.codes) | frozenset(accepted.get(name, {}))))
        if name in integer_rules:
            exceptions = out_of_range.get(name, {}).items()
            this_year = frozenset(value for value, rule in exceptions if year in rule.years)
            checks.append(_integers_in(integer_rules[name], this_year))
        if name in float_rules:
            checks.append(_floats_in(float_rules[name]))
        if name == "collision_year":
            checks.append(_matches(rf"^{year}$", "year_of_shard"))
        if name == "time":
            checks.append(_matches(r"^([01]\d|2[0-3]):[0-5]\d$", "hh_mm"))
        if name == "date":
            checks.append(_matches(rf"^\d{{2}}/\d{{2}}/{year}$", "dd_mm_yyyy_of_year"))
            checks.append(pa.Check(_is_calendar_date, name="real_calendar_date"))
        schema_columns[name] = pa.Column(str, checks=checks, nullable=False)
    frame_checks = [
        pa.Check(
            lambda frame: (
                frame["collision_index"] == frame["collision_year"] + frame["collision_ref_no"]
            ),
            name="index_is_year_plus_reference",
        )
    ]
    if table == "collision":
        frame_checks.append(pa.Check(_day_of_week_matches_date, name="day_of_week_matches_date"))
    return pa.DataFrameSchema(
        schema_columns,
        checks=frame_checks,
        strict=True,
        ordered=True,
        unique=list(KEYS[table]),
        name=f"{table}_{year}",
    )


def _parse_dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, format="%d/%m/%Y", errors="coerce")


def _is_calendar_date(series: pd.Series) -> pd.Series:
    return _parse_dates(series).notna()


def _day_of_week_matches_date(frame: pd.DataFrame) -> pd.Series:
    dates = _parse_dates(frame["date"])
    expected = dates.dt.day_of_week.map(DAY_OF_WEEK_SUNDAY_FIRST).astype("Int64").astype("string")
    # An unparseable date gives <NA>, which pandera would count as a pass: fail it instead.
    matches: pd.Series = (expected == frame["day_of_week"]).fillna(False)
    return matches.astype(bool)


def validate(
    frame: pd.DataFrame, schema: pa.DataFrameSchema, *, table: str, year: int
) -> list[Failure]:
    """Validate lazily and summarise every failure per column and check.

    Args:
        frame: Raw table read with :func:`read_shard`.
        schema: Its contract.
        table: Table name, for the report.
        year: Year, for the report.

    Returns:
        Failures (empty when the frame satisfies the contract).
    """
    try:
        schema.validate(frame, lazy=True)
    except SchemaErrors as errors:
        return _summarise(errors.failure_cases, table=table, year=year)
    return []


def _summarise(cases: pd.DataFrame, *, table: str, year: int) -> list[Failure]:
    failures = []
    cases = cases.copy()
    # A failed frame-level check is listed once per column of each failing row; report it once,
    # with the failing row positions as examples.
    frame_level = cases["schema_context"] == "DataFrameSchema"
    cases.loc[frame_level, "column"] = "<frame>"
    cases.loc[frame_level, "failure_case"] = cases.loc[frame_level, "index"].astype("string")
    cases = cases.drop_duplicates(["column", "check", "index", "failure_case"])
    columns = cases["column"].astype("string").fillna("<frame>")
    for (column, check), group in cases.groupby([columns, cases["check"].astype("string")]):
        values = group["failure_case"].astype("string").fillna("<missing>")
        examples = tuple(dict.fromkeys(values.tolist()))[:MAX_EXAMPLES]
        failures.append(
            Failure(
                table=table,
                year=year,
                column=str(column),
                check=str(check),
                count=len(group),
                examples=tuple(str(example) for example in examples),
            )
        )
    return failures


def referential_failures(
    collisions: pd.DataFrame, vehicles: pd.DataFrame, casualties: pd.DataFrame, *, year: int
) -> list[Failure]:
    """Check that every vehicle and casualty joins to a collision, and every casualty to a vehicle.

    Args:
        collisions: Collision table of one year.
        vehicles: Vehicle table of the same year.
        casualties: Casualty table of the same year.
        year: Year, for the report.

    Returns:
        Failures (empty when every row joins).
    """
    failures = []
    known = set(collisions["collision_index"])
    for table, frame in (("vehicle", vehicles), ("casualty", casualties)):
        orphans = frame.loc[~frame["collision_index"].isin(known), "collision_index"]
        if len(orphans):
            failures.append(_failure(table, year, "collision_index", "joins_to_collision", orphans))
    vehicle_keys = set(zip(vehicles["collision_index"], vehicles["vehicle_reference"], strict=True))
    casualty_keys = pd.Series(
        list(zip(casualties["collision_index"], casualties["vehicle_reference"], strict=True)),
        index=casualties.index,
        dtype=object,
    )
    orphans = casualty_keys[~casualty_keys.isin(vehicle_keys)].map(lambda key: f"{key[0]}/{key[1]}")
    if len(orphans):
        failures.append(
            _failure("casualty", year, "vehicle_reference", "joins_to_vehicle", orphans)
        )
    return failures


def cross_table_failures(
    collisions: pd.DataFrame,
    vehicles: pd.DataFrame,
    casualties: pd.DataFrame,
    *,
    config: ContractsConfig,
    year: int,
) -> list[Failure]:
    """Check the invariants that tie the three tables together.

    Run after :func:`referential_failures` passes. Each holds exactly in DfT's data:

    * ``number_of_vehicles`` and ``number_of_casualties`` equal the joined row counts;
    * ``collision_severity`` is the worst ``casualty_severity`` of the collision (this guards the
      label directly);
    * a casualty whose type is listed in ``casualty_type_requires_vehicle_type`` belongs to a
      vehicle of the listed type.

    Returns:
        Failures (empty when every invariant holds), with the collision indexes as examples.
    """
    failures = []
    collision_index = collisions["collision_index"]
    for column, table, rows in (
        ("number_of_vehicles", "vehicle", vehicles),
        ("number_of_casualties", "casualty", casualties),
    ):
        joined = collision_index.map(rows["collision_index"].value_counts()).fillna(0)
        wrong = collision_index[collisions[column].astype("int64") != joined.astype("int64")]
        if len(wrong):
            failures.append(_failure("collision", year, column, f"equals_{table}_rows", wrong))
    worst = (
        casualties["casualty_severity"].astype("int64").groupby(casualties["collision_index"]).min()
    )
    expected = collision_index.map(worst).astype("Int64").astype("string")
    wrong = collision_index[~(expected == collisions["collision_severity"]).fillna(False)]
    if len(wrong):
        failures.append(
            _failure("collision", year, "collision_severity", "is_worst_casualty_severity", wrong)
        )
    if config.casualty_type_requires_vehicle_type:
        vehicle_type = vehicles.set_index(["collision_index", "vehicle_reference"])["vehicle_type"]
        keys = pd.MultiIndex.from_frame(casualties[["collision_index", "vehicle_reference"]])
        linked = pd.Series(vehicle_type.reindex(keys).to_numpy(), index=casualties.index)
        required = casualties["casualty_type"].map(config.casualty_type_requires_vehicle_type)
        wrong_rows = required.notna() & (linked != required).fillna(True)
        if wrong_rows.any():
            failures.append(
                _failure(
                    "casualty",
                    year,
                    "casualty_type",
                    "linked_vehicle_type",
                    casualties.loc[wrong_rows, "collision_index"],
                )
            )
    return failures


def accepted_exceptions(
    frame: pd.DataFrame, table: str, *, codebook: Codebook, config: ContractsConfig
) -> dict[str, dict[str, int]]:
    """Count the rows that pass only through a reviewed exception (issue #4: surfaced, not hidden).

    Returns:
        ``{"table.column": {code: rows}}`` for each accepted unlisted code,
        ``{"table.column": {value: rows}}`` for each accepted out-of-range value, only in a table
        of one of its years, and
        ``{"table.column": {"rows": n, "distinct": k}}`` for values passing by pattern only.
    """
    counts: dict[str, dict[str, int]] = {}
    for column, codes in config.accepted_unlisted_codes.get(table, {}).items():
        found = frame[column].value_counts()
        counts[f"{table}.{column}"] = {code: int(found.get(code, 0)) for code in sorted(codes)}
    years = frozenset(frame["collision_year"].unique())
    for column, values in config.accepted_out_of_range_values.get(table, {}).items():
        for value, rule in values.items():
            if not years.isdisjoint(map(str, rule.years)):
                rows = int((frame[column] == value).sum())
                counts.setdefault(f"{table}.{column}", {})[value] = rows
    for column in config.code_patterns.get(table, {}):
        by_pattern = frame.loc[
            ~frame[column].isin(frozenset(codebook.field(table, column).codes)), column
        ]
        counts[f"{table}.{column}"] = {"rows": len(by_pattern), "distinct": by_pattern.nunique()}
    return counts


def _failure(table: str, year: int, column: str, check: str, values: pd.Series) -> Failure:
    examples = tuple(dict.fromkeys(str(v) for v in values.tolist()))[:MAX_EXAMPLES]
    return Failure(table, year, column, check, len(values), examples)


def failure_records(failures: Sequence[Failure]) -> list[dict[str, Any]]:
    """Failures as JSON-ready dictionaries."""
    return [
        {
            "table": f.table,
            "year": f.year,
            "column": f.column,
            "check": f.check,
            "count": f.count,
            "examples": list(f.examples),
        }
        for f in failures
    ]
