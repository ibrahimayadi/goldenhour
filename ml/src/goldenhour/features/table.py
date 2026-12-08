"""Build the model feature table from the processed collisions (issue #49, ADR-0011).

Each feature the builder makes has one :class:`Spec`: the processed-table columns it reads, its
kind, and how it is derived. The builder reads only those columns plus the keys and labels, keeps
only the modelling population (ADR-0008), and refuses any code the data guide labels as
self-reported in a column it reads (defence in depth: the build already removes them).

Every column a spec reads must come from the feature's allowlisted raw sources. A test checks this
mapping, which closes the gap left by the gate, since the gate checks only names (ADR-0007). A
model never receives this table: :func:`select` builds the model input through the gate.

Features recoded by the 2024 STATS19 specification are read from DfT's 2024-format column, which
DfT has filled for every earlier row that has a code in the historic columns. The builder checks
this on every run and fails if a row has a historic code but no 2024-format code (ADR-0011).

Two features need facts about police forces, which the stage reads once into :class:`Forces`
(issue #53, ADR-0010). ``police_force`` maps the eight former Scottish forces (codes 91-98, used in
2019) to Police Scotland. ``reporting_regime`` says whether the force recorded the collision under
injury-based severity reporting, from DfT's published adoption date for the force, used as
published (the owner's decision J); the record-level flag is never read.

Run with ``python -m goldenhour.features.table``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from goldenhour.data import reporting_systems
from goldenhour.data.build import DEFAULT_OUTPUT_PATH as DEFAULT_PROCESSED_PATH
from goldenhour.data.build import InvolvementConfig, self_report_codes
from goldenhour.data.codebook import Codebook, read_codebook
from goldenhour.data.contracts import load_raw_columns
from goldenhour.data.download import DATA_GUIDE_FILENAME, DEFAULT_RAW_DIR
from goldenhour.features.allowlist import Allowlist, Group, enforce
from goldenhour.params import DEFAULT_PARAMS_PATH, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_FEATURES_PATH = REPO_ROOT / "data" / "features" / "collisions.parquet"
DEFAULT_REPORT_PATH = REPO_ROOT / "reports" / "data_quality" / "features.json"

Kind = Literal["categorical", "numeric", "binary"]

MISSING_CODE = "-1"
"""STATS19's code for "data missing or out of range"; kept as its own category."""
NUMERIC_MISSING = frozenset({"", MISSING_CODE})
"""Raw values read as missing in a numeric feature; any other non-number is an error."""
KEYS = ("collision_index", "collision_year")
LABELS = ("ksi", "fatal", "ksi_adjusted")
POPULATION = "in_population"
TIME = re.compile(r"(?P<hour>[01][0-9]|2[0-3]):[0-5][0-9]")
DATE = re.compile(r"[0-3][0-9]/(?P<month>0[1-9]|1[0-2])/[0-9]{4}")


class FeatureBuildError(ValueError):
    """The processed table cannot be turned into features as specified."""


@dataclass(frozen=True)
class Spec:
    """How one feature is made."""

    kind: Kind
    reads: tuple[str, ...]
    """Processed-table columns the feature is derived from: ``derive`` receives only these."""
    derive: Callable[[pd.DataFrame], pd.Series]

    def __post_init__(self) -> None:
        """Refuse a feature that declares no input, since its reads could not be checked."""
        if not self.reads:
            raise ValueError("a feature must read at least one processed column")


def _code(column: str) -> Spec:
    """A categorical feature that is the column's STATS19 code, unchanged."""
    return Spec("categorical", (column,), lambda frame: frame[column].astype("string"))


def _number(column: str) -> Spec:
    def derive(frame: pd.DataFrame) -> pd.Series:
        raw = frame[column]
        values = pd.to_numeric(raw.where(~raw.isin(NUMERIC_MISSING)), errors="coerce")
        bad = values.isna() & ~raw.isin(NUMERIC_MISSING)
        if bad.any():
            raise FeatureBuildError(f"{column}: {int(bad.sum())} values are not numbers")
        return values.astype("float64")

    return Spec("numeric", (column,), derive)


def _flag(column: str) -> Spec:
    def derive(frame: pd.DataFrame) -> pd.Series:
        if frame[column].dtype != bool:
            raise FeatureBuildError(f"{column} must be boolean, got {frame[column].dtype}")
        return frame[column]

    return Spec("binary", (column,), derive)


def _matching(frame: pd.DataFrame, column: str, pattern: re.Pattern[str]) -> pd.Series:
    """The column as text, after checking that every value matches ``pattern`` in full."""
    values = frame[column].astype("string")
    bad = ~values.str.fullmatch(pattern.pattern).fillna(False).astype(bool)
    if bad.any():
        raise FeatureBuildError(f"{column}: {int(bad.sum())} values are not in the expected format")
    return values


def _part(column: str, pattern: re.Pattern[str], group: str) -> Callable[[pd.DataFrame], pd.Series]:
    """A categorical feature: one named group of a value that must match ``pattern`` in full."""

    def derive(frame: pd.DataFrame) -> pd.Series:
        values = _matching(frame, column, pattern)
        parts = values.str.extract(pattern, expand=True)[group].astype(int)
        return parts.astype(str).astype("string")

    return derive


def _harmonised(column: str, *historic: str) -> Spec:
    """A feature recoded in 2024: DfT's 2024-format column, checked against the historic ones."""

    def derive(frame: pd.DataFrame) -> pd.Series:
        has_historic = (frame[list(historic)] != MISSING_CODE).any(axis=1)
        gap = (frame[column] == MISSING_CODE) & has_historic
        if gap.any():
            raise FeatureBuildError(
                f"{column}: {int(gap.sum())} rows have a historic code but no 2024-format code"
            )
        return frame[column].astype("string")

    return Spec("categorical", (column, *historic), derive)


@dataclass(frozen=True)
class Forces:
    """What the features need to know about each ``police_force`` code (ADR-0010).

    Both are facts about forces, fixed before any call is taken: the force a code belongs to now,
    and when that force adopted injury-based severity reporting.
    """

    codes: Mapping[str, str]
    """``police_force`` code -> the code of the force it belongs to now (91-98 -> 99)."""
    adoption: Mapping[str, tuple[str, date | None]]
    """``police_force`` code -> (force, first day of its adoption month or None): DfT's Table 2."""


def load_forces(codebook: Codebook, config_path: Path, table_path: Path) -> Forces:
    """Read the force lookups from the data guide and DfT's pinned adoption table.

    Args:
        codebook: The data guide, for the ``police_force`` codes and labels.
        config_path: ``reporting_systems.yaml``: the pin, aliases, merged forces and the forces
            without an injury-based system.
        table_path: The adoption table saved by the ``reporting_systems`` stage.

    Returns:
        Each code's harmonised code and its force's adoption month.

    Raises:
        ReportingSystemsError: If the saved table is not the pinned one, or a force is not
            accounted for.
    """
    config = reporting_systems.load_config(config_path)
    table = reporting_systems.read_table(config, table_path)
    return Forces(
        codes=reporting_systems.harmonised_force_codes(codebook, config),
        adoption=reporting_systems.adoption_by_force_code(table, codebook, config),
    )


def _force(codes: Mapping[str, str]) -> Spec:
    """``police_force``, with each former force's code replaced by its successor's."""

    def derive(frame: pd.DataFrame) -> pd.Series:
        values = frame["police_force"].astype("string")
        unknown = sorted(set(values.fillna("<missing>")) - set(codes))
        if unknown:
            raise FeatureBuildError(f"police_force codes not in the data guide: {unknown}")
        return values.map(dict(codes)).astype("string")

    return Spec("categorical", ("police_force",), derive)


def _regime(adoption: Mapping[str, tuple[str, date | None]]) -> Spec:
    """True if the force recorded the collision under injury-based reporting, by DfT's dates.

    True from the first day of the force's adoption month (the whole month counts), and never
    for a force that DfT's Table 2 does not list. The feature checks its own inputs: a date in
    another format or a code without a regime stops the build.
    """

    def derive(frame: pd.DataFrame) -> pd.Series:
        dates = _matching(frame, "date", DATE)
        if frame["police_force"].isna().any():
            raise FeatureBuildError("reporting_regime: police_force is missing")
        try:
            return reporting_systems.injury_based_period(frame.assign(date=dates), adoption)
        except (reporting_systems.ReportingSystemsError, ValueError) as error:
            raise FeatureBuildError(f"reporting_regime: {error}") from error

    return Spec("binary", ("police_force", "date"), derive)


def feature_specs(forces: Forces) -> dict[str, Spec]:
    """Every feature the builder makes: all the allowed ones, in the allowlist's order.

    The borderline features are added for M3's "with borderline" sensitivity run (#72); until
    then such a run fails in :func:`select`.
    """
    return {
        "hour_of_day": Spec("categorical", ("time",), _part("time", TIME, "hour")),
        "day_of_week": _code("day_of_week"),
        "month": Spec("categorical", ("date",), _part("date", DATE, "month")),
        "latitude": _number("latitude"),
        "longitude": _number("longitude"),
        "police_force": _force(forces.codes),
        "local_authority": _code("local_authority_highway_current"),
        "urban_or_rural_area": _code("urban_or_rural_area"),
        "first_road_class": _code("first_road_class"),
        "road_type": _code("road_type"),
        "speed_limit": _number("speed_limit"),
        "junction_detail": _harmonised("junction_detail", "junction_detail_historic"),
        "junction_control": _code("junction_control"),
        "second_road_class": _code("second_road_class"),
        "pedestrian_crossing": _harmonised(
            "pedestrian_crossing",
            "pedestrian_crossing_physical_facilities_historic",
            "pedestrian_crossing_human_control_historic",
        ),
        "trunk_road_flag": _code("trunk_road_flag"),
        "light_conditions": _code("light_conditions"),
        "weather_conditions": _code("weather_conditions"),
        "road_surface_conditions": _code("road_surface_conditions"),
        "number_of_vehicles": _number("number_of_vehicles"),
        "pedestrian_casualty": _flag("pedestrian_casualty"),
        "cyclist_involved": _flag("cyclist_involved"),
        "motorcycle_involved": _flag("motorcycle_involved"),
        "hgv_involved": _flag("hgv_involved"),
        "bus_or_coach_involved": _flag("bus_or_coach_involved"),
        "reporting_regime": _regime(forces.adoption),
    }


def processed_sources(
    column: str, raw_columns: Mapping[str, Sequence[str]], involvement: InvolvementConfig
) -> frozenset[str]:
    """The raw ``table.column`` sources a processed-table column is made from.

    Args:
        column: A processed-table column.
        raw_columns: The verified raw headers.
        involvement: The code groups that make the build's involvement flags.

    Returns:
        ``{"collision.<column>"}`` for a collision column, or the raw column that an
        involvement flag aggregates.

    Raises:
        KeyError: If the column is neither.
    """
    if column in raw_columns["collision"]:
        return frozenset({f"collision.{column}"})
    found = {
        f"{table}.{raw}"
        for table, groups in (("vehicle", involvement.vehicle), ("casualty", involvement.casualty))
        for raw, flags in groups.items()
        if column in flags
    }
    if not found:
        raise KeyError(f"{column} is not a raw collision column or an involvement flag")
    return frozenset(found)


def read_processed(path: Path, specs: Mapping[str, Spec]) -> pd.DataFrame:
    """Read only the columns the specs, keys, labels and population flag need."""
    reads = {column for spec in specs.values() for column in spec.reads}
    return pd.read_parquet(path, columns=sorted({*KEYS, *LABELS, POPULATION, *reads}))


def build_table(
    processed: pd.DataFrame,
    self_reported: Mapping[str, Collection[str]],
    specs: Mapping[str, Spec],
) -> pd.DataFrame:
    """One row per population collision: keys, labels and every feature of ``specs``.

    Args:
        processed: Rows of the processed table (:func:`read_processed`).
        self_reported: Codes the data guide labels as self-reported, per ``table.column``.
        specs: The features to build.

    Returns:
        The feature table, in the processed table's row order.

    Raises:
        FeatureBuildError: If the population flag is not boolean, a column holds a self-reported
            code in a population row, or a feature cannot be derived as specified.
    """
    if processed[POPULATION].dtype != bool:
        raise FeatureBuildError(f"{POPULATION} must be boolean, got {processed[POPULATION].dtype}")
    population = processed.loc[processed[POPULATION]].reset_index(drop=True)
    for spec in specs.values():
        for column in spec.reads:
            codes = self_reported.get(f"collision.{column}", ())
            hits = population[column].isin(list(codes))
            if hits.any():
                raise FeatureBuildError(
                    f"{column}: {int(hits.sum())} population rows hold a self-reported code"
                )
    table = population.loc[:, [*KEYS, *LABELS]].copy()
    for name, spec in specs.items():
        table[name] = spec.derive(population.loc[:, list(spec.reads)])
    return table


def select(
    table: pd.DataFrame,
    allowlist: Allowlist,
    *,
    include_borderline: bool = False,
    drop_groups: Collection[Group] = (),
) -> pd.DataFrame:
    """The model input: exactly the features permitted for this run.

    Only the permitted columns are selected, and ``enforce`` re-checks the selection. The check
    that can catch a mistake downstream is the one at the model call
    (:mod:`goldenhour.models.gate`).

    Args:
        table: The feature table.
        allowlist: The loaded allowlist.
        include_borderline: Whether this run may use borderline features.
        drop_groups: Groups excluded from this run (ablations; ``location`` for RQ4).

    Returns:
        The permitted feature columns, in allowlist order, and nothing else.

    Raises:
        FeatureBuildError: If a permitted feature is not in the table.
    """
    names = allowlist.permitted(include_borderline=include_borderline, drop_groups=drop_groups)
    missing = [name for name in names if name not in table.columns]
    if missing:
        raise FeatureBuildError(f"permitted features missing from the table: {missing}")
    columns = enforce(
        names, allowlist, include_borderline=include_borderline, drop_groups=drop_groups
    )
    return table.loc[:, list(columns)]


def year_report(
    table: pd.DataFrame, reference_years: Collection[int], specs: Mapping[str, Spec]
) -> dict[str, Any]:
    """Per year: rows, missing shares, categorical shifts, and rows where each flag is true.

    The shift is the total variation distance between the year's category shares and those of
    ``reference_years`` pooled (the training years): half the sum of absolute differences, from 0
    (same distribution) to 1 (no category in common).

    Args:
        table: The feature table.
        reference_years: Years pooled as the reference distribution.
        specs: The features to report.

    Returns:
        ``{year: {"rows", "missing_share", "category_shift", "flag_rows"}}``.

    Raises:
        FeatureBuildError: If the table has no row in the reference years.
    """
    reference = table.loc[table["collision_year"].isin(list(reference_years))]
    if reference.empty:
        raise FeatureBuildError(f"no rows in the reference years {sorted(reference_years)}")
    categorical = [name for name, spec in specs.items() if spec.kind == "categorical"]
    binary = [name for name, spec in specs.items() if spec.kind == "binary"]
    expected = {name: reference[name].value_counts(normalize=True) for name in categorical}
    report: dict[str, Any] = {}
    for year, rows in table.groupby("collision_year"):
        missing = {}
        for name, spec in specs.items():
            values = rows[name]
            absent = values == MISSING_CODE if spec.kind == "categorical" else values.isna()
            missing[name] = round(float(absent.mean()), 6)
        shift = {}
        for name in categorical:
            shares = rows[name].value_counts(normalize=True)
            gap = shares.sub(expected[name], fill_value=0.0).abs().sum() / 2
            shift[name] = round(float(gap), 6)
        report[str(year)] = {
            "rows": len(rows),
            "missing_share": missing,
            "category_shift": shift,
            "flag_rows": {name: int(rows[name].sum()) for name in binary},
        }
    return report


def _write_parquet(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    try:
        table.to_parquet(partial, index=False)
        os.replace(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    features = len(table.columns) - len(KEYS) - len(LABELS)
    logger.info("Wrote %d collisions and %d features to %s", len(table), features, path)


def run(
    processed_path: Path,
    guide_path: Path,
    output: Path,
    report: Path,
    reference_years: Collection[int],
    *,
    systems_config: Path = reporting_systems.DEFAULT_CONFIG_PATH,
    systems_table: Path = reporting_systems.DEFAULT_TABLE_PATH,
) -> pd.DataFrame:
    """Build the feature table and its report from the processed table."""
    codebook = read_codebook(guide_path)
    specs = feature_specs(load_forces(codebook, systems_config, systems_table))
    raw_columns = load_raw_columns()
    self_reported = self_report_codes(codebook, {"collision": raw_columns["collision"]})
    table = build_table(read_processed(processed_path, specs), self_reported, specs)
    payload = {
        "features": list(specs),
        "shift_reference_years": sorted(reference_years),
        "years": year_report(table, reference_years, specs),
    }
    _write_parquet(table, output)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return table


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``features`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_PATH)
    parser.add_argument("--guide", type=Path, default=DEFAULT_RAW_DIR / DATA_GUIDE_FILENAME)
    parser.add_argument("--output", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument(
        "--systems-config", type=Path, default=reporting_systems.DEFAULT_CONFIG_PATH
    )
    parser.add_argument("--systems-table", type=Path, default=reporting_systems.DEFAULT_TABLE_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    train_years = load_params().splits.train_years
    run(
        args.processed,
        args.guide,
        args.output,
        args.report,
        train_years,
        systems_config=args.systems_config,
        systems_table=args.systems_table,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
