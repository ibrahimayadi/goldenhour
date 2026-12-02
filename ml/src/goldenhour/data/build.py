"""Validate the raw shards, join them to one row per collision, and write the processed table.

For each unsealed year in the manifest:

1. re-check every raw file against the manifest hashes;
2. validate the three raw tables against their contracts (:mod:`goldenhour.data.contracts`) and
   check referential integrity;
3. aggregate vehicles and casualties to collision level (``any row`` flags and row counts, from
   ``ml/configs/involvement.yaml``) and join them one-to-one, so no collision is duplicated or lost;
4. derive the labels: ``ksi`` (fatal or serious, as recorded), ``fatal``, and ``ksi_adjusted``
   (DfT's probability that the collision would be KSI under injury-based reporting; 1 for fatal
   collisions, which DfT does not adjust);
5. reconcile counts with DfT's published totals (RAS0101).

Outputs ``data/processed/collisions.parquet`` and the data-quality report
``reports/data_quality/contracts.json``. The report is always written, and the stage fails after
writing it if any contract failed. Run with ``python -m goldenhour.data.build``.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.pandas as pa
import yaml
from pydantic import BaseModel, ConfigDict

from goldenhour.data import contracts, reference
from goldenhour.data.codebook import Codebook, read_codebook
from goldenhour.data.contracts import ContractReport, ContractsConfig, Failure
from goldenhour.data.download import (
    DATA_GUIDE_FILENAME,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_RAW_DIR,
    read_manifest,
    verify_raw,
)
from goldenhour.features.allowlist import load_allowlist
from goldenhour.params import DEFAULT_PARAMS_PATH, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_INVOLVEMENT_PATH = REPO_ROOT / "ml" / "configs" / "involvement.yaml"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "processed" / "collisions.parquet"
DEFAULT_REPORT_PATH = REPO_ROOT / "reports" / "data_quality" / "contracts.json"
SEVERITY_FATAL = "1"
SEVERITY_SERIOUS = "2"
INJURY_BASED = "1"
ATTENDANCE_COLUMN = "did_police_officer_attend_scene_of_accident"
SELF_COMPLETION = "3"
"""Attendance code of a self-completion report: not in the modelling population (ADR-0008)."""
SELF_REPORT_LABEL = re.compile(r"self rep", re.IGNORECASE)
"""Guide labels "... (self rep only)" and "... (self reported)" mark codes used by self-reports."""

CodeGroups = Mapping[str, Mapping[str, Sequence[int]]]
"""source column -> aggregate name -> codes."""


class InvolvementConfig(BaseModel):
    """``ml/configs/involvement.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    vehicle: dict[str, dict[str, list[int]]]
    casualty: dict[str, dict[str, list[int]]]


def load_involvement(path: Path = DEFAULT_INVOLVEMENT_PATH) -> InvolvementConfig:
    """Load the involvement code groups."""
    with path.open(encoding="utf-8") as handle:
        return InvolvementConfig.model_validate(yaml.safe_load(handle))


def aggregate(frame: pd.DataFrame, groups: CodeGroups, *, rows_name: str) -> pd.DataFrame:
    """Collapse a vehicle or casualty table to one row per collision.

    Args:
        frame: Raw rows with a ``collision_index`` column.
        groups: For each source column, the aggregates to build and their codes.
        rows_name: Name of the row-count column.

    Returns:
        One row per collision present in ``frame``: a row count and one boolean per aggregate,
        True when any row of the collision has a listed code.
    """
    keys = frame["collision_index"]
    out = pd.DataFrame({rows_name: keys.value_counts()})
    out.index.name = "collision_index"
    for column, flags in groups.items():
        for name, codes in flags.items():
            hit = frame[column].isin({str(code) for code in codes})
            out[name] = hit.groupby(keys).any().reindex(out.index)
    return out


def collision_level(
    collisions: pd.DataFrame,
    vehicles: pd.DataFrame,
    casualties: pd.DataFrame,
    involvement: InvolvementConfig,
) -> pd.DataFrame:
    """Join vehicle and casualty aggregates onto the collisions, one-to-one, and add labels.

    Args:
        collisions: Raw collision rows of one year (validated).
        vehicles: Raw vehicle rows of the same year.
        casualties: Raw casualty rows of the same year.
        involvement: Code groups for the aggregates.

    Returns:
        One row per collision, in the input order.

    Raises:
        ValueError: If the join would duplicate or drop a collision.
    """
    by_vehicle = aggregate(vehicles, involvement.vehicle, rows_name="vehicle_rows")
    manoeuvres = vehicles.groupby("collision_index")["vehicle_manoeuvre"].agg(
        lambda codes: "|".join(sorted(set(codes), key=_code_order))
    )
    by_vehicle["vehicle_manoeuvre_codes"] = manoeuvres.reindex(by_vehicle.index)
    by_casualty = aggregate(casualties, involvement.casualty, rows_name="casualty_rows")
    joined = collisions.merge(
        by_vehicle, left_on="collision_index", right_index=True, how="left", validate="one_to_one"
    ).merge(
        by_casualty, left_on="collision_index", right_index=True, how="left", validate="one_to_one"
    )
    if len(joined) != len(collisions) or not joined.index.equals(collisions.index):
        raise ValueError("joining vehicles and casualties changed the collision rows")
    for name in [*_flag_names(involvement.vehicle), *_flag_names(involvement.casualty)]:
        joined[name] = joined[name].astype("boolean").fillna(False).astype(bool)
    for name in ("vehicle_rows", "casualty_rows"):
        joined[name] = joined[name].fillna(0).astype("int64")
    return _with_labels(joined)


def _code_order(code: str) -> tuple[int, str]:
    try:
        return (int(code), code)
    except ValueError:
        return (0, code)


def _flag_names(groups: CodeGroups) -> list[str]:
    return [name for flags in groups.values() for name in flags]


def _with_labels(frame: pd.DataFrame) -> pd.DataFrame:
    severity = frame["collision_severity"]
    out = frame.copy()
    out["fatal"] = severity == SEVERITY_FATAL
    out["ksi"] = severity.isin([SEVERITY_FATAL, SEVERITY_SERIOUS])
    adjusted = pd.to_numeric(frame["collision_adjusted_severity_serious"].replace("", None))
    out["ksi_adjusted"] = adjusted.astype("Float64").mask(out["fatal"], 1.0)
    out["injury_based"] = frame["collision_injury_based"] == INJURY_BASED
    out["self_completion_report"] = frame[ATTENDANCE_COLUMN] == SELF_COMPLETION
    out["collision_year"] = frame["collision_year"].astype("int64")
    return out


def processed_schema(years: Sequence[int]) -> pa.DataFrameSchema:
    """Contract of the processed collision table."""
    return pa.DataFrameSchema(
        {
            "collision_index": pa.Column(str, unique=True),
            "collision_year": pa.Column("int64", pa.Check.isin(list(years))),
            "ksi": pa.Column(bool),
            "fatal": pa.Column(bool),
            "ksi_adjusted": pa.Column("Float64", pa.Check.in_range(0.0, 1.0), nullable=True),
            "vehicle_rows": pa.Column("int64", pa.Check.ge(1)),
            "casualty_rows": pa.Column("int64", pa.Check.ge(1)),
        },
        checks=[
            pa.Check(lambda f: ~f["fatal"] | f["ksi"], name="fatal_implies_ksi"),
            pa.Check(
                lambda f: ~f["fatal"] | (f["ksi_adjusted"] == 1.0).fillna(False),
                name="fatal_is_certainly_ksi",
            ),
        ],
        strict=False,
        name="processed_collisions",
    )


def reconcile(
    frame: pd.DataFrame, published: Mapping[str, float], *, year: int, tolerance: float
) -> tuple[dict[str, float], list[Failure]]:
    """Compare one year's counts with DfT's published totals.

    Args:
        frame: Processed collisions of one year.
        published: RAS0101 totals for that year.
        year: The year.
        tolerance: Allowed relative difference.

    Returns:
        The observed totals and any failures.
    """
    observed = {
        "collisions": float(len(frame)),
        "fatal": float(frame["fatal"].sum()),
        "fsc_unadjusted": float(frame["ksi"].sum()),
        "fsc_adjusted": float(frame["ksi_adjusted"].sum()),
    }
    failures = []
    for name, value in observed.items():
        expected = published[name]
        if abs(value - expected) > tolerance * expected:
            failures.append(
                Failure(
                    table="collision",
                    year=year,
                    column=name,
                    check=f"matches_ras0101_within_{tolerance:g}",
                    count=1,
                    examples=(f"observed {value:g}, published {expected:g}",),
                )
            )
    return observed, failures


def self_report_codes_in_population(
    frames: Mapping[str, pd.DataFrame],
    population: pd.Series,
    codebook: Codebook,
    sources: Sequence[str],
) -> dict[str, int]:
    """Count self-report codes left in the population, per feature source column.

    The guide labels some codes "(self rep only)" or "(self reported)". If such a code appeared in
    a collision of the population, it would carry the police-attendance information that ADR-0008
    removes; every count must be zero.

    Args:
        frames: Raw tables of one year.
        population: ``collision_index`` values of the collisions in the population.
        codebook: Codes and labels from the data guide.
        sources: Raw columns (``table.column``) that feed a feature.

    Returns:
        ``{source: rows of population collisions with a self-report code}`` for every categorical
        source that has such codes.
    """
    members = set(population)
    counts: dict[str, int] = {}
    for source in sorted(set(sources)):
        table, column = source.split(".", 1)
        spec = codebook.field(table, column)
        codes = {code for code, label in spec.codes.items() if SELF_REPORT_LABEL.search(label)}
        if not codes:
            continue
        frame = frames[table]
        in_population = frame["collision_index"].isin(members)
        counts[source] = int((in_population & frame[column].isin(codes)).sum())
    return counts


def build_year(
    raw_dir: Path,
    year: int,
    *,
    columns: Mapping[str, list[str]],
    codebook: Codebook,
    config: ContractsConfig,
    involvement: InvolvementConfig,
    sources: Sequence[str],
) -> tuple[pd.DataFrame | None, dict[str, Any], list[Failure]]:
    """Validate, join and label one year.

    Returns:
        The processed rows (``None`` if a raw contract failed), per-table row counts and
        count-consistency figures, and the failures.
    """
    frames = {t: contracts.read_shard(raw_dir / t / f"{year}.csv") for t in contracts.TABLES}
    failures: list[Failure] = []
    for table, frame in frames.items():
        schema = contracts.raw_schema(
            table, year, columns=columns[table], codebook=codebook, config=config
        )
        failures += contracts.validate(frame, schema, table=table, year=year)
    failures += contracts.referential_failures(
        frames["collision"], frames["vehicle"], frames["casualty"], year=year
    )
    stats: dict[str, Any] = {"rows": {t: len(f) for t, f in frames.items()}}
    if failures:
        return None, stats, failures
    processed = collision_level(
        frames["collision"], frames["vehicle"], frames["casualty"], involvement
    )
    stats["declared_count_mismatches"] = {
        "number_of_vehicles": int(
            (processed["number_of_vehicles"].astype("int64") != processed["vehicle_rows"]).sum()
        ),
        "number_of_casualties": int(
            (processed["number_of_casualties"].astype("int64") != processed["casualty_rows"]).sum()
        ),
    }
    population = processed.loc[~processed["self_completion_report"], "collision_index"]
    stats["population"] = {
        "collisions": len(population),
        "self_completion_reports_excluded": int(processed["self_completion_report"].sum()),
    }
    leaks = self_report_codes_in_population(frames, population, codebook, sources)
    stats["self_report_codes_in_population"] = leaks
    for source, count in leaks.items():
        if count:
            failures.append(
                Failure(
                    table=source.split(".", 1)[0],
                    year=year,
                    column=source.split(".", 1)[1],
                    check="no_self_report_code_in_population",
                    count=count,
                    examples=("self-report codes would leak police attendance (ADR-0008)",),
                )
            )
    return processed, stats, failures


def run(
    *,
    raw_dir: Path,
    manifest_path: Path,
    reference_path: Path,
    output_path: Path,
    report_path: Path,
) -> ContractReport:
    """Build the processed table and the data-quality report for every unsealed year."""
    manifest = read_manifest(manifest_path)
    problems = verify_raw(manifest, raw_dir)
    if problems:
        raise contracts.ContractError(
            "raw data does not match the manifest: " + "; ".join(problems)
        )
    params = load_params()
    years = manifest.kept_years
    codebook = read_codebook(raw_dir / DATA_GUIDE_FILENAME)
    columns = contracts.load_raw_columns()
    config = contracts.load_contracts()
    involvement = load_involvement()
    sources = sorted(load_allowlist().sources())
    published = reference.read_reference(reference_path, reference.load_config(), years)

    report = ContractReport()
    per_year: dict[str, Any] = {}
    processed_years = []
    for year in years:
        processed, stats, failures = build_year(
            raw_dir,
            year,
            columns=columns,
            codebook=codebook,
            config=config,
            involvement=involvement,
            sources=sources,
        )
        for failure in failures:
            report.add(failure)
        if processed is not None:
            observed, mismatches = reconcile(
                processed, published[year], year=year, tolerance=params.data.reference_tolerance
            )
            for failure in mismatches:
                report.add(failure)
            stats["observed"] = observed
            processed_years.append(processed)
        stats["published"] = published[year]
        per_year[str(year)] = stats
        logger.info("%d: %s", year, stats)

    if report.ok:
        table = pd.concat(processed_years, ignore_index=True)
        processed_schema(years).validate(table, lazy=True)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(output_path, index=False)
        logger.info("Wrote %d collisions to %s", len(table), output_path)
    _write_report(report_path, manifest_path, per_year, report)
    report.raise_if_failed()
    return report


def _write_report(
    path: Path, manifest_path: Path, per_year: Mapping[str, Any], report: ContractReport
) -> None:
    manifest = read_manifest(manifest_path)
    payload = {
        "release": {t.name: t.sha256 for t in manifest.tables},
        "kept_years": list(manifest.kept_years),
        "years": per_year,
        "failures": contracts.failure_records(report.failures),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--reference", type=Path, default=reference.DEFAULT_REFERENCE_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        raw_dir=args.raw_dir,
        manifest_path=args.manifest,
        reference_path=args.reference,
        output_path=args.output,
        report_path=args.report,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
