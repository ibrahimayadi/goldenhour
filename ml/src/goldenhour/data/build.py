"""Validate the raw shards, join them to one row per collision, and write the processed table.

For each unsealed year in the manifest:

1. re-check every raw file against the manifest hashes, and the manifest's years against the
   split definition (the sealed test year must not be there);
2. validate the three raw tables against their contracts (:mod:`goldenhour.data.contracts`),
   including referential integrity and the cross-table invariants;
3. aggregate vehicles and casualties to collision level (``any row`` flags and row counts, from
   ``ml/configs/involvement.yaml``) and join them one-to-one, so no collision is duplicated or lost;
4. derive the labels: ``ksi`` (fatal or serious, as recorded), ``fatal``, and ``ksi_adjusted``
   (DfT's probability that the collision would be KSI under injury-based reporting; 1 for fatal
   collisions, which DfT does not adjust);
5. flag the modelling population (ADR-0008): not a self-completion report, and no code that the
   data guide labels as self-reported in any table; check that no such code is left in it. The
   report also counts the excluded collisions whose code sits in a column that feeds an
   allowlisted feature, and records which allowlist that count used (ADR-0008);
6. validate the processed rows and reconcile the counts with DfT's published totals (RAS0101).

Outputs ``data/processed/collisions.parquet`` and the data-quality report
``reports/data_quality/contracts.json``. The report is always written. If any contract failed, the
stage fails after writing it, and no processed table is left behind. Run with
``python -m goldenhour.data.build``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
from collections.abc import Collection, Mapping, Sequence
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
    unsealed_years,
    verify_raw,
)
from goldenhour.features.allowlist import load_allowlist
from goldenhour.params import DEFAULT_PARAMS_PATH, Params, load_params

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
COUNT_TOTALS = ("collisions", "fatal", "fsc_unadjusted")
"""RAS0101 totals that are counts of collisions, so they must match exactly."""
ADJUSTED_TOTAL = "fsc_adjusted"

CodeGroups = Mapping[str, Mapping[str, Sequence[int]]]
"""source column -> aggregate name -> codes."""


class InvolvementConfig(BaseModel):
    """``ml/configs/involvement.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    vehicle: dict[str, dict[str, list[int]]]
    casualty: dict[str, dict[str, list[int]]]

    def flag_names(self) -> list[str]:
        """Names of every aggregate flag, vehicle flags first."""
        return [*_flag_names(self.vehicle), *_flag_names(self.casualty)]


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
    by_casualty = aggregate(casualties, involvement.casualty, rows_name="casualty_rows")
    joined = collisions.merge(
        by_vehicle, left_on="collision_index", right_index=True, how="left", validate="one_to_one"
    ).merge(
        by_casualty, left_on="collision_index", right_index=True, how="left", validate="one_to_one"
    )
    if len(joined) != len(collisions) or not joined.index.equals(collisions.index):
        raise ValueError("joining vehicles and casualties changed the collision rows")
    for name in involvement.flag_names():
        joined[name] = joined[name].astype("boolean").fillna(False).astype(bool)
    for name in ("vehicle_rows", "casualty_rows"):
        joined[name] = joined[name].fillna(0).astype("int64")
    return _with_labels(joined)


def _flag_names(groups: CodeGroups) -> list[str]:
    return [name for flags in groups.values() for name in flags]


def _with_labels(frame: pd.DataFrame) -> pd.DataFrame:
    severity = frame["collision_severity"]
    out = frame.copy()
    out["fatal"] = severity == SEVERITY_FATAL
    out["ksi"] = severity.isin([SEVERITY_FATAL, SEVERITY_SERIOUS])
    # DfT leaves fatal collisions unadjusted and records their adjusted values as 0; a fatal
    # collision is certainly KSI, so its adjusted label is 1 (this reproduces RAS0101 exactly).
    adjusted = pd.to_numeric(frame["collision_adjusted_severity_serious"], errors="coerce")
    out["ksi_adjusted"] = adjusted.astype("float64").mask(out["fatal"], 1.0)
    out["injury_based"] = frame["collision_injury_based"] == INJURY_BASED
    out["self_completion_report"] = frame[ATTENDANCE_COLUMN] == SELF_COMPLETION
    out["collision_year"] = frame["collision_year"].astype("int64")
    return out


def self_report_codes(
    codebook: Codebook, columns: Mapping[str, Sequence[str]]
) -> dict[str, frozenset[str]]:
    """Codes the data guide labels as self-reported, per raw source ``table.column``.

    Args:
        codebook: Codes and labels from the data guide.
        columns: The verified raw headers.

    Returns:
        ``{source: codes}`` for every categorical column that has such codes.
    """
    found: dict[str, frozenset[str]] = {}
    for table, names in columns.items():
        for name in names:
            spec = codebook.field(table, name)
            if spec.kind != "categorical":
                continue
            codes = frozenset(
                c for c, label in spec.codes.items() if SELF_REPORT_LABEL.search(label)
            )
            if codes:
                found[f"{table}.{name}"] = codes
    return found


def collisions_with_codes(
    frames: Mapping[str, pd.DataFrame], codes: Mapping[str, frozenset[str]]
) -> dict[str, set[str]]:
    """For each source ``table.column``, the collisions with at least one row holding a code."""
    found: dict[str, set[str]] = {}
    for source, listed in codes.items():
        table, column = source.split(".", 1)
        frame = frames[table]
        found[source] = set(frame.loc[frame[column].isin(listed), "collision_index"])
    return found


def add_population(processed: pd.DataFrame, flagged: Mapping[str, set[str]]) -> pd.DataFrame:
    """Add ``self_report_coded`` and ``in_population`` (ADR-0008).

    Args:
        processed: Collision-level rows with ``self_completion_report``.
        flagged: Collisions carrying a self-report code, per source column.

    Returns:
        A copy with both flags. The population is every collision that is not a self-completion
        report and carries no self-report code in any table.
    """
    out = processed.copy()
    coded = set().union(*flagged.values())
    out["self_report_coded"] = out["collision_index"].isin(coded)
    out["in_population"] = ~out["self_completion_report"] & ~out["self_report_coded"]
    return out


def self_report_codes_in_population(
    frames: Mapping[str, pd.DataFrame],
    population: pd.Series,
    codes: Mapping[str, frozenset[str]],
    *,
    year: int,
) -> list[Failure]:
    """Check, row by row, that no self-report code is left in the population.

    This is the guard ADR-0008 and the allowlist rely on: such a code would carry the
    police-attendance information that the population definition removes.

    Args:
        frames: Raw tables of one year.
        population: ``collision_index`` values of the collisions in the population.
        codes: Self-report codes per source column.
        year: Year, for the report.

    Returns:
        One failure per source column whose codes occur in population rows.
    """
    members = set(population)
    failures = []
    for source, listed in sorted(codes.items()):
        table, column = source.split(".", 1)
        frame = frames[table]
        hits = frame.loc[frame["collision_index"].isin(members) & frame[column].isin(listed)]
        if len(hits):
            failures.append(
                Failure(
                    table=table,
                    year=year,
                    column=column,
                    check="no_self_report_code_in_population",
                    count=len(hits),
                    examples=tuple(sorted(set(hits[column])))[: contracts.MAX_EXAMPLES],
                )
            )
    return failures


def processed_schema(
    year: int, *, raw_columns: Sequence[str], involvement: InvolvementConfig
) -> pa.DataFrameSchema:
    """Contract of the processed collision table of one year.

    Every raw collision column is carried through as text; every derived column has its type and
    range, and the label and population rules hold row by row.
    """
    derived = {
        "collision_year": pa.Column("int64", pa.Check.isin([year])),
        "ksi": pa.Column(bool),
        "fatal": pa.Column(bool),
        "ksi_adjusted": pa.Column("float64", pa.Check.in_range(0.0, 1.0), nullable=False),
        "injury_based": pa.Column(bool),
        "self_completion_report": pa.Column(bool),
        "self_report_coded": pa.Column(bool),
        "in_population": pa.Column(bool),
        "vehicle_rows": pa.Column("int64", pa.Check.ge(1)),
        "casualty_rows": pa.Column("int64", pa.Check.ge(1)),
        **{name: pa.Column(bool) for name in involvement.flag_names()},
    }
    raw = {name: pa.Column(str) for name in raw_columns if name not in derived}
    return pa.DataFrameSchema(
        {**raw, **derived},
        checks=[
            pa.Check(lambda f: ~f["fatal"] | f["ksi"], name="fatal_implies_ksi"),
            pa.Check(lambda f: ~f["fatal"] | (f["ksi_adjusted"] == 1.0), name="fatal_is_ksi"),
            pa.Check(
                lambda f: (
                    f["in_population"] == (~f["self_completion_report"] & ~f["self_report_coded"])
                ),
                name="population_rule",
            ),
        ],
        strict=True,
        unique=["collision_index"],
        name=f"processed_{year}",
    )


def reconcile(
    frame: pd.DataFrame, published: Mapping[str, float], *, year: int, adjusted_tolerance: float
) -> tuple[dict[str, float], list[Failure]]:
    """Compare one year's totals with DfT's published RAS0101 totals.

    Counts (collisions, fatal, KSI as recorded) must match exactly. The adjusted KSI total is a
    sum of probabilities, so it may differ by at most ``adjusted_tolerance`` (absolute).

    Args:
        frame: Processed collisions of one year.
        published: RAS0101 totals for that year.
        year: The year.
        adjusted_tolerance: Allowed absolute difference of the adjusted total.

    Returns:
        The observed totals and any failures. A missing adjusted label is a failure, never
        skipped in the sum.
    """
    failures = []
    missing = int(frame["ksi_adjusted"].isna().sum())
    if missing:
        failures.append(
            Failure("collision", year, "ksi_adjusted", "not_missing", missing, ("<missing>",))
        )
    observed = {
        "collisions": float(len(frame)),
        "fatal": float(frame["fatal"].sum()),
        "fsc_unadjusted": float(frame["ksi"].sum()),
        ADJUSTED_TOTAL: float(frame["ksi_adjusted"].sum(skipna=False)),
    }
    for name in COUNT_TOTALS:
        if observed[name] != published[name]:
            failures.append(_mismatch(year, name, "equals_ras0101", observed, published))
    difference = abs(observed[ADJUSTED_TOTAL] - published[ADJUSTED_TOTAL])
    if not difference <= adjusted_tolerance:  # also catches NaN
        check = f"matches_ras0101_within_{adjusted_tolerance:g}"
        failures.append(_mismatch(year, ADJUSTED_TOTAL, check, observed, published))
    return observed, failures


def _mismatch(
    year: int,
    name: str,
    check: str,
    observed: Mapping[str, float],
    published: Mapping[str, float],
) -> Failure:
    example = f"observed {observed[name]:.6f}, published {published[name]:.6f}"
    return Failure("collision", year, name, check, 1, (example,))


def build_year(
    raw_dir: Path,
    year: int,
    *,
    columns: Mapping[str, list[str]],
    codebook: Codebook,
    config: ContractsConfig,
    involvement: InvolvementConfig,
    feature_sources: Collection[str],
) -> tuple[pd.DataFrame | None, dict[str, Any], list[Failure]]:
    """Validate, join, label and flag the population of one year.

    Args:
        raw_dir: Downloaded raw shards.
        year: The year to build.
        columns: The verified raw headers.
        codebook: Codes and labels from the data guide.
        config: The data contracts.
        involvement: The collision-level flags and counts.
        feature_sources: Raw ``table.column`` sources of the allowlisted features. Only the
            report's feature-column count uses them; the population rule covers every column
            (ADR-0008).

    Returns:
        The processed rows (``None`` if a contract failed), the year's figures for the report,
        and the failures.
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
    stats: dict[str, Any] = {
        "rows": {t: len(f) for t, f in frames.items()},
        "accepted_exceptions": {
            source: counts
            for table, frame in frames.items()
            for source, counts in contracts.accepted_exceptions(
                frame, table, codebook=codebook, config=config
            ).items()
        },
    }
    if failures:
        return None, stats, failures
    # Only after referential integrity holds: the invariants join the tables.
    failures += contracts.cross_table_failures(
        frames["collision"], frames["vehicle"], frames["casualty"], config=config, year=year
    )
    processed = collision_level(
        frames["collision"], frames["vehicle"], frames["casualty"], involvement
    )
    codes = self_report_codes(codebook, columns)
    flagged = collisions_with_codes(frames, codes)
    processed = add_population(processed, flagged)
    not_self_completion = set(
        processed.loc[~processed["self_completion_report"], "collision_index"]
    )
    in_feature_columns = set().union(*(flagged[s] for s in flagged.keys() & set(feature_sources)))
    stats["population"] = {
        "collisions": int(processed["in_population"].sum()),
        "self_completion_reports_excluded": int(processed["self_completion_report"].sum()),
        # The denominator of the next two counts: police attended (code 1), were told at the time
        # (2), or attendance is missing (-1); that is, every collision but a self-completion report.
        "not_self_completion_reports": len(not_self_completion),
        "self_report_coded_excluded": int(
            (~processed["self_completion_report"] & processed["self_report_coded"]).sum()
        ),
        # Of those, the collisions with a code in a column that feeds an allowlisted feature; the
        # report's `feature_columns` says which allowlist (ADR-0008).
        "self_report_coded_in_feature_columns": len(in_feature_columns & not_self_completion),
    }
    # Distinct collisions, not self-completion reports, excluded because of each source column
    # (a collision with codes in several columns counts once per column).
    stats["self_report_coded_by_source"] = {
        source: len(hits & not_self_completion)
        for source, hits in sorted(flagged.items())
        if hits & not_self_completion
    }
    population = processed.loc[processed["in_population"], "collision_index"]
    failures += self_report_codes_in_population(frames, population, codes, year=year)
    schema = processed_schema(year, raw_columns=columns["collision"], involvement=involvement)
    failures += contracts.validate(processed, schema, table="processed", year=year)
    return (None if failures else processed), stats, failures


def run(
    *,
    raw_dir: Path,
    manifest_path: Path,
    reference_path: Path,
    output_path: Path,
    report_path: Path,
    params: Params | None = None,
) -> ContractReport:
    """Build the processed table and the data-quality report for every unsealed year.

    Args:
        raw_dir: Downloaded raw shards and data guide.
        manifest_path: The download manifest.
        reference_path: DfT's RAS0101 totals of the unsealed years (the ``reference``
            stage's output; it is refused if it holds any other year).
        output_path: Where the processed Parquet table goes.
        report_path: Where the data-quality report goes.
        params: Pipeline parameters (``params.yaml`` when omitted).

    Raises:
        ContractError: If the raw files or the manifest's years are not the expected ones
            (before anything is read), or, after the report is written, if any contract failed.
    """
    output_path.unlink(missing_ok=True)  # a failed build never leaves a stale table behind
    manifest = read_manifest(manifest_path)
    problems = verify_raw(manifest, raw_dir)
    if problems:
        raise contracts.ContractError(
            "raw data does not match the manifest: " + "; ".join(problems)
        )
    params = params or load_params()
    years = tuple(manifest.kept_years)
    expected = unsealed_years(params.splits)
    if years != expected:
        raise contracts.ContractError(
            f"manifest years {list(years)} differ from the unsealed years {list(expected)} "
            "of params.yaml; rerun the download stage"
        )
    codebook = read_codebook(raw_dir / DATA_GUIDE_FILENAME)
    columns = contracts.load_raw_columns()
    config = contracts.load_contracts()
    involvement = load_involvement()
    allowlist = load_allowlist()
    feature_sources = allowlist.sources()
    feature_columns = {  # which allowlist the feature-column counts used (ADR-0008)
        "allowlist_version": allowlist.version,
        "sources_sha256": hashlib.sha256("\n".join(sorted(feature_sources)).encode()).hexdigest(),
    }
    published = reference.read_unsealed(reference_path, reference.load_config(), years)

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
            feature_sources=feature_sources,
        )
        for failure in failures:
            report.add(failure)
        if processed is not None:
            observed, mismatches = reconcile(
                processed,
                published[year],
                year=year,
                adjusted_tolerance=params.data.adjusted_total_tolerance,
            )
            for failure in mismatches:
                report.add(failure)
            stats["observed"] = observed
            processed_years.append(processed)
        stats["published"] = published[year]
        per_year[str(year)] = stats
        logger.info("%d: %s", year, stats)

    if report.ok:
        _write_parquet(pd.concat(processed_years, ignore_index=True), output_path)
    _write_report(report_path, manifest_path, per_year, report, feature_columns)
    report.raise_if_failed()
    return report


def _write_parquet(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    table.to_parquet(partial, index=False)
    os.replace(partial, path)
    logger.info("Wrote %d collisions to %s", len(table), path)


def _write_report(
    path: Path,
    manifest_path: Path,
    per_year: Mapping[str, Any],
    report: ContractReport,
    feature_columns: Mapping[str, Any],
) -> None:
    manifest = read_manifest(manifest_path)
    payload = {
        "release": {t.name: t.sha256 for t in manifest.tables},
        "kept_years": list(manifest.kept_years),
        "feature_columns": dict(feature_columns),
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
