"""Build the five borderline features for the "with borderline" sensitivity run (#72, ADR-0022).

The allowlist's borderline tier (ADR-0007) holds five features that a caller may know but police
record afterwards. Only the pre-specified "with borderline" sensitivity run uses them, so they
have their own table, ``data/features/borderline.parquet``, made by their own stage. Every frozen
model stage depends on ``table.py``, the allowlist and the feature table, and ``build`` depends on
``involvement.yaml``; all of them stay unchanged, so no frozen stage reruns (ADR-0022).

* ``carriageway_hazards`` and ``number_of_casualties`` are collision columns, made by the feature
  table's own helpers. ``table._harmonised`` and ``table._number`` are imported rather than
  copied, so each coding rule exists once.
* ``vehicle_manoeuvres``, ``vehicle_impact_circumstances`` and ``child_or_older_casualty`` are
  one categorical column each (:class:`RowSpec`): the code groups of
  ``ml/configs/borderline.yaml`` present in any vehicle or casualty row of the collision, joined
  by ``+`` in the configuration's order; ``none`` when no group is present but a row has a known
  code; ``-1`` when every code is missing. A population collision with no row stops the stage.

The stage reads the processed table and the raw vehicle and casualty shards of its years, each
checked against the manifest's SHA-256 before it is parsed. A year that is not unsealed stops it.
It writes the table, one row per population collision in the feature table's order, and a report
in ``features.json``'s format, with the raw rows read per table and year. :func:`with_borderline`
adds the table to the feature table, for :func:`goldenhour.features.table.select` with
``include_borderline=True``.

Run with ``python -m goldenhour.features.borderline``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from goldenhour.data.build import DEFAULT_OUTPUT_PATH as DEFAULT_PROCESSED_PATH
from goldenhour.data.build import SELF_REPORT_LABEL, self_report_codes
from goldenhour.data.codebook import Codebook, read_codebook
from goldenhour.data.contracts import load_raw_columns
from goldenhour.data.download import (
    DATA_GUIDE_FILENAME,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_RAW_DIR,
    Manifest,
    read_manifest,
    unsealed_years,
)
from goldenhour.features import table as features
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.params import DEFAULT_PARAMS_PATH, Splits, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "borderline.yaml"
DEFAULT_BORDERLINE_PATH = REPO_ROOT / "data" / "features" / "borderline.parquet"
DEFAULT_REPORT_PATH = REPO_ROOT / "reports" / "data_quality" / "borderline_features.json"

MISSING_CODE = features.MISSING_CODE
NONE = "none"
"""A set-valued feature's value when no group is present but some code is known."""
SEPARATOR = "+"
GROUP_NAME = re.compile(r"[a-z][a-z0-9_]*")

RowTable = Literal["vehicle", "casualty"]


class SetFeature(BaseModel):
    """One set-valued feature of ``borderline.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    table: RowTable
    complete: bool
    """Whether every code of its one column but ``-1`` and self-reported codes is in a group."""
    historic: dict[str, list[str]]
    """2024-format column -> the historic columns checked against it on every row (ADR-0011)."""
    groups: dict[str, dict[str, list[int]]]
    """Group -> {column: codes}, one column per group, in the order the value lists them."""

    @model_validator(mode="after")
    def _well_formed(self) -> Self:
        if not self.groups:
            raise ValueError("a set feature needs at least one group")
        owner: dict[tuple[str, int], str] = {}
        for group, mapping in self.groups.items():
            if not GROUP_NAME.fullmatch(group) or group == NONE:
                raise ValueError(f"group name {group!r} must be lower-case words and not {NONE!r}")
            if len(mapping) != 1:
                raise ValueError(f"group {group} must read exactly one column")
            ((column, codes),) = mapping.items()
            if not codes:
                raise ValueError(f"group {group} lists no code")
            if MISSING_CODE in {str(code) for code in codes}:
                raise ValueError(f"group {group} lists the missing-data code {MISSING_CODE}")
            for code in codes:
                if (column, code) in owner:
                    raise ValueError(
                        f"{column} code {code} is in {owner[column, code]} and {group}"
                    )
                owner[column, code] = group
        if self.complete and len(self.columns()) != 1:
            raise ValueError("a complete feature groups the codes of one column")
        if not set(self.historic) <= set(self.columns()):
            raise ValueError("a historic check must be on a column the groups read")
        return self

    def columns(self) -> tuple[str, ...]:
        """The columns the groups read, in order of first use."""
        return tuple(
            dict.fromkeys(column for mapping in self.groups.values() for column in mapping)
        )

    def reads(self) -> tuple[str, ...]:
        """Every column the feature reads: the groups' columns, then the historic ones."""
        historic = (column for columns in self.historic.values() for column in columns)
        return tuple(dict.fromkeys([*self.columns(), *historic]))


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, SetFeature]:
    """Load the set-valued features' code groups.

    Args:
        path: ``borderline.yaml``.

    Returns:
        Each set-valued feature's groups, by feature name, in the file's order.
    """
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return {name: SetFeature.model_validate(body) for name, body in data.items()}


@dataclass(frozen=True)
class RowSpec(features.Spec):
    """A feature made from the vehicle or casualty rows of each collision.

    ``derive`` receives that table's rows of the population collisions, with ``collision_index``
    and the columns in ``reads``, and returns one value per collision it saw, indexed by
    ``collision_index``.
    """

    table: RowTable


def check_groups(config: Mapping[str, SetFeature], codebook: Codebook) -> None:
    """Check the groups against the data guide: real codes, and full coverage where promised.

    Raises:
        features.FeatureBuildError: If a code is not in the guide, is labelled as self-reported,
            or a complete feature leaves a code out of every group.
    """
    for name, feature in config.items():
        for mapping in feature.groups.values():
            for column, codes in mapping.items():
                labels = codebook.field(feature.table, column).codes
                unknown = sorted(str(code) for code in codes if str(code) not in labels)
                if unknown:
                    raise features.FeatureBuildError(
                        f"{name}: {feature.table}.{column} codes not in the data guide: {unknown}"
                    )
                self_reported = sorted(
                    str(code) for code in codes if SELF_REPORT_LABEL.search(labels[str(code)])
                )
                if self_reported:
                    raise features.FeatureBuildError(
                        f"{name}: {feature.table}.{column} self-reported codes in a group: "
                        f"{self_reported}"
                    )
        if feature.complete:
            (column,) = feature.columns()
            labels = codebook.field(feature.table, column).codes
            expected = {
                code
                for code, label in labels.items()
                if code != MISSING_CODE and not SELF_REPORT_LABEL.search(label)
            }
            grouped = {str(c) for mapping in feature.groups.values() for c in mapping[column]}
            if grouped != expected:
                raise features.FeatureBuildError(
                    f"{name}: {feature.table}.{column} codes in no group: "
                    f"{sorted(expected - grouped)}; not in the guide's list: "
                    f"{sorted(grouped - expected)}"
                )


def _set_spec(name: str, feature: SetFeature) -> RowSpec:
    groups = [
        (group, column, frozenset(str(code) for code in codes))
        for group, mapping in feature.groups.items()
        for column, codes in mapping.items()
    ]
    columns = list(feature.columns())

    def derive(rows: pd.DataFrame) -> pd.Series:
        for column, historic in feature.historic.items():
            has_historic = (rows[historic] != MISSING_CODE).any(axis=1)
            gap = (rows[column] == MISSING_CODE) & has_historic
            if gap.any():
                raise features.FeatureBuildError(
                    f"{name}: {int(gap.sum())} {feature.table} rows have a historic code but no "
                    f"2024-format {column} code"
                )
        keys = rows["collision_index"]
        known = (rows[columns] != MISSING_CODE).any(axis=1).groupby(keys, sort=False).any()
        value = pd.Series("", index=known.index, dtype="string")
        for group, column, codes in groups:
            present = rows[column].isin(codes).groupby(keys, sort=False).any()
            value = value + present.reindex(known.index).map({True: group + SEPARATOR, False: ""})
        value = value.str.removesuffix(SEPARATOR)
        empty = value == ""
        return value.mask(empty & known, NONE).mask(empty & ~known, MISSING_CODE)

    return RowSpec("categorical", feature.reads(), derive, table=feature.table)


def borderline_specs(
    config: Mapping[str, SetFeature], allowlist: Allowlist
) -> dict[str, features.Spec]:
    """Every borderline feature, in the allowlist's order.

    Raises:
        features.FeatureBuildError: If the configuration redefines a collision feature, or the
            features made are not exactly the allowlist's borderline tier.
    """
    collision: dict[str, features.Spec] = {
        "carriageway_hazards": features._harmonised(
            "carriageway_hazards", "carriageway_hazards_historic", "special_conditions_at_site"
        ),
        "number_of_casualties": features._number("number_of_casualties"),
    }
    redefined = sorted(set(collision) & set(config))
    if redefined:
        raise features.FeatureBuildError(f"the configuration redefines {redefined}")
    made = {**collision, **{name: _set_spec(name, feature) for name, feature in config.items()}}
    tier = [feature.name for feature in allowlist.features if feature.status == "borderline"]
    if set(made) != set(tier):
        raise features.FeatureBuildError(
            f"borderline features made {sorted(made)} are not the allowlist's {sorted(tier)}"
        )
    return {name: made[name] for name in tier}


def build_borderline(
    processed: pd.DataFrame,
    rows: Mapping[RowTable, pd.DataFrame],
    self_reported: Mapping[str, Collection[str]],
    specs: Mapping[str, features.Spec],
) -> pd.DataFrame:
    """One row per population collision: its keys and every feature of ``specs``.

    Args:
        processed: Rows of the processed table, with the columns the collision features read.
        rows: The raw vehicle and casualty rows the row features read.
        self_reported: Codes the data guide labels as self-reported, per ``table.column``.
        specs: The features to build (:func:`borderline_specs`).

    Returns:
        The borderline table, in the processed table's row order, as the feature table.

    Raises:
        features.FeatureBuildError: If a column holds a self-reported code in a population row,
            a population collision has no row in a table a feature reads, or a feature cannot be
            derived as specified.
    """
    collision_specs = {n: s for n, s in specs.items() if not isinstance(s, RowSpec)}
    table = features.build_table(processed, self_reported, collision_specs)
    keys = table["collision_index"]
    for name, spec in specs.items():
        if not isinstance(spec, RowSpec):
            continue
        frame = rows[spec.table]
        frame = frame.loc[frame["collision_index"].isin(keys), ["collision_index", *spec.reads]]
        # The build requires a vehicle and a casualty row for every collision, so a collision
        # without one means the rows given are not the table's: stop rather than code it -1.
        absent = ~keys.isin(frame["collision_index"])
        if absent.any():
            raise features.FeatureBuildError(
                f"{name}: {int(absent.sum())} population collisions have no {spec.table} row"
            )
        for column in spec.reads:
            codes = self_reported.get(f"{spec.table}.{column}", ())
            hits = frame[column].isin(list(codes))
            if hits.any():
                raise features.FeatureBuildError(
                    f"{spec.table}.{column}: {int(hits.sum())} population rows hold a "
                    "self-reported code"
                )
        values = spec.derive(frame.reset_index(drop=True)).reindex(keys)
        if values.isna().any():
            raise features.FeatureBuildError(
                f"{name}: no value for {int(values.isna().sum())} collisions"
            )
        table[name] = values.astype("string").set_axis(table.index)
    return table.loc[:, [*features.KEYS, *specs]]


def with_borderline(table: pd.DataFrame, borderline: pd.DataFrame) -> pd.DataFrame:
    """The feature table with the borderline features added, row for row.

    Args:
        table: The feature table.
        borderline: The borderline table.

    Returns:
        The feature table's columns, then the borderline features.

    Raises:
        features.FeatureBuildError: If the two tables do not list the same collisions in the same
            order, or share a feature column.
    """
    keys = list(features.KEYS)
    if not table[keys].reset_index(drop=True).equals(borderline[keys].reset_index(drop=True)):
        raise features.FeatureBuildError(
            "the borderline table's collisions are not the feature table's, in the same order"
        )
    added = borderline.drop(columns=keys)
    shared = sorted(set(added.columns) & set(table.columns))
    if shared:
        raise features.FeatureBuildError(f"columns in both tables: {shared}")
    return pd.concat([table.reset_index(drop=True), added.reset_index(drop=True)], axis=1)


def read_rows(
    raw_dir: Path,
    manifest: Manifest,
    table: RowTable,
    years: Collection[int],
    columns: Sequence[str],
) -> pd.DataFrame:
    """Read the columns of one raw table's shards, each checked against the manifest first.

    Args:
        raw_dir: Downloaded raw shards.
        manifest: The download manifest.
        table: The raw table to read.
        years: The years whose shards are read.
        columns: The columns read, besides ``collision_index``.

    Returns:
        The rows of every year, as text, in shard order.

    Raises:
        features.FeatureBuildError: If the manifest has no shard of the table for a year, or a
            shard's bytes are not the ones the manifest records.
    """
    records = {record.name: record for record in manifest.tables}
    if table not in records:
        raise features.FeatureBuildError(f"the manifest has no {table} table")
    shards = {shard.year: shard for shard in records[table].shards}
    frames = []
    for year in sorted(years):
        if year not in shards:
            raise features.FeatureBuildError(f"the manifest has no {table} shard for {year}")
        shard = shards[year]
        data = (raw_dir / shard.path).read_bytes()
        if hashlib.sha256(data).hexdigest() != shard.sha256:
            raise features.FeatureBuildError(f"{shard.path} is not the file the manifest records")
        frame = pd.read_csv(
            io.BytesIO(data),
            dtype=str,
            keep_default_na=False,
            na_filter=False,
            usecols=["collision_index", *columns],
        )
        logger.info("Read %d %s rows of %d from %s", len(frame), table, year, shard.path)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _write_parquet(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    try:
        table.to_parquet(partial, index=False)
        os.replace(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    added = len(table.columns) - len(features.KEYS)
    logger.info("Wrote %d collisions and %d borderline features to %s", len(table), added, path)


def run(
    *,
    processed_path: Path,
    raw_dir: Path,
    manifest_path: Path,
    config_path: Path,
    output: Path,
    report: Path,
    splits: Splits,
    allowlist: Allowlist,
) -> pd.DataFrame:
    """Build the borderline table and its report.

    Args:
        processed_path: The processed table.
        raw_dir: Downloaded raw shards and data guide.
        manifest_path: The download manifest.
        config_path: ``borderline.yaml``.
        output: Where the borderline table goes.
        report: Where its report goes.
        splits: The split definition: its unsealed years, and the training years as the shift
            reference.
        allowlist: The loaded allowlist.

    Returns:
        The borderline table.

    Raises:
        features.FeatureBuildError: If the processed table holds a year that is not unsealed, or
            any check of :func:`check_groups`, :func:`read_rows` or :func:`build_borderline`
            fails.
    """
    codebook = read_codebook(raw_dir / DATA_GUIDE_FILENAME)
    config = load_config(config_path)
    check_groups(config, codebook)
    specs = borderline_specs(config, allowlist)
    raw_columns = load_raw_columns()
    self_reported = self_report_codes(codebook, raw_columns)
    collision_specs = {n: s for n, s in specs.items() if not isinstance(s, RowSpec)}
    processed = features.read_processed(processed_path, collision_specs)
    years = {int(year) for year in processed["collision_year"].unique()}
    sealed = sorted(years - set(unsealed_years(splits)))
    if sealed:
        raise features.FeatureBuildError(f"the processed table holds years not unsealed: {sealed}")
    manifest = read_manifest(manifest_path)
    reads: dict[RowTable, list[str]] = {}
    for spec in specs.values():
        if isinstance(spec, RowSpec):
            reads.setdefault(spec.table, []).extend(spec.reads)
    rows = {
        name: read_rows(raw_dir, manifest, name, years, list(dict.fromkeys(columns)))
        for name, columns in reads.items()
    }
    table = build_borderline(processed, rows, self_reported, specs)
    years_of = table.set_index("collision_index")["collision_year"]
    population_rows = {}
    for name, frame in rows.items():
        # The shards hold every collision's rows; count only the population's, by its years.
        keys = frame.loc[frame["collision_index"].isin(years_of.index), "collision_index"]
        counts = keys.map(years_of).value_counts().sort_index()
        population_rows[name] = {str(year): int(count) for year, count in counts.items()}
    payload = {
        "features": list(specs),
        "shift_reference_years": sorted(splits.train_years),
        # Raw rows of the population collisions, per table and year: what the features read.
        "population_rows": population_rows,
        "years": features.year_report(table, splits.train_years, specs),
    }
    _write_parquet(table, output)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return table


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``borderline_features`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_PATH)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_BORDERLINE_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run(
        processed_path=args.processed,
        raw_dir=args.raw_dir,
        manifest_path=args.manifest,
        config_path=args.config,
        output=args.output,
        report=args.report,
        splits=load_params().splits,
        allowlist=load_allowlist(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
