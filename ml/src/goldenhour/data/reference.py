"""DfT's published collision totals (table RAS0101), an independent check on the raw data.

DfT publishes one table for all years, so the published file also holds the sealed test year's
national totals. The full table therefore never touches the disk (the owner's decision at the M1
STOP, item E):

1. the table is downloaded into memory and its SHA-256 is checked against the pin in
   ``ml/configs/reference_counts.yaml``;
2. the sheet is parsed, and only the rows of the unsealed years (``params.yaml``) are kept;
3. those rows alone are written to ``data/reference/ras0101_unsealed.csv``.

The build reads that file and refuses it if it holds any other year. Run with
``python -m goldenhour.data.reference`` (the DVC ``reference`` stage).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import logging
import math
import os
import re
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
import yaml
from pandera.errors import SchemaErrors
from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from goldenhour.data.download import (
    DEFAULT_SOURCES_PATH,
    Fetch,
    load_sources,
    make_fetch,
    unsealed_years,
)
from goldenhour.params import DEFAULT_PARAMS_PATH, Splits, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "reference_counts.yaml"
DEFAULT_REFERENCE_PATH = REPO_ROOT / "data" / "reference" / "ras0101_unsealed.csv"
YEAR_HEADER = "Year"
YEAR = "year"
STORED_YEAR = re.compile(r"[0-9]{4}")
"""A stored year, matched whole: four ASCII digits, nothing else."""
STORED_TOTAL = re.compile(r"[0-9]+(\.[0-9]+)?")
"""A stored total, matched whole: a non-negative ASCII decimal, as ``write_unsealed``
writes it. It must also be finite as a float."""

Totals = dict[int, dict[str, float]]
"""``{year: {name: value}}``, with the names of ``ReferenceConfig.columns`` except ``year``."""


class ReferenceError(RuntimeError):
    """The reference table changed or does not have the expected layout or years."""


class ReferenceConfig(BaseModel):
    """``ml/configs/reference_counts.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: HttpUrl
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    verified_on: date
    sheet: str
    columns: dict[str, str] = Field(min_length=2)

    def names(self) -> list[str]:
        """The stored column names: ``year`` first, then the totals, in configuration order."""
        totals = [name for name in self.columns.values() if name != YEAR]
        return [YEAR, *totals]


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> ReferenceConfig:
    """Load the reference configuration."""
    with path.open(encoding="utf-8") as handle:
        return ReferenceConfig.model_validate(yaml.safe_load(handle))


def fetch_reference(config: ReferenceConfig, fetch: Fetch) -> bytes:
    """Download the reference table into memory and check its pinned SHA-256.

    Returns:
        The published file's bytes. They are never written to disk.

    Raises:
        ReferenceError: If the file's hash differs from the pinned one (DfT republished it).
    """
    with fetch(str(config.url)) as response:
        payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != config.sha256:
        raise ReferenceError(
            f"RAS0101 changed: sha256 {digest}, pinned {config.sha256}. Review the new table, "
            "then update reference_counts.yaml."
        )
    logger.info("Reference table downloaded (sha256 %s, matches the pin)", digest)
    return payload


def _check_years(found: list[int], wanted: list[int], source: str) -> None:
    duplicated = sorted({value for value in found if found.count(value) > 1})
    if duplicated:
        raise ReferenceError(f"years listed more than once in {source}: {duplicated}")
    missing = sorted(set(wanted) - set(found))
    if missing:
        raise ReferenceError(f"years missing from {source}: {missing}")


def parse_reference(payload: bytes, config: ReferenceConfig, years: Iterable[int]) -> Totals:
    """Parse the published table and keep only the rows of ``years``.

    Args:
        payload: The published ODS file, in memory.
        config: Sheet name and column mapping.
        years: Years to keep. The sheet is parsed in memory, then every other row is dropped;
            nothing is written.

    Raises:
        ReferenceError: If the header row or a configured column is missing, or a year is absent
            or listed twice.
    """
    raw = pd.read_excel(io.BytesIO(payload), sheet_name=config.sheet, header=None, engine="odf")
    first = raw.iloc[:, 0].astype("string").str.strip()
    header_rows = first.index[first == YEAR_HEADER]
    if len(header_rows) != 1:
        raise ReferenceError(f"expected one {YEAR_HEADER!r} header row in sheet {config.sheet!r}")
    header_row = int(header_rows[0])
    body = raw.iloc[header_row + 1 :].copy()
    body.columns = [str(name) for name in raw.iloc[header_row]]
    missing = sorted(set(config.columns) - set(body.columns))
    if missing:
        raise ReferenceError(f"columns missing from the reference table: {missing}")
    wanted = sorted(set(years))
    year = pd.to_numeric(body[YEAR_HEADER], errors="coerce")
    body = body.loc[year.isin(wanted), list(config.columns)].rename(columns=config.columns)
    _check_years([int(value) for value in body[YEAR]], wanted, "the reference table")
    return {
        int(row[YEAR]): {name: float(row[name]) for name in config.names()[1:]}
        for _, row in body.iterrows()
    }


def write_unsealed(totals: Totals, config: ReferenceConfig, path: Path) -> None:
    """Write the kept years' totals atomically; a failed write leaves no file behind."""
    names = config.names()
    table = pd.DataFrame(
        [[year, *(values[name] for name in names[1:])] for year, values in sorted(totals.items())],
        columns=names,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    try:
        table.to_csv(partial, index=False, lineterminator="\n")
        os.replace(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def _matches(regex: re.Pattern[str], name: str, *, finite: bool = False) -> pa.Check:
    def ok(value: str) -> bool:
        return regex.fullmatch(value) is not None and (not finite or math.isfinite(float(value)))

    return pa.Check(lambda series: series.map(ok).astype(bool), name=name)


def _stored_schema(names: list[str]) -> pa.DataFrameSchema:
    """The stored file's values, read as text: four-digit years, finite non-negative totals."""
    columns = {YEAR: pa.Column(str, _matches(STORED_YEAR, "four_digit_year"), nullable=False)}
    for name in names[1:]:
        columns[name] = pa.Column(
            str, _matches(STORED_TOTAL, "finite_non_negative_decimal", finite=True)
        )
    return pa.DataFrameSchema(columns, strict=True, ordered=True)


def read_unsealed(path: Path, config: ReferenceConfig, years: Iterable[int]) -> Totals:
    """Read the stored totals, which must be exactly those of ``years``.

    Args:
        path: The file written by the ``reference`` stage.
        config: The column names.
        years: The unsealed years; the file must hold these and no other.

    Raises:
        ReferenceError: If the file cannot be parsed, the columns differ, a value is missing or
            malformed, a year is absent or listed twice, or the file holds any other year (the
            sealed year included). No message quotes a stored value.
    """
    try:
        table = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise ReferenceError(f"{path.name} cannot be read: {type(error).__name__}") from error
    names = config.names()
    if list(table.columns) != names:
        raise ReferenceError(f"{path.name} has columns {list(table.columns)}, expected {names}")
    if (table == "").any().any():
        raise ReferenceError(f"{path.name} has missing values")
    try:
        _stored_schema(names).validate(table, lazy=True)
    except SchemaErrors as errors:  # name the columns and checks, never the values
        cases = errors.failure_cases[["column", "check"]].astype(str).drop_duplicates()
        failed = sorted(zip(cases["column"], cases["check"], strict=True))
        raise ReferenceError(f"{path.name} has malformed values: {failed}") from None
    found = [int(value) for value in table[YEAR]]
    wanted = sorted(set(years))
    extra = sorted(set(found) - set(wanted))
    if extra:
        raise ReferenceError(f"{path.name} holds years outside the unsealed years: {extra}")
    _check_years(found, wanted, path.name)
    return {
        int(row[YEAR]): {name: float(row[name]) for name in names[1:]}
        for _, row in table.iterrows()
    }


def run(config: ReferenceConfig, splits: Splits, output: Path, fetch: Fetch) -> Totals:
    """Download, check, keep the unsealed years, and write them; nothing else reaches the disk.

    The kept years are computed here, by ``download.unsealed_years``, which refuses a test year
    even if ``Splits`` validation was bypassed: a second check where data is written, as in the
    download stage (ADR-0005). Nothing is fetched before it passes.
    """
    years = unsealed_years(splits)
    totals = parse_reference(fetch_reference(config, fetch), config, years)
    write_unsealed(totals, config, output)
    logger.info("Kept RAS0101 rows for %s in %s", sorted(totals), output)
    return totals


def main(argv: Sequence[str] | None = None) -> int:
    """Download RAS0101 and store the unsealed years' totals."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_REFERENCE_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        load_config(args.config),
        load_params().splits,
        args.output,
        make_fetch(load_sources(args.sources).http),
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
