"""DfT's published collision totals (table RAS0101), an independent check on the raw data.

The table is downloaded once, its SHA-256 is checked against the pinned value in
``ml/configs/reference_counts.yaml``, and only the rows of the unsealed years are kept. DfT
publishes one table for all years, so the downloaded file also holds the sealed test year's
national totals; the whole sheet is parsed and every other year's row is dropped as soon as the
year column is read. Those totals are never used.

Run with ``python -m goldenhour.data.reference`` (the DVC ``reference`` stage).
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from goldenhour.data.download import (
    DEFAULT_SOURCES_PATH,
    Fetch,
    load_sources,
    make_fetch,
    unsealed_years,
)
from goldenhour.params import DEFAULT_PARAMS_PATH, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "reference_counts.yaml"
DEFAULT_REFERENCE_PATH = REPO_ROOT / "data" / "reference" / "ras0101.ods"
YEAR_HEADER = "Year"


class ReferenceError(RuntimeError):
    """The reference table changed or does not have the expected layout."""


class ReferenceConfig(BaseModel):
    """``ml/configs/reference_counts.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: HttpUrl
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    verified_on: date
    sheet: str
    columns: dict[str, str] = Field(min_length=2)


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> ReferenceConfig:
    """Load the reference configuration."""
    with path.open(encoding="utf-8") as handle:
        return ReferenceConfig.model_validate(yaml.safe_load(handle))


def fetch_reference(config: ReferenceConfig, destination: Path, fetch: Fetch) -> None:
    """Download the reference table and check its pinned SHA-256.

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
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    logger.info("Reference table saved to %s (sha256 %s)", destination, digest)


def read_reference(
    path: Path, config: ReferenceConfig, years: Iterable[int]
) -> dict[int, dict[str, float]]:
    """Read the published totals of the given years.

    Args:
        path: The downloaded ODS file.
        config: Sheet name and column mapping.
        years: Years to keep; every other row is dropped unread beyond its year.

    Returns:
        ``{year: {name: value}}`` with the names from ``config.columns`` (except ``year``).

    Raises:
        ReferenceError: If the header row or a configured column is missing, or a year is absent
            or listed twice.
    """
    raw = pd.read_excel(path, sheet_name=config.sheet, header=None, engine="odf")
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
    found = [int(value) for value in body["year"]]
    duplicated = sorted({value for value in found if found.count(value) > 1})
    if duplicated:
        raise ReferenceError(f"years listed more than once in the reference table: {duplicated}")
    if set(found) != set(wanted):
        raise ReferenceError(
            f"years missing from the reference table: {sorted(set(wanted) - set(found))}"
        )
    return {
        int(row["year"]): {name: float(row[name]) for name in body.columns if name != "year"}
        for _, row in body.iterrows()
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Download and verify the reference table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_REFERENCE_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    fetch_reference(config, args.output, make_fetch(load_sources(args.sources).http))
    # Fail early if the layout changed: read the unsealed years once.
    read_reference(args.output, config, unsealed_years(load_params().splits))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
