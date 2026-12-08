"""When each police force adopted injury-based severity reporting (DfT, Table 2).

Police forces record casualty severity under two regimes: injury-based systems (CRASH, COPA or
others), where the officer records the injury and the system derives the severity, and the older
system, where the officer judges the severity. DfT's "Guide to severity adjustments for reported
road casualties, Great Britain" lists in its Table 2 each force's system and the month it adopted
it. This module reads that table by code and maps it onto the data guide's ``police_force`` codes.

The page's HTML changes on every request, but the table does not: the table is written as a
canonical CSV, and that CSV's SHA-256 is pinned in ``ml/configs/reporting_systems.yaml``. A change
to the table stops the ``reporting_systems`` stage until it is reviewed.

DfT calls the dates indicative (forces may phase a system in). The EDA checks them against the
record-level flag and against the records DfT itself adjusts, per force-year and month by month
around each adoption date; both checks are DfT's own data, and they do not always agree with the
dates. The whole adoption month counts as injury-based.

Reading a published table from an HTML page deviates from the spec's "no scraping" non-goal; see
ADR-0010.

Run with ``python -m goldenhour.data.reporting_systems`` (the DVC ``reporting_systems`` stage).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import logging
from collections.abc import Mapping, Sequence
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from goldenhour.data.codebook import Codebook
from goldenhour.data.download import DEFAULT_SOURCES_PATH, Fetch, load_sources, make_fetch
from goldenhour.params import DEFAULT_PARAMS_PATH

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "reporting_systems.yaml"
DEFAULT_TABLE_PATH = REPO_ROOT / "data" / "reference" / "reporting_systems.csv"
COLUMNS = ("force", "system", "adopted")
"""Columns of the canonical table: Table 2's force name, system, and adoption month (YYYY-MM)."""


class ReportingSystemsError(RuntimeError):
    """The table changed, or does not match the data guide's police forces."""


class ReportingSystemsConfig(BaseModel):
    """``ml/configs/reporting_systems.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: HttpUrl
    verified_on: date
    header: tuple[str, str, str]
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    force_aliases: dict[str, str] = Field(default_factory=dict)
    """Table 2 name -> the data guide's ``police_force`` label, where they differ."""
    merged_forces: dict[str, str] = Field(default_factory=dict)
    """Data guide label of a former force -> the Table 2 force it now belongs to."""
    not_adopted: tuple[str, ...] = ()
    """Data guide labels of forces that Table 2 does not list: no injury-based system yet."""


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> ReportingSystemsConfig:
    """Load ``reporting_systems.yaml``."""
    with path.open(encoding="utf-8") as handle:
        return ReportingSystemsConfig.model_validate(yaml.safe_load(handle))


class _Tables(HTMLParser):
    """Collect the text of every table cell, as tables of rows of cells."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self.tables[-1].append([])
        elif tag in ("td", "th") and self.tables and self.tables[-1]:
            self._cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._cell is not None:
            self.tables[-1][-1].append(" ".join("".join(self._cell).split()))
            self._cell = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def parse_table(page: str, header: Sequence[str]) -> pd.DataFrame:
    """Find the table with the given header and return it in canonical form.

    Args:
        page: The HTML page.
        header: The exact header row of Table 2.

    Returns:
        One row per force with ``force``, ``system`` and ``adopted`` (``YYYY-MM``).

    Raises:
        ReportingSystemsError: If no table, or more than one, has the header; or a row is
            malformed, a date cannot be read, or a force is listed twice.
    """
    parser = _Tables()
    parser.feed(page)
    found = [table for table in parser.tables if table and table[0] == list(header)]
    if len(found) != 1:
        raise ReportingSystemsError(f"expected one table with header {list(header)}")
    rows = found[0][1:]
    if not rows or any(len(row) != len(COLUMNS) for row in rows):
        raise ReportingSystemsError("the adoption table is empty or has malformed rows")
    table = pd.DataFrame(rows, columns=list(COLUMNS))
    months = pd.to_datetime(table["adopted"], format="%B %Y", errors="coerce")
    if months.isna().any():
        raise ReportingSystemsError(
            f"unreadable adoption dates: {table.loc[months.isna(), 'adopted'].tolist()}"
        )
    table["adopted"] = months.dt.strftime("%Y-%m")
    if table["force"].duplicated().any():
        raise ReportingSystemsError("a force is listed twice in the adoption table")
    return table


def canonical_csv(table: pd.DataFrame) -> bytes:
    """The table as UTF-8 CSV with LF line endings, in Table 2's row order."""
    buffer = io.StringIO()
    table.loc[:, list(COLUMNS)].to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue().encode("utf-8")


def fetch_table(config: ReportingSystemsConfig, destination: Path, fetch: Fetch) -> pd.DataFrame:
    """Download the guide, read Table 2, check its pinned SHA-256 and save it.

    Raises:
        ReportingSystemsError: If the table's hash differs from the pinned one.
    """
    with fetch(str(config.url)) as response:
        page = response.read().decode("utf-8")
    table = parse_table(page, config.header)
    payload = canonical_csv(table)
    digest = hashlib.sha256(payload).hexdigest()
    if digest != config.sha256:
        raise ReportingSystemsError(
            f"DfT's adoption table changed: sha256 {digest}, pinned {config.sha256}. Review the "
            "new table, then update reporting_systems.yaml."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    logger.info("Adoption table (%d forces) saved to %s", len(table), destination)
    return table


def read_table(config: ReportingSystemsConfig, path: Path = DEFAULT_TABLE_PATH) -> pd.DataFrame:
    """Read the saved canonical table, after checking it is the pinned one.

    Raises:
        ReportingSystemsError: If the file differs from the pin (for example a hand edit:
            reviewed overrides belong in ``reporting_systems.yaml``).
    """
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != config.sha256:
        raise ReportingSystemsError(
            f"{path} does not match the pinned table (sha256 {digest}); rerun the stage"
        )
    return pd.read_csv(io.BytesIO(payload), dtype=str, keep_default_na=False)


def adoption_by_force_code(
    table: pd.DataFrame, codebook: Codebook, config: ReportingSystemsConfig
) -> dict[str, tuple[str, date | None]]:
    """Map every ``police_force`` code of the data guide to its force and adoption month.

    Args:
        table: The canonical adoption table.
        codebook: The data guide, for the ``police_force`` labels.
        config: Name aliases, merged forces and forces without an injury-based system.

    Returns:
        ``{code: (force name, first day of the adoption month or None)}``. Merged forces take
        the name and date of the force they belong to.

    Raises:
        ReportingSystemsError: If a guide label is not accounted for, or a Table 2 force matches
            no guide label: each must be reviewed rather than guessed.
    """
    names = [config.force_aliases.get(str(force), str(force)) for force in table["force"]]
    if len(set(names)) != len(names):
        raise ReportingSystemsError("two Table 2 rows map to the same force")
    adopted = {
        name: date.fromisoformat(f"{month}-01")
        for name, month in zip(names, table["adopted"], strict=True)
    }
    listed_twice = sorted(set(adopted) & set(config.not_adopted))
    if listed_twice:
        raise ReportingSystemsError(f"forces both in Table 2 and not adopted: {listed_twice}")
    labels = codebook.field("collision", "police_force").codes
    mapped: dict[str, tuple[str, date | None]] = {}
    unknown = []
    for code, label in labels.items():
        force = config.merged_forces.get(label, label)
        if force in adopted:
            mapped[code] = (force, adopted[force])
        elif force in config.not_adopted:
            mapped[code] = (force, None)
        else:
            unknown.append(label)
    unmatched = sorted(set(adopted) - {force for force, _ in mapped.values()})
    if unknown or unmatched:
        raise ReportingSystemsError(
            f"police forces not accounted for: guide labels {sorted(unknown)}, "
            f"Table 2 forces {unmatched}"
        )
    return mapped


def harmonised_force_codes(codebook: Codebook, config: ReportingSystemsConfig) -> dict[str, str]:
    """Map every ``police_force`` code of the data guide to the code of the force it is now.

    The eight former Scottish forces (codes 91-98, used in 2019) map to Police Scotland's code;
    every other code maps to itself. ``merged_forces`` is the same list the regime uses.

    Raises:
        ReportingSystemsError: If two codes share a label, or a merged force's successor is not
            a label of the guide.
    """
    labels = codebook.field("collision", "police_force").codes
    code_of = {label: code for code, label in labels.items()}
    if len(code_of) != len(labels):
        raise ReportingSystemsError("two police_force codes share a label in the data guide")
    successors = sorted(set(config.merged_forces.values()) - set(code_of))
    if successors:
        raise ReportingSystemsError(f"merged forces' successors not in the guide: {successors}")
    return {code: code_of[config.merged_forces.get(label, label)] for code, label in labels.items()}


def injury_based_period(
    collisions: pd.DataFrame, adoption: Mapping[str, tuple[str, date | None]]
) -> pd.Series:
    """Whether each collision falls on or after its force's adoption month.

    Args:
        collisions: Rows with ``police_force`` and ``date`` (``dd/mm/yyyy``).
        adoption: From :func:`adoption_by_force_code`.

    Returns:
        A boolean Series aligned with ``collisions``.

    Raises:
        ReportingSystemsError: If a ``police_force`` code is not in ``adoption``.
    """
    unknown = sorted(set(collisions["police_force"]) - set(adoption))
    if unknown:
        raise ReportingSystemsError(f"police_force codes without a regime: {unknown}")
    starts = pd.to_datetime(
        collisions["police_force"].map(
            {code: start.isoformat() for code, (_, start) in adoption.items() if start is not None}
        ),
        format="%Y-%m-%d",
    )
    dates = pd.to_datetime(collisions["date"], format="%d/%m/%Y")
    after: pd.Series = (dates >= starts).fillna(False)
    return after.astype(bool)


def main(argv: Sequence[str] | None = None) -> int:
    """Download Table 2 and check it against the pin."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_TABLE_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    fetch_table(load_config(args.config), args.output, make_fetch(load_sources(args.sources).http))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
