"""Step 1 of the run: store the test year's rows, from the training data's release (protocol §10).

DfT publishes one file per table for every year. Each is streamed whole, and only the test year's
rows are written, by the download stage's own functions. Every byte is hashed: a file that is not
the release of ``data/manifest.json`` means that DfT has republished, and then nothing is kept.
DfT's published totals for the year (RAS0101) are fetched first. They are small, so a change there
is found before any row is stored.

The copy is complete once its record is written, last of all. Whatever a cut-off download left has
no record, so it is deleted and fetched again. A complete copy is kept, and no run fetches twice.
"""

from __future__ import annotations

import csv
import functools
import hashlib
import logging
import shutil
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from goldenhour.data.download import (
    MANIFEST_VERSION,
    DataSources,
    Fetch,
    Manifest,
    SourceFormatError,
    download_table,
    read_manifest,
    verify_raw,
    with_retries,
)
from goldenhour.data.reference import (
    ReferenceConfig,
    ReferenceError,
    fetch_reference,
    parse_reference,
)
from goldenhour.params import load_params
from goldenhour.test_run.approval import STORE
from goldenhour.test_run.run_log import Entry, Event, RunLog
from goldenhour.test_run.seal import Pass, require_pass
from goldenhour.test_run.store import StoreError, save

LOGGER = logging.getLogger(__name__)

RAW = f"{STORE}/raw"
"""The test year's rows, one file per table."""
RECORD = f"{STORE}/fetched.json"
"""What was stored. It is written last, so a copy without it is not complete."""
TRAINING_MANIFEST = "data/manifest.json"
NOT_THE_FORMAT = (SourceFormatError, UnicodeDecodeError, csv.Error)
"""What a file of another format raises, once it is known to be complete. The training data's
release has no such record, so that file is another release."""


class ReleaseError(RuntimeError):
    """DfT's files are no longer the release the models were trained on."""


class Stored(BaseModel):
    """One year's stored rows, and what DfT published about that year."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    year: int
    manifest: Manifest
    """The release's hashes, and each stored file's own hash and number of rows."""
    published: Mapping[str, float]
    """RAS0101's totals for the year."""
    published_sha256: str
    """The hash of the RAS0101 file they come from."""


class Record(BaseModel):
    """What ``RECORD`` holds: a copy, and the run that stored it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    stored: Stored


def fetch(
    given: object,
    *,
    sources: DataSources,
    published: ReferenceConfig,
    opener: Fetch,
    sleep: Callable[[float], None] = time.sleep,
) -> Stored:
    """Store the test year's rows once, and record it.

    Args:
        given: The pass.
        sources: DfT's files.
        published: DfT's table of totals.
        opener: Opens an address as a stream of bytes.
        sleep: Waits between tries.

    Returns:
        What is stored.

    Raises:
        NotApprovedError: If ``given`` is not a pass for this step.
        ReleaseError: If DfT has republished. The run is then stopped, and the owner decides.
        StoreError: If a complete copy is there but is not the one the log and the release say, or
            if this run's copy is gone.
    """
    passed = require_pass(given, at={Event.STARTED, Event.CONTINUED})
    (year,) = load_params().splits.test_years
    release = {t.name: t.sha256 for t in read_manifest(passed.repo / TRAINING_MANIFEST).tables}
    if (passed.repo / RECORD).exists():
        stored, digest = _read(passed)
        _check_release(stored, year, release, published)
        LOGGER.info("The test year is already stored, so nothing is requested")
    elif any(entry.run_id == passed.approval.run_id for entry in _fetches(passed.log)):
        raise StoreError(f"this run stored the test year, but {RECORD} is gone: the owner decides")
    else:
        try:
            stored = _download(
                passed.repo / RAW,
                year,
                release,
                sources=sources,
                published=published,
                opener=opener,
                sleep=sleep,
            )
        except (*NOT_THE_FORMAT, ReleaseError, ReferenceError) as error:
            passed.record(Event.STOPPED, reason="release_changed")
            raise ReleaseError(
                f"DfT's files are not the training data's release: {error}"
            ) from error
        record = Record(run_id=passed.approval.run_id, stored=stored)
        digest = save(passed.repo / RECORD, record.model_dump_json(indent=2).encode())
    passed.record(Event.FETCHED, record=digest, collisions=_rows(stored, "collision"))
    return stored


def stored_rows(given: object) -> Stored:
    """The stored copy, once every file in it is checked against the log.

    Raises:
        NotApprovedError: If ``given`` is not a pass for the step after the fetch.
        StoreError: If anything differs from what was fetched.
    """
    passed = require_pass(given, at={Event.FETCHED})
    stored, _ = _read(passed)
    return stored


def _fetches(log: RunLog) -> list[Entry]:
    """Every step that recorded a complete copy, of this run and of those it replaces."""
    return [entry for entry in log.entries() if entry.event is Event.FETCHED]


def _read(passed: Pass) -> tuple[Stored, str]:
    """The complete copy and its record's hash, if the log vouches for them.

    If this run has logged a copy, only that one will do. If not, the copy may be one that a
    replaced run stored and logged, or this run's own, when its process ended before that step.
    """
    content = (passed.repo / RECORD).read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    try:
        record = Record.model_validate_json(content)
    except ValidationError as error:
        raise StoreError(f"{RECORD} cannot be read: the owner decides") from error
    this_run, fetches = passed.approval.run_id, _fetches(passed.log)
    own = {entry.details["record"] for entry in fetches if entry.run_id == this_run}
    logged = own or {e.details["record"] for e in fetches if e.run_id == record.run_id}
    if logged != {digest} and (logged or record.run_id != this_run):
        raise StoreError(f"{RECORD} is not the one the run recorded: the owner decides")
    problems = verify_raw(record.stored.manifest, passed.repo / RAW)
    if problems:
        raise StoreError(f"the stored rows are not the ones fetched: {'; '.join(problems)}")
    return record.stored, digest


def _check_release(
    stored: Stored, year: int, release: Mapping[str, str], published: ReferenceConfig
) -> None:
    """Check that a copy stored earlier is of this year and of the approved release."""
    found = {table.name: table.sha256 for table in stored.manifest.tables}
    if (stored.year, found, stored.published_sha256) != (year, release, published.sha256):
        raise StoreError("the rows stored earlier are of another release: the owner decides")


def _download(
    raw: Path,
    year: int,
    release: Mapping[str, str],
    *,
    sources: DataSources,
    published: ReferenceConfig,
    opener: Fetch,
    sleep: Callable[[float], None],
) -> Stored:
    """Fetch DfT's totals, then the year's rows of every table.

    On a failure the rows are deleted. If another program holds one of the files, the next start
    deletes it.

    Raises:
        ReleaseError: If a table's file is not the training data's, or the tables differ.
        ReferenceError: If the table of totals is not the approved one.
    """

    def retry[T](action: Callable[[], T], what: str) -> T:
        return with_retries(
            action,
            attempts=sources.http.attempts,
            what=what,
            wait_seconds=sources.http.retry_wait_seconds,
            sleep=sleep,
        )

    if set(sources.tables) != set(release):
        raise ReleaseError(f"the tables are not {sorted(release)}")
    _clear(raw)
    try:
        payload = retry(functools.partial(fetch_reference, published, opener), "RAS0101")
        totals = parse_reference(payload, published, [year])[year]
        tables = []
        for name, source in sources.tables.items():
            table = retry(
                functools.partial(
                    download_table,
                    name,
                    str(source.url),
                    fetch=opener,
                    year_column=sources.year_column,
                    keep_years=(year,),
                    chunk_bytes=sources.http.chunk_bytes,
                    raw_dir=raw,
                ),
                name,
            )
            if table.sha256 != release[name]:
                raise ReleaseError(f"{name} has SHA-256 {table.sha256}, not {release[name]}")
            tables.append(table)
    except BaseException:
        shutil.rmtree(raw, ignore_errors=True)
        if raw.exists():
            LOGGER.warning("%s is still there, because another program holds a file in it", RAW)
        raise
    return Stored(
        year=year,
        manifest=Manifest(
            manifest_version=MANIFEST_VERSION,
            sources_page=str(sources.page),
            sources_verified_on=sources.verified_on,
            kept_years=(year,),
            tables=tuple(tables),
            files=(),
        ),
        published=totals,
        published_sha256=published.sha256,
    )


def _clear(raw: Path) -> None:
    if raw.exists():
        LOGGER.warning("Deleting an incomplete copy of the test year, unread")
        shutil.rmtree(raw)


def _rows(stored: Stored, table: str) -> int:
    return sum(s.rows for t in stored.manifest.tables if t.name == table for s in t.shards)
