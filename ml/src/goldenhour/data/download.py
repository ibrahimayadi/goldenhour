"""Download the STATS19 tables and the data guide, and record a SHA-256 manifest.

The 2024 test year is sealed (CLAUDE.md rule 2). DfT no longer publishes per-year files for 2019
and 2020; its only official files that contain them ("1979 - latest published year") also contain
2024. Rows are therefore filtered on the year column **while the file streams in**: only rows whose
year is in the unsealed set derived from ``params.yaml`` are ever written to disk. Rows of any other
year are discarded as they are read; they are never stored, counted or logged (ADR-0005).

The SHA-256 in the manifest covers every upstream byte, so it pins the exact DfT release. Each kept
per-year shard also gets its own SHA-256 and row count. The expected upstream hashes are pinned in
``ml/configs/data_sources.yaml`` (committed and reviewed): a file whose hash differs stops the run
unless ``--allow-new-release`` is given, because DfT revises its back series (for example the
yearly severity adjustments). The pin lives in the config rather than in the previous manifest
because DVC deletes a stage's outputs before running it.

The download fails closed: any record with the wrong number of fields or a line break inside a
field stops the run, so a stray quote cannot pull other records (possibly of a sealed year) into a
kept one.

Run with ``python -m goldenhour.data.download`` (the DVC ``download`` stage).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import functools
import hashlib
import http.client
import io
import json
import logging
import os
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Buffer, Callable, Iterable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, BinaryIO, TextIO

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, NonNegativeInt, PositiveInt

from goldenhour.params import DEFAULT_PARAMS_PATH, Splits, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_SOURCES_PATH = REPO_ROOT / "ml" / "configs" / "data_sources.yaml"
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
MANIFEST_VERSION = 1
DATA_GUIDE_NAME = "data_guide"
DATA_GUIDE_FILENAME = "data-guide.xlsx"

Fetch = Callable[[str], contextlib.AbstractContextManager[BinaryIO]]
"""Opens a URL and yields a binary stream of its body (injectable for tests)."""


class SealedYearError(RuntimeError):
    """A sealed test year would have been written to disk."""


class SourceFormatError(ValueError):
    """An upstream file does not have the expected structure."""


class IncompleteDownloadError(RuntimeError):
    """Fewer (or more) bytes arrived than the server declared in Content-Length.

    ``http.client`` reports a connection closed mid-body as an ordinary end of file when reading in
    chunks, so a truncated file would otherwise look complete (this happened on 2026-12-02: the
    vehicle file stopped after 217 MB of 1.78 GB).
    """


class ReleaseChangedError(RuntimeError):
    """An upstream file's SHA-256 differs from the one pinned in ``data_sources.yaml``."""


class HttpSettings(BaseModel):
    """HTTP client settings for the download."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    user_agent: str = Field(min_length=1)
    timeout_seconds: PositiveInt
    chunk_bytes: PositiveInt
    attempts: PositiveInt
    """Tries per file; a failed or incomplete transfer restarts that file from the beginning."""
    retry_wait_seconds: NonNegativeInt
    """Wait before try n+1 is n times this, so a network that is briefly down can come back."""


class Source(BaseModel):
    """One upstream file and the SHA-256 it is expected to have."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: HttpUrl
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    """Pinned hash of the reviewed release; ``None`` until the first complete download."""


class DataSources(BaseModel):
    """Verified upstream URLs and pinned hashes (``ml/configs/data_sources.yaml``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page: HttpUrl
    verified_on: date
    release: str
    tables: dict[str, Source] = Field(min_length=1)
    year_column: str = Field(min_length=1)
    data_guide: Source
    http: HttpSettings


class Shard(BaseModel):
    """One kept year of one table, as written to disk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    year: int
    path: str = Field(description="POSIX path relative to the raw data directory.")
    rows: int = Field(ge=0)
    sha256: str


class TableRecord(BaseModel):
    """A downloaded table: the upstream file's identity and the shards kept from it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    url: str
    retrieved_at: datetime
    sha256: str = Field(description="SHA-256 of every upstream byte.")
    bytes: int = Field(ge=0)
    shards: tuple[Shard, ...]


class FileRecord(BaseModel):
    """A file stored exactly as downloaded."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    url: str
    retrieved_at: datetime
    sha256: str
    bytes: int = Field(ge=0)
    path: str = Field(description="POSIX path relative to the raw data directory.")


class Manifest(BaseModel):
    """Provenance of everything in the raw data directory (committed as ``data/manifest.json``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest_version: int
    sources_page: str
    sources_verified_on: date
    kept_years: tuple[int, ...]
    tables: tuple[TableRecord, ...]
    files: tuple[FileRecord, ...]


class _HashingReader(io.RawIOBase):
    """Read-through wrapper that hashes and counts every byte read from ``raw``."""

    def __init__(self, raw: BinaryIO) -> None:
        self._raw = raw
        self._sha256 = hashlib.sha256()
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Buffer, /) -> int:
        view = memoryview(buffer).cast("B")
        data = self._raw.read(len(view))
        size = len(data)
        view[:size] = data
        self._sha256.update(data)
        self.bytes_read += size
        return size

    def hexdigest(self) -> str:
        return self._sha256.hexdigest()


def load_sources(path: Path = DEFAULT_SOURCES_PATH) -> DataSources:
    """Load and validate the upstream source configuration.

    Args:
        path: Location of ``data_sources.yaml``.

    Returns:
        The validated configuration.
    """
    with path.open(encoding="utf-8") as handle:
        return DataSources.model_validate(yaml.safe_load(handle))


def unsealed_years(splits: Splits) -> tuple[int, ...]:
    """Return the years that may be written to disk: training, validation and drift years.

    Args:
        splits: Validated split definition.

    Returns:
        Sorted unsealed years.

    Raises:
        SealedYearError: If any test year would be included. ``Splits`` already rejects such a
            configuration; this second check guards the seal at the point where data is written.
    """
    years = set(splits.train_years) | set(splits.validation_years) | set(splits.drift_years)
    leaked = years & set(splits.test_years)
    if leaked:
        raise SealedYearError(f"sealed test years would be downloaded: {sorted(leaked)}")
    return tuple(sorted(years))


def file_sha256(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file.

    Args:
        path: File to hash.
        chunk_bytes: Read size.

    Returns:
        Lower-case hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


_YEAR = re.compile(r"\d{4}")


def filter_rows_by_year(
    text: TextIO, year_column: str, keep_years: Iterable[int], out_dir: Path
) -> tuple[Shard, ...]:
    """Stream CSV rows from ``text`` and write only rows of ``keep_years``, one file per year.

    Rows of other years are dropped as they are read; nothing about them is stored, counted or
    logged. Every record must have exactly the header's number of fields, no line break inside a
    field, and a four-digit year, otherwise the stream is rejected (fail closed): a stray quote
    could otherwise merge later records, possibly of a sealed year, into a kept one. Error messages
    never contain record content or position.

    Args:
        text: CSV text stream with a header row.
        year_column: Name of the column holding the calendar year.
        keep_years: Years to write.
        out_dir: Directory that receives ``<year>.csv`` files (created if missing).

    Returns:
        One shard per kept year, in year order, with paths relative to ``out_dir.parent``.

    Raises:
        SourceFormatError: If the stream is empty, has no ``year_column``, has a malformed record,
            or has no record for a kept year.
    """
    reader = csv.reader(text)
    header = next(reader, None)
    if header is None:
        raise SourceFormatError("upstream file is empty")
    if year_column not in header:
        raise SourceFormatError(f"upstream header has no {year_column!r} column")
    index = header.index(year_column)
    width = len(header)
    keep = {str(year): year for year in sorted(set(keep_years))}
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {key: out_dir / f"{year}.csv" for key, year in keep.items()}
    counts = dict.fromkeys(keep, 0)
    with contextlib.ExitStack() as stack:
        writers: dict[str, Any] = {}  # csv writer objects have no public type
        for key, path in paths.items():
            handle = stack.enter_context(path.open("w", encoding="utf-8", newline=""))
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(header)
            writers[key] = writer
        for row in reader:
            if len(row) != width:
                raise SourceFormatError(f"a record has {len(row)} fields; the header has {width}")
            if any("\n" in field or "\r" in field for field in row):
                raise SourceFormatError("a record has a line break inside a field")
            year_text = row[index]
            if not _YEAR.fullmatch(year_text):
                raise SourceFormatError(f"a record's {year_column!r} is not a four-digit year")
            if year_text not in writers:
                continue
            writers[year_text].writerow(row)
            counts[year_text] += 1
    empty = [keep[key] for key, count in counts.items() if count == 0]
    if empty:
        raise SourceFormatError(f"no records for kept years {empty}")
    return tuple(
        Shard(
            year=keep[key],
            path=paths[key].relative_to(out_dir.parent).as_posix(),
            rows=counts[key],
            sha256=file_sha256(paths[key]),
        )
        for key in keep
    )


def download_table(
    name: str,
    url: str,
    *,
    fetch: Fetch,
    year_column: str,
    keep_years: Sequence[int],
    chunk_bytes: int,
    raw_dir: Path,
) -> TableRecord:
    """Stream one upstream table, keep only ``keep_years`` and hash the whole upstream file.

    Args:
        name: Table name (``collision``, ``vehicle`` or ``casualty``).
        url: Upstream URL.
        fetch: Opens ``url`` as a binary stream.
        year_column: Column holding the calendar year.
        keep_years: Unsealed years to write.
        chunk_bytes: Network read size.
        raw_dir: Directory that receives ``<name>/<year>.csv``.

    Returns:
        The table's manifest record.
    """
    retrieved_at = datetime.now(UTC)
    logger.info("Streaming %s from %s (keeping years %s)", name, url, list(keep_years))
    with fetch(url) as raw:
        declared = declared_length(raw)
        hashing = _HashingReader(raw)
        buffered = io.BufferedReader(hashing, buffer_size=chunk_bytes)
        text = io.TextIOWrapper(buffered, encoding="utf-8-sig", newline="")
        try:
            shards = filter_rows_by_year(text, year_column, keep_years, raw_dir / name)
        except (SourceFormatError, UnicodeDecodeError, csv.Error):
            # A transfer cut mid-record or mid-character looks malformed; report it as incomplete
            # (and retryable) if it is.
            _drain(buffered, chunk_bytes)
            check_complete(url, received=hashing.bytes_read, declared=declared)
            raise
        # Hash any bytes the CSV reader did not need (normally none), so the digest is complete.
        _drain(buffered, chunk_bytes)
        check_complete(url, received=hashing.bytes_read, declared=declared)
    record = TableRecord(
        name=name,
        url=url,
        retrieved_at=retrieved_at,
        sha256=hashing.hexdigest(),
        bytes=hashing.bytes_read,
        shards=shards,
    )
    logger.info("%s: %d upstream bytes, sha256 %s", name, record.bytes, record.sha256)
    for shard in shards:
        logger.info("  kept %s: %d rows", shard.path, shard.rows)
    return record


def _drain(stream: io.BufferedIOBase, chunk_bytes: int) -> None:
    while stream.read(chunk_bytes):
        pass


def download_file(
    name: str, url: str, *, fetch: Fetch, chunk_bytes: int, raw_dir: Path, filename: str
) -> FileRecord:
    """Download a file unchanged and hash it.

    Args:
        name: Manifest name of the file.
        url: Upstream URL.
        fetch: Opens ``url`` as a binary stream.
        chunk_bytes: Network read size.
        raw_dir: Directory that receives the file.
        filename: File name inside ``raw_dir``.

    Returns:
        The file's manifest record.
    """
    retrieved_at = datetime.now(UTC)
    path = raw_dir / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    with fetch(url) as raw, path.open("wb") as out:
        declared = declared_length(raw)
        for chunk in iter(lambda: raw.read(chunk_bytes), b""):
            out.write(chunk)
            digest.update(chunk)
            size += len(chunk)
        check_complete(url, received=size, declared=declared)
    logger.info("%s: %d bytes, sha256 %s", name, size, digest.hexdigest())
    return FileRecord(
        name=name,
        url=url,
        retrieved_at=retrieved_at,
        sha256=digest.hexdigest(),
        bytes=size,
        path=filename,
    )


def declared_length(response: object) -> int | None:
    """Return the Content-Length a response declared, if any."""
    headers = getattr(response, "headers", None)
    value = headers.get("Content-Length") if headers is not None else None
    if isinstance(value, str) and value.isascii() and value.isdigit():
        return int(value)
    return None


def check_complete(url: str, *, received: int, declared: int | None) -> None:
    """Fail unless the body is exactly as long as declared.

    Raises:
        IncompleteDownloadError: On a length mismatch.
    """
    if declared is None:
        logger.warning("%s declared no Content-Length; completeness cannot be checked", url)
    elif received != declared:
        raise IncompleteDownloadError(f"{url}: received {received} of {declared} bytes")


_RETRYABLE = (IncompleteDownloadError, urllib.error.URLError, http.client.HTTPException, OSError)


def with_retries[T](
    action: Callable[[], T],
    *,
    attempts: int,
    what: str,
    wait_seconds: float = 0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run ``action``, retrying transfer failures and HTTP 429/5xx, but not errors such as 404.

    Args:
        action: The download to run; it must restart from scratch when called again.
        attempts: Maximum number of tries.
        what: Description for the log.
        wait_seconds: Before try ``n + 1``, wait ``n * wait_seconds`` (a DNS failure right after
            the computer wakes resolves in seconds; immediate retries would all fail).
        sleep: Waits; injectable for tests.

    Returns:
        The result of the first successful try.
    """
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except urllib.error.HTTPError as error:
            if not _transient(error) or attempt == attempts:
                raise
            _wait(what, attempt, attempts, error, attempt * wait_seconds, sleep)
        except _RETRYABLE as error:
            if attempt == attempts:
                raise
            _wait(what, attempt, attempts, error, attempt * wait_seconds, sleep)
    raise AssertionError("unreachable")  # pragma: no cover


_TOO_MANY_REQUESTS = 429
_FIRST_SERVER_ERROR = 500


def _transient(error: urllib.error.HTTPError) -> bool:
    return error.code == _TOO_MANY_REQUESTS or error.code >= _FIRST_SERVER_ERROR


def _wait(
    what: str,
    attempt: int,
    attempts: int,
    error: BaseException,
    delay: float,
    sleep: Callable[[float], None],
) -> None:
    logger.warning(
        "%s failed (try %d of %d): %s; retrying in %g s", what, attempt, attempts, error, delay
    )
    sleep(delay)


def read_manifest(path: Path) -> Manifest:
    """Read a manifest written by :func:`write_manifest`."""
    return Manifest.model_validate_json(path.read_text(encoding="utf-8"))


def write_manifest(path: Path, manifest: Manifest) -> None:
    """Write the manifest as stable, human-readable JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=False)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(payload + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, path)  # atomic: readers see the old or the new manifest, never half


def check_pinned(name: str, observed: str, pinned: str | None, *, allow_new_release: bool) -> None:
    """Compare a downloaded file's SHA-256 with the hash pinned in ``data_sources.yaml``.

    Args:
        name: Source name, for messages.
        observed: SHA-256 of the bytes just downloaded.
        pinned: The reviewed hash, or ``None`` if none is pinned yet.
        allow_new_release: Accept a different hash (after reviewing DfT's revision notes).

    Raises:
        ReleaseChangedError: If the hashes differ and ``allow_new_release`` is false.
    """
    if pinned is None:
        logger.warning("%s: no pinned sha256; pin %s in data_sources.yaml", name, observed)
    elif observed != pinned:
        if not allow_new_release:
            raise ReleaseChangedError(
                f"{name} changed upstream: sha256 {observed}, pinned {pinned}. DfT revised its "
                "data; review the revision notes on the gov.uk page, re-run with "
                "--allow-new-release, then pin the new hash in data_sources.yaml."
            )
        logger.warning("%s: accepted new upstream release %s (pinned %s)", name, observed, pinned)


def verify_raw(manifest: Manifest, raw_dir: Path) -> list[str]:
    """Check the raw data directory: every manifest file present and unchanged, and no other.

    Args:
        manifest: Manifest to verify against.
        raw_dir: Raw data directory.

    Returns:
        Problems found (empty when everything matches).
    """
    expected = [(s.path, s.sha256) for t in manifest.tables for s in t.shards]
    expected += [(f.path, f.sha256) for f in manifest.files]
    problems = []
    for relative, sha256 in expected:
        path = raw_dir / relative
        if not path.is_file():
            problems.append(f"missing: {relative}")
        elif file_sha256(path) != sha256:
            problems.append(f"sha256 mismatch: {relative}")
    known = {relative for relative, _ in expected}
    if raw_dir.is_dir():
        for path in sorted(raw_dir.rglob("*")):
            relative = path.relative_to(raw_dir).as_posix()
            if path.is_file() and relative not in known:
                problems.append(f"unexpected: {relative}")
    return problems


def run(
    sources: DataSources,
    splits: Splits,
    *,
    raw_dir: Path,
    manifest_path: Path,
    fetch: Fetch,
    allow_new_release: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> Manifest:
    """Download every source into a staging directory, then swap it in and write the manifest.

    Args:
        sources: Verified upstream sources.
        splits: Split definition; only unsealed years are written.
        raw_dir: Final raw data directory (replaced on success).
        manifest_path: Manifest location.
        fetch: Opens a URL as a binary stream.
        allow_new_release: Accept upstream files whose hash differs from the pinned one.
        sleep: Waits between retries; injectable for tests.

    Returns:
        The new manifest.
    """
    keep_years = unsealed_years(splits)
    chunk = sources.http.chunk_bytes
    raw_dir.parent.mkdir(parents=True, exist_ok=True)
    _remove_leftovers(raw_dir)
    staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=raw_dir.parent))
    try:

        def retry[T](action: Callable[[], T], what: str) -> T:
            return with_retries(
                action,
                attempts=sources.http.attempts,
                what=what,
                wait_seconds=sources.http.retry_wait_seconds,
                sleep=sleep,
            )

        tables = []
        for name, source in sources.tables.items():
            table = retry(
                functools.partial(
                    download_table,
                    name,
                    str(source.url),
                    fetch=fetch,
                    year_column=sources.year_column,
                    keep_years=keep_years,
                    chunk_bytes=chunk,
                    raw_dir=staging,
                ),
                name,
            )
            check_pinned(name, table.sha256, source.sha256, allow_new_release=allow_new_release)
            tables.append(table)
        guide = retry(
            functools.partial(
                download_file,
                DATA_GUIDE_NAME,
                str(sources.data_guide.url),
                fetch=fetch,
                chunk_bytes=chunk,
                raw_dir=staging,
                filename=DATA_GUIDE_FILENAME,
            ),
            DATA_GUIDE_NAME,
        )
        check_pinned(
            DATA_GUIDE_NAME,
            guide.sha256,
            sources.data_guide.sha256,
            allow_new_release=allow_new_release,
        )
        manifest = Manifest(
            manifest_version=MANIFEST_VERSION,
            sources_page=str(sources.page),
            sources_verified_on=sources.verified_on,
            kept_years=keep_years,
            tables=tuple(tables),
            files=(guide,),
        )
        _swap_into_place(staging, raw_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    write_manifest(manifest_path, manifest)
    return manifest


STAGING_PREFIX = ".download-"
BACKUP_SUFFIX = ".previous"


def _remove_leftovers(raw_dir: Path) -> None:
    """Delete staging or backup directories left by a killed run (they hold unsealed years only)."""
    backup = raw_dir.with_name(raw_dir.name + BACKUP_SUFFIX)
    for leftover in [*raw_dir.parent.glob(f"{STAGING_PREFIX}*"), backup]:
        if leftover.is_dir():
            logger.warning("Removing %s left by an interrupted download", leftover)
            shutil.rmtree(leftover)


def _swap_into_place(staging: Path, raw_dir: Path) -> None:
    """Replace ``raw_dir`` by ``staging`` so that a failure never leaves neither in place.

    The old directory is renamed aside first (a rename fails as a whole, for example when a file
    inside is open on Windows), the new one is renamed in, and only then is the old one deleted.
    """
    backup = raw_dir.with_name(raw_dir.name + BACKUP_SUFFIX)
    if raw_dir.exists():
        raw_dir.rename(backup)
    try:
        staging.rename(raw_dir)
    except BaseException:
        if backup.exists():
            backup.rename(raw_dir)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def make_fetch(http: HttpSettings) -> Fetch:
    """Return a fetcher that opens HTTPS URLs with the configured user agent and timeout."""

    def fetch(url: str) -> contextlib.AbstractContextManager[BinaryIO]:
        if not url.startswith("https://"):
            raise ValueError(f"refusing non-HTTPS URL: {url}")
        # The scheme is checked above, so S310's concern (file: and custom schemes) cannot apply.
        request = urllib.request.Request(url, headers={"User-Agent": http.user_agent})  # noqa: S310
        response = urllib.request.urlopen(request, timeout=http.timeout_seconds)  # noqa: S310
        final = str(response.geturl())
        if not final.startswith("https://"):  # urllib follows redirects, also to http or ftp
            response.close()
            raise ValueError(f"refusing redirect to non-HTTPS URL: {final}")
        opened: contextlib.AbstractContextManager[BinaryIO] = response
        return opened

    return fetch


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES_PATH)
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_PATH)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument(
        "--allow-new-release",
        action="store_true",
        help="accept upstream files whose SHA-256 differs from the pin in data_sources.yaml",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="check the raw directory against the manifest without downloading",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.verify_only:
        problems = verify_raw(read_manifest(args.manifest), args.raw_dir)
        for problem in problems:
            logger.error(problem)
        if not problems:
            logger.info("Raw data matches %s", args.manifest)
        return 1 if problems else 0
    sources = load_sources(args.sources)
    run(
        sources,
        load_params(args.params).splits,
        raw_dir=args.raw_dir,
        manifest_path=args.manifest,
        fetch=make_fetch(sources.http),
        allow_new_release=args.allow_new_release,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
