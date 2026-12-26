"""The run's private files: written whole or not at all, and read only by their hash (ADR-0028).

They hold the test year's rows, features, outcomes and predictions, so git ignores their folder,
:data:`goldenhour.test_run.approval.STORE`, and only their SHA-256 is ever published.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import logging
import os
from collections.abc import Callable, Collection, Sequence
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger(__name__)

PARTIAL = ".partial"
"""Added to a file's name until it is complete."""
RETRY_SECONDS = 5.0
"""The wait before a write that failed is tried again."""


class StoreError(RuntimeError):
    """A private file is not the one the run wrote or the owner approved."""


def save(path: Path, content: bytes) -> str:
    """Write a file so that, after a crash, it is either complete or not there.

    Args:
        path: Where to write it.
        content: The whole file.

    Returns:
        Its SHA-256.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + PARTIAL)
    try:
        with partial.open("wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, path)
    except OSError:
        # On a full disk, half a file would take the room that the next try needs.
        with contextlib.suppress(OSError):
            partial.unlink()
        raise
    return hashlib.sha256(content).hexdigest()


def until_written[T](
    write: Callable[[], T],
    what: str,
    sleep: Callable[[float], None],
    *,
    attempts: int | None = None,
) -> T:
    """Repeat what another program or a full disk stops, such as a write or a read.

    Args:
        write: Writes the content, or does whatever else needs the file.
        what: The file, for the messages.
        sleep: Waits before the next try.
        attempts: How often to try. If omitted, until it succeeds: once scoring has begun, ending
            would leave a run that is used up without its result.

    Returns:
        What ``write`` returns.

    Raises:
        OSError: After the last attempt.
    """
    tried = 0
    while True:
        try:
            return write()
        except OSError as error:
            tried += 1
            if tried == attempts:
                raise
            LOGGER.warning(
                "%s cannot be read or written yet (%s). Free the disk or close what holds it. "
                "Do not close this window.",
                what,
                error,
            )
            sleep(RETRY_SECONDS)


def read(path: Path, sha256: str) -> bytes:
    """A file's bytes, only if they have the hash given.

    Raises:
        StoreError: If the file is missing or has another hash.
    """
    if not path.is_file():
        raise StoreError(f"{path.name} is missing")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise StoreError(f"{path.name} is not the file that was approved or written by this run")
    return content


def table_bytes(table: pd.DataFrame) -> bytes:
    """``table`` as the pipeline writes one: a Parquet file without the index."""
    buffer = io.BytesIO()
    table.to_parquet(buffer, index=False)
    return buffer.getvalue()


def read_table(
    path: Path,
    sha256: str,
    *,
    columns: Sequence[str] | None = None,
    years: Collection[int] | None = None,
) -> pd.DataFrame:
    """Read a table, only if the file's bytes have the hash given.

    Args:
        path: The Parquet file.
        sha256: The hash its bytes must have.
        columns: The columns to read; every one if omitted.
        years: The collisions' years to read; every one if omitted.

    Returns:
        The rows, by year and ``collision_index``: the order in which the frozen models scored the
        validation year.

    Raises:
        StoreError: If the file is missing or has another hash.
    """
    content = read(path, sha256)
    filters = None if years is None else [("collision_year", "in", sorted(years))]
    names = None if columns is None else list(columns)
    table = pd.read_parquet(io.BytesIO(content), columns=names, filters=filters)
    ordered = table.sort_values(["collision_year", "collision_index"], kind="stable")
    return ordered.reset_index(drop=True)
