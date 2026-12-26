"""The test run's log: what was started, and how far it got (ADR-0028).

The log has two copies. The private one is a folder inside git's own directory, which ``git clean``
does not empty and which every worktree of the clone shares. Each step is a numbered file there. It
is written first, and it decides. The public copy, one file with a line per step, lies with the
results and may lag behind after a crash; the next step completes it, and :meth:`RunLog.complete`
does before anything is published. No step is ever changed, and a public copy that says anything
else stops everything.

A model scores the test year at most once because of two rules. Nothing can follow
:attr:`Event.SCORING` but its own result, and only one process can create a step's file.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, BinaryIO, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

from goldenhour.test_run.approval import PUBLIC_LOG, git

LOGGER = logging.getLogger(__name__)

PRIVATE_LOG = "goldenhour-test-run"


class RunLogError(RuntimeError):
    """The log cannot be trusted, or the step may not follow the last one."""


class Event(StrEnum):
    """A step of the run."""

    STARTED = "started"
    """Written before the first request to DfT."""
    CONTINUED = "continued"
    """Written before an interrupted run goes on."""
    FETCHED = "fetched"
    """Written once the test year's rows are stored and checked."""
    STOPPED = "stopped"
    """A check failed before scoring. Only a new approval that replaces this run may follow."""
    SCORING = "scoring"
    """Written before any model sees the test year."""
    PREDICTED = "predicted"
    """Written once both years' predictions are saved. S4b's are not yet."""
    SCORED = "scored"
    """Written once every prediction is saved, S4b's included."""
    MEASURED = "measured"
    """Written once the metrics are computed from the saved predictions, each time they are."""


BEFORE_SCORING = frozenset({Event.STARTED, Event.CONTINUED, Event.FETCHED})
"""The steps after which no model has seen the test year, so the run may continue."""
REPLACEABLE = BEFORE_SCORING | {Event.STOPPED}
"""The steps after which a newly approved run may replace this one."""
FOLLOWS: Mapping[Event, frozenset[Event]] = {
    Event.STARTED: frozenset({Event.CONTINUED, Event.FETCHED, Event.STOPPED}),
    Event.CONTINUED: frozenset({Event.CONTINUED, Event.FETCHED, Event.STOPPED}),
    Event.FETCHED: frozenset({Event.CONTINUED, Event.SCORING, Event.STOPPED}),
    Event.STOPPED: frozenset(),
    Event.SCORING: frozenset({Event.PREDICTED}),
    Event.PREDICTED: frozenset({Event.SCORED}),
    Event.SCORED: frozenset({Event.MEASURED}),
    Event.MEASURED: frozenset({Event.MEASURED}),
}
"""Each step, and the steps of the same run that may come next."""

Name = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,39}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Count = Annotated[int, Field(strict=True, ge=0, le=9_999_999)]


class Entry(BaseModel):
    """One line of the log. It is published, so its details are names, hashes and counts only."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event: Event
    at: AwareDatetime
    run_id: str
    commit: str
    details: Mapping[Name, Digest | Name | Count]

    def line(self) -> bytes:
        """The entry as it is written, in both copies."""
        return (self.model_dump_json() + "\n").encode()


def check_order(entries: Sequence[Entry]) -> None:
    """Check that every step may follow the one before.

    A run's steps follow :data:`FOLLOWS`, on one commit. Only the measuring may run on a later
    commit, after a correction (protocol §10). Another run may start only if no model had begun
    to score.

    Raises:
        RunLogError: At the first step out of order.
    """
    runs: set[str] = set()
    previous: Entry | None = None
    for entry in entries:
        if entry.event is Event.STARTED:
            allowed = previous is None or previous.event in REPLACEABLE
            allowed = allowed and entry.run_id not in runs
            runs.add(entry.run_id)
        else:
            allowed = (
                previous is not None
                and entry.event in FOLLOWS[previous.event]
                and entry.run_id == previous.run_id
                and (entry.event is Event.MEASURED or entry.commit == previous.commit)
            )
        if not allowed:
            last = f"{previous.event} of {previous.run_id}" if previous else "nothing"
            raise RunLogError(f"{entry.event} of {entry.run_id} may not follow {last}")
        previous = entry


@dataclass(frozen=True)
class RunLog:
    """The log's two copies."""

    public: Path
    private: Path

    @classmethod
    def of(cls, repo: Path) -> Self:
        """The log of ``repo``'s run."""
        # Relative to the repository in its main worktree, absolute in another.
        common = repo / git(repo, "rev-parse", "--git-common-dir").strip()
        return cls(public=repo / PUBLIC_LOG, private=common / PRIVATE_LOG)

    def entries(self) -> list[Entry]:
        """Every step recorded so far, or none if no run was ever started.

        Raises:
            RunLogError: If a step is missing, cannot be read or is out of order, or the public
                copy says anything else.
        """
        public = self._published()
        steps = sorted(self.private.iterdir()) if self.private.exists() else []
        if not steps and not self.public.exists():
            return []
        if not steps or steps != [self._step(number) for number in range(len(steps))]:
            raise RunLogError(
                "a step is missing from the log's private copy, or another file is there: "
                "the owner decides"
            )
        text = [step.read_bytes() for step in steps]
        try:
            found = [Entry.model_validate_json(line) for line in text]
        except ValidationError as error:
            raise RunLogError("the run's log cannot be read: the owner decides") from error
        if text != [entry.line() for entry in found]:
            raise RunLogError("the run's log was changed: the owner decides")
        if not b"".join(text).startswith(public):
            raise RunLogError("the log's two copies differ: the owner decides")
        check_order(found)
        return found

    def _step(self, number: int) -> Path:
        return self.private / f"{number:04d}.json"

    def add(self, event: Event, *, run_id: str, commit: str, **details: str | int) -> None:
        """Record a step in both copies, on the disk.

        If the public copy cannot be written, it lags behind: the step is recorded all the same.

        Args:
            event: The step.
            run_id: The approved run.
            commit: The commit that runs.
            details: What the step is about: names, hashes and counts.

        Raises:
            RunLogError: If the step may not follow the last one, or another process has just
                recorded a step.
            OSError: If the private copy cannot be written. Nothing is recorded then.
            ValueError: If a detail is not one that may be published.
        """
        found = self.entries()
        entry = Entry(
            event=event,
            at=datetime.now(UTC).replace(microsecond=0),
            run_id=run_id,
            commit=commit,
            details=details,
        )
        check_order([*found, entry])
        self.private.mkdir(parents=True, exist_ok=True)
        try:
            _create(self._step(len(found)), entry.line())
        except FileExistsError as error:
            raise RunLogError("another process has just recorded a step of the run") from error
        try:
            self._write_public([*found, entry])
        except OSError:
            LOGGER.warning("%s could not be written; the next step completes it", PUBLIC_LOG)

    def complete(self) -> bytes:
        """Give the public copy every step of the private one, and check that they are the same.

        Returns:
            What both copies hold.

        Raises:
            RunLogError: If the copies differ, or the log cannot be trusted.
            OSError: If the public copy cannot be written, for example while another program holds
                it. Nothing is lost, and it can be tried again.
        """
        found = self.entries()
        text = b"".join(entry.line() for entry in found)
        if found and self._published() != text:
            self._write_public(found)
        if not found or self._published() != text:
            raise RunLogError("the log's two copies differ: the owner decides")
        return text

    def _published(self) -> bytes:
        return self.public.read_bytes() if self.public.exists() else b""

    def _write_public(self, entries: Sequence[Entry]) -> None:
        self.public.parent.mkdir(parents=True, exist_ok=True)
        with self.public.open("wb") as handle:
            _write(handle, b"".join(entry.line() for entry in entries))


def _create(path: Path, text: bytes) -> None:
    """Write a file that must not exist yet, or leave none: half a step would damage the log.

    If the file cannot be deleted either, the half step stays, and the log says that it is damaged.

    Raises:
        FileExistsError: If the file exists. It is another process's, and stays as it is.
    """
    handle = path.open("xb")
    try:
        with handle:
            _write(handle, text)
    except BaseException:
        path.unlink()
        raise


def _write(handle: BinaryIO, text: bytes) -> None:
    """Write, and wait until the bytes are on the disk."""
    handle.write(text)
    handle.flush()
    os.fsync(handle.fileno())
