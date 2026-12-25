"""The test run's log: what was started, and how far it got (ADR-0028).

The log has two copies. The private one is inside git's own directory, which ``git clean`` does not
empty and which every worktree of the clone shares. It is written first, and it decides. The public
one lies with the results and may lag behind after a crash; the next step completes it. No line is
ever changed, and a public copy that holds anything else stops everything.

A model scores the test year at most once because of two rules. Nothing can follow
:attr:`Event.SCORING` but its own result. And before that step is written, a file is created that
only one process can create, and that no code removes.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

from goldenhour.test_run.approval import PUBLIC_LOG, git

PRIVATE_LOG = "goldenhour-test-run.jsonl"
CLAIM = "goldenhour-test-run.scoring"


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
    SCORED = "scored"
    """Written once every prediction is saved."""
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
    Event.SCORING: frozenset({Event.SCORED}),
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

    @property
    def claim(self) -> Path:
        """The file whose creation gives one process the right to score."""
        return self.private.with_name(CLAIM)

    def entries(self) -> list[Entry]:
        """Every step recorded so far, or none if no run was ever started.

        Raises:
            RunLogError: If the private copy is missing or cannot be read, the public one holds
                anything else, a step is out of order, or scoring began without being recorded.
        """
        public = self.public.read_bytes() if self.public.exists() else b""
        if not self.private.exists():
            if self.public.exists() or self.claim.exists():
                raise RunLogError("the log's private copy is missing: the owner decides")
            return []
        text = self.private.read_bytes()
        if not text.startswith(public):
            raise RunLogError("the log's two copies differ: the owner decides")
        try:
            found = [Entry.model_validate_json(line) for line in text.splitlines()]
        except ValidationError as error:
            raise RunLogError("the run's log cannot be read: the owner decides") from error
        if not found:
            raise RunLogError("the run's log is empty: the owner decides")
        check_order(found)
        if self.claim.exists() and all(entry.event is not Event.SCORING for entry in found):
            raise RunLogError("a model may have begun to score: the owner decides")
        return found

    def add(self, event: Event, *, run_id: str, commit: str, **details: str | int) -> None:
        """Record a step in both copies, on the disk.

        Args:
            event: The step.
            run_id: The approved run.
            commit: The commit that runs.
            details: What the step is about: names, hashes and counts.

        Raises:
            RunLogError: If the step may not follow the last one, or another process has just
                started the run or begun to score.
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
        line = (entry.model_dump_json() + "\n").encode()
        try:
            if event is Event.SCORING:
                _append(self.claim, line, new=True)
            _append(self.private, line, new=not found)
        except FileExistsError as error:
            raise RunLogError(f"another process has just {event} the run") from error
        published = len(self.public.read_bytes()) if self.public.exists() else 0
        _append(self.public, self.private.read_bytes()[published:], new=False)


def _append(path: Path, text: bytes, *, new: bool) -> None:
    """Add ``text`` to a file and wait until it is on the disk; ``new`` refuses an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb" if new else "ab") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
