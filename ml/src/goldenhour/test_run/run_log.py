"""The test run's log: what was started, and how far it got (ADR-0028).

The log has two copies, one with the results and one inside git's own directory, which ``git clean``
does not empty and which every worktree of the clone shares. Each step is added to both before it
begins. No line is ever changed, and copies that differ stop everything.

The order of the steps is what makes the evaluation happen once: nothing can follow ``scoring`` but
its own result, so a model never scores the test year a second time.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, ValidationError

from goldenhour.test_run.approval import RESULTS_DIR, git

PUBLIC_LOG = f"{RESULTS_DIR}/log.jsonl"
PRIVATE_LOG = "goldenhour-test-run.jsonl"


class RunLogError(RuntimeError):
    """The log cannot be trusted, or the step may not follow the last one."""


class Event(StrEnum):
    """A step of the run."""

    STARTED = "started"
    CONTINUED = "continued"
    FETCHED = "fetched"
    SCORING = "scoring"
    SCORED = "scored"
    MEASURED = "measured"
    STOPPED = "stopped"
    """Ended by a check, for the owner to decide. Nothing may follow."""


BEFORE_SCORING = frozenset({Event.STARTED, Event.CONTINUED, Event.FETCHED})
"""The steps after which no model has seen the test year, so the run may continue."""
FOLLOWS: Mapping[Event | None, frozenset[Event]] = {
    None: frozenset({Event.STARTED}),
    Event.STARTED: frozenset({Event.FETCHED, Event.CONTINUED, Event.STOPPED}),
    Event.CONTINUED: frozenset({Event.FETCHED, Event.CONTINUED, Event.STOPPED}),
    Event.FETCHED: frozenset({Event.SCORING, Event.CONTINUED, Event.STOPPED}),
    Event.SCORING: frozenset({Event.SCORED}),
    Event.SCORED: frozenset({Event.MEASURED}),
    Event.MEASURED: frozenset(),
    Event.STOPPED: frozenset(),
}
"""Each step, and the steps that may come next."""


class Entry(BaseModel):
    """One line of the log."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event: Event
    at: AwareDatetime
    run_id: str
    commit: str
    details: Mapping[str, str | int]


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
            RunLogError: If a copy is missing, the copies differ, a line cannot be read, the lines
                are of several runs, or a step does not follow the one before.
        """
        if not self.public.exists() and not self.private.exists():
            return []
        if not (self.public.is_file() and self.private.is_file()):
            raise RunLogError("one copy of the run's log is missing: the owner decides")
        text = self.private.read_bytes()
        if self.public.read_bytes() != text:
            raise RunLogError("the two copies of the run's log differ: the owner decides")
        try:
            found = [Entry.model_validate_json(line) for line in text.splitlines()]
        except ValidationError as error:
            raise RunLogError("the run's log cannot be read: the owner decides") from error
        last: Event | None = None
        for entry in found:
            if entry.event not in FOLLOWS[last]:
                raise RunLogError(f"the run's log has {entry.event} after {last}")
            last = entry.event
        if len({entry.run_id for entry in found}) != 1:
            raise RunLogError("the run's log is empty, or holds several runs")
        return found

    def last(self) -> Event | None:
        """The last step recorded, or ``None`` if no run was ever started."""
        found = self.entries()
        return found[-1].event if found else None

    def add(self, event: Event, *, run_id: str, commit: str, **details: str | int) -> None:
        """Record a step in both copies, on the disk, before it begins.

        Args:
            event: The step.
            run_id: The approved run.
            commit: The commit that runs.
            details: What the step is about. The log is published: hashes and counts only.

        Raises:
            RunLogError: If the step may not follow the last one, belongs to another run, or
                another process started a run in the meantime.
        """
        found = self.entries()
        last = found[-1].event if found else None
        if event not in FOLLOWS[last]:
            raise RunLogError(f"{event} may not follow {last or 'nothing'}")
        if found and found[-1].run_id != run_id:
            raise RunLogError(f"the log is of the run {found[-1].run_id}, not {run_id}")
        entry = Entry(
            event=event,
            at=datetime.now(UTC).replace(microsecond=0),
            run_id=run_id,
            commit=commit,
            details=details,
        )
        line = (entry.model_dump_json() + "\n").encode()
        for path in (self.private, self.public):
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with path.open("ab" if found else "xb") as handle:
                    handle.write(line)
                    handle.flush()
                    os.fsync(handle.fileno())
            except FileExistsError as error:
                raise RunLogError("another process has just started the run") from error
