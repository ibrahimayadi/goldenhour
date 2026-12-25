"""This package's only way to the test year: a pass, given once every check passed (ADR-0028).

:func:`open_seal` checks the person, the approval, the checkout and the log. It then asks the owner
to type a sentence, records the start, and returns a :class:`Pass`. Every function of this package
that can reach the test year takes that pass and gives it to :func:`require_pass` first. Nothing in
this module contacts DfT.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path

from goldenhour.params import Splits
from goldenhour.test_run.approval import (
    STORE,
    Approval,
    NotApprovedError,
    check_replacement,
    verify,
)
from goldenhour.test_run.run_log import BEFORE_SCORING, REPLACEABLE, Entry, Event, RunLog

CI_VARIABLES = ("CI", "GITHUB_ACTIONS")

_issued: list[Pass] = []
"""The passes :func:`open_seal` gave in this process."""


class Pass:
    """The proof, within this process, that every check passed. Only :func:`open_seal` gives one."""

    __slots__ = ("approval", "commit", "log", "repo")

    approval: Approval
    commit: str
    log: RunLog
    repo: Path

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Refuse subclasses, which could skip the checks."""
        raise TypeError("a Pass cannot be subclassed")

    def __init__(self) -> None:
        """Refuse: a pass is not made, it is given.

        Raises:
            NotApprovedError: Always.
        """
        raise NotApprovedError("only open_seal gives a pass to the test year")

    def __setattr__(self, name: str, value: object) -> None:
        """Refuse every change: a pass stays as it was given."""
        raise AttributeError("a Pass cannot be changed")

    def record(self, event: Event, **details: str | int) -> None:
        """Record a step of this run.

        The fetch takes about an hour, so every check is made again before scoring is recorded.

        Raises:
            NotApprovedError: If scoring would begin and anything is no longer as approved.
            RunLogError: If the step may not follow the last one.
        """
        if event is Event.SCORING and verify(self.repo) != (self.approval, self.commit):
            raise NotApprovedError("the approval changed after the run started")
        self.log.add(event, run_id=self.approval.run_id, commit=self.commit, **details)


def require_pass(given: object, *, at: Collection[Event]) -> Pass:
    """Return ``given`` if it is a pass from :func:`open_seal` in this process, at the right step.

    Args:
        given: What the caller holds.
        at: The steps after which the calling function may run.

    Raises:
        NotApprovedError: If ``given`` is anything else, a copy of a pass included, or the run's
            last step is not one of ``at``.
        RunLogError: If the log cannot be trusted.
    """
    for issued in _issued:
        if given is issued:
            last = issued.log.entries()[-1]
            if last.run_id != issued.approval.run_id or last.event not in at:
                raise NotApprovedError(f"not at this step of the run: {last.event}")
            return issued
    raise NotApprovedError("the test year is sealed: this is not a pass from open_seal")


def allow(year: int, given: object, *, splits: Splits, at: Collection[Event]) -> None:
    """Refuse every year but the validation year, unless ``given`` is a pass at the right step.

    The run's own code scores the validation year once before STOP 1, to compare the scores with the
    saved ones (ADR-0028, choice 4). The drift year is scored only in the run, so it needs the pass
    as well.

    Args:
        year: The year that the calling function was asked for.
        given: What the caller holds.
        splits: The split definition.
        at: The steps after which the calling function may run.

    Raises:
        NotApprovedError: As :func:`require_pass`, for any other year.
        RunLogError: If the log cannot be trusted.
    """
    if year not in splits.validation_years:
        require_pass(given, at=at)


def sentence(run_id: str) -> str:
    """What the owner types to start or continue the run."""
    return f"evaluate the test year once: {run_id}"


def _first_step(
    repo: Path, found: Sequence[Entry], approval: Approval, commit: str, *, continuing: bool
) -> Event:
    """How the approved run may begin, given the log.

    Raises:
        NotApprovedError: If it may not.
    """
    if not found:
        if continuing or approval.replaces is not None:
            raise NotApprovedError("no run was started, so none can be continued or replaced")
        if (repo / STORE).exists():
            raise NotApprovedError(f"no run was started, but {STORE} exists: the owner decides")
        return Event.STARTED
    last = found[-1]
    if continuing:
        if last.event not in BEFORE_SCORING:
            raise NotApprovedError(f"the run cannot continue: its last step is {last.event}")
        if (last.run_id, last.commit) != (approval.run_id, commit):
            raise NotApprovedError("the run that was interrupted is not the approved one")
        return Event.CONTINUED
    if last.event not in REPLACEABLE or approval.replaces != last.run_id:
        raise NotApprovedError(f"a run was already started: its last step is {last.event}")
    check_replacement(repo, approval, last.commit)
    return Event.STARTED


def open_seal(
    repo: Path,
    *,
    environ: Mapping[str, str],
    at_terminal: bool,
    ask: Callable[[str], str],
    continuing: bool = False,
) -> Pass:
    """Check everything, ask the owner, record the start and give the pass.

    Args:
        repo: The repository.
        environ: The environment variables.
        at_terminal: Whether a person can read and type.
        ask: Shows a prompt and returns what was typed.
        continuing: Whether to go on with an approved run that was interrupted before scoring.

    Returns:
        The pass that every function of this package reaching the test year requires.

    Raises:
        NotApprovedError: If any check fails or the sentence is not the one asked for.
        RunLogError: If the log cannot be trusted.
    """
    if any(environ.get(name) for name in CI_VARIABLES):
        raise NotApprovedError("the test year is never evaluated in CI")
    if not at_terminal:
        raise NotApprovedError("the owner starts the run, at a terminal such as PowerShell's")
    log = RunLog.of(repo)
    found = log.entries()
    approval, commit = verify(repo)
    event = _first_step(repo, found, approval, commit, continuing=continuing)
    expected = sentence(approval.run_id)
    try:
        typed = ask(f"This run cannot be repeated. To go on, type: {expected}\n> ")
    except EOFError as error:
        raise NotApprovedError("nobody confirmed the run") from error
    if typed != expected:
        raise NotApprovedError("the run was not confirmed")
    given = object.__new__(Pass)
    parts = {"approval": approval, "commit": commit, "log": log, "repo": repo}
    for name, value in parts.items():
        object.__setattr__(given, name, value)
    given.record(event)
    _issued.append(given)
    return given
