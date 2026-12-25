"""The only way to the test year: a pass, given once every check has passed (ADR-0028).

:func:`open_seal` checks the approval, the checkout, the files, the environment and the log. It
then asks the owner to type a sentence, records the start, and returns a :class:`Pass`. A function
that can reach the test year takes that pass and gives it to :func:`require_pass` first. Nothing
here contacts DfT.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

from goldenhour.test_run import approval as approvals
from goldenhour.test_run.approval import Approval, NotApprovedError
from goldenhour.test_run.run_log import BEFORE_SCORING, Event, RunLog

CI_VARIABLES = ("CI", "GITHUB_ACTIONS")

_issued: list[Pass] = []
"""The passes :func:`open_seal` gave in this process."""


class Pass:
    """The proof, within this process, that every check passed. Only :func:`open_seal` gives one."""

    __slots__ = ("approval", "commit", "log")

    approval: Approval
    commit: str
    log: RunLog

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Refuse subclasses, which could skip the checks."""
        raise TypeError("a Pass cannot be subclassed")

    def __init__(self) -> None:
        """Refuse: a pass is not made, it is given.

        Raises:
            NotApprovedError: Always.
        """
        raise NotApprovedError("only open_seal gives a pass to the test year")

    def record(self, event: Event, **details: str | int) -> None:
        """Record a step of this run, before it begins."""
        self.log.add(event, run_id=self.approval.run_id, commit=self.commit, **details)


def require_pass(given: object) -> Pass:
    """Return ``given`` if it is a pass from :func:`open_seal` in this process.

    Raises:
        NotApprovedError: If it is anything else, a copy of a pass included.
    """
    for issued in _issued:
        if given is issued:
            return issued
    raise NotApprovedError("the test year is sealed: this is not a pass from open_seal")


def sentence(run_id: str) -> str:
    """What the owner types to start or continue the run."""
    return f"evaluate the test year once: {run_id}"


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
        The pass that every function reaching the test year requires.

    Raises:
        NotApprovedError: If any check fails or the sentence is not the one asked for.
        RunLogError: If the log cannot be trusted.
    """
    if any(environ.get(name) for name in CI_VARIABLES):
        raise NotApprovedError("the test year is never evaluated in CI")
    if not at_terminal:
        raise NotApprovedError("the owner starts the run, at a terminal")
    approval = approvals.read_approval(repo)
    commit = approvals.check_commit(repo, approval)
    log = RunLog.of(repo)
    last = log.last()
    if continuing:
        if last not in BEFORE_SCORING:
            raise NotApprovedError(f"no run to continue: the last step is {last or 'none'}")
        if {(e.run_id, e.commit) for e in log.entries()} != {(approval.run_id, commit)}:
            raise NotApprovedError("the run that was interrupted is not the approved one")
    else:
        if last is not None:
            raise NotApprovedError(f"a run was already started: its last step is {last}")
        approvals.check_no_results(repo)
    approvals.check_working_copy(repo)
    approvals.check_versions(approval)
    approvals.check_files(repo, approval)
    expected = sentence(approval.run_id)
    try:
        typed = ask(f"This run cannot be repeated. To go on, type: {expected}\n> ")
    except EOFError as error:
        raise NotApprovedError("nobody confirmed the run") from error
    if typed != expected:
        raise NotApprovedError("the run was not confirmed")
    given = object.__new__(Pass)
    given.approval, given.commit, given.log = approval, commit, log
    given.record(Event.CONTINUED if continuing else Event.STARTED)
    _issued.append(given)
    return given
