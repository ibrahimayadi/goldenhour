"""The test run's command, which the owner starts in PowerShell (ADR-0028, choice 2).

``python -m goldenhour.test_run`` with one of:

* ``files``: print the list that STOP 1 approves.
* ``rehearse``: score the validation year again, and compare. Only when the owner says so.
* ``run``: evaluate the test year, once, and publish the results.
* ``continue``: go on with an approved run that was interrupted before scoring.
* ``measure``: compute, check and publish the metrics again, from the saved predictions.

Before STOP 1 is approved, ``run`` and ``continue`` stop at their first check: the approval is a
file that does not exist.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from http.client import HTTPException
from pathlib import Path

import goldenhour
from goldenhour.data import reference
from goldenhour.data.download import IncompleteDownloadError, load_sources, make_fetch
from goldenhour.evaluation import baseline_thresholds, lightgbm_validation
from goldenhour.features.allowlist import LeakageError
from goldenhour.features.table import FeatureBuildError
from goldenhour.models.frozen_files import FrozenFileError
from goldenhour.test_run import fetch, files, launch, prepare, publish, rehearse, score, seal
from goldenhour.test_run.approval import STORE, NotApprovedError
from goldenhour.test_run.check import CheckError
from goldenhour.test_run.measure import MeasureError
from goldenhour.test_run.run_log import BEFORE_SCORING, Event, RunLog, RunLogError
from goldenhour.test_run.shifts import ShiftError
from goldenhour.test_run.store import StoreError

LOGGER = logging.getLogger(__name__)

EXPECTED = (
    NotApprovedError,
    RunLogError,
    IncompleteDownloadError,
    HTTPException,
    fetch.ReleaseError,
    StoreError,
    prepare.ContractsFailedError,
    FeatureBuildError,
    LeakageError,
    ShiftError,
    score.ScoringError,
    baseline_thresholds.StageError,
    lightgbm_validation.StageError,
    FrozenFileError,
    MeasureError,
    CheckError,
    publish.PublishError,
    rehearse.RehearsalError,
    OSError,
)
"""What stops the command with a message of its own. Anything else is a mistake in the code."""
NEXT: Mapping[Event, str] = {
    **dict.fromkeys(
        BEFORE_SCORING,
        "No model has seen the test year. Once the cause is gone, the same run can go on, with "
        "'continue'.",
    ),
    Event.STOPPED: "The run is stopped, and no model has seen the test year. The owner decides.",
    Event.SCORING: f"The scoring was cut short, so the run is used up. Keep {STORE} and this "
    "window's text. The owner decides.",
    Event.PREDICTED: "S4b was cut short, so the run is used up. The log vouches for both years' "
    f"predictions. Keep {STORE}. The owner decides whether to publish without S4b.",
    **dict.fromkeys(
        (Event.SCORED, Event.MEASURED),
        "Every prediction is saved, so nothing is lost. Once the cause is gone, use 'measure'.",
    ),
}
"""What the person reads after a failure, by the last step of the log."""


def _files(repo: Path) -> None:
    sys.stdout.write(files.listing(repo))


def _rehearse(repo: Path) -> None:
    compared = rehearse.rehearse(repo)
    LOGGER.info("The rehearsal agrees with the pipeline on all %d collisions", compared)


def _run(repo: Path, *, continuing: bool = False) -> None:
    """The whole evaluation: the test year is fetched, prepared, scored and measured."""
    given = seal.open_seal(
        repo,
        environ=os.environ,
        at_terminal=sys.stdin.isatty() and sys.stdout.isatty(),
        ask=input,
        continuing=continuing,
    )
    sources = load_sources()
    fetch.fetch(
        given,
        sources=sources,
        published=reference.load_config(),
        opener=make_fetch(sources.http),
    )
    score.score(given, prepare.prepare(given))
    publish.publish(repo)


def _continue(repo: Path) -> None:
    _run(repo, continuing=True)


def _measure(repo: Path) -> None:
    publish.publish(repo)


COMMANDS: Mapping[str, tuple[Callable[[Path], None], str]] = {
    "files": (_files, "print the list that STOP 1 approves"),
    "rehearse": (_rehearse, "score the validation year again, and compare"),
    "run": (_run, "evaluate the test year, once, and publish the results"),
    "continue": (_continue, "go on with a run that was interrupted before scoring"),
    "measure": (_measure, "compute and publish the metrics again, from the saved predictions"),
    publish.COMPUTE: (publish.compute_and_leave, "one computation; 'measure' starts two of them"),
}
REACH_THE_LOG = ("run", "continue", "measure")
"""The commands after whose failure the log says what is possible."""


def repository() -> Path:
    """The repository whose code runs, whatever the current folder."""
    return Path(goldenhour.__file__).resolve().parents[3]


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code: 0 only if the command did all it should.
    """
    parser = argparse.ArgumentParser(prog=f"python -m {launch.MODULE}", description=__doc__)
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, (_, text) in COMMANDS.items():
        commands.add_parser(name, help=text)
    command: str = parser.parse_args(argv).command
    if not launch.is_clean():
        return launch.start([command])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    repo = repository()
    act, _ = COMMANDS[command]
    try:
        act(repo)
    except EXPECTED as error:
        LOGGER.error("%s: %s", type(error).__name__, error)
        _say_what_next(repo, command)
        return 1
    except BaseException:
        _say_what_next(repo, command)
        raise
    return 0


def _say_what_next(repo: Path, command: str) -> None:
    if command not in REACH_THE_LOG:
        return
    try:
        found = RunLog.of(repo).entries()
    except (RunLogError, NotApprovedError, OSError):
        return  # The error above says it already.
    LOGGER.error(NEXT[found[-1].event] if found else "No run has started.")


if __name__ == "__main__":
    sys.exit(main())
