"""The owner's command, from the approval to the published results (issue #21).

On an invented repository and release (``run_world``). The test year here is invented too.
"""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from goldenhour.data import reference
from goldenhour.test_run import __main__ as command
from goldenhour.test_run import (
    approval,
    fetch,
    files,
    launch,
    measure,
    prepare,
    publish,
    rehearse,
    score,
    seal,
    store,
)
from goldenhour.test_run.approval import METRICS, PUBLIC_LOG, STORE, TABLE, NotApprovedError
from goldenhour.test_run.run_log import Event, RunLog
from run_repo import RUN_ID, refuse_network
from run_world import DRIFT_YEAR, IDENTIFIER, QUICK, TEST_YEAR, Response, World, population

WHOLE_RUN = [
    Event.STARTED,
    Event.FETCHED,
    Event.SCORING,
    Event.PREDICTED,
    Event.SCORED,
    Event.MEASURED,
]


class Terminal(io.StringIO):
    """What the owner sees."""

    def isatty(self) -> bool:
        """It is a terminal."""
        return True


def started_here(monkeypatch: pytest.MonkeyPatch, world: World) -> list[list[str]]:
    """Run the command in this process, at a terminal, on ``world``. Returns the processes that it
    would start, which run here too."""
    refuse_network(monkeypatch)
    processes: list[list[str]] = []

    def start(arguments: list[str], variables: dict[str, str] | None = None) -> int:
        processes.append(arguments)
        return command.main(arguments)

    monkeypatch.setattr(launch, "is_clean", lambda: True)
    monkeypatch.setattr(launch, "start", start)
    for stream in (sys.stdin, sys.stdout):
        monkeypatch.setattr(stream, "isatty", lambda: True)
    for name in seal.CI_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt: seal.sentence(RUN_ID))
    monkeypatch.setattr(command, "load_sources", lambda: world.release.sources)
    monkeypatch.setattr(command, "make_fetch", lambda http: world.release.open)
    monkeypatch.setattr(reference, "load_config", lambda: world.release.published)
    for module in (measure, publish):
        monkeypatch.setattr(module, "load_params", lambda: QUICK)
    monkeypatch.setattr(publish.os, "cpu_count", lambda: 1)
    monkeypatch.setattr(store, "RETRY_SECONDS", 0.0)
    return processes


@pytest.fixture
def here(world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return world.own(tmp_path, monkeypatch)


@pytest.fixture
def processes(here: World, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    return started_here(monkeypatch, here)


@pytest.fixture
def quick_results(monkeypatch: pytest.MonkeyPatch, metrics_file: bytes) -> None:
    """The metrics of the shared run, instead of computing them again."""
    monkeypatch.setattr(publish, "compute", lambda repo, *, sleep: metrics_file)
    monkeypatch.setattr(publish.check, "check", lambda *args, **kwargs: 1)


def events(world: World) -> list[Event]:
    return [entry.event for entry in RunLog.of(world.path).entries()]


def test_the_whole_run_from_the_approval_to_the_results(
    here: World,
    processes: list[list[str]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The list, the approval, the run and its results, which are then committed."""
    screen = Terminal()
    monkeypatch.setattr(sys, "stdout", screen)
    assert command.main(["files"]) == 0
    listed = screen.getvalue()
    words = f"run_id: {RUN_ID}\napproved_on: 2030-01-01\nstatement: Invented.\n"
    here.repo.write(approval.APPROVAL_PATH, words + listed)
    head = here.repo.commit("docs: approve the run (#2)")

    with caplog.at_level("DEBUG"):
        assert command.main(["run"]) == 0
    assert processes == [[publish.COMPUTE]] * 2
    assert events(here) == WHOLE_RUN
    assert {entry.commit for entry in RunLog.of(here.path).entries()} == {head}
    # Each table and DfT's totals were asked for once. The approved data guide was not.
    names = ("collision", "vehicle", "casualty", "ras0101")
    assert sorted(here.release.requests) == sorted(map(here.release.address, names))

    # Git would commit three files, all of them aggregates.
    status = here.repo.git("status", "--porcelain", "-uall").splitlines()
    assert {line[3:] for line in status} == {METRICS, TABLE, PUBLIC_LOG}
    published = {name: (here.path / name).read_text(encoding="utf-8") for name in approval.RESULTS}
    payload = json.loads(published[METRICS])
    assert set(payload["years"]) == {str(TEST_YEAR), str(DRIFT_YEAR)}
    text = "".join(published.values()) + caplog.text + screen.getvalue()
    assert not re.search(IDENTIFIER, text)
    for year in (TEST_YEAR, DRIFT_YEAR):
        assert not [index for index in population(here.rows, year) if index in text]
    # The predictions, the rows and the inputs stay in the folder that git ignores.
    kept = {p.relative_to(here.path).as_posix() for p in (here.path / STORE).rglob("*.parquet")}
    assert {f"{score.PREDICTIONS}/{TEST_YEAR}.parquet", prepare.OUTCOMES} <= kept

    # A second run is refused, before and after the results are committed.
    here.release.requests.clear()
    for _ in range(2):
        for again in ("run", "continue"):
            assert command.main([again]) == 1
        here.repo.commit("docs: the results of the test year (#5)")
    assert here.release.requests == []
    assert events(here) == WHOLE_RUN


def refused(world: World) -> Any:
    raise OSError("the connection was reset")


def closed(world: World) -> Any:
    raise http.client.RemoteDisconnected("closed without a response")


def cut_short(world: World) -> Any:
    body = world.release.bodies[world.release.address("vehicle")]
    return contextlib.nullcontext(Response(body[: len(body) // 2], len(body)))


def noticed(world: World) -> Any:
    """What Python's own client says of a file it reads in one go."""
    raise http.client.IncompleteRead(b"half", 4)


@pytest.mark.usefixtures("quick_results", "processes")
@pytest.mark.parametrize(
    ("drop", "name"),
    [(refused, "vehicle"), (closed, "vehicle"), (cut_short, "vehicle"), (noticed, "ras0101")],
)
def test_a_network_that_drops_leaves_a_run_that_can_go_on(
    here: World,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    drop: Callable[[World], Any],
    name: str,
) -> None:
    here.repo.approve()
    real = here.release.open

    def dropped(url: str) -> Any:
        return drop(here) if url == here.release.address(name) else real(url)

    with monkeypatch.context() as patch:
        patch.setattr(command, "make_fetch", lambda http: dropped)
        patch.setattr("goldenhour.data.download.time.sleep", lambda seconds: None)
        assert command.main(["run"]) == 1
    assert "No model has seen the test year" in caplog.text
    assert "'continue'" in caplog.text
    assert events(here) == [Event.STARTED]
    assert command.main(["run"]) == 1  # It is not a new run.
    assert command.main(["continue"]) == 0
    assert events(here) == [Event.STARTED, Event.CONTINUED, *WHOLE_RUN[1:]]


@pytest.mark.usefixtures("quick_results", "processes")
def test_a_crash_while_measuring_loses_nothing(
    here: World, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    here.repo.approve()
    with monkeypatch.context() as patch:
        patch.setattr(launch, "start", lambda arguments, variables: 1)
        assert command.main(["run"]) == 1
    assert "Every prediction is saved, so nothing is lost" in caplog.text
    assert "'measure'" in caplog.text
    here.release.requests.clear()
    monkeypatch.setattr(seal, "open_seal", lambda *a, **k: pytest.fail("measuring needs no pass"))
    assert command.main(["measure"]) == 0
    assert here.release.requests == []
    assert events(here) == WHOLE_RUN


@pytest.mark.usefixtures("processes")
@pytest.mark.parametrize(
    ("step", "advice", "last"),
    [
        ("_predict", "The scoring was cut short, so the run is used up", Event.SCORING),
        ("_predict_shifted", "S4b was cut short, so the run is used up", Event.PREDICTED),
    ],
)
def test_a_crash_while_scoring_uses_the_run_up(
    here: World,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    step: str,
    advice: str,
    last: Event,
) -> None:
    here.repo.approve()

    def broken(*args: object, **kwargs: object) -> None:
        raise ZeroDivisionError("a mistake in the code")

    monkeypatch.setattr(score, step, broken)
    # What is not expected keeps its traceback.
    with pytest.raises(ZeroDivisionError):
        command.main(["run"])
    assert advice in caplog.text
    for again in ("run", "continue", "measure"):
        assert command.main([again]) == 1
    assert events(here) == WHOLE_RUN[: WHOLE_RUN.index(last) + 1]


def no_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)


def output_to_a_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)


def in_ci(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(seal.CI_VARIABLES[0], "true")


def another_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt: "yes")


@pytest.mark.usefixtures("processes")
@pytest.mark.parametrize("name", ["run", "continue"])
@pytest.mark.parametrize("change", [no_terminal, output_to_a_file, in_ci, another_answer, None])
def test_without_the_owner_or_the_approval_nothing_starts(
    here: World,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    change: Callable[[pytest.MonkeyPatch], None] | None,
    name: str,
) -> None:
    """The last case is the repository as it is until STOP 1: everything but the approval."""
    if change is not None:
        here.repo.approve()
        change(monkeypatch)
    monkeypatch.setattr(command, "make_fetch", lambda http: pytest.fail("it asks DfT"))
    assert command.main([name]) == 1
    assert "NotApprovedError" in caplog.text
    assert "No run has started." in caplog.text
    assert not (here.path / STORE).exists()
    assert not RunLog.of(here.path).private.exists()


@pytest.mark.usefixtures("processes")
def test_a_log_that_cannot_be_read_gives_no_advice(
    here: World, caplog: pytest.LogCaptureFixture
) -> None:
    here.start()
    public = here.path / PUBLIC_LOG
    public.write_bytes(public.read_bytes().replace(b"started", b"startee"))
    assert command.main(["measure"]) == 1
    assert "RunLogError" in caplog.text
    assert not [text for text in {*command.NEXT.values(), "No run has"} if text in caplog.text]


@pytest.mark.usefixtures("processes")
def test_the_rehearsal_says_that_it_agrees(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(rehearse, "rehearse", lambda repo: 12)
    with caplog.at_level("INFO"):
        assert command.main(["rehearse"]) == 0
    assert "agrees with the pipeline on all 12 collisions" in caplog.text

    def differs(repo: Path) -> int:
        raise rehearse.RehearsalError("the scores differ in seed_1_score")

    monkeypatch.setattr(rehearse, "rehearse", differs)
    assert command.main(["rehearse"]) == 1
    assert "the scores differ in seed_1_score" in caplog.text


def test_there_is_advice_for_every_step_of_the_log() -> None:
    assert set(command.NEXT) == set(Event)


def test_every_command_acts_on_the_repository_whose_code_runs() -> None:
    root = Path(__file__).resolve().parents[2]
    assert command.repository() == root
    for module in (files, fetch, measure):
        assert str(module.__file__).startswith(str(root))


# --- the clean process -------------------------------------------------------------------------

PROBE = """
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from goldenhour.test_run import launch
if __name__ == "__main__":
    with ProcessPoolExecutor(1) as pool:
        child = pool.submit(launch.is_clean).result()
    print(json.dumps({
        "clean": launch.is_clean(), "child": child, "path": sys.path,
        "cache": sys.pycache_prefix, "empty": not os.listdir(sys.pycache_prefix),
        "threads": os.environ.get("OPENBLAS_NUM_THREADS"),
    }))
"""


def test_the_command_runs_in_a_clean_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a real process, whose own processes are clean too, with code planted beside it."""
    for name in ("numpy.py", "goldenhour.py"):
        (tmp_path / name).write_text("raise SystemExit('planted')\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("PYTHONSTARTUP", str(tmp_path / "numpy.py"))
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "3")
    real, found = subprocess.run, []

    def run(argv: list[str], **settings: Any) -> Any:
        assert argv == [sys.executable, "-s", "-P", "-m", launch.MODULE, "files"]
        # The same start, but the process says what it is.
        done = real(
            [*argv[:3], "-c", PROBE], **settings, capture_output=True, text=True, timeout=90
        )
        assert done.returncode == 0, done.stderr
        found.append(json.loads(done.stdout))
        return done

    monkeypatch.setattr(launch.subprocess, "run", run)
    assert not launch.is_clean()
    assert launch.start(["files"], {"OPENBLAS_NUM_THREADS": "1"}) == 0
    (probe,) = found
    assert (probe["clean"], probe["child"]) == (True, True)
    assert str(tmp_path) not in probe["path"]
    assert probe["threads"] == "1"
    # The folder for compiled copies was new, and is gone.
    assert not Path(probe["cache"]).exists()


def test_the_command_starts_itself_again_and_gives_the_exit_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[list[str]] = []

    def start(arguments: list[str]) -> int:
        asked.append(arguments)
        return 7

    monkeypatch.setattr(launch, "start", start)
    monkeypatch.setattr(command, "repository", lambda: pytest.fail("it acts in this process"))
    assert command.main(["measure"]) == 7
    assert asked == [["measure"]]
    for wrong in ([], ["score"], ["run", "--force"]):
        with pytest.raises(SystemExit) as raised:
            command.main(wrong)
        assert raised.value.code == 2
    assert asked == [["measure"]]


@pytest.mark.parametrize(
    ("variables", "clean"),
    [
        ({"PYTHONPYCACHEPREFIX": "x"}, True),
        ({}, False),
        ({"PYTHONPYCACHEPREFIX": "x", "PYTHONPATH": "y"}, False),
        ({"PYTHONPYCACHEPREFIX": "x", "PYTHONHASHSEED": "0"}, False),
    ],
)
def test_a_process_with_another_variable_is_not_clean(
    monkeypatch: pytest.MonkeyPatch, variables: dict[str, str], *, clean: bool
) -> None:
    flags = type("Flags", (), {"safe_path": True, "no_user_site": 1})
    for name in [name for name in launch.os.environ if name.upper().startswith("PYTHON")]:
        monkeypatch.delenv(name)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(launch.sys, "flags", flags)
    monkeypatch.setattr(launch.sys, "pycache_prefix", f"/tmp/{launch.FOLDER}abc")  # noqa: S108
    assert launch.is_clean() is clean
    for flag in ("safe_path", "no_user_site"):
        with monkeypatch.context() as patch:
            patch.setattr(flags, flag, 0)
            assert not launch.is_clean()
    monkeypatch.setattr(launch.sys, "pycache_prefix", None)
    assert not launch.is_clean()


def test_the_pass_is_still_needed_inside_the_command(here: World) -> None:
    """The command gives the steps their pass. Without it, they refuse."""
    with pytest.raises(NotApprovedError):
        score.score(None, prepare.Prepared("0" * 64, "0" * 64))
    assert not (here.path / STORE).exists()
