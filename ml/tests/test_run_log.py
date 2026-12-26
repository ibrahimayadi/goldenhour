"""The test run's log: two copies, and no order of steps that scores twice (ADR-0028)."""

import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from goldenhour.test_run import run_log
from goldenhour.test_run.run_log import Event, RunLog, RunLogError

RUN_ID = "synthetic-run-1"
STEPS = [
    Event.STARTED,
    Event.FETCHED,
    Event.SCORING,
    Event.PREDICTED,
    Event.SCORED,
    Event.MEASURED,
]


@pytest.fixture
def log(tmp_path: Path) -> RunLog:
    return RunLog(public=tmp_path / "results" / "log.jsonl", private=tmp_path / "git" / "log")


def note(log: RunLog, event: Event, run_id: str = RUN_ID, commit: str = "c" * 40) -> None:
    log.add(event, run_id=run_id, commit=commit)


def private(log: RunLog) -> bytes:
    """The private copy's steps, one after the other."""
    return b"".join(step.read_bytes() for step in sorted(log.private.glob("*")))


def reachable(event: Event) -> set[Event]:
    """Every step that can ever come after ``event``."""
    found: set[Event] = set()
    new = set(run_log.FOLLOWS[event])
    while new:
        found |= new
        new = {later for step in new for later in run_log.FOLLOWS[step]} - found
    return found


def test_no_order_of_steps_scores_twice() -> None:
    assert reachable(Event.SCORING) == {Event.PREDICTED, Event.SCORED, Event.MEASURED}
    assert all(Event.STARTED not in reachable(event) for event in Event)
    assert reachable(Event.STOPPED) == set()
    assert reachable(Event.MEASURED) == {Event.MEASURED}
    assert {e for e in Event if Event.SCORING in reachable(e)} == run_log.BEFORE_SCORING
    # Another run may replace this one only from the steps before scoring.
    assert set(Event) - {Event.SCORING} - reachable(Event.SCORING) == run_log.REPLACEABLE


def test_no_step_can_be_left_out_once_a_model_scores() -> None:
    """The later steps vouch for the files of the earlier ones."""
    steps = [Event.SCORING, Event.PREDICTED, Event.SCORED, Event.MEASURED]
    assert [run_log.FOLLOWS[step] for step in steps[:-1]] == [{step} for step in steps[1:]]


@pytest.mark.parametrize("event", [e for e in Event if e is not Event.STARTED])
def test_a_log_begins_with_a_start(log: RunLog, event: Event) -> None:
    with pytest.raises(RunLogError, match="may not follow nothing"):
        note(log, event)
    assert log.entries() == []


def test_a_step_out_of_order_is_refused(log: RunLog) -> None:
    note(log, Event.STARTED)
    for event in (Event.STARTED, *STEPS[2:]):
        with pytest.raises(RunLogError, match="may not follow started"):
            note(log, event)
    assert [entry.event for entry in log.entries()] == [Event.STARTED]


def test_a_step_is_added_and_no_line_changes(log: RunLog) -> None:
    before = b""
    for event in STEPS:
        note(log, event)
        now = log.public.read_bytes()
        assert now == private(log)
        assert now.startswith(before)
        assert len(now) > len(before)
        before = now
    assert [entry.event for entry in log.entries()] == STEPS


def test_a_step_of_another_run_or_commit_is_refused(log: RunLog) -> None:
    note(log, Event.STARTED)
    for other in ({"run_id": "another-run"}, {"commit": "d" * 40}):
        with pytest.raises(RunLogError, match="may not follow started"):
            note(log, Event.FETCHED, **other)


@pytest.mark.parametrize("steps", [1, 2])
def test_another_run_may_follow_until_a_model_scores(log: RunLog, steps: int) -> None:
    for event in STEPS[:steps]:
        note(log, event)
    note(log, Event.STARTED, run_id="another-run", commit="d" * 40)
    with pytest.raises(RunLogError, match="may not follow started of another-run"):
        note(log, Event.STARTED)  # the first run does not come back


@pytest.mark.parametrize("steps", range(3, len(STEPS) + 1))
def test_no_run_follows_one_in_which_a_model_scored(log: RunLog, steps: int) -> None:
    for event in STEPS[:steps]:
        note(log, event)
    with pytest.raises(RunLogError, match="started of another-run may not follow"):
        note(log, Event.STARTED, run_id="another-run")


def test_a_corrected_metric_is_measured_again_and_both_stay(log: RunLog) -> None:
    """The protocol asks for both results in the log (section 10). The models do not run again."""
    for event in STEPS:
        note(log, event)
    note(log, Event.MEASURED, commit="d" * 40)
    assert [entry.event for entry in log.entries()] == [*STEPS, Event.MEASURED]
    with pytest.raises(RunLogError, match="scoring of synthetic-run-1 may not follow measured"):
        note(log, Event.SCORING, commit="d" * 40)


@pytest.mark.parametrize("lost", [[0], [1], [0, 1]])
def test_a_missing_step_stops_everything(log: RunLog, lost: list[int]) -> None:
    """Even when the public copy is gone and cannot show the difference."""
    for event in STEPS[:3]:
        note(log, event)
    for number in lost:
        (log.private / f"{number:04d}.json").unlink()
    log.public.unlink()
    with pytest.raises(RunLogError, match="a step is missing"):
        log.entries()


@pytest.mark.parametrize(("left", "match"), [(2, "differ"), (0, "a step is missing")])
def test_the_public_copy_shows_that_the_last_steps_are_gone(
    log: RunLog, left: int, match: str
) -> None:
    for event in STEPS[:3]:
        note(log, event)
    for number in range(left, 3):
        (log.private / f"{number:04d}.json").unlink()
    with pytest.raises(RunLogError, match=match):
        log.entries()


def test_a_step_under_another_name_stops_everything(log: RunLog) -> None:
    for event in STEPS[:3]:
        note(log, event)
    (log.private / "0001.json").rename(log.private / "0001.txt")
    with pytest.raises(RunLogError, match="another file is there"):
        log.entries()


def test_another_file_among_the_steps_stops_everything(log: RunLog) -> None:
    note(log, Event.STARTED)
    (log.private / "notes.txt").write_text("", encoding="utf-8")
    with pytest.raises(RunLogError, match="another file is there"):
        log.entries()


def test_a_public_copy_that_cannot_be_written_lags_behind(
    log: RunLog, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Another program may hold the file. The run must not be used up with nothing scored."""
    real_open = Path.open

    def refuse(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if path == log.public and mode == "wb":
            raise PermissionError(path)
        return real_open(path, mode, *args, **kwargs)

    note(log, Event.STARTED)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", refuse)
        note(log, Event.FETCHED)
        note(log, Event.SCORING)
    assert "could not be written" in caplog.text
    assert [entry.event for entry in log.entries()] == STEPS[:3]
    assert len(log.public.read_bytes().splitlines()) == 1
    note(log, Event.PREDICTED)
    note(log, Event.SCORED)
    assert log.public.read_bytes() == private(log)


def test_a_step_that_cannot_be_written_is_not_recorded(
    log: RunLog, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The disk is full: the file was created, but not filled. Later the same step succeeds."""
    note(log, Event.STARTED)
    before = [log.public.read_bytes(), private(log)]

    def full(descriptor: int) -> None:
        raise OSError("no space left")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", full)
        with pytest.raises(OSError, match="no space left"):
            note(log, Event.FETCHED)
    assert [log.public.read_bytes(), private(log)] == before
    note(log, Event.FETCHED)
    assert [entry.event for entry in log.entries()] == STEPS[:2]


@pytest.mark.parametrize("kept", [0, 1, 7])
def test_a_crash_between_the_copies_loses_nothing(log: RunLog, kept: int) -> None:
    """The private copy is written first. The next step completes the public one."""
    note(log, Event.STARTED)
    whole = log.public.read_bytes()
    log.public.write_bytes(whole[:kept])
    assert [entry.event for entry in log.entries()] == [Event.STARTED]
    note(log, Event.FETCHED)
    assert log.public.read_bytes() == private(log)
    assert log.public.read_bytes().startswith(whole)


def test_a_public_copy_that_says_anything_else_stops_everything(log: RunLog) -> None:
    note(log, Event.STARTED)
    for text in (private(log) + b"\n", b"{" + private(log)):
        log.public.write_bytes(text)
        with pytest.raises(RunLogError, match="differ"):
            log.entries()


@pytest.mark.parametrize("kept", [0, 20, -1])
def test_a_step_that_was_not_finished_stops_everything(log: RunLog, kept: int) -> None:
    """A crash while a step is written. With -1, only its line break is missing."""
    note(log, Event.STARTED)
    note(log, Event.FETCHED)
    last = log.private / "0001.json"
    last.write_bytes(last.read_bytes()[:kept])
    log.public.unlink()
    for event in Event:
        with pytest.raises(RunLogError, match=r"cannot be read|was changed"):
            note(log, event)


@pytest.mark.parametrize(
    "details",
    [
        {"error": "Collision 20XX010000001 has no severity"},
        {"path": "C:/Users/somebody/run"},
        {"rows": -1},
        {"rows": 2_030_010_000_001},
        {"rows": 0.5},
        {"rows": True},
        {"Rows of the year": 1},
    ],
)
def test_only_names_hashes_and_counts_are_published(log: RunLog, details: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        log.add(Event.STARTED, run_id=RUN_ID, commit="c" * 40, **details)
    assert not log.public.exists()
    assert not log.private.exists()
    log.add(Event.STARTED, run_id=RUN_ID, commit="c" * 40, table="a" * 64, rows=7, why="contracts")


def _both(log: RunLog, text: str) -> None:
    log.private.mkdir(parents=True)
    log.public.parent.mkdir(parents=True)
    log.public.write_text(text, encoding="utf-8", newline="\n")
    for number, line in enumerate(text.splitlines(keepends=True)):
        path = log.private / f"{number:04d}.json"
        path.write_text(line, encoding="utf-8", newline="\n")


def _line(event: str, **changes: object) -> str:
    entry = {"event": event, "at": "2030-01-01T00:00:00Z", "run_id": RUN_ID, "commit": "c" * 40}
    return json.dumps({**entry, "details": {}, **changes}, separators=(",", ":")) + "\n"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "a step is missing"),
        (_line("started").replace(":", ": "), "cannot be read|was changed"),
        (
            _line("started", at="2030-01-01T01:00:00+01:00").replace("+01:00", "+0100"),
            "was changed",
        ),
        ("not json\n", "cannot be read"),
        (_line("guessed"), "cannot be read"),
        (_line("started", extra=1), "cannot be read"),
        (_line("started", at="2030-01-01T00:00:00"), "cannot be read"),
        (_line("started", details={"why": "A sentence."}), "cannot be read"),
        (_line("scored"), "scored of synthetic-run-1 may not follow nothing"),
        (_line("started") + _line("scoring"), "scoring of synthetic-run-1 may not follow started"),
        (_line("started") + _line("fetched", run_id="another-run"), "fetched of another-run"),
        (_line("started") + _line("fetched", commit="d" * 40), "may not follow started"),
    ],
)
def test_a_log_that_was_tampered_with_stops_everything(log: RunLog, text: str, match: str) -> None:
    _both(log, text)
    with pytest.raises(RunLogError, match=match):
        log.entries()


def _together(log: RunLog, event: Event) -> list[str]:
    """What two processes hear when they take the same step at the same moment."""
    ready = threading.Barrier(2)
    heard: list[str] = []

    def take() -> None:
        ready.wait()
        try:
            note(log, event)
        except RunLogError as error:
            heard.append(str(error))
        else:
            heard.append("done")

    threads = [threading.Thread(target=take) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return heard


@pytest.mark.parametrize("before", [[], [Event.STARTED, Event.FETCHED]])
def test_two_processes_cannot_take_the_same_step(tmp_path: Path, before: list[Event]) -> None:
    for attempt in range(30):
        folder = tmp_path / str(attempt)
        log = RunLog(public=folder / "log.jsonl", private=folder / "git" / "log")
        for step in before:
            note(log, step)
        assert _together(log, Event.SCORING if before else Event.STARTED).count("done") == 1


@pytest.mark.parametrize("before", [[], [Event.STARTED, Event.FETCHED]])
def test_a_process_that_looked_too_early_is_refused(
    log: RunLog, monkeypatch: pytest.MonkeyPatch, before: list[Event]
) -> None:
    """The second one looked before the first one wrote."""
    for step in before:
        note(log, step)
    seen = log.entries()
    monkeypatch.setattr(RunLog, "entries", lambda self: seen)
    event = Event.SCORING if before else Event.STARTED
    note(log, event)
    for late in (event, Event.CONTINUED) if before else (event,):
        with pytest.raises(RunLogError, match="another process"):
            note(log, late)
    assert len(list(log.private.iterdir())) == len(before) + 1


# --- before anything is published --------------------------------------------------------------


def test_a_public_copy_that_lags_is_completed(log: RunLog) -> None:
    """Both copies must be the same before a result is published beside one of them."""
    for event in STEPS:
        note(log, event)
    whole = log.public.read_bytes()
    assert log.complete() == whole
    lines = whole.splitlines(keepends=True)
    for kept in range(len(lines)):
        log.public.write_bytes(b"".join(lines[:kept]))
        assert log.complete() == whole == log.public.read_bytes() == private(log)
    log.public.unlink()
    assert log.complete() == whole == log.public.read_bytes()


def test_copies_that_differ_are_not_completed(log: RunLog) -> None:
    for event in STEPS:
        note(log, event)
    changed = log.public.read_bytes().replace(b"fetched", b"fetchee")
    log.public.write_bytes(changed)
    with pytest.raises(RunLogError, match="differ"):
        log.complete()
    assert log.public.read_bytes() == changed


def test_a_log_without_a_step_is_not_complete(log: RunLog) -> None:
    with pytest.raises(RunLogError, match="differ"):
        log.complete()
    assert not log.public.exists()


def test_a_copy_that_is_held_can_be_completed_later(
    log: RunLog, monkeypatch: pytest.MonkeyPatch
) -> None:
    for event in STEPS:
        note(log, event)
    whole = log.public.read_bytes()
    log.public.write_bytes(b"")
    real = Path.open

    def held(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self == log.public and "w" in mode:
            raise PermissionError("held")
        return real(self, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", held)
        with pytest.raises(PermissionError):
            log.complete()
    assert log.complete() == whole


def test_a_copy_that_was_not_written_whole_is_not_complete(
    log: RunLog, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bytes are read again after the write."""
    for event in STEPS:
        note(log, event)
    log.public.write_bytes(b"")
    monkeypatch.setattr(RunLog, "_write_public", lambda self, entries: None)
    with pytest.raises(RunLogError, match="differ"):
        log.complete()
