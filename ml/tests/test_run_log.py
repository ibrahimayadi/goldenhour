"""The test run's log: two equal copies, and no order of steps that scores twice (ADR-0028)."""

import json
from pathlib import Path

import pytest

from goldenhour.test_run import run_log
from goldenhour.test_run.run_log import Event, RunLog, RunLogError

RUN_ID = "synthetic-run-1"
STEPS = [Event.STARTED, Event.FETCHED, Event.SCORING, Event.SCORED, Event.MEASURED]


@pytest.fixture
def log(tmp_path: Path) -> RunLog:
    return RunLog(public=tmp_path / "results" / "log.jsonl", private=tmp_path / "git" / "log")


def note(log: RunLog, event: Event, run_id: str = RUN_ID) -> None:
    log.add(event, run_id=run_id, commit="c" * 40)


def reachable(event: Event) -> set[Event]:
    """Every step that can ever come after ``event``."""
    found: set[Event] = set()
    new = set(run_log.FOLLOWS[event])
    while new:
        found |= new
        new = {later for step in new for later in run_log.FOLLOWS[step]} - found
    return found


def test_no_order_of_steps_scores_twice() -> None:
    assert reachable(Event.SCORING) == {Event.SCORED, Event.MEASURED}
    assert all(Event.STARTED not in reachable(event) for event in Event)
    assert reachable(Event.STOPPED) == reachable(Event.MEASURED) == set()
    assert {e for e in Event if Event.SCORING in reachable(e)} == run_log.BEFORE_SCORING


@pytest.mark.parametrize("event", [e for e in Event if e is not Event.STARTED])
def test_a_log_begins_with_a_start(log: RunLog, event: Event) -> None:
    with pytest.raises(RunLogError, match="may not follow nothing"):
        note(log, event)
    assert log.entries() == []


def test_a_step_out_of_order_is_refused(log: RunLog) -> None:
    note(log, Event.STARTED)
    for event in (Event.STARTED, Event.SCORING, Event.SCORED, Event.MEASURED):
        with pytest.raises(RunLogError, match="may not follow started"):
            note(log, event)
    assert log.last() is Event.STARTED


def test_a_step_is_added_and_no_line_changes(log: RunLog) -> None:
    before = b""
    for event in STEPS:
        note(log, event)
        now = log.public.read_bytes()
        assert now == log.private.read_bytes()
        assert now.startswith(before)
        assert len(now) > len(before)
        before = now
    assert [entry.event for entry in log.entries()] == STEPS


def test_a_step_of_another_run_is_refused(log: RunLog) -> None:
    note(log, Event.STARTED)
    with pytest.raises(RunLogError, match="the log is of the run"):
        note(log, Event.FETCHED, run_id="another-run")


@pytest.mark.parametrize("copy_name", ["public", "private"])
def test_a_missing_copy_stops_everything(log: RunLog, copy_name: str) -> None:
    note(log, Event.STARTED)
    getattr(log, copy_name).unlink()
    with pytest.raises(RunLogError, match="is missing"):
        log.entries()


@pytest.mark.parametrize("copy_name", ["public", "private"])
def test_copies_that_differ_stop_everything(log: RunLog, copy_name: str) -> None:
    note(log, Event.STARTED)
    with getattr(log, copy_name).open("ab") as handle:
        handle.write(b"\n")
    with pytest.raises(RunLogError, match="differ"):
        log.entries()


def _both(log: RunLog, text: str) -> None:
    for path in (log.public, log.private):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")


def _line(event: str, **changes: object) -> str:
    entry = {"event": event, "at": "2030-01-01T00:00:00Z", "run_id": RUN_ID, "commit": "c" * 40}
    return json.dumps({**entry, "details": {}, **changes}) + "\n"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "is empty"),
        ("not json\n", "cannot be read"),
        (_line("guessed"), "cannot be read"),
        (_line("started", extra=1), "cannot be read"),
        (_line("started", at="2030-01-01T00:00:00"), "cannot be read"),
        (_line("scored"), "scored after None"),
        (_line("started") + _line("scoring"), "scoring after started"),
        (_line("started") + _line("fetched", run_id="another-run"), "several runs"),
    ],
)
def test_a_log_that_was_tampered_with_stops_everything(log: RunLog, text: str, match: str) -> None:
    _both(log, text)
    with pytest.raises(RunLogError, match=match):
        log.entries()


def test_two_processes_cannot_both_start(log: RunLog, monkeypatch: pytest.MonkeyPatch) -> None:
    """The second one looked before the first one wrote."""
    monkeypatch.setattr(RunLog, "entries", lambda self: [])
    note(log, Event.STARTED)
    with pytest.raises(RunLogError, match="another process"):
        note(log, Event.STARTED)
    assert len(log.private.read_bytes().splitlines()) == 1
