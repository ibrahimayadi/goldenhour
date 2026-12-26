"""The test run's first step: what is stored, and what stops it (ADR-0028, issue #21).

DfT's files are invented here (``run_world``), and no test uses the network.
"""

from __future__ import annotations

import contextlib
import csv
import functools
import hashlib
import io
import re
import shutil
import urllib.error
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import BinaryIO

import pytest

from goldenhour.data import download
from goldenhour.test_run import fetch, seal
from goldenhour.test_run.approval import PUBLIC_LOG, STORE, NotApprovedError
from goldenhour.test_run.run_log import Event
from goldenhour.test_run.store import StoreError
from run_repo import refuse_network
from run_world import IDENTIFIER, TEST_YEAR, Release, World, totals

TABLES = ["collision", "vehicle", "casualty"]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    refuse_network(monkeypatch)


@pytest.fixture
def here(world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return world.own(tmp_path, monkeypatch)


def run(given: object, release: Release, opener: download.Fetch | None = None) -> fetch.Stored:
    """The step as the command will call it, without waiting between tries."""
    return fetch.fetch(
        given,
        sources=release.sources,
        published=release.published,
        opener=opener or release.open,
        sleep=lambda seconds: None,
    )


def stored_files(world: World) -> dict[str, bytes]:
    """Everything the run keeps privately, by its path there."""
    root = world.path / STORE
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def events(given: seal.Pass) -> list[Event]:
    return [entry.event for entry in given.log.entries()]


def test_only_the_test_year_s_rows_are_stored(here: World) -> None:
    given = here.start()
    stored = run(given, here.release)
    files = stored_files(here)
    assert set(files) == {"fetched.json", *(f"raw/{name}/{TEST_YEAR}.csv" for name in TABLES)}
    for name in TABLES:
        found = list(csv.DictReader(io.StringIO(files[f"raw/{name}/{TEST_YEAR}.csv"].decode())))
        year = str(TEST_YEAR)
        assert found == [row for row in here.rows[name] if row["collision_year"] == year]
    assert stored.year == TEST_YEAR
    assert stored.published == totals(here.rows)[TEST_YEAR]


def test_the_step_is_recorded_with_its_hash_and_its_count_only(here: World) -> None:
    given = here.start()
    run(given, here.release)
    last = given.log.entries()[-1]
    record = stored_files(here)["fetched.json"]
    expected = {
        "record": hashlib.sha256(record).hexdigest(),
        "collisions": totals(here.rows)[TEST_YEAR]["collisions"],
    }
    assert (last.event, last.details) == (Event.FETCHED, expected)


def test_the_small_table_of_totals_is_asked_for_first(here: World) -> None:
    run(here.start(), here.release)
    names = ["ras0101", *TABLES]
    assert here.release.requests == [here.release.address(name) for name in names]


def test_no_pass_no_request(here: World) -> None:
    forged = object.__new__(seal.Pass)
    for given in (None, True, "pass", forged):
        with pytest.raises(NotApprovedError):
            run(given, here.release)
    assert here.release.requests == []
    assert not (here.path / STORE).exists()


def test_a_pass_at_a_later_step_makes_no_request(here: World) -> None:
    given = here.start()
    run(given, here.release)
    here.release.requests.clear()
    for later in (None, Event.SCORING, Event.PREDICTED, Event.SCORED):
        if later:
            given.record(later)
        with pytest.raises(NotApprovedError, match="not at this step"):
            run(given, here.release)
    assert here.release.requests == []


# --- the network fails -------------------------------------------------------------------------


def cut_off(release: Release, name: str) -> tuple[download.Fetch, list[str]]:
    """A connection that says how long ``name``'s file is, and sends half of it.

    The small table of totals is not tried here: Python's own HTTP client notices that it is short.
    """
    asked: list[str] = []

    @contextlib.contextmanager
    def opener(url: str) -> Iterator[BinaryIO]:
        with release.open(url) as response:
            asked.append(url)
            if url == release.address(name):
                body = response.read()
                response.seek(0)
                response.truncate(len(body) // 2)
            yield response

    return opener, asked


@pytest.mark.parametrize("name", TABLES)
def test_a_file_cut_off_leaves_nothing_and_the_run_can_continue(here: World, name: str) -> None:
    given = here.start()
    opener, asked = cut_off(here.release, name)
    with pytest.raises(download.IncompleteDownloadError):
        run(given, here.release, opener)
    assert asked.count(here.release.address(name)) == here.release.sources.http.attempts
    assert stored_files(here) == {}
    assert events(given) == [Event.STARTED]

    again = here.repo.open(continuing=True)
    run(again, here.release)
    assert events(again) == [Event.STARTED, Event.CONTINUED, Event.FETCHED]


@pytest.mark.parametrize("name", ["ras0101", *TABLES])
@pytest.mark.parametrize("error", [urllib.error.URLError("no route"), KeyboardInterrupt()])
def test_a_lost_connection_or_an_interruption_leaves_nothing(
    here: World, name: str, error: BaseException
) -> None:
    @contextlib.contextmanager
    def opener(url: str) -> Iterator[BinaryIO]:
        if url == here.release.address(name):
            raise error
        with here.release.open(url) as response:
            yield response

    given = here.start()
    with pytest.raises(type(error)):
        run(given, here.release, opener)
    assert stored_files(here) == {}
    assert events(given) == [Event.STARTED]


def test_what_a_crash_left_is_deleted_and_fetched_again(here: World) -> None:
    given = here.start()
    left = here.path / fetch.RAW / "collision" / f"{TEST_YEAR}.csv"
    left.parent.mkdir(parents=True)
    left.write_text("half a file")
    (left.parent / "other.csv").write_text("another")
    run(given, here.release)
    assert len(stored_files(here)) == 1 + len(TABLES)
    assert b"half a file" not in left.read_bytes()


# --- DfT has republished -----------------------------------------------------------------------


@pytest.mark.parametrize("name", ["ras0101", *TABLES])
def test_a_republished_file_stops_the_run_and_nothing_is_kept(here: World, name: str) -> None:
    given = here.start()
    body = here.release.bodies[here.release.address(name)]
    other = here.release.with_file(name, body.rstrip(b"\n"))
    if name == "ras0101":
        other = here.release.with_file(name, body + b" ")
    with pytest.raises(fetch.ReleaseError) as caught:
        run(given, other)
    assert not re.search(IDENTIFIER, str(caught.value))
    assert stored_files(here) == {}
    last = given.log.entries()[-1]
    assert (last.event, last.details) == (Event.STOPPED, {"reason": "release_changed"})
    # The tables after the one that changed are not asked for.
    assert other.requests[-1] == other.address(name)
    with pytest.raises(NotApprovedError, match="cannot continue"):
        here.repo.open(continuing=True)


def test_a_republished_file_that_is_held_open_still_stops_the_run(
    here: World, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The rows cannot be deleted then. The next start deletes them, and never reads them."""
    given = here.start()
    body = here.release.bodies[here.release.address("casualty")]
    with monkeypatch.context() as patch:
        patch.setattr(fetch.shutil, "rmtree", lambda path, ignore_errors: None)
        with pytest.raises(fetch.ReleaseError):
            run(given, here.release.with_file("casualty", body + b"\n"))
    assert events(given)[-1] is Event.STOPPED
    assert "is still there" in caplog.text
    assert set(stored_files(here)) == {f"raw/{name}/{TEST_YEAR}.csv" for name in TABLES}

    here.repo.approve(run_id="synthetic-run-2", replaces=given.approval.run_id)
    answer = seal.sentence("synthetic-run-2")
    run(here.repo.open(ask=lambda prompt: answer), here.release)
    assert len(stored_files(here)) == 1 + len(TABLES)


@pytest.mark.parametrize(
    "body",
    [b"<html>Sorry, this page has moved</html>", b"collision_year\n\xff\xfe\n", b""],
    ids=["a web page", "not text", "empty"],
)
def test_a_file_of_another_format_is_another_release(here: World, body: bytes) -> None:
    given = here.start()
    with pytest.raises(fetch.ReleaseError):
        run(given, here.release.with_file("vehicle", body))
    assert stored_files(here) == {}
    assert events(given)[-1] is Event.STOPPED


def test_other_tables_than_the_release_s_stop_the_run(here: World) -> None:
    given = here.start()
    tables = {name: here.release.sources.tables[name] for name in TABLES[:2]}
    sources = here.release.sources.model_copy(update={"tables": tables})
    with pytest.raises(fetch.ReleaseError, match="the tables are not"):
        fetch.fetch(
            given, sources=sources, published=here.release.published, opener=here.release.open
        )
    assert here.release.requests == []
    assert events(given)[-1] is Event.STOPPED


# --- a complete copy ---------------------------------------------------------------------------


def test_a_complete_copy_is_never_fetched_twice(here: World) -> None:
    first = run(here.start(), here.release)
    before = stored_files(here)
    here.release.requests.clear()
    given = here.repo.open(continuing=True)
    assert run(given, here.release) == first
    assert here.release.requests == []
    assert stored_files(here) == before
    fetched = [entry.details for entry in given.log.entries() if entry.event is Event.FETCHED]
    assert len(fetched) == 2
    assert fetched[0] == fetched[1]


@pytest.mark.parametrize("replacing", [False, True])
def test_a_copy_completed_just_before_a_crash_is_used(
    here: World, monkeypatch: pytest.MonkeyPatch, replacing: bool
) -> None:
    """Also when the log holds the copy of an earlier run, which the owner has removed."""
    given = here.start()
    ask = {}
    if replacing:
        run(given, here.release)
        given.record(Event.STOPPED, reason="faulty_code")
        shutil.rmtree(here.path / STORE)
        here.repo.approve(run_id="synthetic-run-2", replaces=given.approval.run_id)
        answer = seal.sentence("synthetic-run-2")
        ask = {"ask": lambda prompt: answer}
        given = here.repo.open(**ask)
    with monkeypatch.context() as patch:

        def crash(self: seal.Pass, event: Event, **details: object) -> None:
            raise KeyboardInterrupt

        patch.setattr(seal.Pass, "record", crash)
        with pytest.raises(KeyboardInterrupt):
            run(given, here.release)
    assert events(given)[-1] is Event.STARTED
    before = stored_files(here)
    here.release.requests.clear()
    run(here.repo.open(continuing=True, **ask), here.release)
    assert here.release.requests == []
    assert stored_files(here) == before


def test_a_run_that_replaces_a_stopped_one_uses_its_copy(here: World) -> None:
    given = here.start()
    run(given, here.release)
    given.record(Event.STOPPED, reason="contracts")
    replaced = given.approval.run_id
    here.release.requests.clear()
    here.repo.approve(run_id="synthetic-run-2", replaces=replaced)
    answer = seal.sentence("synthetic-run-2")
    run(here.repo.open(ask=lambda prompt: answer), here.release)
    assert here.release.requests == []


def test_a_replaced_run_s_copy_cannot_come_back(here: World, tmp_path: Path) -> None:
    """The owner removed it, and this run logged its own. Then the old folder is put back."""
    given = here.start()
    run(given, here.release)
    given.record(Event.STOPPED, reason="faulty_code")
    shutil.move(here.path / STORE, tmp_path / "aside")
    here.repo.approve(run_id="synthetic-run-2", replaces=given.approval.run_id)
    answer = seal.sentence("synthetic-run-2")
    second = here.repo.open(ask=lambda prompt: answer)
    run(second, here.release)
    fetch.stored_rows(second)
    shutil.rmtree(here.path / STORE)
    shutil.move(tmp_path / "aside", here.path / STORE)
    with pytest.raises(StoreError, match="not the one the run recorded"):
        fetch.stored_rows(second)


def test_a_third_run_accepts_the_second_s_copy_and_not_the_first_s(
    here: World, tmp_path: Path
) -> None:
    given = here.start()
    run(given, here.release)
    for number in (2, 3):
        given.record(Event.STOPPED, reason="faulty_code")
        if number == 2:
            shutil.move(here.path / STORE, tmp_path / "first")
        name = f"synthetic-run-{number}"
        here.repo.approve(run_id=name, replaces=given.approval.run_id)
        given = here.repo.open(
            ask=functools.partial(lambda said, prompt: said, seal.sentence(name))
        )
        if number == 2:
            run(given, here.release)
    here.release.requests.clear()
    shutil.move(here.path / STORE, tmp_path / "second")
    shutil.copytree(tmp_path / "first", here.path / STORE)
    with pytest.raises(StoreError, match="not the one the run recorded"):
        run(given, here.release)
    shutil.rmtree(here.path / STORE)
    shutil.move(tmp_path / "second", here.path / STORE)
    run(given, here.release)
    assert here.release.requests == []


def test_a_run_whose_copy_is_gone_fetches_no_second_one(here: World) -> None:
    run(here.start(), here.release)
    shutil.rmtree(here.path / STORE)
    here.release.requests.clear()
    given = here.repo.open(continuing=True)
    with pytest.raises(StoreError, match="is gone"):
        run(given, here.release)
    assert here.release.requests == []

    # A run that the owner approves instead may fetch once more.
    given.record(Event.STOPPED, reason="copy_lost")
    here.repo.approve(run_id="synthetic-run-2", replaces=given.approval.run_id)
    answer = seal.sentence("synthetic-run-2")
    run(here.repo.open(ask=lambda prompt: answer), here.release)
    assert len(stored_files(here)) == 1 + len(TABLES)


def edit_rows(world: World) -> None:
    path = world.path / fetch.RAW / "collision" / f"{TEST_YEAR}.csv"
    path.write_bytes(path.read_bytes().replace(b"14:05", b"14:06") + b"\n")


def add_a_file(world: World) -> None:
    (world.path / fetch.RAW / "collision" / "more.csv").write_text("more")


def remove_a_file(world: World) -> None:
    (world.path / fetch.RAW / "casualty" / f"{TEST_YEAR}.csv").unlink()


def edit_the_record(world: World) -> None:
    path = world.path / fetch.RECORD
    path.write_text(path.read_text(encoding="utf-8").replace('"fatal":', '"fatal": 0'))


def edit_the_rows_and_the_record(world: World) -> None:
    """The two agree with each other, but not with the log."""
    path = world.path / fetch.RAW / "casualty" / f"{TEST_YEAR}.csv"
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    path.write_bytes(path.read_bytes() + b"\n")
    after = hashlib.sha256(path.read_bytes()).hexdigest()
    record = world.path / fetch.RECORD
    record.write_text(record.read_text(encoding="utf-8").replace(before, after), encoding="utf-8")


CHANGES = [edit_rows, add_a_file, remove_a_file, edit_the_record, edit_the_rows_and_the_record]


@pytest.mark.parametrize("change", CHANGES)
def test_a_copy_that_changed_is_neither_used_nor_replaced(
    here: World, change: Callable[[World], None]
) -> None:
    run(here.start(), here.release)
    change(here)
    before = stored_files(here)
    here.release.requests.clear()
    given = here.repo.open(continuing=True)
    with pytest.raises(StoreError):
        run(given, here.release)
    assert here.release.requests == []
    assert stored_files(here) == before
    assert events(given)[-1] is Event.CONTINUED


@pytest.mark.parametrize("change", CHANGES)
def test_the_next_steps_read_only_the_copy_the_log_records(
    here: World, change: Callable[[World], None]
) -> None:
    given = here.start()
    stored = run(given, here.release)
    assert fetch.stored_rows(given) == stored
    change(here)
    with pytest.raises(StoreError):
        fetch.stored_rows(given)


def test_an_unreadable_record_that_the_log_never_saw_is_refused(here: World) -> None:
    given = here.start()
    record = here.path / fetch.RECORD
    record.parent.mkdir(parents=True)
    record.write_text("{}")
    with pytest.raises(StoreError, match="cannot be read"):
        run(given, here.release)
    assert here.release.requests == []


@pytest.mark.parametrize(
    ("other", "message"),
    [
        ("table", "another release"),
        ("totals", "another release"),
        ("year", "another release"),
        ("run", "not the one the run recorded"),
    ],
)
def test_a_copy_of_another_release_year_or_run_is_refused(
    here: World, other: str, message: str
) -> None:
    """The log does not vouch for it, so what it says of itself decides."""
    given = here.start()
    raw = here.path / fetch.RAW
    kept = (TEST_YEAR - 1,) if other == "year" else (TEST_YEAR,)
    source = here.release.sources
    tables = [
        download.download_table(
            name,
            str(source.tables[name].url),
            fetch=here.release.open,
            year_column=source.year_column,
            keep_years=kept,
            chunk_bytes=source.http.chunk_bytes,
            raw_dir=raw,
        )
        for name in TABLES
    ]
    if other == "table":
        tables[1] = tables[1].model_copy(update={"sha256": "0" * 64})
    stored = fetch.Stored(
        year=kept[0],
        manifest=download.Manifest(
            manifest_version=1,
            sources_page="page",
            sources_verified_on=source.verified_on,
            kept_years=kept,
            tables=tuple(tables),
            files=(),
        ),
        published={},
        published_sha256="0" * 64 if other == "totals" else here.release.published.sha256,
    )
    run_id = "never-started" if other == "run" else given.approval.run_id
    record = fetch.Record(run_id=run_id, stored=stored)
    (here.path / fetch.RECORD).write_text(record.model_dump_json(), encoding="utf-8")
    here.release.requests.clear()
    with pytest.raises(StoreError, match=message):
        run(given, here.release)
    assert here.release.requests == []


# --- what is public ----------------------------------------------------------------------------


def test_nothing_the_step_shows_or_publishes_names_a_collision(
    here: World, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("DEBUG"):
        given = here.start()
        run(given, here.release)
    public = (here.path / PUBLIC_LOG).read_text(encoding="utf-8")
    assert public.count("\n") == 2
    assert not re.search(IDENTIFIER, caplog.text + public)
    assert re.search(IDENTIFIER, stored_files(here)[f"raw/vehicle/{TEST_YEAR}.csv"].decode())
    assert here.repo.git("status", "--porcelain", "-uall").split() == ["??", PUBLIC_LOG]
