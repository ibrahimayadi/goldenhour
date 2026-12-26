"""The test run's last step: two computations, a second opinion, then the results (issue #21).

On an invented run (``run_world``). The computations are given ready, except where they are tested.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any

import pytest

from goldenhour.test_run import approval, check, launch, measure, publish, report, store
from goldenhour.test_run.approval import METRICS, PUBLIC_LOG, TABLE, NotApprovedError
from goldenhour.test_run.run_log import Event, RunLog, RunLogError
from run_repo import refuse_network
from run_world import DRIFT_YEAR, IDENTIFIER, QUICK, TEST_YEAR, World, population


@pytest.fixture(autouse=True)
def _settings(monkeypatch: pytest.MonkeyPatch) -> None:
    refuse_network(monkeypatch)
    for module in (measure, publish):
        monkeypatch.setattr(module, "load_params", lambda: QUICK)
    # Only the process that computes needs them all.
    monkeypatch.setattr(publish.os, "cpu_count", lambda: 1)


@pytest.fixture
def here(scored: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return scored.own(tmp_path, monkeypatch)


@pytest.fixture
def agreed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The second opinion is tested on its own, and takes a few seconds."""
    monkeypatch.setattr(check, "check", lambda *args, **kwargs: 1)


def never(seconds: float) -> None:
    pytest.fail("it waits")


def events(world: World) -> list[Event]:
    return [entry.event for entry in RunLog.of(world.path).entries()]


def published(world: World) -> set[str]:
    """The results that git would commit."""
    status = world.repo.git("status", "--porcelain", "-uall").splitlines()
    return {line[3:] for line in status}


BEFORE = [Event.STARTED, Event.FETCHED, Event.SCORING, Event.PREDICTED, Event.SCORED]


def test_the_results_are_published_with_their_log(
    here: World, metrics_file: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    computed: list[Path] = []

    def compute(repo: Path) -> bytes:
        computed.append(repo)
        return metrics_file

    with caplog.at_level("DEBUG"):
        digest = publish.publish(here.path, computed=compute, sleep=never)
    assert computed == [here.path] * 2
    assert digest == hashlib.sha256(metrics_file).hexdigest()
    assert published(here) == {METRICS, TABLE, PUBLIC_LOG}
    assert (here.path / METRICS).read_bytes() == metrics_file
    table = (here.path / TABLE).read_text(encoding="utf-8")
    assert table == report.table_of(json.loads(metrics_file))
    assert (here.path / publish.KEPT / f"{digest}.json").read_bytes() == metrics_file
    log = RunLog.of(here.path)
    *_, last = log.entries()
    assert events(here) == [*BEFORE, Event.MEASURED]
    assert (last.details, last.commit) == ({"metrics": digest}, here.repo.head())
    private = b"".join(step.read_bytes() for step in sorted(log.private.iterdir()))
    assert (here.path / PUBLIC_LOG).read_bytes() == private

    # No identifier is in anything that is published or logged.
    public = caplog.text + "".join(
        (here.path / name).read_text(encoding="utf-8") for name in approval.RESULTS
    )
    assert not re.search(IDENTIFIER, public)
    for year in (TEST_YEAR, DRIFT_YEAR):
        assert not [index for index in population(here.rows, year) if index in public]


@pytest.mark.usefixtures("agreed")
def test_two_computations_that_differ_publish_nothing(here: World, metrics_file: bytes) -> None:
    found = iter([metrics_file, metrics_file.replace(b"1", b"2", 1)])
    with pytest.raises(publish.PublishError, match="differ"):
        publish.publish(here.path, computed=lambda repo: next(found), sleep=never)
    assert events(here) == BEFORE
    assert published(here) == {PUBLIC_LOG}
    assert not (here.path / publish.KEPT).exists()


def test_a_number_that_the_second_opinion_refuses_publishes_nothing(
    here: World, metrics_file: bytes
) -> None:
    payload = json.loads(metrics_file)
    payload["years"][str(TEST_YEAR)]["primary_comparison"]["difference"]["lower"] += 0.01
    wrong = measure.as_bytes(payload)
    with pytest.raises(check.CheckError, match="primary comparison, lower bound"):
        publish.publish(here.path, computed=lambda repo: wrong, sleep=never)
    assert events(here) == BEFORE
    assert published(here) == {PUBLIC_LOG}


@pytest.mark.usefixtures("agreed")
@pytest.mark.parametrize("text", ["2099000000001", "20990000A0001"])
def test_an_identifier_in_the_results_publishes_nothing(
    here: World, metrics_file: bytes, text: str
) -> None:
    payload = json.loads(metrics_file) | {"example": text}
    wrong = measure.as_bytes(payload)
    with pytest.raises(publish.PublishError, match="identifier") as raised:
        publish.publish(here.path, computed=lambda repo: wrong, sleep=never)
    assert text not in str(raised.value)
    assert published(here) == {PUBLIC_LOG}
    # The decimals of a number may look like one.
    assert not publish.IDENTIFIER.search('{"pr_auc": 0.2099000000001, "count": 20240}')


@pytest.mark.usefixtures("agreed")
def test_nothing_is_published_beside_a_log_whose_copies_differ(
    here: World, metrics_file: bytes
) -> None:
    public = RunLog.of(here.path).public
    lines = public.read_bytes().splitlines(keepends=True)
    public.write_bytes(b"".join([*lines[:-1], lines[-1].replace(b"scored", b"scorec")]))
    with pytest.raises(RunLogError, match="differ"):
        publish.publish(here.path, computed=lambda repo: metrics_file, sleep=never)
    assert published(here) == {PUBLIC_LOG}


@pytest.mark.usefixtures("agreed")
def test_a_file_that_is_held_is_tried_again(
    here: World, metrics_file: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another program holds each published file twice, the log's copy included."""
    names = [Path(name).name for name in approval.RESULTS]
    held, waits = [*names, *names], []
    real_open, real_replace = Path.open, store.os.replace

    def hold(path: Path) -> None:
        if path.parent.name == "test_run" and path.parent.parent.name == "reports":
            name = path.name
            if name in held:
                held.remove(name)
                raise PermissionError("held")

    def opened(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if "w" in mode and not self.name.endswith(".partial"):
            hold(self)
        return real_open(self, mode, *args, **kwargs)

    def replace(source: Path, target: Path) -> None:
        hold(Path(target))
        real_replace(source, target)

    monkeypatch.setattr(Path, "open", opened)
    monkeypatch.setattr(store.os, "replace", replace)
    publish.publish(here.path, computed=lambda repo: metrics_file, sleep=waits.append)
    assert held == []
    # The log's first failure is only a warning: completing it is what is tried again.
    assert waits == [store.RETRY_SECONDS] * 5
    assert published(here) == {METRICS, TABLE, PUBLIC_LOG}
    assert events(here) == [*BEFORE, Event.MEASURED]


def hold(
    patch: pytest.MonkeyPatch, owner: object, name: str, calls: Collection[int] = (1,)
) -> None:
    """Have another program hold the file that ``name`` needs, the given times it is called."""
    real, count = getattr(owner, name), itertools.count(1)

    def held(*args: Any, **kwargs: Any) -> Any:
        if next(count) in calls:
            raise PermissionError("held")
        return real(*args, **kwargs)

    patch.setattr(owner, name, held)


@pytest.mark.usefixtures("agreed")
def test_a_file_that_is_held_can_wait_to_be_read_as_well(
    here: World, metrics_file: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After hours of computing, a program that holds a file for a moment must not end it all."""
    waits: list[float] = []
    hold(monkeypatch, measure, "load")
    hold(monkeypatch, publish, "load_params")
    hold(monkeypatch, RunLog, "entries", (1, 3))  # In measure.load, and on its own.
    hold(monkeypatch, RunLog, "complete", (1, 3))  # Before the results, and at the very end.
    hold(monkeypatch, publish, "read", (1, 3))  # Each published file, read back.
    publish.publish(here.path, computed=lambda repo: metrics_file, sleep=waits.append)
    assert waits == [store.RETRY_SECONDS] * 8
    assert published(here) == {METRICS, TABLE, PUBLIC_LOG}


def test_a_held_file_does_not_end_a_computation(
    here: World, quick: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float] = []
    hold(monkeypatch, measure, "load")
    hold(monkeypatch, publish, "load_params")
    hold(monkeypatch, publish, "save")
    publish.compute_and_leave(here.path, sleep=waits.append)
    assert len(quick) == 1

    # The process that started it deletes the last result, and reads the new one.
    path = here.path / publish.COMPUTED
    left = path.read_bytes()

    def start(arguments: list[str], variables: dict[str, str]) -> int:
        assert not path.exists()
        path.write_bytes(left)
        return 0

    monkeypatch.setattr(launch, "start", start)
    hold(monkeypatch, Path, "unlink")
    hold(monkeypatch, Path, "read_bytes")
    assert publish.in_a_new_process(here.path, sleep=waits.append) == left
    assert waits == [store.RETRY_SECONDS] * 5


@pytest.mark.usefixtures("agreed")
def test_a_log_that_stays_held_publishes_nothing_and_loses_nothing(
    here: World, metrics_file: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float] = []
    with monkeypatch.context() as patch:

        def held(self: RunLog, entries: object) -> None:
            raise PermissionError("held")

        patch.setattr(RunLog, "_write_public", held)
        with pytest.raises(PermissionError):
            publish.publish(here.path, computed=lambda repo: metrics_file, sleep=waits.append)
    assert waits == [store.RETRY_SECONDS] * (publish.ATTEMPTS - 1)
    assert published(here) == {PUBLIC_LOG}
    # The same command, once the file is free.
    publish.publish(here.path, computed=lambda repo: metrics_file, sleep=never)
    assert published(here) == {METRICS, TABLE, PUBLIC_LOG}
    assert events(here) == [*BEFORE, Event.MEASURED, Event.MEASURED]


@pytest.mark.usefixtures("agreed")
def test_one_commit_gives_one_result(here: World, metrics_file: bytes) -> None:
    """The same result may be published again. Another one needs a correction, so a commit."""
    publish.publish(here.path, computed=lambda repo: metrics_file, sleep=never)
    publish.publish(here.path, computed=lambda repo: metrics_file, sleep=never)
    payload = json.loads(metrics_file)
    other = measure.as_bytes(payload | {"description": "another"})
    with pytest.raises(publish.PublishError, match="gave other results"):
        publish.publish(here.path, computed=lambda repo: other, sleep=never)
    assert (here.path / METRICS).read_bytes() == metrics_file

    here.repo.commit("docs: the results (#5)")
    here.repo.write("ml/src/goldenhour/correction.py", '"""Invented."""\n')
    head = here.repo.commit("fix: a metric (#6)")
    payload["run"]["measured_at"] = head
    corrected = measure.as_bytes(payload)
    publish.publish(here.path, computed=lambda repo: corrected, sleep=never)
    assert (here.path / METRICS).read_bytes() == corrected
    # Both results stay in the log, and in the private folder.
    measured = [e for e in RunLog.of(here.path).entries() if e.event is Event.MEASURED]
    kept = {path.stem for path in (here.path / publish.KEPT).iterdir()}
    assert len(measured) == 3
    assert {entry.details["metrics"] for entry in measured} == kept
    assert len(kept) == 2


# --- one computation ---------------------------------------------------------------------------


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """What :func:`measure.compute` is asked, without computing."""
    asked: list[dict[str, Any]] = []

    def compute(saved: measure.Saved, params: object, **kwargs: Any) -> dict[str, Any]:
        asked.append(kwargs)
        return {"collisions": saved.years[0].y.size}

    monkeypatch.setattr(measure, "compute", compute)
    return asked


def test_a_computation_is_the_same_as_the_first(here: World, metrics_file: bytes) -> None:
    """The whole of it, from the files: nothing but the inputs decides a byte."""
    publish.compute_and_leave(here.path)
    assert (here.path / publish.COMPUTED).read_bytes() == metrics_file


def on_a_branch(world: World) -> None:
    world.repo.commit("feat: not merged", merged=False)


def with_a_change(world: World) -> None:
    world.repo.write("ml/src/goldenhour/__init__.py", '"""Changed."""\n')


def with_a_new_module(world: World) -> None:
    world.repo.write("ml/src/goldenhour/new.py", "")


def with_other_results(world: World) -> None:
    world.repo.write("reports/test_run/more.json", "{}")


@pytest.mark.parametrize(
    "change", [on_a_branch, with_a_change, with_a_new_module, with_other_results]
)
def test_only_the_merged_code_computes(
    here: World, quick: list[dict[str, Any]], change: Callable[[World], None]
) -> None:
    change(here)
    with pytest.raises(NotApprovedError):
        publish.compute(here.path)
    assert quick == []


def test_a_correction_on_top_of_the_run_computes(
    here: World, quick: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The published files may differ from the committed ones, because it replaces them."""
    here.repo.write("ml/src/goldenhour/correction.py", '"""Invented."""\n')
    here.repo.write(METRICS, "{}\n")
    head = here.repo.commit("fix: a metric (#6)")
    here.repo.write(METRICS, '{"another": 1}\n')
    here.repo.write(TABLE, "a table\n")
    publish.compute(here.path)
    assert quick == [{"commit": head, "workers": 1}]
    monkeypatch.setattr(approval, "installed_packages", lambda: [("numpy", "0")])
    with pytest.raises(NotApprovedError, match="environment"):
        publish.compute(here.path)


def test_a_commit_from_another_history_does_not_compute(
    here: World, quick: list[dict[str, Any]]
) -> None:
    here.repo.git("checkout", "-q", "--orphan", "other")
    here.repo.commit("feat: another history")
    with pytest.raises(NotApprovedError, match="merge-base"):
        publish.compute(here.path)
    assert quick == []


@pytest.mark.parametrize(("code", "leaves"), [(1, True), (0, False)])
def test_a_computation_that_fails_publishes_nothing(
    here: World, monkeypatch: pytest.MonkeyPatch, *, code: int, leaves: bool
) -> None:
    """Not even if an earlier one left its result."""
    path = here.path / publish.COMPUTED
    path.write_bytes(b"an earlier one")

    def start(arguments: list[str], variables: dict[str, str]) -> int:
        assert arguments == [publish.COMPUTE]
        assert variables == {"OPENBLAS_NUM_THREADS": "1"}
        assert not path.exists()
        if leaves:
            path.write_bytes(b"half")
        return code

    monkeypatch.setattr(launch, "start", start)
    with pytest.raises(publish.PublishError, match="could not be computed"):
        publish.publish(here.path, sleep=never)
    assert events(here) == BEFORE


def test_each_computation_has_its_own_process(here: World, monkeypatch: Any) -> None:
    path = here.path / publish.COMPUTED

    def start(arguments: list[str], variables: dict[str, str]) -> int:
        path.write_bytes(b"done")
        return 0

    monkeypatch.setattr(launch, "start", start)
    assert publish.in_a_new_process(here.path) == b"done"
