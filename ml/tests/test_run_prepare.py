"""The test run's second step: the data contracts, then the models' inputs (ADR-0028, issue #21).

The release is invented (``run_world``), and no test uses the network.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from goldenhour.data.download import read_manifest
from goldenhour.features.borderline import with_borderline
from goldenhour.features.table import KEYS, LABELS, FeatureBuildError
from goldenhour.test_run import fetch, prepare, seal
from goldenhour.test_run.approval import PUBLIC_LOG, STORE, NotApprovedError
from goldenhour.test_run.fetch import Stored
from goldenhour.test_run.run_log import Event
from goldenhour.test_run.store import StoreError, read_table, save
from run_repo import refuse_network
from run_world import (
    DRIFT_YEAR,
    IDENTIFIER,
    TEST_YEAR,
    VALIDATION_YEAR,
    Rows,
    World,
    make_release,
    population,
    totals,
)
from variant_fixtures import SPLITS


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    refuse_network(monkeypatch)


@pytest.fixture
def here(world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return world.own(tmp_path, monkeypatch)


def fetched(world: World) -> seal.Pass:
    """A run whose test year is stored."""
    given = world.start()
    release = world.release
    fetch.fetch(given, sources=release.sources, published=release.published, opener=release.open)
    return given


def of_the_pipeline(world: World, year: int) -> Stored:
    """A year that the pipeline itself downloaded, described as the run describes its own."""
    return Stored(
        year=year,
        manifest=read_manifest(world.path / "data" / "manifest.json"),
        published=totals(world.rows)[year],
        published_sha256="0" * 64,
    )


def features_of(world: World, year: int) -> pd.DataFrame:
    """The year's rows of the pipeline's two feature tables, joined."""
    tables = [
        read_table(path, hashlib.sha256(path.read_bytes()).hexdigest(), years=[year])
        for name in ("collisions", "borderline")
        for path in [world.path / "data" / "features" / f"{name}.parquet"]
    ]
    return with_borderline(*tables)


def public_text(world: World, caplog: pytest.LogCaptureFixture) -> str:
    """The published log, and everything the step logged."""
    return caplog.text + (world.path / PUBLIC_LOG).read_text(encoding="utf-8")


# --- the features ------------------------------------------------------------------------------


def test_the_run_builds_the_pipeline_s_own_features(here: World) -> None:
    """On the validation year, where the pipeline's tables exist to compare with."""
    built = prepare.build_inputs(
        of_the_pipeline(here, VALIDATION_YEAR), here.path / "data/raw", repo=here.path, given=None
    )
    ordered = built.sort_values("collision_index").reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered, features_of(here, VALIDATION_YEAR), check_exact=True)


@pytest.mark.parametrize("year", [*SPLITS.train_years, TEST_YEAR, DRIFT_YEAR])
def test_every_other_year_needs_the_pass(here: World, year: int) -> None:
    with pytest.raises(NotApprovedError, match="sealed"):
        prepare.build_inputs(
            of_the_pipeline(here, year), here.path / "data/raw", repo=here.path, given=None
        )


def test_the_outcomes_are_written_apart_from_the_features(here: World) -> None:
    given = fetched(here)
    done = prepare.prepare(given)
    features = read_table(here.path / prepare.FEATURES, done.features)
    outcomes = read_table(here.path / prepare.OUTCOMES, done.outcomes)
    assert not set(LABELS) & set(features.columns)
    assert list(outcomes.columns) == [*KEYS, *LABELS]

    raw = population(here.rows, TEST_YEAR)
    assert len(raw) < totals(here.rows)[TEST_YEAR]["collisions"]  # Some reported it themselves.
    severity = pd.Series({key: row["collision_severity"] for key, row in raw.items()})
    assert features["collision_index"].tolist() == severity.index.tolist()
    assert outcomes["collision_index"].tolist() == severity.index.tolist()
    assert outcomes["ksi"].tolist() == severity.isin(["1", "2"]).tolist()
    assert outcomes["fatal"].tolist() == severity.eq("1").tolist()
    # The same columns and types as the table the models were trained on.
    trained = features_of(here, VALIDATION_YEAR).drop(columns=list(LABELS))
    assert features.dtypes.to_dict() == trained.dtypes.to_dict()


def test_preparing_again_gives_the_same_files(here: World) -> None:
    given = fetched(here)
    assert prepare.prepare(given) == prepare.prepare(given)
    assert given.log.entries()[-1].event is Event.FETCHED


def test_no_pass_or_another_step_prepares_nothing(here: World) -> None:
    given = here.start()
    for held in (None, given):
        with pytest.raises(NotApprovedError):
            prepare.prepare(held)
        with pytest.raises(NotApprovedError):
            fetch.stored_rows(held)
    assert not (here.path / STORE).exists()


def test_rows_that_changed_since_the_fetch_are_not_read(here: World) -> None:
    given = fetched(here)
    path = here.path / fetch.RAW / "vehicle" / f"{TEST_YEAR}.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(StoreError, match="not the ones fetched"):
        prepare.prepare(given)
    assert not (here.path / prepare.FEATURES).exists()


# --- a contract fails --------------------------------------------------------------------------


def stopped(world: World, given: seal.Pass, reason: str) -> dict[str, object]:
    """Check that the run ended before any score, and return what its log says of it."""
    last = given.log.entries()[-1]
    assert last.event is Event.STOPPED
    assert last.details["reason"] == reason
    assert not (world.path / prepare.FEATURES).exists()
    assert not (world.path / prepare.OUTCOMES).exists()
    with pytest.raises(NotApprovedError):
        prepare.prepare(given)
    with pytest.raises(NotApprovedError, match="cannot continue"):
        world.repo.open(continuing=True)
    return dict(last.details)


def speed_limit_35(rows: Rows) -> None:
    for row in rows["collision"][:3]:
        row["speed_limit"] = "35"


def a_vehicle_of_no_collision(rows: Rows) -> None:
    rows["vehicle"][0]["collision_index"] = f"{TEST_YEAR}999999999"


@pytest.mark.parametrize(
    ("change", "column"),
    [(speed_limit_35, "speed_limit"), (a_vehicle_of_no_collision, "collision_index")],
)
def test_a_broken_contract_stops_the_run_and_names_no_collision(
    here: World, caplog: pytest.LogCaptureFixture, change: object, column: str
) -> None:
    world = here.changed(change)  # type: ignore[arg-type]
    with caplog.at_level("DEBUG"):
        given = fetched(world)
        with pytest.raises(prepare.ContractsFailedError, match=column) as caught:
            prepare.prepare(given)
    assert stopped(world, given, "contracts")["checks"] == len(caught.value.failures)
    assert not re.search(IDENTIFIER, public_text(world, caplog) + str(caught.value))
    # The examples are kept, for the owner's decision, where git does not look.
    kept = json.loads((world.path / prepare.FAILURES).read_text(encoding="utf-8"))
    assert column in {failure["column"] for failure in kept}
    assert world.repo.git("status", "--porcelain", "-uall").split() == ["??", PUBLIC_LOG]


def of_age(age: str) -> Callable[[Rows], None]:
    """A release whose first vehicle of the test year has this age."""

    def change(rows: Rows) -> None:
        first = next(r for r in rows["vehicle"] if r["collision_year"] == str(TEST_YEAR))
        first["age_of_vehicle"] = age

    return change


def test_the_accepted_vehicle_age_changes_nothing_that_is_scored(
    world: World, here: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR-0031: the value that stopped the first run passes, and no model's input depends on it."""
    plain = prepare.prepare(fetched(here))
    other = world.own(tmp_path / "other", monkeypatch).changed(of_age("2023"))
    accepted = prepare.prepare(fetched(other))
    assert accepted == plain


def test_another_impossible_vehicle_age_still_stops_the_run(here: World) -> None:
    given = fetched(here.changed(of_age("2022")))
    with pytest.raises(prepare.ContractsFailedError, match=r"age_of_vehicle: .*, 1 rows"):
        prepare.prepare(given)


def test_examples_that_are_identifiers_stay_private(here: World) -> None:
    """The check above would prove nothing if no contract gave an identifier as its example."""
    world = here.changed(a_vehicle_of_no_collision)
    given = fetched(world)
    with pytest.raises(prepare.ContractsFailedError) as caught:
        prepare.prepare(given)
    assert re.search(IDENTIFIER, (world.path / prepare.FAILURES).read_text(encoding="utf-8"))
    assert not re.search(IDENTIFIER, str(caught.value))


def test_counts_that_are_not_dft_s_stop_the_run(here: World) -> None:
    published = here.release.bodies[here.release.address("ras0101")]
    rows = {name: list(found) for name, found in here.rows.items()}
    rows["collision"].append(
        dict(next(r for r in rows["collision"] if r["collision_year"] == str(TEST_YEAR)))
    )
    other = make_release(rows, b"")
    assert other.bodies[other.address("ras0101")] != published
    given = here.start()
    release = here.release.with_file("ras0101", other.bodies[other.address("ras0101")])
    fetch.fetch(given, sources=release.sources, published=other.published, opener=release.open)
    with pytest.raises(prepare.ContractsFailedError):
        prepare.prepare(given)
    stopped(here, given, "contracts")


def test_a_feature_that_cannot_be_built_stops_the_run(
    here: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object) -> None:
        raise FeatureBuildError("invented")

    given = fetched(here)
    monkeypatch.setattr(prepare, "build_table", refuse)
    with pytest.raises(FeatureBuildError):
        prepare.prepare(given)
    stopped(here, given, "features")


# --- the private files -------------------------------------------------------------------------


def test_a_file_is_written_whole_or_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "folder" / "file"
    assert save(path, b"first") == hashlib.sha256(b"first").hexdigest()

    def crash(handle: int) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr("os.fsync", crash)
        with pytest.raises(OSError, match="disk full"):
            save(path, b"second")
    assert path.read_bytes() == b"first"


def test_a_table_is_read_by_its_hash_in_order_and_only_the_years_asked_for(tmp_path: Path) -> None:
    table = pd.DataFrame(
        {"collision_index": ["b", "a", "c"], "collision_year": [2021, 2021, 2019], "x": [1, 2, 3]}
    )
    path = tmp_path / "table.parquet"
    table.to_parquet(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert read_table(path, digest)["x"].tolist() == [3, 2, 1]
    assert read_table(path, digest, years=[2021])["x"].tolist() == [2, 1]
    assert list(read_table(path, digest, columns=[*KEYS]).columns) == list(KEYS)
    with pytest.raises(StoreError, match=r"table\.parquet"):
        read_table(path, "0" * 64)
