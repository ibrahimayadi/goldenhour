"""The rehearsal on the validation year, tried on an invented repository (issue #21).

The real rehearsal waits for the owner's word. Nothing here reads real data.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from goldenhour.test_run import approval, rehearse, score, shifts
from goldenhour.test_run.approval import STORE, NotApprovedError
from run_repo import MODULE, refuse_network
from run_world import IDENTIFIER, TEST_YEAR, VALIDATION_YEAR, World, population, write_lock

BASELINES, LIGHTGBM = rehearse.SAVED
BORDERLINE = "reports/metrics/lightgbm_borderline.json"
VARIANTS = "reports/metrics/lightgbm_regime_variants.json"


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    refuse_network(monkeypatch)


@pytest.fixture
def here(world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return world.own(tmp_path, monkeypatch)


def snapshot(folder: Path) -> dict[str, str]:
    """Every file's hash, git's own folder included: the run's log is there."""
    return {
        path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in folder.rglob("*")
        # git may refresh its index when it is asked for the status.
        if path.is_file() and path != folder / ".git" / "index"
    }


def test_the_validation_year_comes_out_as_the_pipeline_has_it(
    here: World, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The run's own code gives the pipeline's features and scores, and leaves no trace."""
    asked: list[int] = []
    real = score.score_year

    def scored(*args: object, year: int, **kwargs: object) -> pd.DataFrame:
        asked.append(year)
        return real(*args, year=year, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(rehearse, "score_year", scored)
    monkeypatch.setattr(shifts, "shifted", lambda *a, **k: pytest.fail("S4b is the run's alone"))
    before = snapshot(here.path)
    with caplog.at_level("DEBUG"):
        compared = rehearse.rehearse(here.path)
    rows = population(here.rows, VALIDATION_YEAR)
    assert compared == len(rows)
    assert asked == [VALIDATION_YEAR]
    assert snapshot(here.path) == before
    assert not (here.path / STORE).exists()
    assert not re.search(IDENTIFIER, caplog.text)
    assert str(TEST_YEAR) not in caplog.text
    assert "The metrics of borderline are the published ones: pr_auc" in caplog.text
    assert "The metrics of without_regime are the published ones: pr_auc" in caplog.text
    # The model of S4a was fitted on other regimes for this year.
    assert score.FLAG_MONTHS not in caplog.text


def rewrite(world: World, name: str, change: Callable[[pd.DataFrame], pd.DataFrame]) -> None:
    """Change one of the pipeline's tables, and the lock file with it."""
    path = world.path / name
    change(pd.read_parquet(path)).to_parquet(path, index=False)
    write_lock(world.path)
    world.repo.commit("exp: another output (#8)")


def one_score_less(table: pd.DataFrame) -> pd.DataFrame:
    name = next(str(column) for column in table if str(column).startswith("seed_"))
    return table.assign(**{name: table[name].where(table.index != 7, table[name] * (1 - 1e-12))})


def another_value(table: pd.DataFrame) -> pd.DataFrame:
    chosen = table.index == table.index[table["collision_year"] == VALIDATION_YEAR][3]
    return table.assign(speed_limit=table["speed_limit"].where(~chosen, 40.0))


@pytest.mark.parametrize(
    ("name", "change", "match"),
    [
        (LIGHTGBM, one_score_less, "the scores differ in seed_"),
        (BASELINES, lambda t: t.assign(heuristic_score=0.5), "the scores differ in heuristic"),
        (BASELINES, lambda t: t.iloc[1:], "other collisions"),
        (LIGHTGBM, lambda t: t.assign(new_score=0.5), "holds other scores"),
        (LIGHTGBM, lambda t: t[["collision_index"]], "holds other scores"),
        ("data/features/collisions.parquet", another_value, "the features differ in speed_limit"),
        (
            "data/features/collisions.parquet",
            lambda t: t.assign(ksi=~t["ksi"]),
            "the features differ in ksi",
        ),
    ],
)
def test_one_value_that_differs_is_reported_without_showing_it(
    here: World, name: str, change: Callable[[pd.DataFrame], pd.DataFrame], match: str
) -> None:
    rewrite(here, name, change)
    with pytest.raises(rehearse.RehearsalError, match=match) as raised:
        rehearse.rehearse(here.path)
    assert not re.search(IDENTIFIER, str(raised.value))


@pytest.mark.parametrize(
    ("name", "keys"),
    [(BORDERLINE, ["borderline"]), (VARIANTS, ["variants", "without_regime"])],
)
def test_another_published_metric_is_reported(here: World, name: str, keys: list[str]) -> None:
    content = json.loads((here.path / name).read_text(encoding="utf-8"))
    found = content
    for key in (*keys, "metrics", "recall_at_20"):
        found = found[key]
    found["estimate"] *= 1 + 1e-8
    here.repo.write(name, json.dumps(content))
    here.repo.commit("exp: another metric (#8)")
    with pytest.raises(
        rehearse.RehearsalError, match=f"{keys[-1]}: not the published recall_at_20$"
    ):
        rehearse.rehearse(here.path)


@pytest.mark.parametrize("name", [BASELINES, "data/features/borderline.parquet", rehearse.TOTALS])
def test_a_file_that_the_pipeline_did_not_write_is_refused(here: World, name: str) -> None:
    path = here.path / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(NotApprovedError, match="not the file that the pipeline wrote"):
        rehearse.rehearse(here.path)


def test_other_raw_files_are_refused(here: World) -> None:
    path = here.path / "data" / "raw" / "collision" / f"{VALIDATION_YEAR}.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(rehearse.RehearsalError, match=r"data/manifest\.json records"):
        rehearse.rehearse(here.path)


def test_only_main_s_code_is_rehearsed(here: World, monkeypatch: pytest.MonkeyPatch) -> None:
    here.repo.write(MODULE, '"""Changed."""\n')
    with pytest.raises(NotApprovedError, match="not the last commit"):
        rehearse.rehearse(here.path)
    here.repo.commit("feat: not merged", merged=False)
    with pytest.raises(NotApprovedError, match="not the one GitHub's main had"):
        rehearse.rehearse(here.path)
    here.repo.git("update-ref", approval.MAIN, "HEAD")
    monkeypatch.setattr(approval, "installed_packages", lambda: [("numpy", "0")])
    with pytest.raises(NotApprovedError, match="environment"):
        rehearse.rehearse(here.path)
