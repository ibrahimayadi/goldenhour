"""The rehearsal on the validation year, tried on an invented repository (issue #21).

The real rehearsal waits for the owner's word. Nothing here reads real data.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from goldenhour.params import load_params
from goldenhour.test_run import approval, rehearse, score, shifts
from goldenhour.test_run.approval import STORE, NotApprovedError
from run_repo import MODULE, refuse_network
from run_world import IDENTIFIER, TEST_YEAR, VALIDATION_YEAR, World, population, write_lock

BASELINES, LIGHTGBM = rehearse.SAVED
BORDERLINE = "reports/metrics/lightgbm_borderline.json"
VARIANTS = "reports/metrics/lightgbm_regime_variants.json"
SEEDS = load_params().seeds
CALIBRATED = [
    "prior_rate",
    "logistic_regression",
    *(f"seed_{seed}" for seed in SEEDS),
    "borderline",
    "without_regime",
]
"""Every model that the rehearsal scores, but the heuristic, which has no calibrated risk."""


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
    (cutoffs,) = re.findall(r"cut-offs on the calibrated risks are .*: (.*)", caplog.text)
    assert sorted(cutoffs.split(", ")) == sorted(["heuristic", *CALIBRATED])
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


def with_scores(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[pd.DataFrame], pd.DataFrame]
) -> None:
    """The run's own predictions, changed before the rehearsal compares them."""
    real = score.score_year
    monkeypatch.setattr(rehearse, "score_year", lambda *a, **k: change(real(*a, **k)))


@pytest.mark.parametrize("name", CALIBRATED)
def test_another_calibrated_risk_is_reported(
    here: World, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """The scores and the published metrics stay the same: only the cut-offs can tell."""
    column = f"{name}_calibrated"
    with_scores(monkeypatch, lambda table: table.assign(**{column: table[column] * (1 - 1e-12)}))
    with pytest.raises(
        rehearse.RehearsalError,
        match=rf"^not the frozen cut-offs: {name} at 10, 20, 30% \(no difference is above 1e-09 ",
    ):
        rehearse.rehearse(here.path)


def test_the_calibrator_of_another_seed_is_found(
    here: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every model that differs is named, and that rounding does not explain it."""
    real = score.load_models

    def exchanged(*args: object) -> score.Models:
        models = real(*args)  # type: ignore[arg-type]
        first, second, *others = models.lightgbm.seeds
        seeds = (
            replace(first, calibrator=second.calibrator),
            replace(second, calibrator=first.calibrator),
            *others,
        )
        return replace(models, lightgbm=replace(models.lightgbm, seeds=seeds))

    monkeypatch.setattr(rehearse, "load_models", exchanged)
    first, second = (f"seed_{seed} at 10, 20, 30%" for seed in SEEDS[:2])
    with pytest.raises(
        rehearse.RehearsalError,
        match=rf"^not the frozen cut-offs: {first}; {second} \(some differences are above 1e-09 ",
    ):
        rehearse.rehearse(here.path)


@pytest.mark.parametrize("name", ["prior_rate", "heuristic", "logistic_regression"])
@pytest.mark.parametrize("part", ["score", "tied_fraction"])
def test_another_published_cut_off_is_reported(here: World, name: str, part: str) -> None:
    path = here.path / score.BASELINE_THRESHOLDS
    content = json.loads(path.read_text(encoding="utf-8"))
    content["models"][name]["thresholds"]["20"][part] *= 1 + 1e-12
    here.repo.write(score.BASELINE_THRESHOLDS, json.dumps(content))
    here.repo.commit("exp: another cut-off (#8)")
    with pytest.raises(
        rehearse.RehearsalError,
        match=rf"^not the frozen cut-offs: {name} at 20% \(no difference is above 1e-09 ",
    ):
        rehearse.rehearse(here.path)


@pytest.mark.parametrize(("budget", "change"), [("20", "missing"), ("40", "new")])
def test_a_missing_or_a_new_budget_is_reported(here: World, budget: str, change: str) -> None:
    content = json.loads((here.path / score.BASELINE_THRESHOLDS).read_text(encoding="utf-8"))
    thresholds = content["models"]["heuristic"]["thresholds"]
    if change == "missing":
        del thresholds[budget]
    else:
        thresholds[budget] = thresholds["30"]
    here.repo.write(score.BASELINE_THRESHOLDS, json.dumps(content))
    here.repo.commit("exp: other budgets (#8)")
    with pytest.raises(
        rehearse.RehearsalError,
        match=rf"^not the frozen cut-offs: heuristic at {budget}% \(some differences are above ",
    ):
        rehearse.rehearse(here.path)


@pytest.mark.parametrize(
    "change",
    [
        lambda table: table.drop(columns="borderline_calibrated"),
        lambda table: table.assign(new_calibrated=0.5),
    ],
)
def test_every_calibrated_risk_needs_its_cut_offs(
    here: World,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[pd.DataFrame], pd.DataFrame],
) -> None:
    with_scores(monkeypatch, change)
    with pytest.raises(rehearse.RehearsalError, match="not those of the models that were scored"):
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
