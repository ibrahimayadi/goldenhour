"""Tests for LightGBM's search on the inner split (ADR-0018), on synthetic data only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import pytest

from goldenhour.evaluation import metrics
from goldenhour.features.allowlist import load_allowlist
from goldenhour.models import baselines, tuning
from goldenhour.models.boosting import Range, load_config
from goldenhour.params import load_params

BASE = load_params()
TRIALS = 3
PARAMS = BASE.model_copy(
    update={"tuning": BASE.tuning.model_copy(update={"optuna_trials": TRIALS})}
)
CONFIG = load_config().model_copy(update={"max_rounds": 40})
ALLOWLIST = load_allowlist()
SMALL = ALLOWLIST.model_copy(
    update={
        "features": tuple(
            feature
            for feature in ALLOWLIST.features
            if feature.name in baselines.HEURISTIC_FEATURES
        )
    }
)
INNER = [*BASE.splits.inner_train_years, *BASE.splits.inner_validation_years]
# Every year in the synthetic table, the validation, test and drift years included: the stage
# must read only the inner split's.
ALL_YEARS = sorted(
    {
        *INNER,
        *BASE.splits.validation_years,
        *BASE.splits.test_years,
        *BASE.splits.drift_years,
    }
)
ROWS_PER_YEAR = 400


def _write_table(path: Path) -> None:
    generator = np.random.default_rng(0)
    frames = []
    for year in ALL_YEARS:
        pedestrian = generator.random(ROWS_PER_YEAR) < 0.2
        speed = generator.choice([20.0, 30.0, 60.0, 70.0, np.nan], ROWS_PER_YEAR)
        eta = -1.5 + 1.5 * pedestrian + 0.03 * np.nan_to_num(speed, nan=30.0)
        frames.append(
            pd.DataFrame(
                {
                    "collision_index": [f"{year}{n:09d}" for n in range(ROWS_PER_YEAR)],
                    "collision_year": year,
                    "ksi": generator.random(ROWS_PER_YEAR) < 1.0 / (1.0 + np.exp(-eta)),
                    "pedestrian_casualty": pedestrian,
                    "motorcycle_involved": generator.random(ROWS_PER_YEAR) < 0.1,
                    "speed_limit": speed,
                    "light_conditions": pd.Series(
                        generator.choice(["1", "4", "6", "-1"], ROWS_PER_YEAR), dtype="string"
                    ),
                }
            )
        )
    pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=0).to_parquet(
        path, index=False
    )


def _run(directory: Path) -> tuple[dict[str, Any], Path]:
    features = directory / "features.parquet"
    _write_table(features)
    path = directory / "tuning.json"
    payload = tuning.run(features, params=PARAMS, allowlist=SMALL, config=CONFIG, tuning_path=path)
    return payload, path


@pytest.fixture(scope="module")
def stage(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    return _run(tmp_path_factory.mktemp("tuning"))


def test_the_stage_reads_only_the_inner_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    original = pd.read_parquet

    def spy(source: Path, **kwargs: Any) -> pd.DataFrame:
        calls.append(kwargs)
        return original(source, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    payload, _ = _run(tmp_path)
    # The reader drops every other year's rows, 2023 included, as it decodes the file.
    assert calls == [{"filters": [("collision_year", "in", INNER)]}]
    assert payload["years"] == {
        "train": list(BASE.splits.inner_train_years),
        "validation": list(BASE.splits.inner_validation_years),
    }
    inner_train = len(BASE.splits.inner_train_years)
    assert payload["collisions"] == {
        "train": inner_train * ROWS_PER_YEAR,
        "validation": ROWS_PER_YEAR,
    }


def test_it_records_every_trial_and_the_best(stage: tuple[dict[str, Any], Path]) -> None:
    payload, path = stage
    assert json.loads(path.read_text(encoding="utf-8")) == payload
    trials = payload["trials"]
    assert [trial["number"] for trial in trials] == list(range(TRIALS))
    for trial in trials:
        assert set(trial["params"]) == set(CONFIG.search_space)
        assert 1 <= trial["rounds"] <= CONFIG.max_rounds
        assert 0.0 <= trial["pr_auc"] <= 1.0
    assert payload["best"] == max(trials, key=lambda trial: trial["pr_auc"])
    assert payload["seed"] == BASE.seeds[0]
    assert set(payload["versions"]) == {"lightgbm", "optuna"}


def test_two_runs_write_the_same_bytes(stage: tuple[dict[str, Any], Path], tmp_path: Path) -> None:
    _, again = _run(tmp_path)
    assert again.read_bytes() == stage[1].read_bytes()


def test_a_tie_keeps_the_earliest_trial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metrics, "pr_auc", lambda y, score: 0.5)
    payload, _ = _run(tmp_path)
    assert payload["best"]["number"] == 0


def test_the_inner_split_needs_one_validation_year(tmp_path: Path) -> None:
    splits = PARAMS.splits.model_copy(update={"inner_validation_years": (2021, 2022)})
    with pytest.raises(ValueError, match="exactly one validation year"):
        tuning.run(
            tmp_path / "unused.parquet",
            params=PARAMS.model_copy(update={"splits": splits}),
            allowlist=SMALL,
            config=CONFIG,
            tuning_path=tmp_path / "tuning.json",
        )


def test_draws_stay_in_their_ranges() -> None:
    space = {
        "whole": Range(low=2, high=64, log=True, integer=True),
        "share": Range(low=0.5, high=1.0),
        "scale": Range(low=1.0e-8, high=10.0, log=True),
    }
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(20):
        drawn = tuning.suggest(study.ask(), space)
        assert list(drawn) == list(space)
        assert isinstance(drawn["whole"], int)
        assert 2 <= drawn["whole"] <= 64
        assert isinstance(drawn["share"], float)
        assert 0.5 <= drawn["share"] <= 1.0
        assert 1.0e-8 <= drawn["scale"] <= 10.0


def test_the_command_runs_the_stage_on_the_given_table(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(features_path: Path, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs, features=features_path)
        return {}

    monkeypatch.setattr(tuning, "run", fake)
    assert tuning.main(["--features", "table.parquet"]) == 0
    assert seen["features"] == Path("table.parquet")
    assert seen["params"] == BASE
    assert seen["config"] == load_config()
