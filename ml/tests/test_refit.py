"""Tests for LightGBM's refit and its class-weighting choice (ADR-0019), on synthetic data only."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from goldenhour.evaluation import metrics
from goldenhour.evaluation.validation import outcomes
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.features.table import select
from goldenhour.models import baselines, gate, refit
from goldenhour.models.boosting import Boosting, load_config
from goldenhour.params import load_params

PARAMS = load_params()
SPLITS = PARAMS.splits
CONFIG = load_config()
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
READ = [*SPLITS.train_years, *SPLITS.validation_years]
# Every year in the synthetic table, the test and drift years included: the stage must read only
# the training and validation years.
ALL_YEARS = sorted({*READ, *SPLITS.test_years, *SPLITS.drift_years})
ROWS_PER_YEAR = 400
BEST: dict[str, Any] = {
    "number": 7,
    "params": {
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "lambda_l1": 0.01,
        "lambda_l2": 0.01,
        "cat_smooth": 10.0,
    },
    "rounds": 25,
    "pr_auc": 0.5,
}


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


def _write_search(path: Path, **changes: Any) -> None:
    search = {"config": CONFIG.model_dump(mode="json"), "seed": PARAMS.seeds[0], "best": BEST}
    path.write_text(json.dumps({**search, **changes}), encoding="utf-8")


def _paths(directory: Path) -> dict[str, Path]:
    return {
        "features": directory / "features.parquet",
        "tuning": directory / "tuning.json",
        "record": directory / "lightgbm.json",
        "model": directory / "lightgbm.pkl",
    }


def _run(directory: Path, **search: Any) -> tuple[dict[str, Any], dict[str, Path]]:
    paths = _paths(directory)
    if not paths["features"].exists():
        _write_table(paths["features"])
    _write_search(paths["tuning"], **search)
    payload = refit.run(
        paths["features"],
        params=PARAMS,
        allowlist=SMALL,
        config=CONFIG,
        tuning_path=paths["tuning"],
        record_path=paths["record"],
        model_path=paths["model"],
    )
    return payload, paths


@pytest.fixture(scope="module")
def stage(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], dict[str, Path]]:
    return _run(tmp_path_factory.mktemp("refit"))


def _rows(paths: dict[str, Path], years: Any) -> pd.DataFrame:
    table = pd.read_parquet(paths["features"])
    rows = table.loc[table["collision_year"].isin(years)]
    return rows.sort_values(["collision_year", "collision_index"]).reset_index(drop=True)


def test_the_stage_reads_only_the_training_and_validation_years(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_table(_paths(tmp_path)["features"])
    calls: list[dict[str, Any]] = []
    original = pd.read_parquet

    def spy(source: Path, **kwargs: Any) -> pd.DataFrame:
        calls.append(kwargs)
        return original(source, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    payload, _ = _run(tmp_path)
    # The reader drops every other year's rows, the test year included, as it decodes the file.
    assert calls == [{"filters": [("collision_year", "in", READ)]}]
    assert payload["years"] == {
        "train": list(SPLITS.train_years),
        "validation": list(SPLITS.validation_years),
    }
    assert payload["collisions"] == {
        "train": len(SPLITS.train_years) * ROWS_PER_YEAR,
        "validation": len(SPLITS.validation_years) * ROWS_PER_YEAR,
    }


def test_both_refits_are_the_best_trial_on_the_training_years_scored_on_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fitted: list[tuple[Boosting, pd.DataFrame, Any]] = []
    scored: list[pd.DataFrame] = []
    original_fit, original_predict = gate.fit, gate.predict_risk

    def fit_spy(model: Boosting, features: pd.DataFrame, target: Any, allowlist: Allowlist) -> Any:
        fitted.append((model, features.copy(), target.copy()))
        assert model.early_stopping is None
        return original_fit(model, features, target, allowlist)

    def predict_spy(model: Boosting, features: pd.DataFrame, allowlist: Allowlist) -> Any:
        scored.append(features.copy())
        return original_predict(model, features, allowlist)

    monkeypatch.setattr(refit, "fit", fit_spy)
    monkeypatch.setattr(refit, "predict_risk", predict_spy)
    payload, paths = _run(tmp_path)

    train = _rows(paths, SPLITS.train_years)
    ratio = refit.positive_weight(outcomes(train))
    shared = {**CONFIG.fixed, **BEST["params"], "seed": PARAMS.seeds[0]}
    weighted = {**shared, "scale_pos_weight": ratio}
    assert [model.params for model, _, _ in fitted] == [shared, weighted]
    assert [model.rounds for model, _, _ in fitted] == [BEST["rounds"]] * 2
    assert [model.best_iteration_ for model, _, _ in fitted] == [BEST["rounds"]] * 2
    for _, features, target in fitted:
        pd.testing.assert_frame_equal(features, select(train, SMALL))
        np.testing.assert_array_equal(np.asarray(target, dtype=np.float64), outcomes(train))
    validation = select(_rows(paths, SPLITS.validation_years), SMALL)
    assert len(scored) == 2
    for features in scored:
        pd.testing.assert_frame_equal(features, validation)
    assert payload["positive_weight"] == ratio


def test_the_record_holds_both_scores_and_the_saved_model_is_the_chosen_one(
    stage: tuple[dict[str, Any], dict[str, Path]],
) -> None:
    payload, paths = stage
    assert json.loads(paths["record"].read_text(encoding="utf-8")) == payload
    scores = payload["pr_auc"]
    assert set(scores) == {refit.UNWEIGHTED, refit.WEIGHTED}
    wins = refit.weighting_wins(scores[refit.UNWEIGHTED], scores[refit.WEIGHTED])
    assert payload["chosen"] == (refit.WEIGHTED if wins else refit.UNWEIGHTED)
    assert (payload["seed"], payload["trial"], payload["rounds"]) == (
        PARAMS.seeds[0],
        BEST["number"],
        BEST["rounds"],
    )
    assert payload["params"] == BEST["params"]
    with paths["model"].open("rb") as handle:
        model = pickle.load(handle)  # noqa: S301 - the test's own model, written above
    assert isinstance(model, Boosting)
    assert ("scale_pos_weight" in model.params) == (payload["chosen"] == refit.WEIGHTED)
    validation = _rows(paths, SPLITS.validation_years)
    risk = gate.predict_risk(model, select(validation, SMALL), SMALL).values
    assert metrics.pr_auc(outcomes(validation), risk) == scores[payload["chosen"]]


@pytest.mark.parametrize(
    ("unweighted", "weighted", "chosen"),
    [(0.4, 0.4, refit.UNWEIGHTED), (0.4, 0.5, refit.WEIGHTED), (0.5, 0.4, refit.UNWEIGHTED)],
)
def test_weighting_is_kept_only_when_strictly_higher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unweighted: float, weighted: float, chosen: str
) -> None:
    given = iter([unweighted, weighted])
    monkeypatch.setattr(metrics, "pr_auc", lambda *_: next(given))
    payload, paths = _run(tmp_path)
    assert payload["chosen"] == chosen
    with paths["model"].open("rb") as handle:
        model = pickle.load(handle)  # noqa: S301 - the test's own model, written above
    assert ("scale_pos_weight" in model.params) == (chosen == refit.WEIGHTED)


def test_the_positive_weight_is_the_negative_to_positive_ratio() -> None:
    assert refit.positive_weight(np.array([1.0, 0.0, 0.0, 0.0])) == 3.0
    for one_class in (np.zeros(4), np.ones(4)):
        with pytest.raises(ValueError, match="both outcomes"):
            refit.positive_weight(one_class)


def test_two_runs_write_the_same_record(
    stage: tuple[dict[str, Any], dict[str, Path]], tmp_path: Path
) -> None:
    _, paths = _run(tmp_path)
    assert paths["record"].read_bytes() == stage[1]["record"].read_bytes()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"seed": PARAMS.seeds[0] + 1}, "first seed differs"),
        (
            {"config": CONFIG.model_copy(update={"max_rounds": 9}).model_dump(mode="json")},
            "config differs",
        ),
    ],
)
def test_a_search_with_another_config_or_seed_is_refused_before_any_data_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, Any], message: str
) -> None:
    paths = _paths(tmp_path)
    _write_table(paths["features"])
    reads: list[Any] = []
    monkeypatch.setattr(pd, "read_parquet", lambda *args, **kwargs: reads.append(args))
    with pytest.raises(ValueError, match=message):
        _run(tmp_path, **change)
    assert reads == []
    assert not paths["record"].exists()
    assert not paths["model"].exists()


def test_the_committed_choice_is_the_one_made_on_2026_12_16() -> None:
    """ADR-0019: the choice is final. A rerun that changes it fails here and stops work."""
    record = json.loads(refit.DEFAULT_RECORD_PATH.read_text(encoding="utf-8"))
    assert record["chosen"] == refit.UNWEIGHTED


def test_the_command_runs_the_stage_on_the_given_table(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(features_path: Path, **kwargs: Any) -> dict[str, Any]:
        seen["features"] = features_path
        return {}

    monkeypatch.setattr(refit, "run", fake)
    assert refit.main(["--features", "table.parquet"]) == 0
    assert seen["features"] == Path("table.parquet")
