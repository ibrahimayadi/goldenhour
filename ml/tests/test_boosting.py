"""Tests for LightGBM behind the gate (ADR-0018), on synthetic data only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from goldenhour.features.allowlist import LeakageError, load_allowlist
from goldenhour.models import baselines, gate
from goldenhour.models.boosting import (
    DEFAULT_CONFIG_PATH,
    Boosting,
    BoostingConfig,
    BoostingError,
    EarlyStopping,
    Range,
    load_config,
)

ALLOWLIST = load_allowlist()
# The heuristic's four inputs: one feature of each kind the table holds.
SMALL = ALLOWLIST.model_copy(
    update={
        "features": tuple(
            feature
            for feature in ALLOWLIST.features
            if feature.name in baselines.HEURISTIC_FEATURES
        )
    }
)
CONFIG = load_config()
PARAMS = {**CONFIG.fixed, "learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 20, "seed": 0}


def _frame(rows: int, seed: int, lights: tuple[str, ...] = ("1", "4", "6", "-1")) -> pd.DataFrame:
    generator = np.random.default_rng(seed)
    pedestrian = generator.random(rows) < 0.2
    speed = generator.choice([20.0, 30.0, 60.0, 70.0, np.nan], rows)
    light = generator.choice(list(lights), rows)
    eta = -1.5 + 1.5 * pedestrian + 0.03 * np.nan_to_num(speed, nan=30.0) + 0.8 * (light == "6")
    return pd.DataFrame(
        {
            "ksi": generator.random(rows) < 1.0 / (1.0 + np.exp(-eta)),
            "pedestrian_casualty": pedestrian,
            "motorcycle_involved": generator.random(rows) < 0.1,
            "speed_limit": speed,
            "light_conditions": pd.Series(light, dtype="string"),
        }
    )


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[:, list(baselines.HEURISTIC_FEATURES)]


def _fitted(frame: pd.DataFrame, rounds: int = 30, **kwargs: object) -> Boosting:
    model = Boosting(PARAMS, rounds, **kwargs)  # type: ignore[arg-type]
    return gate.fit(model, _features(frame), frame["ksi"], SMALL)


def test_the_gate_fits_and_scores_it() -> None:
    frame = _frame(2000, seed=0)
    model = _fitted(frame)
    probabilities = model.predict_proba(_features(frame))
    assert probabilities.shape == (2000, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    risk = gate.predict_risk(model, _features(frame), SMALL)
    assert ((risk.values > 0.0) & (risk.values < 1.0)).all()
    # The fit learned something: KSI collisions score higher on average.
    y = frame["ksi"].to_numpy()
    assert risk.values[y].mean() > risk.values[~y].mean()


def test_the_label_cannot_reach_it() -> None:
    frame = _frame(500, seed=1)
    with pytest.raises(LeakageError):
        gate.fit(Boosting(PARAMS, 5), frame, frame["ksi"], SMALL)


def test_one_seed_gives_identical_predictions() -> None:
    frame = _frame(2000, seed=2)
    first = _fitted(frame).predict_proba(_features(frame))
    second = _fitted(frame).predict_proba(_features(frame))
    np.testing.assert_array_equal(first, second)


def test_categories_come_from_the_fit_and_an_unseen_one_is_missing() -> None:
    train = _frame(2000, seed=3, lights=("1", "4", "6"))
    model = _fitted(train)
    assert model.categories_ == {"light_conditions": ["1", "4", "6"]}
    later = _features(_frame(300, seed=4, lights=("1", "6", "7")))
    unseen = later["light_conditions"].eq("7").to_numpy()
    assert unseen.any()
    as_missing = later.copy()
    as_missing.loc[unseen, "light_conditions"] = pd.NA
    np.testing.assert_array_equal(model.predict_proba(later), model.predict_proba(as_missing))


def test_predictions_need_the_fit_s_columns() -> None:
    frame = _frame(500, seed=5)
    model = _fitted(frame)
    reordered = _features(frame).iloc[:, ::-1]
    with pytest.raises(BoostingError, match="columns differ"):
        model.predict_proba(reordered)


def test_the_early_stopping_frame_needs_the_fit_s_columns() -> None:
    frame = _frame(500, seed=6)
    stopping = EarlyStopping(
        _features(frame).iloc[:, ::-1], frame["ksi"].to_numpy(float), 5, "average_precision"
    )
    with pytest.raises(BoostingError, match="columns differ"):
        _fitted(frame, early_stopping=stopping)


def test_early_stopping_ends_the_fit_and_sets_the_rounds_used() -> None:
    train, held_out = _frame(2000, seed=7), _frame(1000, seed=8)
    # A label of pure noise on the held-out frame: its score stops improving at once.
    noise = np.random.default_rng(9).random(1000) < 0.3
    stopping = EarlyStopping(_features(held_out), noise.astype(float), 5, "average_precision")
    model = _fitted(train, rounds=500, early_stopping=stopping)
    assert 1 <= model.best_iteration_ < 500
    assert model.booster_ is not None
    expected = model.booster_.predict(
        model._encode(_features(held_out)), num_iteration=model.best_iteration_
    )
    np.testing.assert_array_equal(model.predict_proba(_features(held_out))[:, 1], expected)


def test_without_early_stopping_every_round_is_used() -> None:
    model = _fitted(_frame(500, seed=10), rounds=12)
    assert model.best_iteration_ == 12
    assert model.booster_ is not None
    assert model.booster_.num_trees() == 12


def test_a_column_of_another_type_is_refused() -> None:
    frame = _frame(200, seed=11)
    features = _features(frame).assign(speed_limit=lambda f: f["speed_limit"].fillna(0).astype(int))
    with pytest.raises(BoostingError, match="no encoding"):
        Boosting(PARAMS, 5).fit(features, frame["ksi"])


def test_it_needs_a_seed_and_a_round() -> None:
    with pytest.raises(BoostingError, match="seed"):
        Boosting({**CONFIG.fixed}, 5)
    with pytest.raises(BoostingError, match="round"):
        Boosting(PARAMS, 0)
    with pytest.raises(BoostingError, match="not fitted"):
        Boosting(PARAMS, 5).predict_proba(_features(_frame(10, seed=12)))


def test_the_committed_config_is_valid() -> None:
    config = load_config(DEFAULT_CONFIG_PATH)
    assert config.fixed["deterministic"] is True
    assert config.fixed["force_row_wise"] is True
    assert isinstance(config.fixed["num_threads"], int)
    assert config.max_rounds > 0
    assert config.search_space


@pytest.mark.parametrize(
    ("bounds", "message"),
    [
        ({"low": 1.0, "high": 1.0}, "increasing"),
        ({"low": 0.0, "high": 1.0, "log": True}, "positive"),
        ({"low": 1.5, "high": 4.0, "integer": True}, "whole-number"),
    ],
)
def test_a_bad_range_is_refused(bounds: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Range.model_validate(bounds)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"fixed": {**CONFIG.fixed, "num_leaves": 31}}, "both fixed and searched"),
        ({"fixed": {**CONFIG.fixed, "seed": 0}}, "set by the code"),
        ({"fixed": {**CONFIG.fixed, "scale_pos_weight": 3.0}}, "set by the code"),
        ({"search_space": {}}, "empty"),
    ],
)
def test_a_bad_config_is_refused(tmp_path: Path, change: dict[str, object], message: str) -> None:
    raw = {**CONFIG.model_dump(), **change}
    path = tmp_path / "lightgbm.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError, match=message):
        load_config(path)
    with pytest.raises(ValidationError, match=message):
        BoostingConfig.model_validate(raw)
