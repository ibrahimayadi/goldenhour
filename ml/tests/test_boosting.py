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
# Subsampling rows and features, so the seed changes the model.
PARAMS = {
    **CONFIG.fixed,
    "learning_rate": 0.1,
    "num_leaves": 7,
    "min_data_in_leaf": 20,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.7,
    "seed": 0,
}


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


def test_the_gate_explains_it_with_contributions_that_add_up_to_its_risk() -> None:
    # Rows keep their own labels, as in a sample of the year.
    frame = _frame(2000, seed=20).set_axis(range(5000, 7000))
    model = _fitted(frame)
    explained = gate.explain_risk(model, _features(frame), SMALL)
    risk = gate.predict_risk(model, _features(frame), SMALL).values
    np.testing.assert_array_equal(explained.risk.values, risk)
    assert list(explained.contributions.columns) == list(baselines.HEURISTIC_FEATURES)
    assert explained.contributions.index.equals(frame.index)
    log_odds = explained.base + explained.contributions.sum(axis=1).to_numpy()
    np.testing.assert_allclose(log_odds, np.log(risk / (1.0 - risk)), rtol=0.0, atol=1e-9)


def test_each_contribution_is_in_its_own_feature_s_column() -> None:
    """Only a pedestrian tells the outcomes apart here, so only that column may be non-zero."""
    frame = _frame(1000, seed=21).assign(
        ksi=lambda data: data["pedestrian_casualty"],
        motorcycle_involved=False,
        speed_limit=30.0,
        light_conditions=pd.Series("1", index=range(1000), dtype="string"),
    )
    model = Boosting({**PARAMS, "feature_fraction": 1.0}, 5)
    gate.fit(model, _features(frame), frame["ksi"], SMALL)
    contributions = gate.explain_risk(model, _features(frame), SMALL).contributions
    others = contributions.drop(columns="pedestrian_casualty")
    assert (others.to_numpy() == 0.0).all()
    pedestrian = frame["pedestrian_casualty"]
    assert (contributions.loc[pedestrian, "pedestrian_casualty"] > 0.0).all()
    assert (contributions.loc[~pedestrian, "pedestrian_casualty"] < 0.0).all()


def test_contributions_use_the_rounds_the_predictions_use() -> None:
    frame = _frame(1000, seed=22)
    model = _fitted(frame, rounds=30)
    model.best_iteration_ = 10
    ten_rounds = _fitted(frame, rounds=10)
    np.testing.assert_allclose(
        gate.explain_risk(model, _features(frame), SMALL).contributions,
        gate.explain_risk(ten_rounds, _features(frame), SMALL).contributions,
        rtol=0.0,
        atol=1e-12,
    )


def test_contributions_need_a_fitted_model_and_the_fit_s_columns() -> None:
    frame = _frame(500, seed=23)
    with pytest.raises(BoostingError, match="not fitted"):
        Boosting(PARAMS, 5).predict_contributions(_features(frame))
    with pytest.raises(BoostingError, match="columns differ"):
        _fitted(frame).predict_contributions(_features(frame).iloc[:, ::-1])


def test_the_label_cannot_reach_the_contributions() -> None:
    frame = _frame(500, seed=24)
    with pytest.raises(LeakageError):
        gate.explain_risk(_fitted(frame), frame, SMALL)


def test_one_seed_gives_identical_predictions() -> None:
    frame = _frame(2000, seed=2)
    first = _fitted(frame).predict_proba(_features(frame))
    second = _fitted(frame).predict_proba(_features(frame))
    np.testing.assert_array_equal(first, second)


def test_another_seed_gives_another_model() -> None:
    frame = _frame(2000, seed=2)
    first = _fitted(frame).predict_proba(_features(frame))
    other = Boosting({**PARAMS, "seed": 1}, 30)
    second = gate.fit(other, _features(frame), frame["ksi"], SMALL).predict_proba(_features(frame))
    assert not np.array_equal(first, second)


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


def test_the_label_cannot_reach_it_through_the_early_stopping_frame() -> None:
    frame, held_out = _frame(500, seed=13), _frame(300, seed=14)
    with_label = _features(held_out).assign(ksi=held_out["ksi"])
    stopping = EarlyStopping(with_label, held_out["ksi"].to_numpy(float), 5, "average_precision")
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
    # The configured metric, not LightGBM's default for the objective, stopped the fit.
    assert set(model.booster_.best_score["valid_0"]) == {"average_precision"}
    # The fitted model holds none of the held-out rows.
    assert model.early_stopping is None
    held_out_features = _features(held_out)
    every_round = Boosting(PARAMS, model.best_iteration_)
    gate.fit(every_round, _features(train), train["ksi"], SMALL)
    np.testing.assert_array_equal(
        model.predict_proba(held_out_features), every_round.predict_proba(held_out_features)
    )


def test_without_early_stopping_every_round_is_used() -> None:
    model = _fitted(_frame(500, seed=10), rounds=12)
    assert model.best_iteration_ == 12
    assert model.booster_ is not None
    assert model.booster_.num_trees() == 12


def test_without_a_split_left_the_rounds_used_are_the_trees_built() -> None:
    frame = _frame(200, seed=15)
    model = Boosting({**PARAMS, "min_data_in_leaf": 1000}, 12)
    gate.fit(model, _features(frame), frame["ksi"], SMALL)
    assert model.booster_ is not None
    assert model.best_iteration_ == model.booster_.current_iteration() < 12


def test_a_failed_fit_leaves_the_model_unfitted() -> None:
    frame = _frame(200, seed=16)
    features = _features(frame).assign(speed_limit=lambda f: f["speed_limit"].fillna(0).astype(int))
    model = Boosting(PARAMS, 5)
    with pytest.raises(BoostingError, match="no encoding"):
        model.fit(features, frame["ksi"])
    assert model.columns_ is None
    assert model.categories_ == {}
    assert model.booster_ is None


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


def test_the_committed_config_is_adr_0018s() -> None:
    """The config can change only with ADR-0018: its values are pinned here."""
    config = load_config(DEFAULT_CONFIG_PATH)
    assert config.fixed == {
        "objective": "binary",
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": 4,
        "verbosity": -1,
        "bagging_freq": 1,
    }
    assert config.max_rounds == 5000
    assert config.early_stopping_metric == "average_precision"
    assert {name: bounds.model_dump() for name, bounds in config.search_space.items()} == {
        "learning_rate": {"low": 0.02, "high": 0.3, "log": True, "integer": False},
        "num_leaves": {"low": 15, "high": 255, "log": True, "integer": True},
        "min_data_in_leaf": {"low": 20, "high": 1000, "log": True, "integer": True},
        "feature_fraction": {"low": 0.5, "high": 1.0, "log": False, "integer": False},
        "bagging_fraction": {"low": 0.5, "high": 1.0, "log": False, "integer": False},
        "lambda_l1": {"low": 1.0e-8, "high": 10.0, "log": True, "integer": False},
        "lambda_l2": {"low": 1.0e-8, "high": 10.0, "log": True, "integer": False},
        "cat_smooth": {"low": 1.0, "high": 100.0, "log": True, "integer": False},
    }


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


SPACE = {name: bounds.model_dump() for name, bounds in CONFIG.search_space.items()}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"fixed": {**CONFIG.fixed, "num_leaves": 31}}, "both fixed and searched"),
        ({"fixed": {**CONFIG.fixed, "seed": 0}}, "set by the code"),
        ({"fixed": {**CONFIG.fixed, "scale_pos_weight": 3.0}}, "set by the code"),
        ({"fixed": {**CONFIG.fixed, "is_unbalance": True}}, "set by the code"),
        ({"fixed": {**CONFIG.fixed, "num_iterations": 3}}, "set by the code"),
        (
            {"search_space": {**SPACE, "scale_pos_weight": {"low": 1.0, "high": 5.0}}},
            "set by the code",
        ),
        ({"fixed": {**CONFIG.fixed, "n_estimators": 3}}, "main name"),
        ({"fixed": {**CONFIG.fixed, "lamda_l1": 1.0}}, "main name"),
        ({"search_space": {**SPACE, "reg_alpha": {"low": 0.1, "high": 1.0}}}, "main name"),
        ({"fixed": {**CONFIG.fixed, "objective": "regression"}}, "binary"),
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
