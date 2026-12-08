"""Tests for the protocol's baselines (§5): prior rate, rule heuristic, logistic regression."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from goldenhour.features.allowlist import LeakageError, load_allowlist
from goldenhour.models import baselines, gate

ALLOWLIST = load_allowlist()
MIN_SPEED = 60


def _heuristic_input(rows: list[tuple[bool, bool, float, str]]) -> pd.DataFrame:
    pedestrian, motorcycle, speed, light = zip(*rows, strict=True)
    return pd.DataFrame(
        {
            "pedestrian_casualty": pd.Series(pedestrian, dtype=bool),
            "motorcycle_involved": pd.Series(motorcycle, dtype=bool),
            "speed_limit": pd.Series(speed, dtype="float64"),
            "light_conditions": pd.Series(light, dtype="string"),
        }
    )


def test_the_heuristic_scores_one_point_per_criterion_met() -> None:
    cases = [
        ((True, False, 30.0, "1"), 1),  # a pedestrian casualty only
        ((False, True, 60.0, "6"), 3),  # motorcycle, 60 mph, darkness without lighting
        ((False, False, 70.0, "4"), 1),  # speed only: darkness with lights lit does not count
        ((False, False, math.nan, "6"), 1),  # a missing speed limit never counts
        ((False, False, 50.0, "5"), 0),  # lights present but unlit (5) is not "no lighting"
        ((True, True, 20.0, "7"), 1),  # pedestrian and motorcycle make one criterion
        ((False, False, math.nan, "-1"), 0),
    ]
    frame = _heuristic_input([row for row, _ in cases])
    score = baselines.heuristic_score(frame, ALLOWLIST, MIN_SPEED)
    assert score.tolist() == [expected for _, expected in cases]
    assert score.dtype == np.int64


def test_the_heuristic_reads_only_permitted_features() -> None:
    frame = _heuristic_input([(True, False, 30.0, "1")]).assign(ksi=[True])
    assert baselines.heuristic_score(frame, ALLOWLIST, MIN_SPEED).tolist() == [1]
    # RQ4's run without location keeps every input; a run without involvement loses two.
    assert baselines.heuristic_score(frame, ALLOWLIST, MIN_SPEED, drop_groups=["location"])[0] == 1
    with pytest.raises(LeakageError, match="pedestrian_casualty"):
        baselines.heuristic_score(frame, ALLOWLIST, MIN_SPEED, drop_groups=["involvement"])


def test_the_heuristic_refuses_flags_that_are_not_boolean() -> None:
    frame = _heuristic_input([(True, False, 30.0, "1")]).astype({"pedestrian_casualty": "int64"})
    with pytest.raises(baselines.BaselineError, match="boolean"):
        baselines.heuristic_score(frame, ALLOWLIST, MIN_SPEED)


def test_feature_kinds_follow_the_column_types() -> None:
    frame = _heuristic_input([(True, False, 30.0, "1")])
    assert baselines.feature_kinds(frame) == {
        "pedestrian_casualty": "binary",
        "motorcycle_involved": "binary",
        "speed_limit": "numeric",
        "light_conditions": "categorical",
    }
    with pytest.raises(baselines.BaselineError, match="int64"):
        baselines.feature_kinds(frame.astype({"speed_limit": "int64"}))


def _training() -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.DataFrame(
        {
            "light_conditions": pd.Series(["1", "4", "6", "1", "4", "6", "1", "4"], dtype="string"),
            "speed_limit": [30.0, 60.0, math.nan, 20.0, 70.0, 30.0, 40.0, 60.0],
            "pedestrian_casualty": [True, False, False, True, False, True, False, False],
        }
    )
    return frame, pd.Series([1, 0, 1, 0, 1, 0, 0, 0], name="ksi")


def test_the_prior_rate_gives_every_collision_the_training_rate() -> None:
    frame, ksi = _training()
    prior = gate.fit(baselines.prior_rate(), frame, ksi, ALLOWLIST)
    assert gate.predict_risk(prior, frame.head(3), ALLOWLIST).tolist() == [0.375] * 3


def test_the_logistic_regression_encodes_each_kind_of_feature() -> None:
    frame, ksi = _training()
    model = gate.fit(
        baselines.logistic_regression(baselines.feature_kinds(frame), c=1.0),
        frame,
        ksi,
        ALLOWLIST,
    )
    assert model[-1].C == 1.0
    encoded = np.asarray(model[0].transform(frame), dtype=np.float64)
    # Three one-hot columns, the standardised speed limit and its missing-value indicator,
    # then the flag as 0/1.
    assert encoded.shape == (8, 6)
    assert encoded[:, :3].sum(axis=1).tolist() == [1.0] * 8
    speed, missing = encoded[:, 3], encoded[:, 4]
    assert (speed.mean(), speed.std()) == pytest.approx((0.0, 1.0))
    # The missing limit gets the training median, 40 mph, before standardising.
    assert speed[2] == pytest.approx(speed[6])
    assert missing.argmax() == 2
    assert encoded[:, 5].tolist() == frame["pedestrian_casualty"].astype(float).tolist()


def test_the_logistic_regression_scores_a_category_unseen_in_training() -> None:
    frame, ksi = _training()
    model = gate.fit(
        baselines.logistic_regression(baselines.feature_kinds(frame), c=1.0),
        frame,
        ksi,
        ALLOWLIST,
    )
    unseen = frame.head(1).assign(light_conditions=pd.Series(["7"], dtype="string"))
    encoded = np.asarray(model[0].transform(unseen), dtype=np.float64)
    assert encoded[0, :3].tolist() == [0.0, 0.0, 0.0]
    risk = gate.predict_risk(model, unseen, ALLOWLIST)
    assert 0.0 < risk[0] < 1.0
