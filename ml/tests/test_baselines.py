"""Tests for the protocol's baselines (§5): prior rate, rule heuristic, logistic regression."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

from goldenhour.data.build import load_involvement
from goldenhour.features.allowlist import LeakageError, load_allowlist
from goldenhour.models import baselines, gate
from goldenhour.params import load_params

ALLOWLIST = load_allowlist()
PARAMS = load_params().baselines
MIN_SPEED = PARAMS.heuristic_min_speed_limit_mph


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
    assert MIN_SPEED == 60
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


@pytest.mark.parametrize(
    ("threshold", "expected"), [(50, [1, 1, 1]), (60, [0, 1, 1]), (70, [0, 0, 1])]
)
def test_the_heuristic_reads_its_speed_threshold(threshold: int, expected: list[int]) -> None:
    frame = _heuristic_input([(False, False, speed, "1") for speed in (50.0, 60.0, 70.0)])
    assert baselines.heuristic_score(frame, ALLOWLIST, threshold).tolist() == expected


def test_the_vulnerable_road_user_codes_are_the_protocols() -> None:
    # Protocol §5 fixes these codes; an edit to involvement.yaml must not change the heuristic.
    involvement = load_involvement()
    assert involvement.vehicle["vehicle_type"]["motorcycle_involved"] == [2, 3, 4, 5, 23, 97]
    assert involvement.casualty["casualty_class"]["pedestrian_casualty"] == [3]


def test_the_heuristic_reads_only_permitted_features() -> None:
    frame = _heuristic_input([(True, False, 30.0, "1")]).assign(ksi=[True])
    assert baselines.heuristic_score(frame, ALLOWLIST, MIN_SPEED).tolist() == [1]
    # RQ4's run without location keeps every input; a run without involvement loses two.
    assert baselines.heuristic_score(frame, ALLOWLIST, MIN_SPEED, drop_groups=["location"])[0] == 1
    with pytest.raises(LeakageError, match="pedestrian_casualty"):
        baselines.heuristic_score(frame, ALLOWLIST, MIN_SPEED, drop_groups=["involvement"])


@pytest.mark.parametrize(
    ("column", "dtype", "message"),
    [
        ("pedestrian_casualty", "int64", "boolean"),
        ("speed_limit", "int64", "speed_limit"),
        ("light_conditions", "int64", "light_conditions"),
        ("light_conditions", "object", "light_conditions"),
    ],
)
def test_the_heuristic_refuses_inputs_of_another_type(
    column: str, dtype: str, message: str
) -> None:
    # Codes stored as numbers would never equal "6": the heuristic would weaken, not fail.
    frame = _heuristic_input([(True, False, 30.0, "6")]).astype({column: dtype})
    with pytest.raises(baselines.BaselineError, match=message):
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
    with pytest.raises(baselines.BaselineError, match="object"):
        baselines.feature_kinds(frame.astype({"light_conditions": "object"}))


def _training() -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.DataFrame(
        {
            "light_conditions": pd.Series(["1", "4", "6", "1", "4", "6", "1", "4"], dtype="string"),
            "speed_limit": [30.0, 60.0, math.nan, 20.0, 70.0, 30.0, 40.0, 60.0],
            "pedestrian_casualty": [True, False, False, True, False, True, False, False],
        }
    )
    return frame, pd.Series([1, 0, 1, 0, 1, 0, 0, 0], name="ksi")


def _dense(matrix: object) -> npt.NDArray[np.float64]:
    """The encoder's output as a dense array: it is sparse on the real table."""
    toarray = getattr(matrix, "toarray", None)
    return np.asarray(toarray() if toarray is not None else matrix, dtype=np.float64)


def _fitted_regression(
    c: float = PARAMS.logistic_regression_c, max_iter: int | None = None
) -> Pipeline:
    frame, ksi = _training()
    model = baselines.logistic_regression(
        baselines.feature_kinds(frame),
        c=c,
        max_iter=PARAMS.logistic_regression_max_iter if max_iter is None else max_iter,
    )
    return gate.fit(model, frame, ksi, ALLOWLIST)


def test_the_prior_rate_gives_every_collision_the_training_rate() -> None:
    frame, ksi = _training()
    prior = gate.fit(baselines.prior_rate(), frame, ksi, ALLOWLIST)
    assert gate.predict_risk(prior, frame.head(3), ALLOWLIST).values.tolist() == [0.375] * 3


def test_the_logistic_regression_is_the_protocols_l2_fit() -> None:
    solver = _fitted_regression()[-1]
    assert (solver.C, solver.l1_ratio, solver.solver, solver.max_iter) == (
        PARAMS.logistic_regression_c,
        0.0,
        "lbfgs",
        PARAMS.logistic_regression_max_iter,
    )
    assert solver.n_iter_[0] < solver.max_iter
    # C is used: a stronger penalty shrinks the coefficients.
    strong = _fitted_regression(c=0.01)[-1]
    assert np.linalg.norm(strong.coef_) < np.linalg.norm(solver.coef_)


def test_the_logistic_regression_encodes_each_kind_of_feature() -> None:
    frame, _ = _training()
    model = _fitted_regression()
    assert model[0].get_feature_names_out().tolist() == [
        "categorical__light_conditions_1",
        "categorical__light_conditions_4",
        "categorical__light_conditions_6",
        "numeric__speed_limit",
        "missing__missingindicator_speed_limit",
        "binary__pedestrian_casualty",
    ]
    encoded = _dense(model[0].transform(frame))
    assert encoded[:, :3].sum(axis=1).tolist() == [1.0] * 8
    speed, missing = encoded[:, 3], encoded[:, 4]
    assert (speed.mean(), speed.std()) == pytest.approx((0.0, 1.0))
    # The missing limit gets the training median, 40 mph, before standardising; its indicator
    # stays 0/1, like the flag.
    assert speed[2] == pytest.approx(speed[6])
    assert missing.tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert encoded[:, 5].tolist() == frame["pedestrian_casualty"].astype(float).tolist()


def test_the_logistic_regression_scores_a_category_unseen_in_training() -> None:
    frame, _ = _training()
    model = _fitted_regression()
    unseen = frame.head(1).assign(light_conditions=pd.Series(["7"], dtype="string"))
    assert _dense(model[0].transform(unseen))[0, :3].tolist() == [0.0, 0.0, 0.0]
    risk = gate.predict_risk(model, unseen, ALLOWLIST)
    assert 0.0 < risk.values[0] < 1.0


def test_a_value_missing_only_after_training_gets_the_median_and_no_indicator() -> None:
    # number_of_vehicles is never missing in 2019-2022: a later year's missing value must not
    # stop the model, which has no indicator column for it.
    frame, ksi = _training()
    complete = frame.assign(speed_limit=frame["speed_limit"].fillna(30.0))
    model = baselines.logistic_regression(
        baselines.feature_kinds(complete),
        c=PARAMS.logistic_regression_c,
        max_iter=PARAMS.logistic_regression_max_iter,
    )
    model = gate.fit(model, complete, ksi, ALLOWLIST)
    assert not [n for n in model[0].get_feature_names_out() if n.startswith("missing__")]
    risk = gate.predict_risk(model, complete.head(1).assign(speed_limit=math.nan), ALLOWLIST)
    assert 0.0 < risk.values[0] < 1.0


def test_an_unconverged_logistic_regression_fails_at_the_gate() -> None:
    with pytest.raises(ConvergenceWarning):
        _fitted_regression(max_iter=1)
