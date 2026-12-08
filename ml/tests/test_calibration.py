"""Tests for calibration on the validation year (protocol §5)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from sklearn.isotonic import IsotonicRegression

from goldenhour.evaluation import calibration as c
from goldenhour.evaluation.metrics import MetricError, logit, sigmoid
from goldenhour.features.allowlist import LeakageError
from goldenhour.models import gate
from goldenhour.models.gate import Risk

EPSILON = 1e-6
FOLDS = 5


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def _simulated(seed: int, size: int, truth: str) -> tuple[np.ndarray, np.ndarray]:
    """Model probabilities, and outcomes whose true risk is a known function of them."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.02, 0.9, size)
    risk = sigmoid(-0.5 + 0.7 * logit(p)) if truth == "logistic" else np.where(p < 0.5, 0.1, 0.6)
    return (rng.uniform(size=size) < risk).astype(np.float64), p


def test_platt_fits_two_groups_exactly() -> None:
    # Two distinct predictions and two parameters: the fit reproduces each group's KSI rate.
    p = [0.2] * 10 + [0.6] * 10
    y = [1] + [0] * 9 + [1] * 7 + [0] * 3
    platt = c.fit_platt(y, Risk(p), EPSILON)
    assert isinstance(platt, c.Platt)
    assert platt.predict(np.array([0.2, 0.6])).tolist() == pytest.approx([0.1, 0.7], rel=1e-9)
    slope = (_logit(0.7) - _logit(0.1)) / (_logit(0.6) - _logit(0.2))
    assert platt.slope == pytest.approx(slope, rel=1e-9)


def test_platt_calibrates_barely_varying_predictions_as_it_does_their_spread() -> None:
    """Shrinking every logit towards their mean changes nothing but the scale: the calibrated
    probabilities stay the same, even at a spread where the raw likelihood is almost flat."""
    rng = np.random.default_rng(6)
    logits = rng.normal(-1.0, 1.0, 20_000)
    y = (rng.random(logits.size) < sigmoid(0.2 + 0.7 * logits)).astype(np.float64)
    shrunk = sigmoid(logits.mean() + 1e-10 * (logits - logits.mean()))
    wide = c.fit_platt(y, Risk(sigmoid(logits)), EPSILON).predict(sigmoid(logits))
    narrow = c.fit_platt(y, Risk(shrunk), EPSILON).predict(shrunk)
    np.testing.assert_allclose(narrow, wide, rtol=1e-4)


def test_probabilities_of_exactly_zero_and_one_are_clipped() -> None:
    # Protocol §5: p is clipped to [epsilon, 1 - epsilon] before any logit.
    y, p = _simulated(7, 1_003, "logistic")
    p[:10], p[10:20] = 0.0, 1.0
    bounded = np.clip(p, EPSILON, 1 - EPSILON)
    platt = c.fit_platt(y, Risk(p), EPSILON)
    assert platt == c.fit_platt(y, Risk(bounded), EPSILON)
    assert isinstance(platt, c.Platt)
    np.testing.assert_array_equal(
        platt.predict(np.array([0.0, 1.0])), platt.predict(np.array([EPSILON, 1 - EPSILON]))
    )
    choice = c.choose_calibrator(y, Risk(p), folds=FOLDS, seed=0, epsilon=EPSILON)
    assert np.isfinite([choice.platt_log_loss, choice.isotonic_log_loss]).all()
    assert ((choice.cross_fitted > 0.0) & (choice.cross_fitted < 1.0)).all()


def test_isotonic_pools_adjacent_violators() -> None:
    # 0.2 (KSI) and 0.3 (not) violate the order and pool to 1/2; beyond the knots it is flat.
    isotonic = c.fit_isotonic([0, 1, 0, 1], Risk([0.1, 0.2, 0.3, 0.4]))
    assert isinstance(isotonic, c.Isotonic)
    assert isotonic.predict(np.array([0.1, 0.2, 0.3, 0.4])).tolist() == pytest.approx(
        [0, 0.5, 0.5, 1]
    )
    assert isotonic.predict(np.array([0.0, 0.15, 0.25, 0.5])).tolist() == pytest.approx(
        [0, 0.25, 0.5, 1]
    )


def test_isotonic_predicts_as_scikit_learn_does() -> None:
    y, p = _simulated(0, 5_000, "step")
    model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
    grid = np.linspace(0.0, 1.0, 1_001)
    np.testing.assert_allclose(c.fit_isotonic(y, Risk(p)).predict(grid), model.predict(grid))


@given(
    st.lists(
        st.tuples(st.sampled_from([0.05, 0.1, 0.3, 0.5, 0.7, 0.95]), st.integers(0, 1)),
        min_size=2,
        max_size=60,
    )
)
def test_in_sample_both_calibrators_keep_the_ksi_rate(rows: list[tuple[float, int]]) -> None:
    # Pool-adjacent-violators keeps each block's mean, and a logistic fit with an intercept
    # matches the observed total: either way, the mean prediction is the KSI rate.
    p = np.array([row[0] for row in rows])
    y = np.array([row[1] for row in rows], dtype=np.float64)
    isotonic = c.fit_isotonic(y, Risk(p)).predict(p)
    assert isotonic.mean() == pytest.approx(y.mean())
    assert (np.diff(isotonic[np.argsort(p, kind="stable")]) >= 0).all()
    if 0 < y.sum() < y.size and np.ptp(p) > 0:
        try:
            platt = c.fit_platt(y, Risk(p), EPSILON)
        except MetricError:  # separable rows have no maximum-likelihood fit
            return
        assert platt.predict(p).mean() == pytest.approx(y.mean(), abs=1e-8)


def test_a_constant_model_is_calibrated_to_the_rate_of_the_other_folds() -> None:
    # 1,003 rows: folds of unequal size, so the mean of the folds' rates is not the overall rate.
    rng = np.random.default_rng(0)
    y = (rng.uniform(size=1_003) < 0.3).astype(np.float64)
    risk = Risk(np.full(y.size, 0.25))
    assert c.fit_platt(y, risk, EPSILON) == c.Constant(rate=y.mean())
    assert c.fit_isotonic(y, risk) == c.Constant(rate=y.mean())
    choice = c.choose_calibrator(y, risk, folds=FOLDS, seed=0, epsilon=EPSILON)
    assert choice.method == "constant"
    assert gate.calibrate(choice.calibrator, Risk([0.0, 0.5])).values.tolist() == [y.mean()] * 2
    for k in range(FOLDS):
        held_out = choice.folds == k
        # Out of fold: each collision gets the rate of the folds it is not in.
        assert (choice.cross_fitted[held_out] == y[~held_out].mean()).all()


def test_a_model_constant_once_clipped_is_a_constant_model() -> None:
    # 0 and 1e-7 both clip to epsilon: the method and the calibrator agree that it is constant.
    y, _ = _simulated(9, 200, "step")
    p = np.where(np.arange(y.size) % 2 == 0, 0.0, 1e-7)
    choice = c.choose_calibrator(y, Risk(p), folds=FOLDS, seed=0, epsilon=EPSILON)
    assert choice.method == "constant"
    assert choice.calibrator == c.fit_platt(y, Risk(p), EPSILON) == c.Constant(rate=y.mean())


def test_folds_are_stratified_and_follow_the_seed() -> None:
    y, p = _simulated(1, 2_003, "step")
    first = c.choose_calibrator(y, Risk(p), folds=FOLDS, seed=0, epsilon=EPSILON).folds
    assert sorted(set(first.tolist())) == list(range(FOLDS))
    for outcome in (0, 1):
        sizes = np.bincount(first[y == outcome], minlength=FOLDS)
        assert sizes.max() - sizes.min() <= 1
    again = c.choose_calibrator(y, Risk(p), folds=FOLDS, seed=0, epsilon=EPSILON).folds
    other = c.choose_calibrator(y, Risk(p), folds=FOLDS, seed=1, epsilon=EPSILON).folds
    assert (again == first).all()
    assert (other != first).any()


def test_isotonic_wins_when_the_true_risk_is_a_step() -> None:
    # A step in risk at p = 0.5 is not logistic in logit(p): Platt cannot follow it.
    y, p = _simulated(2, 5_000, "step")
    choice = c.choose_calibrator(y, Risk(p), folds=FOLDS, seed=0, epsilon=EPSILON)
    assert choice.method == "isotonic"
    assert choice.isotonic_log_loss < choice.platt_log_loss
    refit = c.fit_isotonic(y, Risk(p))
    assert isinstance(choice.calibrator, c.Isotonic)
    assert isinstance(refit, c.Isotonic)
    np.testing.assert_array_equal(choice.calibrator.knots, refit.knots)
    np.testing.assert_array_equal(choice.calibrator.values, refit.values)
    for k in range(FOLDS):
        held_out = choice.folds == k
        others = c.fit_isotonic(y[~held_out], Risk(p[~held_out]))
        np.testing.assert_array_equal(choice.cross_fitted[held_out], others.predict(p[held_out]))


def test_platt_wins_when_the_true_risk_is_logistic() -> None:
    # Here Platt's two parameters are the truth; isotonic's extra freedom only adds noise.
    y, p = _simulated(3, 2_000, "logistic")
    choice = c.choose_calibrator(y, Risk(p), folds=FOLDS, seed=0, epsilon=EPSILON)
    assert choice.method == "platt"
    assert choice.platt_log_loss <= choice.isotonic_log_loss
    assert choice.calibrator == c.fit_platt(y, Risk(p), EPSILON)
    for k in range(FOLDS):
        held_out = choice.folds == k
        others = c.fit_platt(y[~held_out], Risk(p[~held_out]), EPSILON)
        np.testing.assert_array_equal(choice.cross_fitted[held_out], others.predict(p[held_out]))


def test_a_tie_in_log_loss_keeps_platt() -> None:
    # Two distinct scores whose KSI rates increase: both calibrators fit each score's rate
    # exactly, so their cross-fitted losses differ only by rounding, in either direction.
    # With these rows, rounding alone favours isotonic at fold seeds 0, 1 and 5.
    rng = np.random.default_rng(2)
    p = rng.choice([0.2, 0.5], 2_003)
    y = (rng.random(p.size) < p).astype(np.float64)
    for seed in range(10):
        choice = c.choose_calibrator(y, Risk(p), folds=FOLDS, seed=seed, epsilon=EPSILON)
        assert choice.isotonic_log_loss == pytest.approx(choice.platt_log_loss, rel=1e-12)
        assert choice.method == "platt"
    assert c.TIE_TOLERANCE == 1e-9  # ADR-0013: rounding, not a real difference


def test_a_calibrator_takes_only_a_risk_from_the_gate() -> None:
    """An array, a feature column or the label itself never reaches a calibrator."""
    y, p = _simulated(5, 50, "step")
    for leak in (p, pd.Series(p, name="police_attended"), y):
        with pytest.raises(LeakageError, match="only a Risk"):
            c.fit_platt(y, leak, EPSILON)  # type: ignore[arg-type]
        with pytest.raises(LeakageError, match="only a Risk"):
            c.fit_isotonic(y, leak)  # type: ignore[arg-type]
        with pytest.raises(LeakageError, match="only a Risk"):
            c.choose_calibrator(y, leak, folds=FOLDS, seed=0, epsilon=EPSILON)  # type: ignore[arg-type]
        with pytest.raises(LeakageError, match="only a Risk"):
            gate.fit_calibrator(IsotonicRegression(), leak, y)  # type: ignore[arg-type]
        with pytest.raises(LeakageError, match="only a Risk"):
            gate.calibrate(c.Constant(rate=0.3), leak)  # type: ignore[arg-type]
    risk = Risk(p)
    assert gate.calibrate(c.Constant(rate=0.3), risk).values.tolist() == [0.3] * p.size
    with pytest.raises(ValueError, match="0/1"):
        gate.fit_calibrator(IsotonicRegression(), risk, y * 7)
    with pytest.raises(ValueError, match="0/1"):
        gate.fit_calibrator(IsotonicRegression(), risk, y[:-1])


class Overshoots:
    """A broken calibrator whose output is not a probability."""

    def predict(self, probability: np.ndarray) -> np.ndarray:
        return probability * 3.0


class Shortens:
    """A broken calibrator that drops collisions."""

    def predict(self, probability: np.ndarray) -> np.ndarray:
        return probability[:1]


def test_a_risk_is_one_model_s_probabilities_and_cannot_change() -> None:
    p = np.array([0.1, 0.5, 0.9])
    risk = Risk(p)
    p[0] = 0.7
    assert risk.values.tolist() == [0.1, 0.5, 0.9]
    assert not risk.values.flags.writeable
    assert len(risk) == 3
    assert risk.rows(np.array([True, False, True])).values.tolist() == [0.1, 0.9]
    with pytest.raises(LeakageError, match="feature frame"):
        Risk(np.column_stack([p, p]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        Risk(p * 30.0)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        Risk([math.nan])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        gate.calibrate(Overshoots(), Risk([0.5]))
    with pytest.raises(ValueError, match="one probability per collision"):
        gate.calibrate(Shortens(), risk)
    with pytest.raises(AttributeError, match="cannot be changed"):
        risk._values = np.array([0.2])  # type: ignore[misc]
    with pytest.raises(TypeError, match="subclassed"):

        class Relabelled(Risk):
            """A subclass defined outside the gate."""


def test_calibration_refuses_inputs_that_cannot_be_cross_fitted() -> None:
    y, p = _simulated(4, 200, "step")
    with pytest.raises(MetricError, match="two folds"):
        c.choose_calibrator(y, Risk(p), folds=1, seed=0, epsilon=EPSILON)
    few = np.zeros(200)
    few[:4] = 1
    with pytest.raises(MetricError, match="every fold"):
        c.choose_calibrator(few, Risk(p), folds=FOLDS, seed=0, epsilon=EPSILON)
    few[4] = 1  # exactly one KSI collision per fold is enough
    assert c.choose_calibrator(few, Risk(p), folds=FOLDS, seed=0, epsilon=EPSILON).folds.size == 200
    with pytest.raises(MetricError, match="0 or 1"):
        c.choose_calibrator(y * 2, Risk(p), folds=FOLDS, seed=0, epsilon=EPSILON)
    with pytest.raises(MetricError, match="both"):
        c.fit_platt(np.zeros(200), Risk(p), EPSILON)
