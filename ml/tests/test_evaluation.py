"""Tests for the protocol's metrics against values worked out by hand."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from sklearn.metrics import average_precision_score

from goldenhour.evaluation import bootstrap as bs
from goldenhour.evaluation import metrics as m
from goldenhour.params import load_params

EPSILON = 1e-6


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def test_pr_auc_is_average_precision() -> None:
    # Ranked: KSI (P 1, R 1/2), non-KSI, KSI (P 2/3, R 1): AP = 1/2 * 1 + 1/2 * 2/3.
    assert m.pr_auc([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx(5 / 6)


def test_pr_auc_resolves_tied_scores_by_expected_value() -> None:
    # After a KSI ranked first, a KSI and a non-KSI tie at 0.5. In either order, equally
    # likely, the second KSI is at rank 2 (precision 1) or rank 3 (precision 2/3):
    # AP = (1 + (1 + 2/3) / 2) / 2 = 11/12. Crediting the whole tie at its end, as
    # scikit-learn does, would give (1 + 2/3) / 2 = 5/6.
    assert m.pr_auc([1, 0, 1, 0], [0.9, 0.5, 0.5, 0.1]) == pytest.approx(11 / 12)
    # One KSI tied with one non-KSI: rank 1 or rank 2, so AP = (1 + 1/2) / 2.
    assert m.pr_auc([1, 0], [0.3, 0.3]) == pytest.approx(3 / 4)


def test_pr_auc_without_ties_is_scikit_learns_average_precision() -> None:
    rng = np.random.default_rng(11)
    for _ in range(50):
        size = int(rng.integers(5, 500))
        y = (rng.random(size) < rng.uniform(0.05, 0.6)).astype(float)
        if y.min() == y.max():
            continue
        score = rng.random(size)
        assert m.pr_auc(y, score) == pytest.approx(average_precision_score(y, score), abs=1e-12)


def _average_over_tie_breaks(y: list[int], score: list[int]) -> float:
    """Average precision averaged over every order of the tied rows: the definition itself."""
    groups: dict[int, list[int]] = {}
    for row, value in enumerate(score):
        groups.setdefault(value, []).append(row)
    orders = itertools.product(
        *(itertools.permutations(groups[value]) for value in sorted(groups, reverse=True))
    )
    total, count = 0.0, 0
    for parts in orders:
        hits, precision = 0, 0.0
        for rank, row in enumerate(itertools.chain.from_iterable(parts), start=1):
            if y[row]:
                hits += 1
                precision += hits / rank
        total += precision / sum(y)
        count += 1
    return total / count


@given(
    st.lists(st.tuples(st.integers(0, 1), st.integers(0, 2)), min_size=2, max_size=7).filter(
        lambda rows: len({ksi for ksi, _ in rows}) == 2
    )
)
def test_pr_auc_is_the_average_over_every_order_of_tied_scores(
    rows: list[tuple[int, int]],
) -> None:
    y, score = (list(column) for column in zip(*rows, strict=True))
    assert m.pr_auc(y, score) == pytest.approx(_average_over_tie_breaks(y, score), abs=1e-12)


def test_roc_auc_counts_correctly_ordered_pairs() -> None:
    # Of the four KSI/non-KSI pairs, only (0.7, 0.8) is misordered.
    assert m.roc_auc([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx(3 / 4)


def test_brier_and_log_loss() -> None:
    assert m.brier([1, 0], [0.8, 0.4]) == pytest.approx((0.04 + 0.16) / 2)
    assert m.log_loss([1, 0], [0.8, 0.4], EPSILON) == pytest.approx(
        -(math.log(0.8) + math.log(0.6)) / 2
    )
    assert m.log_loss([1], [0.0], EPSILON) == pytest.approx(-math.log(EPSILON))


def test_calibration_bins_keep_ties_together_and_a_constant_in_one_bin() -> None:
    assert m.calibration_bins([0.3] * 7, 10).tolist() == [0] * 7
    two = m.calibration_bins([0.1] * 5 + [0.9] * 5, 10)
    assert two.tolist() == [0] * 5 + [1] * 5


@given(st.lists(st.sampled_from([0.1, 0.2, 0.25, 0.5, 0.9]), min_size=1, max_size=60))
def test_equal_predictions_share_a_bin_and_bins_follow_the_risk(values: list[float]) -> None:
    bins = m.calibration_bins(values, 10)
    for value, number in zip(values, bins, strict=True):
        assert set(bins[np.asarray(values) == value]) == {number}
    order = np.argsort(values, kind="stable")
    assert (np.diff(bins[order]) >= 0).all()


def test_ece_weights_each_bin_by_its_collisions() -> None:
    # Bins {0.2} (observed 1, gap 0.8) and {0.8, 0.8, 0.8} (observed 2/3, gap 2/15):
    # 1/4 * 0.8 + 3/4 * 2/15 = 0.3, where an unweighted mean would give 7/15.
    assert m.ece([1, 1, 1, 0], [0.2, 0.8, 0.8, 0.8], 2) == pytest.approx(0.3)


def test_distinct_predictions_fill_equal_bins() -> None:
    p = (np.arange(100) + 0.5) / 100
    curve = m.calibration_curve(np.arange(100) % 2, p, 10)
    assert curve.count.tolist() == [10] * 10
    assert curve.predicted == pytest.approx(p.reshape(10, 10).mean(axis=1))


def test_calibration_intercept_with_a_constant_prediction() -> None:
    y = [1] + [0] * 3
    assert m.calibration_intercept(y, [0.5] * 4, EPSILON) == pytest.approx(_logit(0.25))


def test_calibration_slope_fits_two_groups_exactly() -> None:
    # Two groups of ten: predicted 0.2 with one KSI, predicted 0.6 with seven.
    y = [1] + [0] * 9 + [1] * 7 + [0] * 3
    p = [0.2] * 10 + [0.6] * 10
    slope = (_logit(0.7) - _logit(0.1)) / (_logit(0.6) - _logit(0.2))
    assert m.calibration_slope(y, p, EPSILON) == pytest.approx(slope, rel=1e-8)
    with pytest.raises(m.MetricError, match="constant"):
        m.calibration_slope(y, [0.4] * 20, EPSILON)


def test_a_budget_resolves_ties_by_expected_value() -> None:
    # Budget 2 of 5: one collision above the cut-off, three tied at it for the last alert.
    cutoff = m.budget_cutoff([5, 4, 4, 4, 1], 0.4)
    assert cutoff == m.Cutoff(score=4.0, tied_fraction=1 / 3)
    weights = m.alert_weights([5, 4, 4, 4, 1], cutoff)
    assert weights.tolist() == pytest.approx([1, 1 / 3, 1 / 3, 1 / 3, 0])
    result = m.matched_budget([1, 1, 0, 0, 0], [5, 4, 4, 4, 1], 0.4)
    assert result == m.AlertResult(
        recall=pytest.approx(2 / 3), precision=pytest.approx(2 / 3), alert_rate=pytest.approx(0.4)
    )


@given(
    scores=st.lists(st.integers(0, 5), min_size=10, max_size=80),
    budget=st.sampled_from([0.1, 0.2, 0.3]),
)
def test_every_model_raises_exactly_the_budget(scores: list[int], budget: float) -> None:
    weights = m.alert_weights(scores, m.budget_cutoff(scores, budget))
    assert weights.sum() == pytest.approx(budget * len(scores))
    assert ((weights >= 0) & (weights <= 1)).all()


def test_the_cutoff_is_the_last_collision_the_budget_needs() -> None:
    assert m.budget_cutoff([4, 3, 2, 1], 0.5) == m.Cutoff(score=3.0, tied_fraction=1.0)
    # 0.3 * 4 = 1.2 alerts: the top collision, and a fifth of the next.
    assert m.budget_cutoff([4, 3, 2, 1], 0.3) == m.Cutoff(score=3.0, tied_fraction=0.2)
    # 0.7 * 10 is 7.000000000000001 in floating point; the budget is exactly 7 alerts.
    assert m.budget_cutoff(range(10), 0.7) == m.Cutoff(score=3.0, tied_fraction=1.0)
    # A budget read from an array is a NumPy float, whose repr is not a plain decimal.
    assert m.budget_cutoff([4, 3, 2, 1], np.float64(0.3)) == m.budget_cutoff([4, 3, 2, 1], 0.3)


def test_a_fixed_threshold_carries_the_2023_cutoff_and_tied_fraction() -> None:
    cutoff = m.budget_cutoff([5, 4, 4, 4, 1], 0.4)
    later = m.alert_weights([4, 4, 0, 0], cutoff)
    assert later.tolist() == pytest.approx([1 / 3, 1 / 3, 0, 0])
    assert m.alerts([1, 0, 0, 1], later).alert_rate == pytest.approx(1 / 6)


def test_net_benefit_and_the_decision_curve() -> None:
    # Treated: one KSI and one non-KSI out of four, at threshold 0.25: 1/4 - 1/4 * 1/3.
    assert m.net_benefit([1, 1, 0, 0], [1, 0, 1, 0], 0.25) == pytest.approx(1 / 6)
    grid = load_params().evaluation.decision_curve.thresholds()
    y = [1, 1, 0, 0, 0, 0, 0, 1]
    treat_all = m.decision_curve(y, [1.0] * 8, grid)
    assert treat_all == pytest.approx([3 / 8 - 5 / 8 * t / (1 - t) for t in grid])
    # A risk exactly at the threshold is treated: net benefit 1/2 (one KSI of two), not 0.
    assert m.decision_curve([1, 0], [0.25, 0.1], [0.25]).tolist() == [0.5]


def test_metrics_refuse_inputs_that_do_not_define_them() -> None:
    with pytest.raises(m.MetricError, match="both"):
        m.pr_auc([0, 0], [0.1, 0.2])
    with pytest.raises(m.MetricError, match="same length"):
        m.roc_auc([0, 1], [0.1])
    with pytest.raises(m.MetricError, match="0 or 1"):
        m.brier([2, 0], [0.1, 0.2])
    with pytest.raises(m.MetricError, match=r"\[0, 1\]"):
        m.brier([1, 0], [1.5, 0.2])


def test_the_bootstrap_is_reproducible_and_brackets_the_estimate() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, 400).astype(float)
    score = y * 0.3 + rng.random(400)
    first = bs.bootstrap(m.roc_auc, y, score, resamples=200, confidence=0.95, seed=0)
    again = bs.bootstrap(m.roc_auc, y, score, resamples=200, confidence=0.95, seed=0)
    assert first == again
    assert first.lower < first.estimate < first.upper


def test_the_public_rows_and_interval_give_the_bootstrap_s_own_result() -> None:
    """An analysis that needs more than (outcomes, scores) can resample the same collisions."""
    rng = np.random.default_rng(5)
    y = (rng.random(300) < 0.3).astype(float)
    score = rng.random(300) + 0.2 * y
    draws = [m.roc_auc(y[rows], score[rows]) for rows in bs.resampled_rows(300, 40, seed=3)]
    assert len(draws) == 40
    interval = bs.percentile_interval(m.roc_auc(y, score), np.array(draws), 0.9)
    assert interval == bs.bootstrap(m.roc_auc, y, score, resamples=40, confidence=0.9, seed=3)
    assert interval.lower == np.quantile(draws, 0.05)
    assert interval.upper == np.quantile(draws, 0.95)


def test_the_paired_bootstrap_scores_both_models_on_the_same_collisions() -> None:
    """A model that doubles the baseline's score ranks identically: every paired
    difference is exactly 0, whereas unpaired resamples would scatter."""
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300).astype(float)
    baseline = rng.random(300)
    difference = bs.paired_bootstrap(
        m.roc_auc, y, baseline * 2.0, baseline, resamples=100, confidence=0.95, seed=0
    )
    assert difference == bs.Interval(estimate=0.0, lower=0.0, upper=0.0)


def test_the_paired_bootstrap_differences_each_resample() -> None:
    """For the mean score, the paired difference on a resample is the mean of the row-wise
    differences on the same rows: the bootstrap of ``model - baseline``."""
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 300).astype(float)
    model, baseline = rng.random(300), rng.random(300) ** 2

    def mean(_: np.ndarray, score: np.ndarray) -> float:
        return float(score.mean())

    settings = {"resamples": 200, "confidence": 0.9, "seed": 4}
    paired = bs.paired_bootstrap(mean, y, model, baseline, **settings)
    direct = bs.bootstrap(mean, y, model - baseline, **settings)
    assert paired.estimate == pytest.approx(model.mean() - baseline.mean())
    assert (paired.lower, paired.upper) == pytest.approx((direct.lower, direct.upper))


def test_the_calibration_fit_survives_extreme_predictions() -> None:
    """At p = epsilon a plain Newton step overshoots by orders of magnitude; halving recovers."""
    y = [1, 0] * 50
    expected = _logit(0.5) - _logit(EPSILON)
    assert m.calibration_intercept(y, [0.0] * 100, EPSILON) == pytest.approx(expected, rel=1e-9)


def test_a_well_calibrated_model_has_intercept_0_and_slope_1() -> None:
    rng = np.random.default_rng(11)
    p = rng.uniform(0.02, 0.9, 200_000)
    y = (rng.random(p.size) < p).astype(float)
    assert m.calibration_intercept(y, p, EPSILON) == pytest.approx(0.0, abs=0.02)
    assert m.calibration_slope(y, p, EPSILON) == pytest.approx(1.0, abs=0.02)


def test_the_calibration_fit_converges_on_a_year_sized_sample() -> None:
    """Near the optimum a Newton step's gain is below the rounding error of an 80,000-term
    likelihood. Stopping on the step's size stalled the line search on this sample."""
    rng = np.random.default_rng(11)
    p = np.round(rng.beta(1.2, 3.5, 80_000), 2)
    q = np.clip(p, EPSILON, 1 - EPSILON)
    risk = 1 / (1 + np.exp(-(0.3 + 0.8 * (np.log(q) - np.log1p(-q)))))
    y = (rng.random(p.size) < risk).astype(float)
    intercept = m.calibration_intercept(y, p, EPSILON)
    # The score equation of the intercept: the fitted risks add up to the KSI count.
    fitted = 1 / (1 + np.exp(-(intercept + np.log(q) - np.log1p(-q))))
    assert abs(fitted.sum() - y.sum()) < 1e-6
    assert m.calibration_slope(y, p, EPSILON) == pytest.approx(0.8, abs=0.05)


def test_the_slope_of_barely_varying_predictions_is_the_rescaled_slope() -> None:
    """Logits that vary by 1e-10 leave the likelihood almost flat along the slope. Fitting
    on the standardised logit still finds the maximum: shrinking every logit towards their
    mean by a factor c multiplies the slope by 1/c."""
    rng = np.random.default_rng(2)
    logits = rng.normal(-1.0, 1.0, 80_000)
    y = (rng.random(logits.size) < 1 / (1 + np.exp(-(0.2 + 0.7 * logits)))).astype(float)
    slope = m.calibration_slope(y, 1 / (1 + np.exp(-logits)), EPSILON)
    shrunk = logits.mean() + 1e-10 * (logits - logits.mean())
    tiny = m.calibration_slope(y, 1 / (1 + np.exp(-shrunk)), EPSILON)
    assert tiny * 1e-10 == pytest.approx(slope, rel=1e-3)


def test_a_fit_that_cannot_finish_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    y, p = [1, 0, 0, 1, 0], [0.9, 0.2, 0.4, 0.3, 0.1]
    monkeypatch.setattr(m, "NEWTON_MAX_ITERATIONS", 1)
    with pytest.raises(m.MetricError, match="did not converge"):
        m.calibration_slope(y, p, EPSILON)
    monkeypatch.setattr(m, "NEWTON_MAX_ITERATIONS", 100)
    monkeypatch.setattr(m, "STEP_HALVINGS", 0)
    with pytest.raises(m.MetricError, match="stalled"):
        m.calibration_slope(y, p, EPSILON)


def test_a_separable_calibration_fit_fails_loudly() -> None:
    with pytest.raises(m.MetricError):
        m.calibration_slope([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], EPSILON)


@pytest.mark.parametrize("budget", [0.0, 1.0, -0.1])
def test_a_budget_must_be_a_proper_share(budget: float) -> None:
    with pytest.raises(m.MetricError, match="budget"):
        m.budget_cutoff([0.1, 0.2], budget)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: m.roc_auc([0, 1], [0.1, float("nan")]), "finite"),
        (lambda: m.budget_cutoff([], 0.2), "at least one"),
        (lambda: m.budget_cutoff([0.3, float("nan")], 0.5), "finite"),
        (lambda: m.alert_weights([float("nan")], m.Cutoff(0.5, 1.0)), "finite"),
        (lambda: m.alerts([0, 1], [0.5, 1.5]), r"\[0, 1\]"),
        (lambda: m.net_benefit([0, 1], [0, 1], 1.0), "threshold"),
        (lambda: m.net_benefit([0, 1], [0, 0.5], 0.2), "0 or 1"),
    ],
)
def test_invalid_metric_inputs_are_refused(call: object, message: str) -> None:
    assert callable(call)
    with pytest.raises(m.MetricError, match=message):
        call()


def test_invalid_bootstrap_inputs_are_refused() -> None:
    with pytest.raises(ValueError, match="at least one"):
        bs.bootstrap(m.roc_auc, [], [], resamples=10, confidence=0.95, seed=0)
    with pytest.raises(ValueError, match="confidence"):
        bs.bootstrap(m.roc_auc, [0, 1], [0.1, 0.9], resamples=10, confidence=1.0, seed=0)
    with pytest.raises(ValueError, match="same collisions"):
        bs.paired_bootstrap(
            m.roc_auc, [0, 1], [0.1, 0.9], [0.1], resamples=10, confidence=0.95, seed=0
        )
