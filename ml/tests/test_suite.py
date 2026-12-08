"""Tests for the metric suite: which predictions each metric uses, and the shared resamples."""

from __future__ import annotations

import numpy as np
import pytest

from goldenhour.evaluation import metrics, suite
from goldenhour.evaluation.bootstrap import Interval, bootstrap

SETTINGS = suite.Settings(
    budgets=(0.1, 0.2, 0.3),
    calibration_bins=10,
    epsilon=1e-6,
    resamples=40,
    confidence=0.95,
    seed=0,
)
RANKING = ["pr_auc", "roc_auc"] + [
    f"{kind}_at_{budget}" for budget in ("10", "20", "30") for kind in ("recall", "precision")
]
PROBABILITY = ["brier", "log_loss", "calibration_intercept", "calibration_slope", "ece"]


def _year(size: int = 600, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(seed)
    risk = generator.uniform(0.05, 0.6, size)
    return (generator.random(size) < risk).astype(np.float64), risk


def test_metric_names_follow_the_budgets() -> None:
    assert list(suite.ranking_metrics(SETTINGS.budgets)) == RANKING
    assert suite.budget_name(0.2) == "20"
    assert list(suite.probability_metrics(SETTINGS, constant=False)) == PROBABILITY


def test_the_prior_gets_the_no_skill_ranking_values() -> None:
    y, _ = _year()
    prior = suite.Predictions(score=np.full(y.size, 0.25), calibrated=None, constant=True)
    results, _ = suite.evaluate(y, {"prior": prior}, SETTINGS)
    values = {name: interval.estimate for name, interval in results["prior"].items() if interval}
    assert values["pr_auc"] == pytest.approx(y.mean())
    assert values["roc_auc"] == 0.5
    for budget in ("10", "20", "30"):
        assert values[f"recall_at_{budget}"] == pytest.approx(int(budget) / 100)
        assert values[f"precision_at_{budget}"] == pytest.approx(y.mean())
    assert list(results["prior"]) == RANKING


def test_ranking_metrics_use_the_score_and_probability_metrics_the_calibrated_predictions() -> None:
    y, risk = _year()
    calibrated = np.clip(risk * 1.1, 0.0, 1.0)
    shuffled = np.random.default_rng(2).permutation(calibrated)
    one, _ = suite.evaluate(y, {"m": suite.Predictions(risk, calibrated)}, SETTINGS)
    two, _ = suite.evaluate(y, {"m": suite.Predictions(risk**3, shuffled)}, SETTINGS)
    # A monotone change of the score changes no ranking metric; the calibrated column, none.
    assert all(one["m"][name] == two["m"][name] for name in RANKING)
    assert all(one["m"][name] != two["m"][name] for name in PROBABILITY)
    assert one["m"]["brier"] == bootstrap(
        metrics.brier, y, calibrated, resamples=40, confidence=0.95, seed=0
    )


def test_a_constant_model_reports_slope_and_ece_as_undefined() -> None:
    y, _ = _year()
    calibrated = np.where(np.arange(y.size) % 5 == 0, 0.30, 0.31)
    prior = suite.Predictions(np.full(y.size, 0.25), calibrated, constant=True)
    results, _ = suite.evaluate(y, {"prior": prior}, SETTINGS)
    assert results["prior"]["calibration_slope"] is None
    assert results["prior"]["ece"] is None
    assert isinstance(results["prior"]["calibration_intercept"], Interval)
    assert isinstance(results["prior"]["brier"], Interval)
    assert list(results["prior"]) == RANKING + PROBABILITY


def test_a_score_that_is_not_a_probability_gets_no_probability_metric() -> None:
    y, risk = _year()
    results, _ = suite.evaluate(y, {"rule": suite.Predictions(np.round(risk * 6), None)}, SETTINGS)
    assert list(results["rule"]) == RANKING


def test_every_model_and_metric_uses_the_same_resamples() -> None:
    y, risk = _year()
    models = {
        "a": suite.Predictions(risk, None),
        "b": suite.Predictions(np.exp(risk), None),  # the same ranking
    }
    comparison = suite.Comparison("a", "b", ("pr_auc", "recall_at_20"))
    results, paired = suite.evaluate(y, models, SETTINGS, comparisons=[comparison])
    assert results["a"] == results["b"]
    zero = Interval(estimate=0.0, lower=0.0, upper=0.0)
    assert paired == {"a_minus_b": {"pr_auc": zero, "recall_at_20": zero}}


def test_the_number_of_processes_changes_no_result() -> None:
    y, risk = _year()
    models = {
        "m": suite.Predictions(risk, risk),
        "rule": suite.Predictions(np.round(risk * 6), None),
    }
    comparison = suite.Comparison("m", "rule", ("pr_auc",))
    alone = suite.evaluate(y, models, SETTINGS, comparisons=[comparison], workers=1)
    assert suite.evaluate(y, models, SETTINGS, comparisons=[comparison], workers=2) == alone


def test_point_estimates_are_the_metrics_on_the_whole_year() -> None:
    y, risk = _year()
    estimates = suite.point_estimates(y, risk, SETTINGS, constant=False)
    assert estimates["log_loss"] == metrics.log_loss(y, risk, 1e-6)
    assert estimates["calibration_slope"] == metrics.calibration_slope(y, risk, 1e-6)
    constant = suite.point_estimates(y, np.full(y.size, 0.3), SETTINGS, constant=True)
    assert constant["calibration_slope"] is None
    assert constant["ece"] is None


def test_the_suite_refuses_mismatched_or_unknown_inputs() -> None:
    y, risk = _year()
    model = {"m": suite.Predictions(risk, None)}
    with pytest.raises(ValueError, match="one prediction per collision"):
        suite.evaluate(y, {"m": suite.Predictions(risk[1:], None)}, SETTINGS)
    with pytest.raises(ValueError, match="one prediction per collision"):
        suite.evaluate(y, {"m": suite.Predictions(risk, risk[1:])}, SETTINGS)
    with pytest.raises(ValueError, match="unknown model"):
        suite.evaluate(y, model, SETTINGS, comparisons=[suite.Comparison("m", "x", ("pr_auc",))])
    with pytest.raises(ValueError, match="ranking metrics"):
        suite.evaluate(y, model, SETTINGS, comparisons=[suite.Comparison("m", "m", ("brier",))])
    with pytest.raises(ValueError, match="at least one worker"):
        suite.evaluate(y, model, SETTINGS, workers=0)
