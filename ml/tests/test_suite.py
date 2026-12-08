"""Tests for the metric suite: which predictions each metric uses, and the shared resamples."""

from __future__ import annotations

import numpy as np
import pytest

from goldenhour.evaluation import metrics, suite
from goldenhour.evaluation.bootstrap import Interval, Metric, bootstrap, paired_bootstrap
from goldenhour.params import load_params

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


def _bootstrap(metric: Metric, y: np.ndarray, score: np.ndarray) -> Interval:
    return bootstrap(
        metric,
        y,
        score,
        resamples=SETTINGS.resamples,
        confidence=SETTINGS.confidence,
        seed=SETTINGS.seed,
    )


def test_metric_names_follow_the_budgets() -> None:
    assert list(suite.ranking_metrics(SETTINGS.budgets)) == RANKING
    assert suite.budget_name(0.2) == "20"
    assert list(suite.probability_metrics(SETTINGS, constant=False)) == PROBABILITY
    with pytest.raises(ValueError, match="whole percentages"):
        suite.ranking_metrics((0.12, 0.124))


def test_the_settings_come_from_params_with_the_first_seed() -> None:
    params = load_params()
    settings = suite.Settings.from_params(params)
    assert settings.seed == params.seeds[0]
    assert settings.budgets == params.evaluation.alert_budgets
    assert settings.resamples == params.evaluation.bootstrap_resamples
    assert settings.epsilon == params.evaluation.calibration.probability_epsilon


def test_a_constant_score_gets_the_no_skill_ranking_values() -> None:
    y, _ = _year()
    prior = suite.Predictions(score=np.full(y.size, 0.25), calibrated=None)
    results, _ = suite.evaluate(y, {"prior": prior}, SETTINGS)
    values = {name: interval.estimate for name, interval in results["prior"].items() if interval}
    # The expected average precision of a random order: the KSI rate plus a small-sample term.
    n, k = y.size, y.sum()
    q = (k - 1) / (n - 1)
    harmonic = np.sum(1.0 / np.arange(1, n + 1))
    assert values["pr_auc"] == pytest.approx(q + (1 - q) * harmonic / n, rel=1e-12)
    assert values["roc_auc"] == 0.5
    for budget in ("10", "20", "30"):
        assert values[f"recall_at_{budget}"] == pytest.approx(int(budget) / 100)
        assert values[f"precision_at_{budget}"] == pytest.approx(y.mean())
    assert list(results["prior"]) == RANKING


def test_each_metric_reads_its_predictions_with_the_shared_seed() -> None:
    y, risk = _year()
    calibrated = np.clip(risk * 1.1, 0.0, 1.0)
    results, _ = suite.evaluate(y, {"m": suite.Predictions(risk, calibrated)}, SETTINGS)
    ranking = suite.ranking_metrics(SETTINGS.budgets)
    probability = suite.probability_metrics(SETTINGS, constant=False)
    for name, metric in ranking.items():
        assert results["m"][name] == _bootstrap(metric, y, risk), name
    for name, maybe in probability.items():
        assert maybe is not None
        assert results["m"][name] == _bootstrap(maybe, y, calibrated), name


def test_a_monotone_score_change_moves_no_ranking_metric() -> None:
    y, risk = _year()
    calibrated = np.clip(risk * 1.1, 0.0, 1.0)
    shuffled = np.random.default_rng(2).permutation(calibrated)
    one, _ = suite.evaluate(y, {"m": suite.Predictions(risk, calibrated)}, SETTINGS)
    two, _ = suite.evaluate(y, {"m": suite.Predictions(risk**3, shuffled)}, SETTINGS)
    assert all(one["m"][name] == two["m"][name] for name in RANKING)
    assert all(one["m"][name] != two["m"][name] for name in PROBABILITY)


def test_constancy_is_read_from_the_score() -> None:
    y, risk = _year()
    folds = np.where(np.arange(y.size) % 5 == 0, 0.30, 0.31)  # cross-fitted fold rates
    prior, _ = suite.evaluate(y, {"p": suite.Predictions(np.full(y.size, 0.25), folds)}, SETTINGS)
    assert prior["p"]["calibration_slope"] is None
    assert prior["p"]["ece"] is None
    assert isinstance(prior["p"]["calibration_intercept"], Interval)
    assert list(prior["p"]) == RANKING + PROBABILITY
    # Equal once clipped is constant: the same rule as the calibrator's choice (ADR-0013).
    clipped = np.where(np.arange(y.size) % 2 == 0, 0.0, 1e-9)
    tiny, _ = suite.evaluate(y, {"p": suite.Predictions(clipped, folds)}, SETTINGS)
    assert tiny["p"]["calibration_slope"] is None
    varying, _ = suite.evaluate(y, {"m": suite.Predictions(risk, folds)}, SETTINGS)
    assert isinstance(varying["m"]["calibration_slope"], Interval)


def test_a_score_that_is_not_a_probability_gets_no_probability_metric() -> None:
    y, risk = _year()
    results, _ = suite.evaluate(y, {"rule": suite.Predictions(np.round(risk * 6), None)}, SETTINGS)
    assert list(results["rule"]) == RANKING


def test_a_comparison_is_the_minuends_score_minus_the_subtrahends() -> None:
    y, risk = _year()
    noisy = np.clip(risk + np.random.default_rng(4).normal(0.0, 0.2, y.size), 0.0, 1.0)
    models = {
        "a": suite.Predictions(risk, np.clip(risk * 0.5, 0.0, 1.0)),
        "b": suite.Predictions(noisy, np.clip(risk * 0.9, 0.0, 1.0)),
    }
    comparison = suite.Comparison("a", "b", ("pr_auc", "recall_at_20"))
    _, paired = suite.evaluate(y, models, SETTINGS, comparisons=[comparison])
    ranking = suite.ranking_metrics(SETTINGS.budgets)
    for name in comparison.metrics:
        expected = paired_bootstrap(
            ranking[name],
            y,
            risk,
            noisy,
            resamples=SETTINGS.resamples,
            confidence=SETTINGS.confidence,
            seed=SETTINGS.seed,
        )
        assert paired["a_minus_b"][name] == expected
        assert expected.estimate == ranking[name](y, risk) - ranking[name](y, noisy)
        assert expected.estimate > 0.0  # the noisier score ranks worse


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


def test_a_failing_task_fails_the_parallel_run() -> None:
    y = np.zeros(50)  # no KSI collision: no ranking metric is defined
    with pytest.raises(metrics.MetricError, match="both"):
        suite.evaluate(
            y, {"m": suite.Predictions(np.linspace(0, 1, 50), None)}, SETTINGS, workers=2
        )


def test_point_estimates_are_the_metrics_on_the_whole_year() -> None:
    y, risk = _year()
    estimates = suite.point_estimates(y, risk, SETTINGS)
    assert estimates["log_loss"] == metrics.log_loss(y, risk, SETTINGS.epsilon)
    assert estimates["calibration_slope"] == metrics.calibration_slope(y, risk, SETTINGS.epsilon)
    constant = suite.point_estimates(y, np.full(y.size, 0.3), SETTINGS)
    assert constant["calibration_slope"] is None
    assert constant["ece"] is None
    assert constant["brier"] == metrics.brier(y, np.full(y.size, 0.3))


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
    clash = {"m": model["m"], "n": model["m"], "m_minus_n": model["m"]}
    with pytest.raises(ValueError, match="share a model's name"):
        suite.evaluate(y, clash, SETTINGS, comparisons=[suite.Comparison("m", "n", ("pr_auc",))])
    with pytest.raises(ValueError, match="at least one worker"):
        suite.evaluate(y, model, SETTINGS, workers=0)
