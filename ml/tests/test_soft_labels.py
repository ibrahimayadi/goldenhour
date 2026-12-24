"""Tests for S2's training, calibration and metrics against a soft label (issue #61, ADR-0025).

Each metric is checked twice: against the primary model's own code when every label is 0 or 1, and
against two explicit weighted rows per collision when it is not. Everything is synthetic.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import lightgbm
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from goldenhour.evaluation import calibration, metrics, soft_labels, suite
from goldenhour.evaluation.metrics import MetricError
from goldenhour.features.allowlist import LeakageError
from goldenhour.features.table import select
from goldenhour.models import gate
from goldenhour.models.boosting import Boosting, BoostingError, EarlyStopping
from variant_fixtures import BEST, CONFIG, PARAMS, SMALL, write_table

Array = npt.NDArray[np.float64]
SETTINGS = suite.Settings.from_params(PARAMS)
EPSILON = SETTINGS.epsilon
BINS = SETTINGS.calibration_bins
GRID = PARAMS.evaluation.decision_curve.thresholds()
MODEL_SETTINGS = {**CONFIG.fixed, **BEST["params"], "seed": 0}


class _Model:
    """A model whose risk is one column, so that the gate makes a Risk of chosen values."""

    def fit(self, features: pd.DataFrame, target: pd.Series, /) -> object:
        raise AssertionError("never fitted")

    def predict_proba(self, features: pd.DataFrame, /) -> Array:
        positive = features["latitude"].to_numpy(dtype=np.float64)
        return np.column_stack([1.0 - positive, positive])


def risk_of(values: Array) -> gate.Risk:
    return gate.predict_risk(_Model(), pd.DataFrame({"latitude": values}), SMALL)


def example(seed: int, *, soft: bool, tied: bool) -> tuple[Array, Array]:
    """A label and a probability for 400 collisions; ``tied`` leaves 12 distinct probabilities."""
    generator = np.random.default_rng(seed)
    q = generator.uniform(0.02, 0.98, 400)
    if tied:
        q = np.round(q * 11) / 11 * 0.9 + 0.05
    outcome = (generator.random(400) < q).astype(np.float64)
    if soft:
        moved = generator.random(400) < 0.4
        outcome[moved] = generator.random(int(moved.sum()))
    return outcome, q


def expanded(label: Array, score: Array) -> tuple[Array, Array, Array]:
    """The two weighted rows of each collision, all KSI rows first: outcome, score, weight."""
    ones, zeros = np.ones(label.size), np.zeros(label.size)
    return np.r_[ones, zeros], np.r_[score, score], np.r_[label, 1.0 - label]


CASES = [
    pytest.param(seed, tied, id=f"seed{seed}-{'tied' if tied else 'distinct'}")
    for seed in (0, 1)
    for tied in (False, True)
]


# Training


def test_a_soft_label_becomes_two_weighted_rows_next_to_each_other() -> None:
    position, outcome, weight = soft_labels.two_rows([0.25, 1.0, 0.0, 0.5])
    assert position.tolist() == [0, 0, 1, 2, 3, 3]
    assert outcome.tolist() == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    assert weight.tolist() == [0.25, 0.75, 1.0, 1.0, 0.5, 0.5]


@pytest.fixture(scope="module")
def table(tmp_path_factory: pytest.TempPathFactory) -> pd.DataFrame:
    path = tmp_path_factory.mktemp("soft") / "features.parquet"
    write_table(path)
    frame = pd.read_parquet(path)
    generator = np.random.default_rng(3)
    draws = generator.random(len(frame))
    label = np.where(frame["ksi"], 0.6 + 0.4 * draws, 0.3 * draws)
    fixed = generator.random(len(frame)) < 0.5
    label[fixed] = frame["ksi"].to_numpy(dtype=np.float64)[fixed]
    return frame.assign(ksi_adjusted=label).head(1500).reset_index(drop=True)


def fitted(model: Boosting, table: pd.DataFrame, target: pd.Series) -> Array:
    features = select(table, SMALL)
    return gate.predict_risk(gate.fit(model, features, target, SMALL), features, SMALL).values


def test_with_the_recorded_label_the_soft_model_is_the_primary_s_exactly(
    table: pd.DataFrame,
) -> None:
    """With labels of only 0 and 1, the training rows, and so the model, are the same."""
    hard = fitted(Boosting(MODEL_SETTINGS, 25), table, table["ksi"])
    soft = fitted(soft_labels.SoftBoosting(MODEL_SETTINGS, 25), table, table["ksi"].astype(float))
    assert np.array_equal(hard, soft)
    adjusted = fitted(soft_labels.SoftBoosting(MODEL_SETTINGS, 25), table, table["ksi_adjusted"])
    assert not np.array_equal(hard, adjusted), "the soft label must change the model"


def test_the_soft_model_is_lightgbm_on_the_explicit_weighted_rows(table: pd.DataFrame) -> None:
    """Rebuilt with LightGBM's own interface, one row at a time."""
    features = select(table, SMALL)
    rows: list[int] = []
    outcome: list[float] = []
    weight: list[float] = []
    for index, p in enumerate(table["ksi_adjusted"]):
        for value, share in ((1.0, p), (0.0, 1.0 - p)):
            if share > 0:
                rows.append(index)
                outcome.append(value)
                weight.append(share)
    encoded = pd.DataFrame(
        {
            name: (
                pd.Categorical(column, categories=sorted(column.unique()))
                if isinstance(column.dtype, pd.StringDtype)
                else column.to_numpy(dtype=np.float64)
            )
            for name, column in features.items()
        }
    )
    data = lightgbm.Dataset(encoded.iloc[rows], label=outcome, weight=weight)
    expected = lightgbm.train(dict(MODEL_SETTINGS), data, num_boost_round=25).predict(encoded)
    model = soft_labels.SoftBoosting(MODEL_SETTINGS, 25)
    assert np.array_equal(fitted(model, table, table["ksi_adjusted"]), np.asarray(expected))
    assert 1500 < len(rows) < 3000


def test_the_gate_refuses_a_label_among_the_soft_model_s_features(table: pd.DataFrame) -> None:
    model = soft_labels.SoftBoosting(MODEL_SETTINGS, 5)
    for label in ("ksi", "ksi_adjusted"):
        frame = select(table, SMALL).assign(**{label: table[label].astype(float)})
        with pytest.raises(LeakageError):
            gate.fit(model, frame, table["ksi_adjusted"], SMALL)
    assert model.booster_ is None


def test_the_soft_model_has_no_early_stopping(table: pd.DataFrame) -> None:
    features = select(table, SMALL)
    stopping = EarlyStopping(
        features, table["ksi"].to_numpy(dtype=np.float64), 5, "average_precision"
    )
    model = soft_labels.SoftBoosting(MODEL_SETTINGS, 5, early_stopping=stopping)
    with pytest.raises(BoostingError, match="no early stopping"):
        gate.fit(model, features, table["ksi_adjusted"], SMALL)


@pytest.mark.parametrize(
    "label", [[], [[0.5, 0.5]], [0.5, np.nan], [0.5, 1.1], [-0.1, 0.5], [0.0, 0.0], [1.0, 1.0]]
)
def test_an_invalid_soft_label_is_refused(label: Any) -> None:
    with pytest.raises(MetricError):
        soft_labels.soft_label(label)


# Metrics


@pytest.mark.parametrize(("seed", "tied"), CASES)
def test_with_labels_of_0_and_1_every_metric_is_the_primary_s(seed: int, tied: bool) -> None:
    y, q = example(seed, soft=False, tied=tied)
    hard: dict[str, Any] = {
        **suite.ranking_metrics(SETTINGS.budgets),
        **suite.probability_metrics(SETTINGS, constant=False),
    }
    soft = {
        **soft_labels.ranking_metrics(SETTINGS.budgets),
        **soft_labels.probability_metrics(SETTINGS),
    }
    assert list(soft) == list(hard)
    for name, metric in soft.items():
        assert metric(y, q) == pytest.approx(hard[name](y, q), rel=1e-12, abs=1e-12), name
    ours, theirs = soft_labels.calibration_curve(y, q, BINS), metrics.calibration_curve(y, q, BINS)
    assert ours.count.tolist() == theirs.count.tolist()
    np.testing.assert_allclose(ours.predicted, theirs.predicted, rtol=1e-12)
    np.testing.assert_allclose(ours.observed, theirs.observed, rtol=1e-12)
    np.testing.assert_allclose(
        soft_labels.decision_curve(y, q, GRID), metrics.decision_curve(y, q, GRID), atol=1e-12
    )


@pytest.mark.parametrize(("seed", "tied"), CASES)
def test_roc_auc_and_the_losses_are_those_of_the_two_weighted_rows(seed: int, tied: bool) -> None:
    label, q = example(seed, soft=True, tied=tied)
    outcome, score, weight = expanded(label, q)
    assert soft_labels.roc_auc(label, q) == pytest.approx(
        roc_auc_score(outcome, score, sample_weight=weight), rel=1e-12
    )
    assert soft_labels.brier(label, q) == pytest.approx(
        np.average((score - outcome) ** 2, weights=weight), rel=1e-12
    )
    assert soft_labels.log_loss(label, q, EPSILON) == pytest.approx(
        -np.average(np.where(outcome == 1, np.log(score), np.log(1 - score)), weights=weight),
        rel=1e-12,
    )


def test_pr_auc_without_ties_is_the_average_precision_of_the_weighted_rows() -> None:
    label, q = example(0, soft=True, tied=False)
    assert np.unique(q).size == q.size
    outcome, score, weight = expanded(label, q)
    assert soft_labels.pr_auc(label, q) == pytest.approx(
        average_precision_score(outcome, score, sample_weight=weight), rel=1e-12
    )


def test_pr_auc_with_ties_is_the_mean_over_every_order_of_the_tied_collisions() -> None:
    label = np.array([0.9, 0.2, 1.0, 0.35, 0.0, 0.6, 0.75])
    score = np.array([0.8, 0.5, 0.5, 0.5, 0.5, 0.1, 0.1])
    values = []
    for middle in itertools.permutations([1, 2, 3, 4]):
        for last in itertools.permutations([5, 6]):
            p = label[[0, *middle, *last]]
            values.append(float(np.sum(p * np.cumsum(p) / np.arange(1, 8)) / p.sum()))
    assert soft_labels.pr_auc(label, score) == pytest.approx(math.fsum(values) / 48, rel=1e-12)
    assert len(values) == 48


@pytest.mark.parametrize("seed", range(12))
def test_pr_auc_on_a_resample_is_the_mean_over_every_order_of_its_ties(seed: int) -> None:
    """A bootstrap resample repeats collisions, so it has ties even when the year has none."""
    generator = np.random.default_rng(seed)
    label = np.r_[1.0, 0.0, generator.random(3)]
    score = generator.permutation([0.1, 0.3, 0.5, 0.5, 0.9])
    drawn = generator.integers(0, 5, 6)
    p, q = label[drawn], score[drawn]
    if not 0.0 < p.sum() < p.size:
        p = np.r_[p[:-1], 0.5]
    values = []
    for order in itertools.permutations(range(6)):
        ranked = list(order)
        if all(q[a] >= q[b] for a, b in itertools.pairwise(ranked)):
            x = p[ranked]
            values.append(float(np.sum(x * np.cumsum(x) / np.arange(1, 7)) / p.sum()))
    assert soft_labels.pr_auc(p, q) == pytest.approx(np.mean(values), rel=1e-12)


@pytest.mark.parametrize("budget", [0.1, 0.2, 0.3])
@pytest.mark.parametrize("tied", [False, True])
def test_recall_and_precision_weigh_each_flagged_collision_by_its_label(
    budget: float, tied: bool
) -> None:
    label, q = example(0, soft=True, tied=tied)
    order = np.sort(q)[::-1]
    cut = order[round(budget * q.size) - 1]
    share = (budget * q.size - np.sum(q > cut)) / np.sum(q == cut)
    hits = label[q > cut].sum() + share * label[q == cut].sum()
    assert soft_labels.recall_at(label, q, budget) == pytest.approx(hits / label.sum(), rel=1e-12)
    assert soft_labels.precision_at(label, q, budget) == pytest.approx(
        hits / (budget * q.size), rel=1e-12
    )


@pytest.mark.parametrize(("seed", "tied"), CASES)
def test_the_intercept_and_slope_solve_the_weighted_likelihood_s_equations(
    seed: int, tied: bool
) -> None:
    label, q = example(seed, soft=True, tied=tied)
    outcome, score, weight = expanded(label, q)
    logits = np.log(score / (1 - score))
    intercept = soft_labels.calibration_intercept(label, q, EPSILON)
    residual = weight * (outcome - 1 / (1 + np.exp(-(intercept + logits))))
    assert residual.sum() == pytest.approx(0.0, abs=1e-8)
    platt = soft_labels.fit_soft_platt(label, risk_of(q), EPSILON)
    assert soft_labels.calibration_slope(label, q, EPSILON) == pytest.approx(platt.slope, rel=1e-9)
    residual = weight * (outcome - 1 / (1 + np.exp(-(platt.intercept + platt.slope * logits))))
    assert residual.sum() == pytest.approx(0.0, abs=1e-8)
    assert (residual * logits).sum() == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize(("seed", "tied"), CASES)
def test_the_curves_are_those_of_the_two_weighted_rows(seed: int, tied: bool) -> None:
    label, q = example(seed, soft=True, tied=tied)
    curve = soft_labels.calibration_curve(label, q, BINS)
    groups = metrics.calibration_bins(q, BINS)
    gaps = []
    for group in range(groups.max() + 1):
        inside = groups == group
        outcome, score, weight = expanded(label[inside], q[inside])
        assert curve.count[group] == inside.sum()
        assert curve.predicted[group] == pytest.approx(np.average(score, weights=weight))
        assert curve.observed[group] == pytest.approx(np.average(outcome, weights=weight))
        gaps.append(inside.sum() * abs(label[inside].mean() - q[inside].mean()))
    assert soft_labels.ece(label, q, BINS) == pytest.approx(sum(gaps) / label.size)
    outcome, score, weight = expanded(label, q)
    for threshold, benefit in zip(GRID, soft_labels.decision_curve(label, q, GRID), strict=True):
        treated = weight * (score >= threshold)
        hits, false_alarms = treated[outcome == 1].sum(), treated[outcome == 0].sum()
        odds = threshold / (1 - threshold)
        assert benefit == pytest.approx((hits - false_alarms * odds) / label.size, abs=1e-12)


@pytest.mark.parametrize("score", [[0.5], [0.5, np.nan], [[0.5, 0.5]]])
def test_a_score_that_is_not_one_number_per_collision_is_refused(score: Any) -> None:
    with pytest.raises(MetricError, match="one finite score per collision"):
        soft_labels.pr_auc([0.5, 0.2], score)


@pytest.mark.parametrize("metric", [soft_labels.brier, soft_labels.log_loss])
def test_a_probability_outside_0_and_1_is_refused(metric: Any) -> None:
    arguments = {"epsilon": EPSILON} if metric is soft_labels.log_loss else {}
    with pytest.raises(MetricError, match="must lie in"):
        metric([0.5, 0.2], [0.5, 1.2], **arguments)


# Calibration


@pytest.mark.parametrize(("seed", "tied"), CASES)
def test_isotonic_regression_is_the_one_of_the_two_weighted_rows(seed: int, tied: bool) -> None:
    label, q = example(seed, soft=True, tied=tied)
    outcome, score, weight = expanded(label, q)
    expected = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    expected.fit(score, outcome, sample_weight=weight)
    ours = soft_labels.fit_soft_isotonic(label, risk_of(q))
    at = np.linspace(0.0, 1.0, 501)
    np.testing.assert_allclose(ours.predict(at), expected.predict(at), atol=1e-9)


@pytest.mark.parametrize(("seed", "tied"), CASES)
def test_with_labels_of_0_and_1_the_calibrator_is_chosen_as_the_primary_s(
    seed: int, tied: bool
) -> None:
    y, q = example(seed, soft=False, tied=tied)
    risk = risk_of(q)
    hard = calibration.choose_calibrator(y, risk, folds=5, seed=0, epsilon=EPSILON)
    soft = soft_labels.choose_soft_calibrator(y, risk, hard.folds, epsilon=EPSILON)
    assert soft.method == hard.method
    assert soft.platt_log_loss == pytest.approx(hard.platt_log_loss, rel=1e-12)
    assert soft.isotonic_log_loss == pytest.approx(hard.isotonic_log_loss, rel=1e-12)
    np.testing.assert_allclose(soft.cross_fitted, hard.cross_fitted, rtol=1e-12)
    np.testing.assert_allclose(soft.calibrator.predict(q), hard.calibrator.predict(q), rtol=1e-12)
    assert soft.folds is hard.folds


@pytest.mark.parametrize("shape", ["line", "step"])
def test_the_calibrator_with_the_lower_cross_fitted_loss_is_chosen(shape: str) -> None:
    """Each collision is predicted by calibrators that never saw it, on the given folds."""
    generator = np.random.default_rng(4)
    q = generator.uniform(0.05, 0.95, 3000)
    level = q if shape == "line" else np.where(q > 0.5, 0.7, 0.1)
    label = np.clip(level + generator.normal(0.0, 0.05, q.size), 0.0, 1.0)
    folds = np.arange(q.size) % 5
    risk = risk_of(q)
    losses, predictions = {}, {}
    for method in ("platt", "isotonic"):
        out = np.empty(q.size)
        for fold in range(5):
            held = folds == fold
            rest = risk.rows(~held)
            fitted_on = (
                soft_labels.fit_soft_platt(label[~held], rest, EPSILON)
                if method == "platt"
                else soft_labels.fit_soft_isotonic(label[~held], rest)
            )
            out[held] = fitted_on.predict(q[held])
        predictions[method] = out
        clipped = np.clip(out, EPSILON, 1 - EPSILON)
        losses[method] = -np.mean(label * np.log(clipped) + (1 - label) * np.log(1 - clipped))
    choice = soft_labels.choose_soft_calibrator(label, risk, folds, epsilon=EPSILON)
    assert choice.method == min(losses, key=losses.__getitem__)
    assert choice.method == ("platt" if shape == "line" else "isotonic")
    assert choice.platt_log_loss == pytest.approx(losses["platt"], rel=1e-9)
    assert choice.isotonic_log_loss == pytest.approx(losses["isotonic"], rel=1e-9)
    np.testing.assert_allclose(choice.cross_fitted, predictions[choice.method], rtol=1e-12)
    refit = (
        soft_labels.fit_soft_platt(label, risk, EPSILON)
        if shape == "line"
        else soft_labels.fit_soft_isotonic(label, risk)
    )
    np.testing.assert_allclose(choice.calibrator.predict(q), refit.predict(q), rtol=1e-12)


def test_a_calibrator_takes_only_a_risk() -> None:
    label, q = example(0, soft=True, tied=False)
    folds = np.arange(q.size) % 5
    array: Any = q
    with pytest.raises(LeakageError):
        soft_labels.fit_soft_platt(label, array, EPSILON)
    with pytest.raises(LeakageError):
        soft_labels.fit_soft_isotonic(label, array)
    with pytest.raises(LeakageError):
        soft_labels.choose_soft_calibrator(label, array, folds, epsilon=EPSILON)


def test_a_constant_risk_and_folds_of_another_size_are_refused() -> None:
    label, q = example(0, soft=True, tied=False)
    constant = risk_of(np.full(q.size, 0.3))
    folds = np.arange(q.size) % 5
    with pytest.raises(MetricError, match="constant"):
        soft_labels.choose_soft_calibrator(label, constant, folds, epsilon=EPSILON)
    with pytest.raises(MetricError, match="constant"):
        soft_labels.fit_soft_platt(label, constant, EPSILON)
    with pytest.raises(MetricError, match="constant"):
        soft_labels.calibration_slope(label, constant.values, EPSILON)
    with pytest.raises(MetricError, match="one fold per collision"):
        soft_labels.choose_soft_calibrator(label, risk_of(q), folds[1:], epsilon=EPSILON)
