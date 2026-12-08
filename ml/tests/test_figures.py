"""Tests for the evaluation figures (issue #11): drawn from the validation stage's outputs only."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from goldenhour.evaluation import figures, metrics, suite, validation
from goldenhour.params import load_params

PARAMS = load_params()
YEAR = 2023
ROWS = 400


def _orders_over_ties(score: np.ndarray) -> list[np.ndarray]:
    """Every order of the collisions that sorts ``score`` decreasingly."""
    groups = [np.flatnonzero(score == value) for value in sorted(set(score), reverse=True)]
    return [
        np.concatenate(choice)
        for choice in itertools.product(*(itertools.permutations(g) for g in groups))
    ]


@settings(max_examples=60, deadline=None)
@given(
    st.lists(st.tuples(st.integers(0, 2), st.booleans()), min_size=2, max_size=7).filter(
        lambda rows: 0 < sum(k for _, k in rows) < len(rows)
    )
)
def test_tied_precision_and_recall_are_the_average_over_tie_orders(
    rows: list[tuple[int, bool]],
) -> None:
    score = np.array([s for s, _ in rows], dtype=np.float64)
    y = np.array([k for _, k in rows], dtype=np.float64)
    orders = _orders_over_ties(score)
    found = np.mean([np.cumsum(y[order]) for order in orders], axis=0)
    recall, precision = figures.expected_precision_recall(y, score)
    depth = np.arange(1, y.size + 1)
    np.testing.assert_allclose(recall, found / y.sum())
    np.testing.assert_allclose(precision, found / depth)


def test_without_ties_the_curve_is_the_usual_precision_and_recall() -> None:
    y = np.array([1, 0, 1, 1, 0, 0], dtype=np.float64)
    score = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.1])
    recall, precision = figures.expected_precision_recall(y, score)
    np.testing.assert_allclose(recall, [1 / 3, 1 / 3, 2 / 3, 1, 1, 1])
    np.testing.assert_allclose(precision, [1, 1 / 2, 2 / 3, 3 / 4, 3 / 5, 3 / 6])


def test_a_constant_score_has_the_ksi_rate_at_every_depth() -> None:
    y = np.array([1, 0, 0, 1, 0], dtype=np.float64)
    recall, precision = figures.expected_precision_recall(y, np.full(5, 0.3))
    np.testing.assert_allclose(precision, np.full(5, 0.4))
    np.testing.assert_allclose(recall, np.arange(1, 6) / 5)


def _interval(value: float) -> dict[str, float]:
    return {"estimate": value, "lower": value - 0.01, "upper": value + 0.02}


@pytest.fixture(scope="module")
def outputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """A small set of validation-stage outputs, with every metric from the metric functions."""
    rng = np.random.default_rng(3)
    risk = rng.uniform(0.05, 0.6, ROWS)
    y = (rng.uniform(size=ROWS) < risk).astype(np.float64)
    predictions = pd.DataFrame(
        {
            "collision_index": [f"c{i:04d}" for i in range(ROWS)],
            "collision_year": YEAR,
            validation.LABEL: y.astype(bool),
            "calibration_fold": np.arange(ROWS) % 5,
            "prior_rate_score": np.full(ROWS, 0.25),
            "prior_rate_calibrated": np.full(ROWS, y.mean()),
            "heuristic_score": np.minimum(3, np.floor(risk * 6)).astype(np.float64),
            "logistic_regression_score": np.clip(risk + rng.normal(0, 0.05, ROWS), 0.01, 0.99),
            "logistic_regression_calibrated": risk,
        }
    )
    budgets = list(PARAMS.evaluation.alert_budgets)
    models: dict[str, Any] = {}
    for name in validation.MODELS:
        score = predictions[f"{name}_score"].to_numpy()
        values = {"pr_auc": _interval(metrics.pr_auc(y, score))}
        for budget in budgets:
            recall = metrics.matched_budget(y, score, budget).recall
            values[f"recall_at_{suite.budget_name(budget)}"] = _interval(recall)
        models[name] = {"metrics": values}
    grid = list(PARAMS.evaluation.decision_curve.thresholds())
    rule = predictions["heuristic_score"].to_numpy() >= 1
    curves = {
        "year": YEAR,
        "decision_curve": {
            "thresholds": grid,
            "logistic_regression": metrics.decision_curve(y, risk, grid).tolist(),
            "heuristic": [metrics.net_benefit(y, rule.astype(np.float64), t) for t in grid],
            "treat_all": [metrics.net_benefit(y, np.ones(ROWS), t) for t in grid],
            "treat_none": [0.0 for _ in grid],
        },
    }
    # A level other than the repository's, so a figure that hard-codes 95% fails.
    bootstrap = {"resamples": 100, "confidence": 0.9, "seed": 0}
    payload = {"year": YEAR, "bootstrap": bootstrap, "budgets": budgets, "models": models}
    root = tmp_path_factory.mktemp("figures")
    paths = {
        "predictions": root / "predictions.parquet",
        "metrics": root / "metrics.json",
        "curves": root / "curves.json",
    }
    predictions.to_parquet(paths["predictions"], index=False)
    paths["metrics"].write_text(json.dumps(payload), encoding="utf-8")
    paths["curves"].write_text(json.dumps(curves), encoding="utf-8")
    return {"predictions": predictions, "payload": payload, "curves": curves, "paths": paths}


def test_the_stage_writes_the_four_figures_reproducibly(
    outputs: dict[str, Any], tmp_path: Path
) -> None:
    config = figures.load_config()
    written = []
    for run in ("first", "second"):
        paths = figures.run(
            params=PARAMS,
            config=config,
            predictions_path=outputs["paths"]["predictions"],
            metrics_path=outputs["paths"]["metrics"],
            curves_path=outputs["paths"]["curves"],
            figures_dir=tmp_path / run,
        )
        assert [path.name for path in paths] == list(figures.FIGURES)
        assert all(path.read_bytes().startswith(b"\x89PNG") for path in paths)
        written.append([path.read_bytes() for path in paths])
    # The same inputs give the same bytes, so DVC's record of the figures is stable.
    assert written[0] == written[1]


def test_the_precision_recall_figure_shows_each_models_reported_pr_auc(
    outputs: dict[str, Any],
) -> None:
    figure = figures.precision_recall(outputs["predictions"], outputs["payload"])
    labels = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
    for name, display in validation.MODELS.items():
        estimate = outputs["payload"]["models"][name]["metrics"]["pr_auc"]["estimate"]
        assert f"{display} (PR-AUC {estimate:.3f})" in labels
    # The heuristic's curve is the tie-averaged one, not scikit-learn's end-of-group steps.
    y = outputs["predictions"][validation.LABEL].to_numpy(dtype=np.float64)
    recall, precision = figures.expected_precision_recall(
        y, outputs["predictions"]["heuristic_score"]
    )
    heuristic = figure.axes[0].lines[1]
    np.testing.assert_allclose(heuristic.get_xdata(), recall)
    np.testing.assert_allclose(heuristic.get_ydata(), precision)


def test_the_recall_figure_marks_the_reported_intervals(outputs: dict[str, Any]) -> None:
    figure = figures.recall_at_budget(outputs["predictions"], outputs["payload"], points=9)
    axis = figure.axes[0]
    budgets = outputs["payload"]["budgets"]
    for index, name in enumerate(validation.MODELS):
        reported = outputs["payload"]["models"][name]["metrics"]
        container = axis.containers[index]
        markers = container.lines[0]
        # matplotlib keeps error-bar data as object arrays.
        np.testing.assert_allclose(np.asarray(markers.get_xdata(), dtype=float), budgets)
        np.testing.assert_allclose(
            np.asarray(markers.get_ydata(), dtype=float),
            [reported[f"recall_at_{suite.budget_name(b)}"]["estimate"] for b in budgets],
        )


def test_the_recall_figure_states_how_wide_the_intervals_are(outputs: dict[str, Any]) -> None:
    # At the real year's size the intervals hide behind the dots, so the legend gives their width.
    payload = outputs["payload"]
    figure = figures.recall_at_budget(outputs["predictions"], payload, points=9)
    widest = max(
        value["upper"] - value["lower"]
        for model in payload["models"].values()
        for budget in payload["budgets"]
        for value in [model["metrics"][f"recall_at_{suite.budget_name(budget)}"]]
    )
    labels = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
    assert labels[:-1] == list(validation.MODELS.values())
    assert labels[-1].startswith("The protocol's budgets\n(90% intervals at most ")
    stated = float(labels[-1].split("at most ")[1].split(" ")[0])
    assert widest <= stated <= widest + 10**-validation.DECIMALS
    assert "interval" not in figure.axes[0].get_title()


def test_the_decision_figure_draws_the_curves_file(outputs: dict[str, Any]) -> None:
    figure = figures.decision_curve(outputs["curves"])
    decision = outputs["curves"]["decision_curve"]
    lines = figure.axes[0].lines
    for line, key in zip(
        lines, ("logistic_regression", "heuristic", "treat_all", "treat_none"), strict=True
    ):
        np.testing.assert_allclose(line.get_xdata(), decision["thresholds"])
        np.testing.assert_allclose(line.get_ydata(), decision[key])


def test_the_calibration_figure_compares_before_and_after(outputs: dict[str, Any]) -> None:
    bins = PARAMS.evaluation.calibration_bins
    figure = figures.calibration(outputs["predictions"], bins, YEAR)
    y = outputs["predictions"][validation.LABEL].to_numpy(dtype=np.float64)
    _, before, after = figure.axes[0].lines
    for line, column in (
        (before, "logistic_regression_score"),
        (after, "logistic_regression_calibrated"),
    ):
        curve = metrics.calibration_curve(y, outputs["predictions"][column], bins)
        np.testing.assert_allclose(line.get_xdata(), curve.predicted)
        np.testing.assert_allclose(line.get_ydata(), curve.observed)


def test_main_draws_with_the_repositorys_settings(
    outputs: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    called: dict[str, Any] = {}
    monkeypatch.setattr(figures, "run", lambda **kwargs: called.update(kwargs) or [])
    assert figures.main([]) == 0
    assert called["config"] == figures.load_config()
    assert called["params"] == load_params()
