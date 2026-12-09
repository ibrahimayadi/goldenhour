"""Tests for the evaluation figures (issue #11): drawn from the validation stage's outputs only."""

from __future__ import annotations

import copy
import itertools
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from matplotlib.figure import Figure

from goldenhour.evaluation import figures, metrics, suite, validation
from goldenhour.params import Params, load_params

PARAMS = load_params()
YEAR = 2021
"""Not the validation year, so a figure that hard-codes 2023 fails."""
ROWS = 400
OFFSET = 0.0005
"""Added to every reported estimate, so a figure that recomputes a metric instead of reading
the metrics file fails."""
WIDTHS = {
    "prior_rate": (0.004, 0.005, 0.006),
    "heuristic": (0.007, 0.0123, 0.008),
    "logistic_regression": (0.009, 0.010, 0.011),
}
"""Each model's interval width at each of the protocol's budgets. The widest belongs to neither
the last model nor the first budget, and lies off the 0.001 grid: rounded up it is 0.013, while
rounding to nearest or down gives 0.012."""
PNG_CHUNKS = {b"IHDR", b"pHYs", b"IDAT", b"IEND"}
"""The only chunks a figure may hold: image data and resolution, no text such as a version."""


def _orders_over_ties(score: np.ndarray) -> list[np.ndarray]:
    """Every order of the collisions that sorts ``score`` decreasingly."""
    groups = [np.flatnonzero(score == value) for value in sorted(set(score), reverse=True)]
    return [
        np.concatenate(choice)
        for choice in itertools.product(*(itertools.permutations(g) for g in groups))
    ]


def _area(recall: np.ndarray, precision: np.ndarray) -> float:
    """The step area under a precision-recall curve given at every depth."""
    return float(np.sum(precision * np.diff(np.r_[0.0, recall])))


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
    # PR-AUC, the expected average precision, is at least the area under this curve.
    pr_auc = metrics.pr_auc(y, score)
    area = _area(recall, precision)
    assert area <= pr_auc or np.isclose(area, pr_auc)


def test_without_ties_the_curve_is_the_usual_precision_and_recall() -> None:
    y = np.array([1, 0, 1, 1, 0, 0], dtype=np.float64)
    score = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.1])
    recall, precision = figures.expected_precision_recall(y, score)
    np.testing.assert_allclose(recall, [1 / 3, 1 / 3, 2 / 3, 1, 1, 1])
    np.testing.assert_allclose(precision, [1, 1 / 2, 2 / 3, 3 / 4, 3 / 5, 3 / 6])
    assert np.isclose(_area(recall, precision), metrics.pr_auc(y, score))


def test_a_constant_score_has_the_ksi_rate_at_every_depth() -> None:
    y = np.array([1, 0, 0, 1, 0], dtype=np.float64)
    recall, precision = figures.expected_precision_recall(y, np.full(5, 0.3))
    np.testing.assert_allclose(precision, np.full(5, 0.4))
    np.testing.assert_allclose(recall, np.arange(1, 6) / 5)


def test_widths_are_rounded_up_past_float_noise() -> None:
    assert figures.rounded_up(0.0123) == "0.013"
    assert figures.rounded_up(0.012) == "0.012"
    assert figures.rounded_up(0.030000000000000027) == "0.030"
    assert figures.rounded_up(0.0) == "0.000"


def _interval(estimate: float, width: float) -> dict[str, float]:
    # Asymmetric, so that swapping the limits shows.
    return {"estimate": estimate, "lower": estimate - width / 3, "upper": estimate + 2 * width / 3}


@pytest.fixture(scope="module")
def outputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """A small set of validation-stage outputs; each reported metric is offset from its value."""
    rng = np.random.default_rng(3)
    risk = rng.uniform(0.05, 0.6, ROWS)
    y = (rng.uniform(size=ROWS) < risk).astype(np.float64)
    folds = np.arange(ROWS) % 5
    # Leave-fold-out KSI rates, as the stage writes for the prior: they rank the collisions,
    # unlike the prior's constant score.
    held_out_rates = np.array([y[folds != fold].mean() for fold in range(5)])[folds]
    predictions = pd.DataFrame(
        {
            "collision_index": [f"c{i:04d}" for i in range(ROWS)],
            "collision_year": YEAR,
            validation.LABEL: y.astype(bool),
            "calibration_fold": folds,
            "prior_rate_score": np.full(ROWS, 0.25),
            "prior_rate_calibrated": held_out_rates,
            "heuristic_score": np.minimum(3, np.floor(risk * 6)).astype(np.float64),
            "logistic_regression_score": np.clip(risk + rng.normal(0, 0.05, ROWS), 0.01, 0.99),
            "logistic_regression_calibrated": risk,
        }
    )
    budgets = list(PARAMS.evaluation.alert_budgets)
    models: dict[str, Any] = {}
    for name in validation.MODELS:
        score = predictions[f"{name}_score"].to_numpy()
        values = {"pr_auc": _interval(metrics.pr_auc(y, score) + OFFSET, 0.02)}
        for budget, width in zip(budgets, WIDTHS[name], strict=True):
            recall = metrics.matched_budget(y, score, budget).recall
            values[f"recall_at_{suite.budget_name(budget)}"] = _interval(recall + OFFSET, width)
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
    payload = {
        "year": YEAR,
        "collisions": ROWS,
        "bootstrap": bootstrap,
        "budgets": budgets,
        "models": models,
    }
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


def _run(
    outputs: dict[str, Any], directory: Path, params: Params = PARAMS, **paths: Path
) -> list[Path]:
    return figures.run(
        params=params,
        config=figures.load_config(),
        predictions_path=paths.get("predictions", outputs["paths"]["predictions"]),
        metrics_path=paths.get("metrics", outputs["paths"]["metrics"]),
        curves_path=paths.get("curves", outputs["paths"]["curves"]),
        figures_dir=directory,
    )


def _chunks(png: bytes) -> set[bytes]:
    """The chunk types of a PNG file."""
    found, offset = set(), 8
    while offset < len(png):
        length = int.from_bytes(png[offset : offset + 4], "big")
        found.add(png[offset + 4 : offset + 8])
        offset += 12 + length
    return found


def test_the_stage_writes_the_four_figures_reproducibly(
    outputs: dict[str, Any], tmp_path: Path
) -> None:
    written = []
    for run in ("first", "second"):
        paths = _run(outputs, tmp_path / run)
        assert [path.name for path in paths] == list(figures.FIGURES)
        assert all(path.read_bytes().startswith(b"\x89PNG") for path in paths)
        written.append([path.read_bytes() for path in paths])
    # The same inputs give the same bytes, so DVC's record of the figures is stable.
    assert written[0] == written[1]
    # Two runs in one process write the same version, so check for it directly.
    assert all(_chunks(png) <= PNG_CHUNKS for png in written[0])
    # The header's width and height are the figure's size at the configured resolution.
    dpi = figures.load_config().figure_dpi
    size = [round(inches * dpi) for inches in figures.FIGURE_SIZE]
    assert all(
        [int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")] == size
        for png in written[0]
    )


def test_a_users_matplotlib_settings_change_no_figure(
    outputs: dict[str, Any], tmp_path: Path
) -> None:
    plain = _run(outputs, tmp_path / "plain")
    user = {"lines.linewidth": 4.0, "font.size": 14.0, "savefig.facecolor": "black"}
    with mpl.rc_context(user):
        styled = _run(outputs, tmp_path / "styled")
    assert [path.read_bytes() for path in plain] == [path.read_bytes() for path in styled]


def test_the_stage_draws_with_the_inputs_year_and_the_settings(
    outputs: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn: list[Figure] = []
    original = figures._save

    def spy(figure: Figure, path: Path, dpi: int) -> None:
        drawn.append(figure)
        original(figure, path, dpi)

    monkeypatch.setattr(figures, "_save", spy)
    evaluation = PARAMS.evaluation.model_copy(update={"calibration_bins": 5})
    _run(outputs, tmp_path, params=PARAMS.model_copy(update={"evaluation": evaluation}))
    assert all(figure.axes[0].get_title().endswith(f"on {YEAR}") for figure in drawn)
    _, before, after = drawn[1].axes[0].lines
    assert len(before.get_xdata()) == len(after.get_xdata()) == 5
    floor = figures.load_config().decision_curve_floor
    assert drawn[3].axes[0].get_ylim()[0] == floor


def test_the_stage_refuses_inputs_from_different_runs(
    outputs: dict[str, Any], tmp_path: Path
) -> None:
    curves = tmp_path / "curves.json"
    curves.write_text(json.dumps({**outputs["curves"], "year": YEAR + 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree on the year"):
        _run(outputs, tmp_path / "figures", curves=curves)
    predictions = outputs["predictions"]
    payload = outputs["payload"]
    two_years = predictions.assign(collision_year=[YEAR, YEAR + 1] * (ROWS // 2))
    with pytest.raises(ValueError, match="disagree on the year"):
        figures.check_inputs(two_years, payload, outputs["curves"])
    with pytest.raises(ValueError, match="predictions, but the metrics file counts"):
        figures.check_inputs(predictions.iloc[1:], payload, outputs["curves"])
    one_more = pd.concat([predictions, predictions.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="predictions, but the metrics file counts"):
        figures.check_inputs(one_more, payload, outputs["curves"])
    figures.check_inputs(predictions, payload, outputs["curves"])


def test_the_precision_recall_figure_ranks_each_models_score_with_its_reported_pr_auc(
    outputs: dict[str, Any],
) -> None:
    predictions, payload = outputs["predictions"], outputs["payload"]
    figure = figures.precision_recall(predictions, payload)
    y = predictions[validation.LABEL].to_numpy(dtype=np.float64)
    lines = figure.axes[0].lines
    assert len(lines) == len(validation.MODELS)
    for line, (name, display) in zip(lines, validation.MODELS.items(), strict=True):
        estimate = payload["models"][name]["metrics"]["pr_auc"]["estimate"]
        assert line.get_label() == f"{display} (PR-AUC {estimate:.3f})"
        recall, precision = figures.expected_precision_recall(y, predictions[f"{name}_score"])
        np.testing.assert_allclose(line.get_xdata(), recall)
        np.testing.assert_allclose(line.get_ydata(), precision)


def test_the_legends_use_the_tables_decimals(
    outputs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # With 2 decimals, as the results table would then have, both legends follow.
    monkeypatch.setattr(validation, "DECIMALS", 2)
    predictions, payload = outputs["predictions"], outputs["payload"]
    labels = [
        line.get_label() for line in figures.precision_recall(predictions, payload).axes[0].lines
    ]
    assert labels == [
        f"{display} (PR-AUC {payload['models'][name]['metrics']['pr_auc']['estimate']:.2f})"
        for name, display in validation.MODELS.items()
    ]
    legend = figures.recall_at_budget(predictions, payload, points=9).axes[0].get_legend()
    assert legend.get_texts()[-1].get_text().endswith("at most 0.02 wide)")


def test_the_recall_figure_ranks_each_models_score_with_its_reported_intervals(
    outputs: dict[str, Any],
) -> None:
    predictions, payload = outputs["predictions"], outputs["payload"]
    figure = figures.recall_at_budget(predictions, payload, points=9)
    axis = figure.axes[0]
    y = predictions[validation.LABEL].to_numpy(dtype=np.float64)
    grid = np.linspace(0.0, 1.0, 11)[1:-1]
    budgets = payload["budgets"]
    curves = [line for line in axis.lines if not line.get_label().startswith("_")]
    dots = [line for line in axis.lines if line.get_label().startswith("_")]
    for index, (name, display) in enumerate(validation.MODELS.items()):
        score = predictions[f"{name}_score"]
        assert curves[index].get_label() == display
        np.testing.assert_allclose(curves[index].get_xdata(), grid)
        np.testing.assert_allclose(
            curves[index].get_ydata(), [metrics.matched_budget(y, score, b).recall for b in grid]
        )
        reported = [
            payload["models"][name]["metrics"][f"recall_at_{suite.budget_name(b)}"] for b in budgets
        ]
        np.testing.assert_allclose(dots[index].get_xdata(), budgets)
        np.testing.assert_allclose(dots[index].get_ydata(), [r["estimate"] for r in reported])
        segments = axis.collections[index].get_segments()
        for segment, budget, value in zip(segments, budgets, reported, strict=True):
            np.testing.assert_allclose(
                segment, [[budget, value["lower"]], [budget, value["upper"]]]
            )


def test_the_recall_figure_states_how_wide_the_intervals_are(outputs: dict[str, Any]) -> None:
    # At the real year's size the intervals hide behind the dots, so the legend gives their width.
    figure = figures.recall_at_budget(outputs["predictions"], outputs["payload"], points=9)
    labels = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
    assert labels[:-1] == list(validation.MODELS.values())
    assert labels[-1] == "The protocol's budgets\n(90% intervals at most 0.013 wide)"
    assert "interval" not in figure.axes[0].get_title()


def test_an_interval_that_misses_its_estimate_is_still_drawn(outputs: dict[str, Any]) -> None:
    # A percentile interval need not contain the estimate, by a rounding error or more.
    payload = copy.deepcopy(outputs["payload"])
    value = payload["models"]["prior_rate"]["metrics"]["recall_at_30"]
    value["upper"] = float(np.nextafter(value["estimate"], -np.inf))
    value["lower"] = value["upper"]
    figure = figures.recall_at_budget(outputs["predictions"], payload, points=9)
    segment = figure.axes[0].collections[0].get_segments()[-1]
    np.testing.assert_array_equal(segment[:, 1], [value["lower"], value["upper"]])


def test_the_decision_figure_draws_the_curves_file(outputs: dict[str, Any]) -> None:
    figure = figures.decision_curve(outputs["curves"], floor=-0.1)
    decision = outputs["curves"]["decision_curve"]
    expected = {
        "logistic_regression": "Logistic regression (calibrated)",
        "heuristic": 'Rule heuristic ("score >= 1")',
        "treat_all": "Treat all",
        "treat_none": "Treat none",
    }
    lines = figure.axes[0].lines
    for line, (key, label) in zip(lines, expected.items(), strict=True):
        assert line.get_label() == label
        np.testing.assert_allclose(line.get_xdata(), decision["thresholds"])
        np.testing.assert_allclose(line.get_ydata(), decision[key])
    assert figure.axes[0].get_ylim()[0] == -0.1
    assert figure.axes[0].get_title() == f"Decision curve on {YEAR}"


def test_the_calibration_figure_compares_before_and_after(outputs: dict[str, Any]) -> None:
    bins = PARAMS.evaluation.calibration_bins
    figure = figures.calibration(outputs["predictions"], bins, YEAR)
    y = outputs["predictions"][validation.LABEL].to_numpy(dtype=np.float64)
    diagonal, before, after = figure.axes[0].lines
    assert diagonal.get_label() == "Perfect calibration"
    for line, column, label in (
        (before, "logistic_regression_score", "Before calibration (training years' fit)"),
        (after, "logistic_regression_calibrated", f"Calibrated (cross-fitted on {YEAR})"),
    ):
        assert line.get_label() == label
        curve = metrics.calibration_curve(y, outputs["predictions"][column], bins)
        np.testing.assert_allclose(line.get_xdata(), curve.predicted)
        np.testing.assert_allclose(line.get_ydata(), curve.observed)


def test_main_draws_with_the_repositorys_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    called: dict[str, Any] = {}
    monkeypatch.setattr(figures, "run", lambda **kwargs: called.update(kwargs) or [])
    assert figures.main([]) == 0
    assert called["config"] == figures.load_config()
    assert called["params"] == load_params()
