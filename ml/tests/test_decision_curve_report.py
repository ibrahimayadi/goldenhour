"""Tests of the LightGBM decision curve's report (#18, protocol §6), on made-up curves."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
import yaml

from goldenhour.evaluation import decision_curve_report as report
from goldenhour.evaluation import figures, metrics
from goldenhour.evaluation.validation import DECIMALS
from goldenhour.params import load_params

GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
CURVES: dict[str, Any] = {
    "year": 2023,
    "seed": 0,
    "decision_curve": {
        "thresholds": GRID,
        "lightgbm": [0.24, 0.20, 0.16, 0.13, 0.10, -0.00001, 0.0],
        "heuristic": [0.14, 0.13, 0.12, 0.10, 0.09, 0.09, -0.02],
        "treat_all": [0.24, 0.19, 0.15, 0.10, 0.04, -0.03, -0.11],
        "treat_none": [0.0] * 7,
    },
}
CONFIG = figures.load_config()


def _figure(curves: dict[str, Any]) -> Any:
    with plt.style.context("default"):
        figure = report.figure_of(curves, CONFIG.decision_curve_floor)
        figure.canvas.draw()
    return figure


def test_the_strategies_are_the_protocols_and_the_published_ones() -> None:
    """§6: the model, the heuristic, treat-all and treat-none, on its grid."""
    assert list(report.STRATEGIES) == ["lightgbm", "heuristic", "treat_all", "treat_none"]
    published = json.loads(report.DEFAULT_CURVES_PATH.read_text(encoding="utf-8"))
    decision = published["decision_curve"]
    assert set(decision) == {"thresholds", *report.STRATEGIES}
    assert decision["thresholds"] == list(load_params().evaluation.decision_curve.thresholds())
    assert (published["year"],) == load_params().splits.validation_years


def test_the_highest_net_benefit_names_ties_and_runs_of_thresholds() -> None:
    assert report.highest(CURVES) == [
        (["LightGBM (calibrated)", "Treat all"], 0.05, 0.05),
        (["LightGBM (calibrated)"], 0.10, 0.25),
        (['Rule heuristic ("score >= 1")'], 0.30, 0.30),
        (["LightGBM (calibrated)", "Treat none"], 0.35, 0.35),
    ]


def test_float_noise_changes_neither_the_winner_nor_a_pixel() -> None:
    noisy = deepcopy(CURVES)
    for index, name in enumerate(report.STRATEGIES):
        # Another noise for each strategy, so that a tie would break without the rounding.
        values = noisy["decision_curve"][name]
        noisy["decision_curve"][name] = [value - index * 1e-16 for value in values]
    assert noisy != CURVES
    assert report.highest(noisy) == report.highest(CURVES)
    assert report.table_of(noisy) == report.table_of(CURVES)
    first, second = _figure(CURVES), _figure(noisy)
    assert bytes(first.canvas.buffer_rgba()) == bytes(second.canvas.buffer_rgba())
    plt.close(first)
    plt.close(second)


def test_the_figure_draws_the_four_published_curves() -> None:
    figure = _figure(CURVES)
    (axis,) = figure.get_axes()
    lines = axis.get_lines()
    assert [line.get_label() for line in lines] == list(report.STRATEGIES.values())
    for line, name in zip(lines, report.STRATEGIES, strict=True):
        assert line.get_xdata().tolist() == GRID
        assert line.get_ydata().tolist() == CURVES["decision_curve"][name]
    assert len({(line.get_color(), line.get_linestyle()) for line in lines}) == 4
    assert axis.get_ylim()[0] == CONFIG.decision_curve_floor
    assert axis.get_xlabel() == "Threshold probability"
    assert axis.get_ylabel() == "Net benefit"
    # The legend hides no point of a curve.
    box = axis.get_legend().get_window_extent()
    for line in lines:
        points = axis.transData.transform(line.get_xydata())
        assert not any(box.contains(x, y) for x, y in points), line.get_label()
    plt.close(figure)


def test_the_net_benefit_explained_is_the_one_computed() -> None:
    """The table divides false alerts by "that number": four at 20%, one at 50%."""
    y, treat = np.array([1.0, 1.0, 0.0, 0.0, 0.0]), np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    for threshold, number in ((0.2, 4.0), (0.5, 1.0)):
        expected = 1 / 5 - 2 / 5 / number
        assert metrics.net_benefit(y, treat, threshold) == pytest.approx(expected)
    assert "slight and prioritised, divided by that number" in report.table_of(CURVES)


def test_the_table_quotes_the_curves_and_says_how_to_read_them() -> None:
    table = report.table_of(CURVES)
    cells = [[f"{v:.{DECIMALS}f}" for v in row] for row in ([0.24, 0.14, 0.24], [0, 0.09, -0.03])]
    zero = f"{0:.{DECIMALS}f}"
    assert f"| 5% | {' | '.join(cells[0])} | {zero} |" in table
    assert f"| 30% | {' | '.join(cells[1])} | {zero} |" in table, "never a negative zero"
    assert "| 10% |" not in table, "every fifth threshold only"
    assert "over the grid's 7 thresholds" in table
    assert "* 5%: LightGBM (calibrated) and Treat all (tied)\n" in table
    assert "* 10% to 25%: LightGBM (calibrated)\n" in table
    assert '* 30%: Rule heuristic ("score >= 1")\n' in table
    for words in (
        "at 20%, four; at 50%, one",
        "a judgement for an ambulance service",
        "not an alert budget",
        "has no interval",
        "slightly optimistic",
    ):
        assert words in table


def test_the_report_is_written_from_the_file_with_the_same_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "curves.json"
    source.write_text(json.dumps(CURVES), encoding="utf-8")
    first, second = (
        report.run(
            config=CONFIG,
            curves_path=source,
            figure_path=tmp_path / name / "figures" / "curve.png",
            table_path=tmp_path / name / "tables" / "curve.md",
        )
        for name in ("first", "second")
    )
    assert [file.read_bytes() for file in first] == [file.read_bytes() for file in second]
    assert first[1].read_text(encoding="utf-8") == report.table_of(CURVES)
    assert b"\r" not in first[1].read_bytes()
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(report, "run", lambda **kwargs: calls.append(kwargs))
    assert report.main([]) == 0
    assert calls == [{"config": CONFIG}]


def test_the_stage_is_wired_to_its_input_and_outputs() -> None:
    path = report.REPO_ROOT / "dvc.yaml"
    stage = yaml.safe_load(path.read_text(encoding="utf-8"))["stages"]["report_decision_curve"]

    def relative(path: Path) -> str:
        return path.relative_to(report.REPO_ROOT).as_posix()

    assert stage["cmd"] == "python -m goldenhour.evaluation.decision_curve_report"
    assert relative(report.DEFAULT_CURVES_PATH) in stage["deps"]
    assert {out for outs in stage["outs"] for out in outs} == {
        relative(report.DEFAULT_FIGURE_PATH),
        relative(report.DEFAULT_TABLE_PATH),
    }
