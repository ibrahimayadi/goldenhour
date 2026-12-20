"""Tests for the learning curve and per-year stability (issue #17, ADR-0023, decisions E4 and E5).

The stage runs on synthetic data only.
"""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from goldenhour.evaluation import figures, stability, stability_report, suite
from goldenhour.evaluation.ablation import check_committed
from goldenhour.evaluation.bootstrap import bootstrap, paired_bootstrap
from goldenhour.evaluation.lightgbm_validation import DEFAULT_METRICS_PATH as PRIMARY_METRICS
from goldenhour.evaluation.lightgbm_validation import StageError
from goldenhour.evaluation.stability import StabilityConfig, Window
from goldenhour.evaluation.validation import LABEL, outcomes, read_years
from goldenhour.evaluation.variants import fit_variant, load_primary, variant_risk
from goldenhour.models import refit
from goldenhour.models.boosting import load_config as load_boosting_config
from goldenhour.params import load_params
from variant_fixtures import (
    BEST,
    CONFIG,
    INPUTS,
    PARAMS,
    READ,
    ROWS_PER_YEAR,
    SMALL,
    SPLITS,
    prepare,
)

FRACTIONS = (0.1, 0.25, 0.5, 0.75, 1.0)
STABILITY = StabilityConfig(learning_curve_fractions=FRACTIONS)
SETTINGS = suite.Settings.from_params(PARAMS)
METRICS = ["pr_auc", "roc_auc", "recall_at_10", "recall_at_20", "recall_at_30"]
COMMITTED_PRIMARY = {"trial": 59, "rounds": 646, "weighting": "unweighted", "seed": 0}
"""The frozen primary model's configuration, as ADR-0023 (E3) names it."""


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return prepare(tmp_path_factory.mktemp("stability-inputs"))


def _run(
    inputs: dict[str, Path], directory: Path, *, workers: int = 1, params: Any = PARAMS
) -> tuple[dict[str, Any], Path]:
    path = directory / "lightgbm_stability.json"
    payload = stability.run(
        inputs["features"],
        params=params,
        allowlist=SMALL,
        config=CONFIG,
        stability=STABILITY,
        record_path=inputs["record"],
        tuning_path=inputs["tuning"],
        primary_metrics_path=inputs["primary_metrics"],
        metrics_path=path,
        workers=workers,
    )
    return payload, path


@pytest.fixture(scope="module")
def stage(
    inputs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict[str, Any], Path]:
    return _run(inputs, tmp_path_factory.mktemp("stability"))


@pytest.fixture(scope="module")
def split(inputs: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = read_years(inputs["features"], READ)
    in_validation = frame["collision_year"].isin(SPLITS.validation_years)
    return (
        frame.loc[~in_validation].reset_index(drop=True),
        frame.loc[in_validation].reset_index(drop=True),
    )


def _copy_inputs(inputs: dict[str, Path], directory: Path) -> dict[str, Path]:
    copies = {key: directory / inputs[key].name for key in INPUTS}
    for key in INPUTS:
        shutil.copyfile(inputs[key], copies[key])
    return copies


def _edit_json(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    content = json.loads(path.read_text(encoding="utf-8"))
    change(content)
    path.write_text(json.dumps(content), encoding="utf-8")


def _refuse_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the feature table was read")

    monkeypatch.setattr(pd, "read_parquet", refuse)


def test_the_configuration_is_the_five_fractions_of_decision_e5() -> None:
    assert stability.load_config() == STABILITY
    assert [stability.percent(f) for f in FRACTIONS] == ["10", "25", "50", "75", "100"]


@pytest.mark.parametrize(
    ("fractions", "message"),
    [
        ((0.5, 0.25, 1.0), "must increase"),
        ((0.25, 0.25, 1.0), "must increase"),
        ((0.25, 0.5), "last fraction must be 1.0"),
        ((0.0, 1.0), "greater than 0"),
        ((0.5, 1.5), "less than or equal to 1"),
        ((0.125, 1.0), "whole percentage"),
        ((0.1, 0.1 + 1e-12, 1.0), "same percentage"),
        ((1.0,), "at least 2"),
    ],
)
def test_a_configuration_that_is_not_an_increasing_curve_to_the_primary_is_refused(
    fractions: tuple[float, ...], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        StabilityConfig(learning_curve_fractions=fractions)
    with pytest.raises(ValidationError, match="Extra inputs"):
        StabilityConfig.model_validate({"learning_curve_fractions": FRACTIONS, "seed": 1})


def _frame(sizes: list[tuple[int, bool, int]]) -> pd.DataFrame:
    rows = [
        {"collision_index": f"{year}{label:d}{n:05d}", "collision_year": year, LABEL: label}
        for year, label, count in sizes
        for n in range(count)
    ]
    columns = ["collision_index", "collision_year", LABEL]
    frame = pd.DataFrame(rows, columns=columns)
    return frame.sort_values(["collision_year", "collision_index"], ignore_index=True)


@settings(max_examples=40, deadline=None)
@given(
    sizes=st.lists(
        st.tuples(st.integers(2019, 2022), st.booleans(), st.integers(0, 60)),
        min_size=1,
        max_size=8,
        unique_by=lambda item: (item[0], item[1]),
    ),
    seed=st.integers(0, 4),
)
def test_each_subsample_keeps_each_stratum_s_share_contains_the_smaller_ones_and_keeps_order(
    sizes: list[tuple[int, bool, int]], seed: int
) -> None:
    train = _frame(sizes)
    previous: set[str] = set()
    for fraction in FRACTIONS:
        kept = stability.subsample(train, fraction, seed)
        for year, label, count in sizes:
            in_stratum = (kept["collision_year"] == year) & (kept[LABEL] == label)
            assert int(in_stratum.sum()) == math.floor(fraction * count + 0.5)
        indices = list(kept["collision_index"])
        positions = train.index[train["collision_index"].isin(indices)]
        assert indices == list(train.loc[positions, "collision_index"])
        assert previous <= set(indices)
        previous = set(indices)
    pd.testing.assert_frame_equal(stability.subsample(train, 1.0, seed), train)


@pytest.mark.parametrize(
    ("size", "fraction", "kept"), [(5, 0.1, 1), (6, 0.75, 5), (3, 0.5, 2), (1, 0.25, 0)]
)
def test_a_half_row_is_rounded_up(size: int, fraction: float, kept: int) -> None:
    train = _frame([(2019, True, size)])
    assert len(stability.subsample(train, fraction, 0)) == kept


def test_a_subsample_is_drawn_with_its_seed() -> None:
    train = _frame([(2019, False, 50), (2019, True, 50), (2020, False, 50)])
    first = stability.subsample(train, 0.5, 0)
    pd.testing.assert_frame_equal(stability.subsample(train, 0.5, 0), first)
    assert list(stability.subsample(train, 0.5, 1)["collision_index"]) != list(
        first["collision_index"]
    )


def test_each_window_trains_on_every_earlier_training_year() -> None:
    assert stability.windows_of(PARAMS) == [
        Window(2020, (2019,)),
        Window(2021, (2019, 2020)),
        Window(2022, (2019, 2020, 2021), inner_split=True),
    ]
    reordered = SPLITS.model_copy(update={"train_years": (2021, 2019, 2022, 2020)})
    params = PARAMS.model_copy(update={"splits": reordered})
    assert stability.windows_of(params) == stability.windows_of(PARAMS)


def test_the_window_that_is_the_search_s_inner_split_is_flagged() -> None:
    inner = SPLITS.model_copy(
        update={"inner_train_years": (2019, 2020), "inner_validation_years": (2021,)}
    )
    windows = stability.windows_of(PARAMS.model_copy(update={"splits": inner}))
    assert [window.year for window in windows if window.inner_split] == [2021]
    later = SPLITS.model_copy(
        update={"inner_train_years": (2020, 2021), "inner_validation_years": (2022,)}
    )
    windows = stability.windows_of(PARAMS.model_copy(update={"splits": later}))
    assert not any(window.inner_split for window in windows)


def test_a_training_year_after_the_validation_year_is_refused_before_any_read(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    splits = SPLITS.model_copy(
        update={"train_years": (2019, 2020, 2021), "validation_years": (2020,)}
    )
    _refuse_reads(monkeypatch)
    with pytest.raises(ValueError, match="before the validation year"):
        _run(inputs, tmp_path, params=PARAMS.model_copy(update={"splits": splits}))


def test_more_than_one_validation_year_is_refused(inputs: dict[str, Path], tmp_path: Path) -> None:
    splits = SPLITS.model_copy(update={"validation_years": (2022, 2023)})
    with pytest.raises(ValueError, match="exactly one validation year"):
        _run(inputs, tmp_path, params=PARAMS.model_copy(update={"splits": splits}))


def test_the_stage_reads_only_the_training_and_validation_years(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, dict[str, Any]]] = []
    original = pd.read_parquet

    def spy(source: Path, **kwargs: Any) -> pd.DataFrame:
        calls.append((Path(source), kwargs))
        return original(source, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    payload, _ = _run(inputs, tmp_path)
    assert calls == [(inputs["features"], {"filters": [("collision_year", "in", READ)]})]
    assert list(payload["per_year"]) == ["2020", "2021", "2022", "2023"]


def test_the_primary_is_the_frozen_primary_on_the_same_resamples(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], Path]
) -> None:
    payload, _ = stage
    committed = json.loads(inputs["primary_metrics"].read_text(encoding="utf-8"))
    saved = {name: committed["primary"]["metrics"][name] for name in METRICS}
    whole = payload["learning_curve"]["points"]["100"]
    assert whole["metrics"] == saved
    assert "minus_primary" not in whole
    assert whole["train_collisions"] == len(SPLITS.train_years) * ROWS_PER_YEAR
    latest = payload["per_year"][str(SPLITS.validation_years[0])]
    assert latest["metrics"] == saved
    assert latest["inner_tuning_split"] is False
    assert latest["train_years"] == list(SPLITS.train_years)
    primary = load_primary(
        PARAMS, CONFIG, record_path=inputs["record"], tuning_path=inputs["tuning"]
    )
    assert payload["configuration"] == primary.describe()
    assert payload["bootstrap"] == committed["bootstrap"]
    assert payload["learning_curve"]["seed"] == PARAMS.seeds[0]


@pytest.mark.parametrize("fraction", [0.1, 0.75])
def test_a_learning_curve_point_is_the_shared_fit_on_its_subsample(
    inputs: dict[str, Path],
    stage: tuple[dict[str, Any], Path],
    split: tuple[pd.DataFrame, pd.DataFrame],
    fraction: float,
) -> None:
    payload, _ = stage
    train, validation = split
    y = outcomes(validation)
    primary = load_primary(
        PARAMS, CONFIG, record_path=inputs["record"], tuning_path=inputs["tuning"]
    )
    rows = stability.subsample(train, fraction, PARAMS.seeds[0])
    score = variant_risk(fit_variant(rows, SMALL, primary), validation, SMALL).values
    whole = variant_risk(fit_variant(train, SMALL, primary), validation, SMALL).values
    entry = payload["learning_curve"]["points"][stability.percent(fraction)]
    assert (entry["train_collisions"], entry["train_ksi"]) == (len(rows), int(rows[LABEL].sum()))
    metrics = suite.ranking_metrics(SETTINGS.budgets)
    for name in METRICS:
        assert entry["metrics"][name] == metrics[name](y, score)
        expected = paired_bootstrap(
            metrics[name],
            y,
            score,
            whole,
            resamples=SETTINGS.resamples,
            confidence=SETTINGS.confidence,
            seed=SETTINGS.seed,
        )
        assert entry["minus_primary"][name] == asdict(expected)


@pytest.mark.parametrize("window", stability.windows_of(PARAMS))
def test_a_year_is_scored_by_the_shared_fit_on_the_years_before_it(
    inputs: dict[str, Path],
    stage: tuple[dict[str, Any], Path],
    split: tuple[pd.DataFrame, pd.DataFrame],
    window: Window,
) -> None:
    payload, _ = stage
    train, _ = split
    primary = load_primary(
        PARAMS, CONFIG, record_path=inputs["record"], tuning_path=inputs["tuning"]
    )
    rows = train[train["collision_year"].isin(window.train_years)].reset_index(drop=True)
    year = train[train["collision_year"] == window.year].reset_index(drop=True)
    score = variant_risk(fit_variant(rows, SMALL, primary), year, SMALL).values
    y = outcomes(year)
    entry = payload["per_year"][str(window.year)]
    assert entry["train_years"] == list(window.train_years)
    assert entry["inner_tuning_split"] is window.inner_split
    assert entry.get("search_pr_auc") == (BEST["pr_auc"] if window.inner_split else None)
    assert entry["train_collisions"] == len(window.train_years) * ROWS_PER_YEAR
    assert (entry["collisions"], entry["ksi"]) == (ROWS_PER_YEAR, int(y.sum()))
    metrics = suite.ranking_metrics(SETTINGS.budgets)
    for name in METRICS:
        expected = bootstrap(
            metrics[name],
            y,
            score,
            resamples=SETTINGS.resamples,
            confidence=SETTINGS.confidence,
            seed=SETTINGS.seed,
        )
        assert entry["metrics"][name] == asdict(expected)


def test_a_primary_refit_that_differs_from_the_record_stops_the_stage(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    copies = _copy_inputs(inputs, tmp_path)

    def shift(record: dict[str, Any]) -> None:
        record["pr_auc"][record["chosen"]] += 1e-12

    _edit_json(copies["record"], shift)
    with pytest.raises(StageError, match="is not the refit's"):
        _run({**inputs, **copies}, tmp_path)


def test_primary_intervals_that_differ_from_the_committed_ones_stop_the_stage(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    copies = _copy_inputs(inputs, tmp_path)

    def shift(saved: dict[str, Any]) -> None:
        saved["primary"]["metrics"]["recall_at_20"]["upper"] += 1e-12

    _edit_json(copies["primary_metrics"], shift)
    with pytest.raises(StageError, match="recall_at_20 interval is not"):
        _run({**inputs, **copies}, tmp_path)


@pytest.mark.parametrize(
    "change",
    [
        lambda saved: saved["refit"].update(rounds=saved["refit"]["rounds"] + 1),
        lambda saved: saved.update(year=2022),
        lambda saved: saved.update(budgets=saved["budgets"][:-1]),
        lambda saved: saved["bootstrap"].update(seed=1),
    ],
)
def test_primary_metrics_of_another_model_year_budgets_or_bootstrap_are_refused_before_any_read(
    inputs: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[dict[str, Any]], None],
) -> None:
    copies = _copy_inputs(inputs, tmp_path)
    _edit_json(copies["primary_metrics"], change)
    _refuse_reads(monkeypatch)
    with pytest.raises(StageError, match=r"lightgbm_validation\.json"):
        _run({**inputs, **copies}, tmp_path)


@pytest.mark.parametrize(
    "change",
    [
        lambda search: search["years"].update(validation=[2021]),
        lambda search: search["years"].update(train=[2019, 2020]),
        lambda search: search.pop("years"),
    ],
)
def test_a_search_record_of_another_split_is_refused_before_any_read(
    inputs: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[dict[str, Any]], None],
) -> None:
    copies = _copy_inputs(inputs, tmp_path)
    _edit_json(copies["tuning"], change)
    _refuse_reads(monkeypatch)
    with pytest.raises(StageError, match="not of the inner split"):
        _run({**inputs, **copies}, tmp_path)


def test_two_runs_with_any_number_of_workers_write_the_same_bytes(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    _, first = stage
    _, second = _run(inputs, tmp_path, workers=2)
    assert second.read_bytes() == first.read_bytes()


def test_the_command_runs_the_stage_on_the_given_table(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(features_path: Path, **kwargs: Any) -> dict[str, Any]:
        seen["features"], seen["workers"] = features_path, kwargs["workers"]
        seen["stability"] = kwargs["stability"]
        return {}

    monkeypatch.setattr(stability, "run", fake)
    assert stability.main(["--features", "table.parquet", "--workers", "2"]) == 0
    assert seen == {"features": Path("table.parquet"), "workers": 2, "stability": STABILITY}


def _report(metrics_path: Path, directory: Path) -> tuple[Path, Path]:
    return stability_report.run(
        config=figures.load_config(),
        metrics_path=metrics_path,
        figure_path=directory / "lightgbm_stability.png",
        table_path=directory / "lightgbm_stability.md",
    )


def test_the_figure_and_the_table_come_from_the_metrics_file_alone(
    stage: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    payload, path = stage
    figure, table = _report(path, tmp_path / "first")
    assert table.read_text(encoding="utf-8") == stability_report.table_of(payload)
    again, _ = _report(path, tmp_path / "second")
    assert figure.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert again.read_bytes() == figure.read_bytes()
    text = table.read_text(encoding="utf-8")
    assert "| 100% (the primary model) | 1,600 |" in text
    assert "| 10% | 160 |" in text
    assert "| 2020 | 2019 | 400 | 400 |" in text
    assert "| 2022 (the search's validation year) | 2019 to 2021 | 1,200 | 400 |" in text
    assert "| 2023 | 2019 to 2022 | 1,600 | 400 |" in text
    assert "per-year stability, 2020 to 2023" in text.lower()
    assert "2019 has no point" in text


def _ksi_rate(entry: dict[str, Any]) -> float:
    return float(entry["ksi"] / entry["collisions"])


def test_the_table_s_numbers_are_the_metrics_file_s(stage: tuple[dict[str, Any], Path]) -> None:
    payload, _ = stage
    text = stability_report.table_of(payload)
    stability_years = payload["per_year"]
    for year, entry in stability_years.items():
        row = next(line for line in text.splitlines() if line.startswith(f"| {year}"))
        cells = row.split(" | ")
        assert cells[4] == f"{_ksi_rate(entry):.1%}"
        pr_auc = entry["metrics"]["pr_auc"]
        assert cells[5] == stability_report._interval(pr_auc)
    difference = payload["learning_curve"]["points"]["25"]["minus_primary"]
    expected = " | ".join(
        stability_report._interval(difference[name], stability_report.DIFFERENCE_DECIMALS)
        for name in METRICS
    )
    assert f"| 25% | {expected} |" in text
    first, last = stability_years["2020"], stability_years["2023"]
    assert f"went from {_ksi_rate(first):.1%} in 2020 to {_ksi_rate(last):.1%} in 2023" in text
    inner = stability_years["2022"]
    assert "2022's point is optimistic and not comparable with the other years" in text
    assert stability_report._number(inner["search_pr_auc"]) in text
    assert "trained on 2019 to 2021, and the best was chosen on 2022" in text
    assert "This point's model has that trial's settings, training rows and rounds" in text


def test_without_an_inner_split_window_the_table_says_nothing_of_one(
    stage: tuple[dict[str, Any], Path],
) -> None:
    payload, _ = stage
    edited = json.loads(json.dumps(payload))
    edited["per_year"]["2022"]["inner_tuning_split"] = False
    text = stability_report.table_of(edited)
    assert "search's validation year" not in text
    assert "optimistic and not comparable" not in text
    assert "* The configuration was chosen with these years. The weighting" in text
    assert "so the 2023 results carry that choice too" in text
    _, right = stability_report.figure_of(edited).axes
    assert [line.get_label() for line in right.lines] == [
        "PR-AUC",
        "KSI rate (about a random ranking's PR-AUC)",
    ]


def test_a_weighted_primary_s_settings_are_named_with_its_weighting(
    stage: tuple[dict[str, Any], Path],
) -> None:
    payload, _ = stage
    edited = json.loads(json.dumps(payload))
    edited["configuration"]["weighting"] = "balanced"
    text = stability_report.table_of(edited)
    assert "has that trial's settings with the primary's weighting (balanced), training" in text


def test_the_figure_draws_the_metrics_file_s_values(stage: tuple[dict[str, Any], Path]) -> None:
    payload, _ = stage
    figure = stability_report.figure_of(payload)
    left, right = figure.axes
    points = [p for p in payload["learning_curve"]["points"].values() if "minus_primary" in p]
    differences = [point["minus_primary"]["pr_auc"] for point in points]
    assert list(left.lines[-1].get_ydata()) == [d["estimate"] for d in differences] + [0.0]
    segments = left.collections[0].get_segments()
    assert [(s[0][1], s[1][1]) for s in segments] == [(d["lower"], d["upper"]) for d in differences]
    years = payload["per_year"]
    estimate, inner, rates = right.lines
    assert list(estimate.get_ydata()) == [
        e["metrics"]["pr_auc"]["estimate"] for e in years.values()
    ]
    assert list(inner.get_xdata()) == [2022]
    assert list(inner.get_ydata()) == [years["2022"]["metrics"]["pr_auc"]["estimate"]]
    assert list(rates.get_ydata()) == [_ksi_rate(entry) for entry in years.values()]
    segments = right.collections[0].get_segments()
    pr_auc = [entry["metrics"]["pr_auc"] for entry in years.values()]
    assert [(s[0][1], s[1][1]) for s in segments] == [(m["lower"], m["upper"]) for m in pr_auc]


def test_the_stage_is_wired_to_its_configuration_and_the_inner_split() -> None:
    root = Path(__file__).resolve().parents[2]
    stages = yaml.safe_load((root / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    stage = stages["stability_lightgbm"]
    assert "ml/configs/stability.yaml" in stage["deps"]
    assert "ml/src/goldenhour/evaluation/ablation.py" in stage["deps"]
    assert {"splits.inner_train_years", "splits.inner_validation_years"} <= set(stage["params"])
    assert stability.DEFAULT_CONFIG_PATH.relative_to(root).as_posix() == (
        "ml/configs/stability.yaml"
    )


def test_the_figure_draws_an_estimate_outside_its_percentile_interval(
    stage: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    """A percentile interval need not contain its estimate; the figure must still be drawn."""
    payload, _ = stage
    edited = json.loads(json.dumps(payload))
    difference = edited["learning_curve"]["points"]["50"]["minus_primary"]["pr_auc"]
    difference.update(estimate=-0.002, lower=-0.001, upper=0.003)
    year = edited["per_year"]["2021"]["metrics"]["pr_auc"]
    year.update(estimate=0.5, lower=0.51, upper=0.6)
    path = tmp_path / "lightgbm_stability.json"
    path.write_text(json.dumps(edited), encoding="utf-8")
    figure, _ = _report(path, tmp_path)
    assert figure.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_the_report_command_draws_from_the_default_file(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(**kwargs: Any) -> tuple[Path, Path]:
        seen.update(kwargs)
        return Path("figure.png"), Path("table.md")

    monkeypatch.setattr(stability_report, "run", fake)
    assert stability_report.main([]) == 0
    assert seen == {"config": figures.load_config()}


def test_years_are_named_for_people() -> None:
    assert stability_report._years([2019]) == "2019"
    assert stability_report._years([2019, 2020, 2021]) == "2019 to 2021"
    assert stability_report._years([2019, 2021]) == "2019 and 2021"
    assert np.isclose(float(stability_report._number(-0.00001)), 0.0)


def test_the_stage_is_set_up_for_the_committed_primary_model_and_search() -> None:
    """ADR-0023, E3: the committed records are of the frozen primary and the inner split."""
    params = load_params()
    primary = load_primary(
        params,
        load_boosting_config(),
        record_path=refit.DEFAULT_RECORD_PATH,
        tuning_path=refit.DEFAULT_TUNING_PATH,
    )
    assert primary.describe() == COMMITTED_PRIMARY
    committed = json.loads(PRIMARY_METRICS.read_text(encoding="utf-8"))
    (year,) = params.splits.validation_years
    check_committed(committed, primary, suite.Settings.from_params(params), year)
    search = json.loads(refit.DEFAULT_TUNING_PATH.read_text(encoding="utf-8"))
    stability.check_search(search, params)


def test_the_committed_stability_is_of_the_committed_primary_model() -> None:
    """The committed run refitted the committed primary model (E3): its 100% and 2023 points
    carry the committed intervals; the committed table is generated from the committed file."""
    payload = json.loads(stability.DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    saved = json.loads(PRIMARY_METRICS.read_text(encoding="utf-8"))
    params = load_params()
    (year,) = params.splits.validation_years
    assert payload["configuration"] == COMMITTED_PRIMARY
    assert (payload["year"], payload["bootstrap"]) == (saved["year"], saved["bootstrap"])
    primary = {name: saved["primary"]["metrics"][name] for name in METRICS}
    assert payload["learning_curve"]["points"]["100"]["metrics"] == primary
    assert payload["per_year"][str(year)]["metrics"] == primary
    fractions = list(stability.load_config().learning_curve_fractions)
    assert payload["learning_curve"]["fractions"] == fractions
    names = [stability.percent(fraction) for fraction in fractions]
    assert list(payload["learning_curve"]["points"]) == names
    windows = stability.windows_of(params)
    assert list(payload["per_year"]) == [*(str(window.year) for window in windows), str(year)]
    flags = [payload["per_year"][str(window.year)]["inner_tuning_split"] for window in windows]
    assert flags == [window.inner_split for window in windows]
    table = stability_report.DEFAULT_TABLE_PATH.read_text(encoding="utf-8")
    assert table == stability_report.table_of(payload)


def test_the_committed_inner_split_point_is_the_search_s_best_trial() -> None:
    """The window that is the search's inner split refits the search's best trial on its rows,
    at its rounds: its PR-AUC is the search's own, which is why the table calls it optimistic."""
    payload = json.loads(stability.DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    search = json.loads(refit.DEFAULT_TUNING_PATH.read_text(encoding="utf-8"))
    (inner,) = load_params().splits.inner_validation_years
    entry = payload["per_year"][str(inner)]
    assert entry["inner_tuning_split"] is True
    assert entry["search_pr_auc"] == search["best"]["pr_auc"]
    assert entry["metrics"]["pr_auc"]["estimate"] == entry["search_pr_auc"]
