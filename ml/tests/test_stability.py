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
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from goldenhour.evaluation import figures, stability, stability_report, suite
from goldenhour.evaluation.bootstrap import bootstrap, paired_bootstrap
from goldenhour.evaluation.lightgbm_validation import StageError
from goldenhour.evaluation.stability import StabilityConfig, Window
from goldenhour.evaluation.validation import LABEL, outcomes, read_years
from goldenhour.evaluation.variants import fit_variant, load_primary, variant_risk
from variant_fixtures import (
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
        ((0.101, 0.102, 1.0), "same percentage"),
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
        Window(2022, (2019, 2020, 2021)),
    ]
    reordered = SPLITS.model_copy(update={"train_years": (2021, 2019, 2022, 2020)})
    params = PARAMS.model_copy(update={"splits": reordered})
    assert stability.windows_of(params) == stability.windows_of(PARAMS)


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


@pytest.mark.parametrize("window", [Window(2020, (2019,)), Window(2022, (2019, 2020, 2021))])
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
    assert "| 2022 | 2019 to 2021 | 1,200 | 400 |" in text
    assert "| 2023 | 2019 to 2022 | 1,600 | 400 |" in text
    assert "per-year stability, 2020 to 2023" in text.lower()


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
