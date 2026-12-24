"""Tests for S2's stage, its table and its isolation (issue #61, ADR-0025, protocol §3).

The stage runs on synthetic data only.
"""

from __future__ import annotations

import ast
import json
import shutil
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.model_selection import StratifiedKFold

from goldenhour.evaluation import (
    ablation,
    adjusted_labels,
    adjusted_labels_report,
    metrics,
    soft_labels,
    suite,
    variants,
)
from goldenhour.evaluation.adjusted_labels import CAVEAT, S2
from goldenhour.evaluation.bootstrap import bootstrap, paired_bootstrap
from goldenhour.evaluation.lightgbm_validation import DEFAULT_CURVES_PATH as PRIMARY_CURVES
from goldenhour.evaluation.lightgbm_validation import DEFAULT_METRICS_PATH as PRIMARY_METRICS
from goldenhour.evaluation.lightgbm_validation import StageError
from goldenhour.evaluation.validation import outcomes, read_years
from goldenhour.evaluation.variants import fit_variant, load_primary, variant_risk
from goldenhour.features.allowlist import load_allowlist
from goldenhour.features.table import select
from goldenhour.models import gate, refit
from goldenhour.models.boosting import load_config as load_boosting_config
from goldenhour.params import load_params
from variant_fixtures import CONFIG, INPUTS, PARAMS, READ, SMALL, SPLITS, prepare

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = suite.Settings.from_params(PARAMS)
METRICS = ["pr_auc", "roc_auc", "recall_at_10", "recall_at_20", "recall_at_30"]
COMMITTED_PRIMARY = {"trial": 59, "rounds": 646, "weighting": "unweighted", "seed": 0}
"""The primary model's frozen configuration (ADR-0023, E3)."""
OUTPUT = "lightgbm_adjusted_labels.json"
STAGE, REPORT = "adjusted_labels_lightgbm", "report_adjusted_labels"
Stage = tuple[dict[str, Any], Path]


def with_adjusted_label(table: pd.DataFrame) -> pd.DataFrame:
    """Give each synthetic collision an adjusted label: the recorded one under injury-based
    reporting, and a probability otherwise."""
    draws = np.random.default_rng(5).random(len(table))
    ksi = table["ksi"].to_numpy(dtype=bool)
    probability = np.where(ksi, 0.6 + 0.4 * draws, 0.4 * draws)
    return table.assign(ksi_adjusted=np.where(table["reporting_regime"], ksi, probability))


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return prepare(tmp_path_factory.mktemp("adjusted-inputs"), extend=with_adjusted_label)


def _run(
    inputs: dict[str, Path], directory: Path, *, workers: int = 1, params: Any = PARAMS
) -> Stage:
    path = directory / OUTPUT
    payload = adjusted_labels.run(
        inputs["features"],
        params=params,
        allowlist=SMALL,
        config=CONFIG,
        record_path=inputs["record"],
        tuning_path=inputs["tuning"],
        primary_metrics_path=inputs["primary_metrics"],
        baselines_predictions_path=inputs["baseline_predictions"],
        metrics_path=path,
        workers=workers,
    )
    return payload, path


@pytest.fixture(scope="module")
def stage(inputs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> Stage:
    return _run(inputs, tmp_path_factory.mktemp("adjusted"))


@pytest.fixture(scope="module")
def expected(inputs: dict[str, Path]) -> dict[str, Any]:
    """Both models refitted without the stage."""
    frame = read_years(inputs["features"], READ)
    later = frame["collision_year"].isin(SPLITS.validation_years)
    train = frame[~later].reset_index(drop=True)
    validation = frame[later].reset_index(drop=True)
    primary = load_primary(
        PARAMS, CONFIG, record_path=inputs["record"], tuning_path=inputs["tuning"]
    )
    model = gate.fit(
        soft_labels.SoftBoosting(primary.settings(), primary.rounds),
        select(train, SMALL),
        train["ksi_adjusted"],
        SMALL,
    )
    y, p = outcomes(validation), validation["ksi_adjusted"].to_numpy(dtype=np.float64)
    first = variant_risk(fit_variant(train, SMALL, primary), validation, SMALL)
    folds = np.empty(y.size, dtype=np.int64)
    cv = PARAMS.evaluation.calibration.cv_folds
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=PARAMS.seeds[0])
    for fold, (_, held_out) in enumerate(splitter.split(np.zeros((y.size, 1)), y)):
        folds[held_out] = fold
    risk = variant_risk(model, validation, SMALL)
    return {
        "train": train,
        "validation": validation,
        "labels": {"recorded": y, "adjusted": p},
        "primary": first,
        "s2": risk,
        "choice": soft_labels.choose_soft_calibrator(p, risk, folds, epsilon=SETTINGS.epsilon),
    }


def _copy_inputs(inputs: dict[str, Path], directory: Path) -> dict[str, Path]:
    copies = {key: directory / inputs[key].name for key in INPUTS}
    for key in copies:
        shutil.copyfile(inputs[key], copies[key])
    return copies


def _edit_json(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    content = json.loads(path.read_text(encoding="utf-8"))
    change(content)
    path.write_text(json.dumps(content), encoding="utf-8")


def _refuse_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a table was read")

    monkeypatch.setattr(pd, "read_parquet", refuse)


# The sealed years


def test_the_stage_reads_only_the_training_and_validation_years(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, dict[str, Any]]] = []
    original = pd.read_parquet

    def spy(source: Path, **kwargs: Any) -> pd.DataFrame:
        calls.append((Path(source), kwargs))
        return original(source, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    _run(inputs, tmp_path)
    features, baselines = calls
    assert features == (inputs["features"], {"filters": [("collision_year", "in", READ)]})
    assert baselines[0] == inputs["baseline_predictions"], "the saved scores of the same year"
    assert not {*SPLITS.test_years, *SPLITS.drift_years} & set(READ)


@pytest.mark.parametrize("sealed", [2024, 2025])
def test_a_sealed_year_s_row_stops_the_stage_before_any_fit(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sealed: int
) -> None:
    """Even if the reader let one through: the synthetic table has both years."""
    assert sealed in {*SPLITS.test_years, *SPLITS.drift_years}

    def leaky(path: Path, years: list[int]) -> pd.DataFrame:
        frame = read_years(path, [*years, sealed])
        last = frame.index[frame["collision_year"] == sealed][1:]
        return frame.drop(index=last).reset_index(drop=True)

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a model was fitted")

    monkeypatch.setattr(adjusted_labels, "read_years", leaky)
    monkeypatch.setattr(adjusted_labels, "fit_variant", refuse)
    monkeypatch.setattr(adjusted_labels, "fit", refuse)
    with pytest.raises(StageError, match=rf"got rows of \[{sealed}\]"):
        _run(inputs, tmp_path)
    assert not (tmp_path / OUTPUT).exists()


@pytest.mark.parametrize("other", [2023, 2024, 2025])
def test_s2_is_never_fitted_on_a_row_outside_the_training_years(
    inputs: dict[str, Path], expected: dict[str, Any], other: int
) -> None:
    primary = load_primary(
        PARAMS, CONFIG, record_path=inputs["record"], tuning_path=inputs["tuning"]
    )
    train = expected["train"].copy()
    train.loc[0, "collision_year"] = other
    with pytest.raises(StageError, match=rf"got rows of \[{other}\]"):
        adjusted_labels.fit_adjusted(train, SMALL, primary, SPLITS.train_years)


@pytest.mark.parametrize("other", [2022, 2024, 2025])
def test_s2_never_scores_a_row_outside_the_validation_year(
    expected: dict[str, Any], other: int
) -> None:
    validation = expected["validation"].copy()
    model: Any = object()  # refused before the model is asked
    validation.loc[0, "collision_year"] = other
    with pytest.raises(StageError, match=rf"got rows of \[{other}\]"):
        adjusted_labels.score_validation(model, validation, SMALL, SPLITS.validation_years[0])


def test_the_stage_writes_its_metrics_and_nothing_else(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    """No model and no predictions are kept (protocol §3, ADR-0025)."""
    before = {path: path.stat().st_mtime_ns for path in inputs["features"].parent.iterdir()}
    _run(inputs, tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == [OUTPUT]
    assert {p: p.stat().st_mtime_ns for p in inputs["features"].parent.iterdir()} == before


def test_the_caveat_is_in_the_output_and_opens_the_table(stage: Stage) -> None:
    payload, _ = stage
    assert payload["caveat"] == CAVEAT
    assert CAVEAT in payload["description"]
    for part in (
        "updated with 2024 and 2025 data",
        "the sealed test year, 2024",
        "the drift year, 2025",
        "never scored on 2024 or 2025",
    ):
        assert part in CAVEAT
    text = adjusted_labels_report.table_of(payload)
    assert text.count(CAVEAT) == 1
    assert text.index(CAVEAT) < text.index("\n|"), "the caveat comes before the first table"
    assert "both how severe a collision was and how its police force records" in text


# The results


def test_the_primary_against_the_recorded_label_is_the_published_one(
    inputs: dict[str, Path], stage: Stage
) -> None:
    payload, _ = stage
    committed = json.loads(inputs["primary_metrics"].read_text(encoding="utf-8"))
    curves = json.loads(inputs["primary_curves"].read_text(encoding="utf-8"))
    (first,) = [entry for entry in committed["by_seed"] if entry["seed"] == PARAMS.seeds[0]]
    assert payload["labels"]["recorded"]["primary"] == {
        "metrics": {name: committed["primary"]["metrics"][name] for name in METRICS},
        "point_estimates": first["metrics"],
        "before_calibration": first["before_calibration"],
        "calibration_curve": curves["calibration_curve"]["lightgbm"],
        "net_benefit": curves["decision_curve"]["lightgbm"],
    }
    assert payload["decision_thresholds"] == curves["decision_curve"]["thresholds"]
    assert payload["bootstrap"] == committed["bootstrap"]
    assert payload["calibration"]["primary"] == {"fitted_to": "recorded", **first["calibration"]}


@pytest.mark.parametrize("label", ["recorded", "adjusted"])
def test_the_intervals_are_the_paired_bootstrap_s_on_the_primary_s_resamples(
    stage: Stage, expected: dict[str, Any], label: str
) -> None:
    payload, _ = stage
    ranking = (suite if label == "recorded" else soft_labels).ranking_metrics(SETTINGS.budgets)
    y, scores = expected["labels"][label], {"primary": expected["primary"], S2: expected["s2"]}
    common = {
        "resamples": SETTINGS.resamples,
        "confidence": SETTINGS.confidence,
        "seed": SETTINGS.seed,
    }
    entry = payload["labels"][label]
    assert list(entry) == ["primary", S2]
    assert list(entry[S2]["minus_primary"]) == METRICS
    for metric in METRICS:
        for model, risk in scores.items():
            own = bootstrap(ranking[metric], y, risk.values, **common)
            assert entry[model]["metrics"][metric] == asdict(own)
        difference = paired_bootstrap(
            ranking[metric], y, scores[S2].values, scores["primary"].values, **common
        )
        assert entry[S2]["minus_primary"][metric] == asdict(difference)
    assert "minus_primary" not in entry["primary"]


@pytest.mark.parametrize("label", ["recorded", "adjusted"])
def test_s2_s_other_metrics_use_its_own_calibration_on_both_labels(
    stage: Stage, expected: dict[str, Any], label: str
) -> None:
    payload, _ = stage
    code: Any = metrics if label == "recorded" else soft_labels
    y, score = expected["labels"][label], expected["s2"].values
    choice, entry = expected["choice"], payload["labels"][label][S2]
    assert payload["calibration"][S2] == {
        "fitted_to": "adjusted",
        "method": choice.method,
        "platt_log_loss": choice.platt_log_loss,
        "isotonic_log_loss": choice.isotonic_log_loss,
    }
    estimates = entry["point_estimates"]
    assert estimates["brier"] == code.brier(y, choice.cross_fitted)
    assert estimates["log_loss"] == code.log_loss(y, choice.cross_fitted, SETTINGS.epsilon)
    assert estimates["ece"] == code.ece(y, choice.cross_fitted, SETTINGS.calibration_bins)
    for name in ("calibration_intercept", "calibration_slope"):
        assert estimates[name] == getattr(code, name)(y, choice.cross_fitted, SETTINGS.epsilon)
        assert entry["before_calibration"][name] == getattr(code, name)(y, score, SETTINGS.epsilon)
    assert entry["before_calibration"]["brier"] == code.brier(y, score)
    for name in METRICS:
        assert estimates[name] == entry["metrics"][name]["estimate"]
    order = np.argsort(-score, kind="stable")
    flagged, rest = np.split(order, [round(0.2 * y.size)])
    assert score[flagged].min() > score[rest].max(), "no tie at this cut-off"
    assert estimates["precision_at_20"] == pytest.approx(y[flagged].mean())
    curve = code.calibration_curve(y, choice.cross_fitted, SETTINGS.calibration_bins)
    assert entry["calibration_curve"] == {
        "count": curve.count.tolist(),
        "predicted": curve.predicted.tolist(),
        "observed": curve.observed.tolist(),
    }
    grid = payload["decision_thresholds"]
    assert entry["net_benefit"] == code.decision_curve(y, choice.cross_fitted, grid).tolist()


def test_the_reference_strategies_are_given_against_both_labels(
    inputs: dict[str, Path], stage: Stage, expected: dict[str, Any]
) -> None:
    """Protocol §6: the curve covers the model, the heuristic, treat-all and treat-none."""
    payload, _ = stage
    reference = payload["reference_net_benefit"]
    curves = json.loads(inputs["primary_curves"].read_text(encoding="utf-8"))["decision_curve"]
    assert reference["recorded"] == {k: curves[k] for k in ("heuristic", "treat_all")}
    assert set(curves["treat_none"]) == {0.0}
    saved = pd.read_parquet(inputs["baseline_predictions"]).set_index("collision_index")
    rule = saved.loc[expected["validation"]["collision_index"], "heuristic_score"].to_numpy() >= 1
    assert 0 < rule.sum() < rule.size
    p = expected["labels"]["adjusted"]
    for index, t in enumerate(payload["decision_thresholds"]):
        for name, treated in (("heuristic", rule), ("treat_all", np.ones(p.size, dtype=bool))):
            hits, false_alarms = p[treated].sum(), (1 - p[treated]).sum()
            benefit = (hits - false_alarms * t / (1 - t)) / p.size
            assert reference["adjusted"][name][index] == pytest.approx(benefit, abs=1e-12)


def test_saved_baselines_of_other_collisions_stop_the_stage(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    saved = pd.read_parquet(inputs["baseline_predictions"])
    path = tmp_path / "baselines.parquet"
    saved.iloc[1:].to_parquet(path, index=False)
    with pytest.raises(StageError, match="no saved baseline prediction"):
        _run({**inputs, "baseline_predictions": path}, tmp_path)
    assert not (tmp_path / OUTPUT).exists()


def test_the_log_gives_the_caveat_before_any_result(
    inputs: dict[str, Path], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO"):
        _run(inputs, tmp_path)
    messages = [record.getMessage() for record in caplog.records]
    results = [index for index, text in enumerate(messages) if text.startswith("S2 against")]
    assert len(results) == 2
    assert messages.index(CAVEAT) < results[0]


def test_the_header_counts_both_labels(stage: Stage, expected: dict[str, Any]) -> None:
    payload, _ = stage
    train, validation = expected["train"], expected["validation"]
    assert [payload["year"]] == list(SPLITS.validation_years)
    assert payload["train_years"] == list(SPLITS.train_years)
    assert (payload["train_collisions"], payload["collisions"]) == (len(train), len(validation))
    between = {
        name: int(((part["ksi_adjusted"] > 0) & (part["ksi_adjusted"] < 1)).sum())
        for name, part in (("train", train), ("validation", validation))
    }
    assert payload["fractional_labels"] == between
    assert payload["train_rows"] == len(train) + between["train"]
    for name, part in (("train", train), ("validation", validation)):
        assert payload["ksi"]["recorded"][name] == part["ksi"].sum()
        assert payload["ksi"]["adjusted"][name] == pytest.approx(part["ksi_adjusted"].sum())
    assert payload["features"] == len(SMALL.permitted())


def test_with_the_recorded_label_as_the_adjusted_one_s2_is_the_primary_model(
    tmp_path: Path,
) -> None:
    """The whole stage reduces to the primary model when no label is adjusted."""
    same = prepare(tmp_path, extend=lambda t: t.assign(ksi_adjusted=t["ksi"].astype(np.float64)))
    out = tmp_path / "out"
    out.mkdir()
    payload, _ = _run(same, out)
    assert payload["train_rows"] == payload["train_collisions"]
    for label in ("recorded", "adjusted"):
        entry = payload["labels"][label]
        for value in entry[S2]["minus_primary"].values():
            assert value == {"estimate": 0.0, "lower": 0.0, "upper": 0.0}
        for part in ("point_estimates", "before_calibration"):
            assert entry[S2][part] == pytest.approx(entry["primary"][part], rel=1e-9, abs=1e-9)
        assert entry["primary"]["point_estimates"] == pytest.approx(
            payload["labels"]["recorded"]["primary"]["point_estimates"], rel=1e-9, abs=1e-9
        )


def test_two_runs_with_any_number_of_workers_write_the_same_bytes(
    inputs: dict[str, Path], stage: Stage, tmp_path: Path
) -> None:
    _, path = _run(inputs, tmp_path, workers=2)
    assert path.read_bytes() == stage[1].read_bytes()


# Refusals


def test_a_weighted_primary_model_is_refused(
    inputs: dict[str, Path], expected: dict[str, Any]
) -> None:
    primary = load_primary(
        PARAMS, CONFIG, record_path=inputs["record"], tuning_path=inputs["tuning"]
    )
    weighted = replace(primary, chosen=replace(primary.chosen, weight=2.5))
    with pytest.raises(StageError, match="unweighted primary"):
        adjusted_labels.fit_adjusted(expected["train"], SMALL, weighted, SPLITS.train_years)


@pytest.mark.parametrize("missing", ["calibration", "thresholds", "seed"])
def test_the_stage_runs_only_after_the_primary_model_is_frozen(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    copies = _copy_inputs(inputs, tmp_path)

    def change(committed: dict[str, Any]) -> None:
        for entry in committed["by_seed"]:
            if missing == "seed":
                entry["seed"] += 100
            else:
                del entry[missing]

    _edit_json(copies["primary_metrics"], change)
    _refuse_reads(monkeypatch)
    with pytest.raises(StageError, match="not frozen"):
        _run({**inputs, **copies}, tmp_path)


def test_primary_metrics_of_another_model_are_refused_before_any_read(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copies = _copy_inputs(inputs, tmp_path)
    _edit_json(copies["primary_metrics"], lambda c: c["refit"].update(rounds=1))
    _refuse_reads(monkeypatch)
    with pytest.raises(StageError, match="not of the refit's model"):
        _run({**inputs, **copies}, tmp_path)


@pytest.mark.parametrize("part", ["metrics", "before_calibration"])
def test_a_refitted_primary_that_is_not_the_published_one_stops_the_stage(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, part: str
) -> None:
    copies = _copy_inputs(inputs, tmp_path)

    def change(committed: dict[str, Any]) -> None:
        for entry in committed["by_seed"]:
            entry[part]["brier"] += 1e-12

    _edit_json(copies["primary_metrics"], change)

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("S2 was fitted")

    monkeypatch.setattr(adjusted_labels, "fit_adjusted", refuse)
    with pytest.raises(StageError, match=r"are not lightgbm_validation\.json's"):
        _run({**inputs, **copies}, tmp_path)
    assert not (tmp_path / OUTPUT).exists()


def test_primary_intervals_that_differ_from_the_published_ones_stop_the_stage(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    copies = _copy_inputs(inputs, tmp_path)

    def change(committed: dict[str, Any]) -> None:
        committed["primary"]["metrics"]["recall_at_20"]["lower"] += 1e-12

    _edit_json(copies["primary_metrics"], change)
    with pytest.raises(StageError, match="recall_at_20 interval"):
        _run({**inputs, **copies}, tmp_path)
    assert not (tmp_path / OUTPUT).exists()


def test_a_missing_adjusted_label_stops_the_stage(tmp_path: Path) -> None:
    def missing(table: pd.DataFrame) -> pd.DataFrame:
        out = with_adjusted_label(table)
        out.loc[out["collision_year"] == SPLITS.validation_years[0], "ksi_adjusted"] = np.nan
        return out

    broken = prepare(tmp_path, extend=missing)
    with pytest.raises(metrics.MetricError, match="soft label"):
        _run(broken, tmp_path)


def test_more_than_one_validation_year_is_refused(inputs: dict[str, Path], tmp_path: Path) -> None:
    splits = SPLITS.model_copy(update={"validation_years": (2022, 2023)})
    with pytest.raises(ValueError, match="exactly one validation year"):
        _run(inputs, tmp_path, params=PARAMS.model_copy(update={"splits": splits}))


def test_the_command_runs_the_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(features: Path, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs, features=features)
        return {}

    monkeypatch.setattr(adjusted_labels, "run", fake)
    assert adjusted_labels.main(["--features", "f.parquet", "--workers", "3"]) == 0
    assert (seen["features"], seen["workers"]) == (Path("f.parquet"), 3)
    assert "ksi_adjusted" not in seen["allowlist"].permitted()


# The table


def _cell(value: dict[str, float], decimals: int) -> str:
    parts = [f"{round(value[key], decimals) + 0.0:.{decimals}f}" for key in value]
    return f"{parts[0]} ({parts[1]} to {parts[2]})"


def test_the_table_comes_from_the_metrics_file_alone(stage: Stage, tmp_path: Path) -> None:
    payload, path = stage
    table = adjusted_labels_report.run(metrics_path=path, table_path=tmp_path / "t.md")
    text = table.read_text(encoding="utf-8")
    assert text == adjusted_labels_report.table_of(payload)
    assert not any(line.endswith(" ") for line in text.splitlines())
    recorded, adjusted = text.split("### Against the adjusted label")
    for label, part in (("recorded", recorded), ("adjusted", adjusted)):
        entry = payload["labels"][label]
        for name, values, decimals in (
            ("The primary model", entry["primary"]["metrics"], 3),
            ("S2", entry[S2]["metrics"], 3),
            ("S2 minus the primary", entry[S2]["minus_primary"], 4),
        ):
            row = f"| {name} | " + " | ".join(_cell(values[m], decimals) for m in METRICS) + " |"
            assert row in part, (label, name)
    assert "| Model | PR-AUC | ROC-AUC | Recall at 10% | Recall at 20% | Recall at 30% |" in text


def test_the_table_gives_every_other_metric_against_both_labels(stage: Stage) -> None:
    payload, _ = stage
    lines = adjusted_labels_report.table_of(payload).splitlines()
    entries = [
        payload["labels"][label][m] for label in ("recorded", "adjusted") for m in ("primary", S2)
    ]
    head = (
        "The primary model, recorded label | S2, recorded label | "
        "The primary model, adjusted label | S2, adjusted label |"
    )
    assert [line.split(" | ")[0] for line in lines if line.endswith(head)] == [
        "| Metric",
        "| Bin",
    ]
    calibrated = {
        "Brier score": "brier",
        "Log loss": "log_loss",
        "Calibration intercept": "calibration_intercept",
        "Calibration slope": "calibration_slope",
        "ECE": "ece",
    }
    rows = [(f"Precision at {b}%", "point_estimates", f"precision_at_{b}") for b in (10, 20, 30)]
    rows += [(name, "point_estimates", key) for name, key in calibrated.items()]
    rows += [(f"{n}, before calibration", "before_calibration", k) for n, k in calibrated.items()]
    for name, part, key in rows:
        cells = " | ".join(f"{round(entry[part][key], 4) + 0.0:.4f}" for entry in entries)
        assert f"| {name} | {cells} |" in lines
    shown = {key for _, _, key in rows} | set(METRICS)
    assert shown == set(entries[0]["point_estimates"]), "a metric of §6 is missing"
    curves = [entry["calibration_curve"] for entry in entries]
    for index in range(SETTINGS.calibration_bins):
        cells = " | ".join(
            f"{c['predicted'][index]:.3f} / {c['observed'][index]:.3f}" for c in curves
        )
        assert f"| {index + 1} | {cells} |" in lines
    grid = payload["decision_thresholds"]
    head = '| Threshold | The primary model | S2 | Rule heuristic ("score >= 1") | Treat all |'
    first, second = (index for index, line in enumerate(lines) if line == head)
    for label, start in (("recorded", first), ("adjusted", second)):
        assert lines[start - 2] == f"Against the {label} label:"
        curves = [payload["labels"][label][model]["net_benefit"] for model in ("primary", S2)]
        curves += [payload["reference_net_benefit"][label][k] for k in ("heuristic", "treat_all")]
        for row, index in enumerate(range(0, len(grid), 5)):
            cells = " | ".join(f"{round(curve[index], 4) + 0.0:.4f}" for curve in curves)
            assert lines[start + 2 + row] == f"| {round(grid[index] * 100)}% | {cells} |"


def test_a_model_with_fewer_bins_leaves_the_others_empty(stage: Stage) -> None:
    edited = json.loads(json.dumps(stage[0]))
    for values in edited["labels"]["adjusted"][S2]["calibration_curve"].values():
        values.pop()
    (last,) = [
        line
        for line in adjusted_labels_report.table_of(edited).splitlines()
        if line.startswith(f"| {SETTINGS.calibration_bins} | ")
    ]
    assert last.split(" | ")[4] == "none |"


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_the_table_names_each_calibrator_and_its_label(stage: Stage, method: str) -> None:
    edited = json.loads(json.dumps(stage[0]))
    edited["calibration"][S2].update(method=method, platt_log_loss=0.51, isotonic_log_loss=0.52)
    names = {"platt": "Platt scaling", "isotonic": "isotonic regression"}
    losses = {"platt": "0.51000", "isotonic": "0.52000"}
    other = "isotonic" if method == "platt" else "platt"
    assert (
        f"* S2, fitted to the adjusted label: {names[method]}, whose pooled cross-fitted log loss "
        f"was {losses[method]}, against {losses[other]} for {names[other]}."
    ) in adjusted_labels_report.table_of(edited)


def test_the_table_counts_the_labels_and_states_the_limits(stage: Stage) -> None:
    payload, _ = stage
    text = adjusted_labels_report.table_of(payload)
    for name, part, size in (
        ("2019 to 2022", "train", payload["train_collisions"]),
        ("2023", "validation", payload["collisions"]),
    ):
        recorded, adjusted = (payload["ksi"][label][part] for label in ("recorded", "adjusted"))
        between = payload["fractional_labels"][part]
        assert (
            f"| {name} | {size:,} | {recorded:,.0f} ({recorded / size:.1%}) | {adjusted:,.0f} "
            f"({adjusted / size:.1%}) | {between:,} ({between / size:.1%}) |"
        ) in text
    for sentence in (
        "Compare the models within one label, not across them.",
        "favour each model on the label its calibrator was fitted to, by construction",
        "It is not the true severity",
        "LightGBM counts rows, not only weights: towards its minimum leaf size",
        "splits the categorical features",
        "Each model is favoured on the label it was trained on",
        "Nor is a gain against recorded KSI",
        "are slightly optimistic",
        "close to 0 and 1 by construction too",
        "without a significance claim (protocol §7)",
        "Its model is not kept, it changes no development decision",
    ):
        assert sentence in text


def test_the_report_command_writes_from_the_default_file(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(adjusted_labels_report, "run", lambda: calls.append(1))
    assert adjusted_labels_report.main([]) == 0
    assert calls == [1]


# Isolation (protocol §3: no influence on development, and apart from the test run)


def _stages() -> dict[str, dict[str, Any]]:
    stages: dict[str, dict[str, Any]] = yaml.safe_load(
        (ROOT / "dvc.yaml").read_text(encoding="utf-8")
    )["stages"]
    return stages


def _outputs(stage: dict[str, Any]) -> set[str]:
    listed = [*stage.get("outs", []), *stage.get("metrics", []), *stage.get("plots", [])]
    return {out if isinstance(out, str) else next(iter(out)) for out in listed}


def _imports(path: Path) -> set[str]:
    """Every module of the package that ``path`` imports, as a path from the repository's root."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found |= {node.module, *(f"{node.module}.{alias.name}" for alias in node.names)}
    files = {f"ml/src/{name.replace('.', '/')}.py" for name in found}
    return {file for file in files if (ROOT / file).is_file()}


def test_s2_s_output_reaches_its_table_and_no_other_stage() -> None:
    stages = _stages()
    assert _outputs(stages[STAGE]) == {f"reports/metrics/{OUTPUT}"}, "no model, no predictions"
    assert _outputs(stages[REPORT]) == {"reports/tables/lightgbm_adjusted_labels.md"}
    for written, readers in ((stages[STAGE], {REPORT}), (stages[REPORT], set())):
        paths = {
            parent.as_posix()
            for output in _outputs(written)
            for parent in (Path(output), *Path(output).parents)
        }
        found = {name for name, stage in stages.items() if paths & set(stage["deps"])}
        assert found == readers


def test_only_s2_uses_its_modules_and_names_its_output() -> None:
    package = "ml/src/goldenhour/evaluation"
    sources = {
        path.relative_to(ROOT).as_posix(): path
        for root in (ROOT / "ml" / "src", ROOT / "api")
        if root.is_dir()
        for path in root.rglob("*.py")
    }
    importers = {
        module: {
            name for name, path in sources.items() if f"{package}/{module}.py" in _imports(path)
        }
        for module in ("soft_labels", "adjusted_labels", "adjusted_labels_report")
    }
    assert importers == {
        "soft_labels": {f"{package}/adjusted_labels.py"},
        "adjusted_labels": {f"{package}/adjusted_labels_report.py"},
        "adjusted_labels_report": set(),
    }
    named = {
        name
        for name, path in sources.items()
        if "lightgbm_adjusted_labels" in path.read_text(encoding="utf-8")
    }
    assert named == {f"{package}/adjusted_labels.py", f"{package}/adjusted_labels_report.py"}


@pytest.mark.parametrize(
    ("stage", "modules"),
    [(STAGE, ["adjusted_labels", "soft_labels"]), (REPORT, ["adjusted_labels_report"])],
)
def test_each_stage_depends_on_every_module_it_imports(stage: str, modules: list[str]) -> None:
    deps = set(_stages()[stage]["deps"])
    for module in modules:
        path = f"ml/src/goldenhour/evaluation/{module}.py"
        assert _imports(ROOT / path) | {path} <= deps


def test_the_stages_are_wired_to_their_inputs() -> None:
    stage, report = _stages()[STAGE], _stages()[REPORT]
    assert stage["cmd"] == "python -m goldenhour.evaluation.adjusted_labels"
    assert report["cmd"] == "python -m goldenhour.evaluation.adjusted_labels_report"
    assert {
        "data/features/collisions.parquet",
        "reports/metrics/lightgbm.json",
        "reports/metrics/lightgbm_tuning.json",
        "reports/metrics/lightgbm_validation.json",
        "data/predictions/baselines_validation.parquet",
        "ml/configs/features_allowlist.yaml",
        "ml/configs/lightgbm.yaml",
        "ml/src/goldenhour/params.py",
        "uv.lock",
    } <= set(stage["deps"])
    assert stage["params"] == [
        "seeds",
        "splits.train_years",
        "splits.validation_years",
        "evaluation",
    ]
    assert {f"reports/metrics/{OUTPUT}", "uv.lock"} <= set(report["deps"])
    assert "models/lightgbm_frozen.pkl" in _outputs(_stages()["validate_lightgbm"])
    assert "reports/metrics/lightgbm_validation.json" in _outputs(_stages()["validate_lightgbm"])


def test_the_stage_is_set_up_for_the_committed_primary_model() -> None:
    params = load_params()
    primary = load_primary(
        params,
        load_boosting_config(),
        record_path=refit.DEFAULT_RECORD_PATH,
        tuning_path=refit.DEFAULT_TUNING_PATH,
    )
    assert primary.describe() == COMMITTED_PRIMARY
    assert primary.chosen.weight is None
    committed = json.loads(PRIMARY_METRICS.read_text(encoding="utf-8"))
    (year,) = params.splits.validation_years
    ablation.check_committed(committed, primary, suite.Settings.from_params(params), year)
    record = adjusted_labels.frozen_record(committed, primary.seed)
    assert record["metrics"]["pr_auc"] == committed["primary"]["metrics"]["pr_auc"]["estimate"]
    assert "ksi_adjusted" not in load_allowlist().permitted()
    assert list(variants.reported_metrics(params.evaluation.alert_budgets)) == METRICS


def test_the_committed_outputs_are_of_the_committed_primary_model_and_the_eda_s_labels() -> None:
    """The committed run refitted the committed primary model on its resamples; the labels are those
    the EDA counted; and the committed table is generated from the committed file."""
    payload = json.loads(adjusted_labels.DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    saved = json.loads(PRIMARY_METRICS.read_text(encoding="utf-8"))
    curves = json.loads(PRIMARY_CURVES.read_text(encoding="utf-8"))
    assert payload["configuration"] == COMMITTED_PRIMARY
    assert payload["caveat"] == CAVEAT
    assert (payload["year"], payload["bootstrap"]) == (saved["year"], saved["bootstrap"])
    assert payload["collisions"] == saved["collisions"]
    assert payload["ksi"]["recorded"]["validation"] == saved["ksi"]
    primary = payload["labels"]["recorded"]["primary"]
    assert primary["metrics"] == {name: saved["primary"]["metrics"][name] for name in METRICS}
    assert primary["calibration_curve"] == curves["calibration_curve"]["lightgbm"]
    assert primary["net_benefit"] == curves["decision_curve"]["lightgbm"]
    references = {name: curves["decision_curve"][name] for name in ("heuristic", "treat_all")}
    assert payload["reference_net_benefit"]["recorded"] == references
    eda = json.loads((ROOT / "reports" / "metrics" / "eda.json").read_text(encoding="utf-8"))
    years = {row["collision_year"]: row for row in eda["population_rates_per_year"]}
    parts = {"train": payload["train_years"], "validation": [payload["year"]]}
    for part, listed in parts.items():
        rows = [years[year] for year in listed]
        assert payload["ksi"]["adjusted"][part] == pytest.approx(
            sum(row["collisions"] * row["ksi_adjusted_rate"] for row in rows), rel=1e-9
        )
        assert payload["fractional_labels"][part] == pytest.approx(
            sum(row["collisions"] * row["dft_adjusted_share"] for row in rows), rel=1e-9
        )
    table = adjusted_labels_report.DEFAULT_TABLE_PATH.read_text(encoding="utf-8")
    assert table == adjusted_labels_report.table_of(payload)
