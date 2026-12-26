"""Tests for the key secondary analysis (issue #61, protocol §3, ADR-0025). Synthetic data only,
but for the tests of the committed outputs."""

from __future__ import annotations

import ast
import json
from copy import deepcopy
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from goldenhour.evaluation import key_secondary, key_secondary_report, metrics, suite
from goldenhour.evaluation.bootstrap import bootstrap, paired_bootstrap
from goldenhour.evaluation.key_secondary import (
    BASELINE,
    DIFFERENCE,
    INJURY_BASED,
    MODEL,
    WHOLE_YEAR,
)
from goldenhour.evaluation.lightgbm_validation import DEFAULT_METRICS_PATH as PRIMARY_METRICS
from goldenhour.evaluation.lightgbm_validation import StageError
from goldenhour.evaluation.subgroups import DEFAULT_METRICS_PATH as SUBGROUPS_METRICS
from goldenhour.evaluation.validation import DEFAULT_METRICS_PATH as BASELINES_METRICS
from goldenhour.params import DEFAULT_PARAMS_PATH, load_params

ROOT = DEFAULT_PARAMS_PATH.parent
STAGE = "key_secondary_lightgbm"
REPORT = "report_key_secondary"
OUTPUT = "reports/metrics/lightgbm_key_secondary.json"
TABLE = "reports/tables/lightgbm_key_secondary.md"

BASE = load_params()
PARAMS = BASE.model_copy(
    update={"evaluation": BASE.evaluation.model_copy(update={"bootstrap_resamples": 25})}
)
SETTINGS = suite.Settings.from_params(PARAMS)
BUDGET = PARAMS.evaluation.primary_alert_budget
RECALL = partial(suite.recall_at, budget=BUDGET)
SEED = PARAMS.seeds[0]
(YEAR,) = PARAMS.splits.validation_years
SEALED = (*PARAMS.splits.test_years, *PARAMS.splits.drift_years)
SIZE = 3000

type Stage = tuple[dict[str, Any], Path]


def _collisions(year: int, size: int) -> pd.DataFrame:
    """A year's synthetic collisions. Severity-based forces record less KSI, and the model's
    advantage over the heuristic is much larger among them."""
    rng = np.random.default_rng(year)
    regime = rng.random(size) < 0.7
    ksi = rng.random(size) < np.where(regime, 0.35, 0.15)
    signal = np.where(regime, 0.4, 2.5) * ksi
    return pd.DataFrame(
        {
            "collision_index": [f"{year}{n:06d}" for n in range(size)],
            "collision_year": year,
            "ksi": ksi,
            "reporting_regime": regime,
            # Two decimals, so that the scores have ties at the cut-off.
            "model": np.round(metrics.sigmoid(signal + rng.normal(-1.0, 1.0, size)), 2),
            "heuristic": np.clip(rng.poisson(0.5 + 0.3 * ksi), 0, 3).astype(np.float64),
        }
    )


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return _collisions(YEAR, SIZE)


def _expected(rows: pd.DataFrame) -> dict[str, Any]:
    """The comparison of ``rows`` alone, from the bootstrap's own functions."""
    y, model, heuristic = (
        rows[name].to_numpy(dtype=np.float64) for name in ("ksi", "model", "heuristic")
    )
    how = {"resamples": 25, "confidence": SETTINGS.confidence, "seed": SEED}
    return {
        "collisions": len(rows),
        "ksi": int(rows["ksi"].sum()),
        "ksi_rate": float(y.mean()),
        MODEL: asdict(bootstrap(RECALL, y, model, **how)),
        BASELINE: asdict(bootstrap(RECALL, y, heuristic, **how)),
        DIFFERENCE: asdict(paired_bootstrap(RECALL, y, model, heuristic, **how)),
    }


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory, frame: pd.DataFrame) -> dict[str, Path]:
    """The stage's inputs. The table also holds the training and the sealed years, shuffled."""
    directory = tmp_path_factory.mktemp("key_secondary")
    names = ("features", "predictions", "baselines", "primary_metrics", "baselines_metrics")
    paths = {name: directory / name for name in names}
    others = [_collisions(year, 40) for year in (*PARAMS.splits.train_years, *SEALED)]
    table = pd.concat([frame, *others], ignore_index=True).drop(columns=["model", "heuristic"])
    table.sample(frac=1.0, random_state=0).to_parquet(paths["features"], index=False)
    saved = frame[["collision_index", "collision_year", "ksi"]].assign(
        calibration_fold=np.arange(SIZE) % 5
    )
    saved.assign(
        **{
            f"seed_{SEED}_score": frame["model"],
            # Another order than the score's: the comparison ranks by neither of these.
            f"seed_{SEED}_calibrated": frame["model"].to_numpy()[::-1] / 2,
            "seed_1_score": frame["model"].to_numpy()[::-1],
        }
    ).to_parquet(paths["predictions"], index=False)
    saved.assign(
        heuristic_score=frame["heuristic"], logistic_regression_score=frame["model"]
    ).to_parquet(paths["baselines"], index=False)
    whole, metric = _expected(frame), f"recall_at_{suite.budget_name(BUDGET)}"
    primary = {
        "primary": {"metrics": {metric: whole[MODEL]}},
        "comparisons": {DIFFERENCE: {metric: whole[DIFFERENCE]}},
    }
    paths["primary_metrics"].write_text(json.dumps(primary), encoding="utf-8")
    baselines = {"models": {BASELINE: {"metrics": {metric: whole[BASELINE]}}}}
    paths["baselines_metrics"].write_text(json.dumps(baselines), encoding="utf-8")
    return paths


def _run(inputs: dict[str, Path], output: Path, **changes: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "params": PARAMS,
        "predictions_path": inputs["predictions"],
        "baselines_predictions_path": inputs["baselines"],
        "primary_metrics_path": inputs["primary_metrics"],
        "baselines_metrics_path": inputs["baselines_metrics"],
        "metrics_path": output,
    }
    features = changes.pop("features", inputs["features"])
    return key_secondary.run(features, **(arguments | changes))


@pytest.fixture(scope="module")
def stage(inputs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> Stage:
    output = tmp_path_factory.mktemp("output") / "nested" / "lightgbm_key_secondary.json"
    return _run(inputs, output), output


# The comparison


def test_the_budget_and_the_resamples_are_the_injury_based_collisions_own(
    stage: Stage, frame: pd.DataFrame
) -> None:
    payload, output = stage
    assert json.loads(output.read_text(encoding="utf-8")) == payload
    assert payload[INJURY_BASED] == _expected(frame[frame["reporting_regime"]])
    assert payload[WHOLE_YEAR] == _expected(frame)
    # The synthetic model gains most where recording differs: the restriction shows it.
    estimates = {key: payload[key][DIFFERENCE]["estimate"] for key in (INJURY_BASED, WHOLE_YEAR)}
    assert estimates[INJURY_BASED] < estimates[WHOLE_YEAR] / 2


def test_the_group_s_budget_is_not_the_year_s_alerts_that_fall_in_it(
    stage: Stage, frame: pd.DataFrame
) -> None:
    """The year's cut-off flags another share of the group, and so gives another recall."""
    regime = frame["reporting_regime"].to_numpy()
    y, score = frame["ksi"].to_numpy(dtype=np.float64), frame["model"].to_numpy()
    alert = metrics.alert_weights(score, metrics.budget_cutoff(score, BUDGET))
    assert abs(alert[regime].mean() - BUDGET) > 0.02
    by_year = metrics.alerts(y[regime], alert[regime]).recall
    assert stage[0][INJURY_BASED][MODEL]["estimate"] != pytest.approx(by_year, abs=0.01)


def test_the_header_gives_the_protocol_s_settings(stage: Stage) -> None:
    payload, _ = stage
    assert payload["year"] == YEAR
    assert payload["seed"] == SEED
    assert payload["bootstrap"] == {
        "resamples": 25,
        "confidence": SETTINGS.confidence,
        "seed": SEED,
    }
    assert (payload["primary_alert_budget"], payload["metric"]) == (BUDGET, "recall_at_20")
    for words in ("Descriptive", "both injury severity and reporting practice", "DfT's dates"):
        assert words in payload["description"]


def test_two_runs_with_any_number_of_workers_write_the_same_bytes(
    inputs: dict[str, Path], stage: Stage, tmp_path: Path
) -> None:
    _run(inputs, tmp_path / "again.json", workers=2)
    assert (tmp_path / "again.json").read_bytes() == stage[1].read_bytes()


# What the stage reads and refuses


def test_the_stage_reads_the_validation_year_only(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read: list[int] = []
    real = key_secondary.read_years

    def spy(path: Path, years: list[int]) -> pd.DataFrame:
        found = real(path, years)
        read.extend(found["collision_year"].unique().tolist())
        return found

    monkeypatch.setattr(key_secondary, "read_years", spy)
    _run(inputs, tmp_path / "out.json")
    assert read == [YEAR]


@pytest.mark.parametrize("sealed", SEALED)
def test_a_sealed_year_s_prediction_stops_the_stage(
    inputs: dict[str, Path], tmp_path: Path, sealed: int
) -> None:
    for name, argument in (
        ("predictions", "predictions_path"),
        ("baselines", "baselines_predictions_path"),
    ):
        saved = pd.read_parquet(inputs[name])
        extra = saved.iloc[[0]].assign(collision_index=f"{sealed}000000", collision_year=sealed)
        path = tmp_path / f"{name}.parquet"
        pd.concat([saved, extra], ignore_index=True).to_parquet(path, index=False)
        with pytest.raises(StageError, match="saved predictions are not"):
            _run(inputs, tmp_path / "out.json", **{argument: path})
    assert not (tmp_path / "out.json").exists()


def test_more_than_one_validation_year_is_refused(inputs: dict[str, Path], tmp_path: Path) -> None:
    splits = PARAMS.splits.model_copy(update={"validation_years": (2022, 2023)})
    params = PARAMS.model_copy(update={"splits": splits})
    with pytest.raises(ValueError, match="exactly one validation year"):
        _run(inputs, tmp_path / "out.json", params=params)


@pytest.mark.parametrize("name", ["predictions", "baselines"])
def test_predictions_of_other_outcomes_stop_the_stage(
    inputs: dict[str, Path], tmp_path: Path, name: str
) -> None:
    saved = pd.read_parquet(inputs[name])
    saved.loc[0, "ksi"] = not saved.loc[0, "ksi"]
    path = tmp_path / "other.parquet"
    saved.to_parquet(path, index=False)
    argument = {"predictions": "predictions_path", "baselines": "baselines_predictions_path"}[name]
    with pytest.raises(StageError):
        _run(inputs, tmp_path / "out.json", **{argument: path})


@pytest.mark.parametrize("part", [MODEL, BASELINE, DIFFERENCE])
def test_a_whole_year_that_is_not_the_published_one_stops_the_stage(
    inputs: dict[str, Path], tmp_path: Path, part: str
) -> None:
    primary = json.loads(inputs["primary_metrics"].read_text(encoding="utf-8"))
    baselines = json.loads(inputs["baselines_metrics"].read_text(encoding="utf-8"))
    published = key_secondary.published_comparison(primary, baselines, "recall_at_20")
    published[part]["lower"] += 1e-12
    paths = {name: tmp_path / name for name in ("primary_metrics", "baselines_metrics")}
    paths["primary_metrics"].write_text(json.dumps(primary), encoding="utf-8")
    paths["baselines_metrics"].write_text(json.dumps(baselines), encoding="utf-8")
    with pytest.raises(StageError, match="not the published one"):
        _run(
            inputs,
            tmp_path / "out.json",
            primary_metrics_path=paths["primary_metrics"],
            baselines_metrics_path=paths["baselines_metrics"],
        )
    assert not (tmp_path / "out.json").exists()


def test_a_missing_regime_is_refused(frame: pd.DataFrame) -> None:
    regime = frame["reporting_regime"].astype("boolean")
    regime.iloc[0] = pd.NA
    with pytest.raises(StageError, match="true or false for every collision"):
        key_secondary.injury_based(frame.assign(reporting_regime=regime))


def test_the_command_passes_its_arguments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[tuple[Path, dict[str, Any]]] = []
    monkeypatch.setattr(key_secondary, "run", lambda path, **kwargs: seen.append((path, kwargs)))
    assert key_secondary.main(["--features", str(tmp_path / "f"), "--workers", "3"]) == 0
    assert seen == [(tmp_path / "f", {"params": BASE, "workers": 3})]


# The table


def _subgroups(payload: dict[str, Any]) -> dict[str, Any]:
    """S1's file for the same collisions, with a different value for every metric and regime."""
    names = ["pr_auc", "roc_auc", "alert_rate", "calibration_intercept", "calibration_slope", "ece"]
    group = payload[INJURY_BASED]
    sizes = {
        INJURY_BASED: (group["collisions"], group["ksi"]),
        "severity_based": (1234, 321),
    }
    groups = {
        key: {
            "label": label,
            "collisions": sizes[key][0],
            "ksi": sizes[key][1],
            "ksi_rate": sizes[key][1] / sizes[key][0],
            "metrics": {
                name: {"estimate": value, "lower": value - 0.01, "upper": value + 0.02}
                for name, value in zip(names, np.linspace(start, start + 0.05, 6), strict=True)
            },
        }
        for key, label, start in (
            (INJURY_BASED, "Injury-based system", 0.411),
            ("severity_based", "No injury-based system", 0.711),
        )
    }
    return {"year": YEAR, "dimensions": {"reporting_regime": {"groups": groups}}}


def test_the_table_comes_from_the_two_metrics_files_alone(stage: Stage, tmp_path: Path) -> None:
    payload, metrics_path = stage
    subgroups = _subgroups(payload)
    (tmp_path / "subgroups.json").write_text(json.dumps(subgroups), encoding="utf-8")
    path = key_secondary_report.run(
        metrics_path=metrics_path,
        subgroups_path=tmp_path / "subgroups.json",
        table_path=tmp_path / "nested" / "table.md",
    )
    text = path.read_text(encoding="utf-8")
    assert text == key_secondary_report.table_of(payload, subgroups)
    assert b"\r" not in path.read_bytes()
    rows = {line.split(" | ")[0]: line for line in text.splitlines() if line.startswith("| ")}
    for key, label in (
        (INJURY_BASED, "| Injury-based periods only"),
        (WHOLE_YEAR, f"| All of {YEAR} (the primary comparison)"),
    ):
        entry = payload[key]
        cells = [cell.strip() for cell in rows[label].strip("|").split("|")]
        assert cells[1:3] == [f"{entry['collisions']:,}", f"{entry['ksi_rate']:.1%}"]
        for cell, name, decimals in ((3, MODEL, 3), (4, BASELINE, 3), (5, DIFFERENCE, 4)):
            low, mid, high = (entry[name][part] for part in ("lower", "estimate", "upper"))
            expected = f"{mid:.{decimals}f} ({low:.{decimals}f} to {high:.{decimals}f})"
            assert cells[cell] == expected.replace("-0.0000", "0.0000")


def test_the_table_shows_s1_beside_the_comparison(stage: Stage) -> None:
    payload, _ = stage
    subgroups = _subgroups(payload)
    text = key_secondary_report.table_of(payload, subgroups)
    groups = subgroups["dimensions"]["reporting_regime"]["groups"].values()
    for label, name in (
        ("PR-AUC", "pr_auc"),
        ("ROC-AUC", "roc_auc"),
        ("Alert rate at the year's 20% cut-off", "alert_rate"),
        ("Calibration intercept", "calibration_intercept"),
        ("Calibration slope", "calibration_slope"),
        ("ECE", "ece"),
    ):
        cells = [
            "{estimate:.3f} ({lower:.3f} to {upper:.3f})".format(**group["metrics"][name])
            for group in groups
        ]
        assert f"| {label} | {cells[0]} | {cells[1]} |" in text
    assert "| Collisions | " + " | ".join(f"{g['collisions']:,}" for g in groups) + " |" in text
    assert "| KSI rate | " + " | ".join(f"{g['ksi_rate']:.1%}" for g in groups) + " |" in text


@pytest.mark.parametrize("changed", ["year", "collisions", "ksi"])
def test_s1_of_other_collisions_is_refused(stage: Stage, changed: str) -> None:
    payload, _ = stage
    subgroups = deepcopy(_subgroups(payload))
    if changed == "year":
        subgroups["year"] += 1
    else:
        subgroups["dimensions"]["reporting_regime"]["groups"][INJURY_BASED][changed] += 1
    with pytest.raises(StageError, match="is not the one compared"):
        key_secondary_report.table_of(payload, subgroups)


def test_the_table_states_the_limits(stage: Stage) -> None:
    payload, _ = stage
    text = key_secondary_report.table_of(payload, _subgroups(payload))
    group, whole = payload[INJURY_BASED], payload[WHOLE_YEAR]
    for words in (
        "Recorded KSI reflects both how severe a collision was and how its police force records",
        "descriptive, without a significance claim (protocol §7)",
        "on the 2024 test year, once",
        "not automatically a better identification of severe injuries",
        "the police force stays among the model's features",
        f"at most {BUDGET / group['ksi_rate']:.1%} of the KSI collisions in the injury-based",
        f"and {BUDGET / whole['ksi_rate']:.1%} in the whole year",
        "DfT's adoption dates, which DfT calls indicative",
        "slightly optimistic for LightGBM",
        "ignore clustering by police force and over time",
        "Nothing here changes the primary model",
    ):
        assert words in text, words


def test_the_report_command_writes_from_the_default_files(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(key_secondary_report, "run", lambda **kwargs: calls.append(kwargs))
    assert key_secondary_report.main([]) == 0
    assert calls == [{}]


# Isolation (protocol §3: no influence on development)


def _stages() -> dict[str, dict[str, Any]]:
    stages: dict[str, dict[str, Any]] = yaml.safe_load(
        (ROOT / "dvc.yaml").read_text(encoding="utf-8")
    )["stages"]
    return stages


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


def test_the_result_reaches_its_table_and_no_other_stage() -> None:
    stages = _stages()
    assert stages[STAGE]["metrics"] == [{OUTPUT: {"cache": False}}]
    assert "outs" not in stages[STAGE], "no model, no predictions"
    assert stages[REPORT]["outs"] == [{TABLE: {"cache": False}}]
    folders = {parent.as_posix() for path in (OUTPUT, TABLE) for parent in Path(path).parents}
    for name, stage in stages.items():
        assert not folders & set(stage["deps"]), name
    assert {name for name, stage in stages.items() if OUTPUT in stage["deps"]} == {REPORT}
    assert not [name for name, stage in stages.items() if TABLE in stage["deps"]]


def test_only_the_table_and_the_test_run_import_the_stage() -> None:
    """The test run repeats the analysis on its two years with these functions (protocol §3,
    ADR-0028). Only the table names the output of 2023."""
    package = "ml/src/goldenhour/evaluation"
    test_run = "ml/src/goldenhour/test_run/measure.py"
    module, report = f"{package}/key_secondary.py", f"{package}/key_secondary_report.py"
    sources = {
        path.relative_to(ROOT).as_posix(): path for path in (ROOT / "ml" / "src").rglob("*.py")
    }
    assert {n for n, path in sources.items() if module in _imports(path)} == {report, test_run}
    assert not [name for name, path in sources.items() if report in _imports(path)]
    named = {
        name
        for name, path in sources.items()
        if "lightgbm_key_secondary" in path.read_text(encoding="utf-8")
    }
    assert named == {module, report}


@pytest.mark.parametrize(
    ("stage", "module"), [(STAGE, "key_secondary"), (REPORT, "key_secondary_report")]
)
def test_each_stage_depends_on_every_module_it_imports(stage: str, module: str) -> None:
    path = f"ml/src/goldenhour/evaluation/{module}.py"
    assert _imports(ROOT / path) | {path} <= set(_stages()[stage]["deps"])


def test_the_stages_are_wired_to_their_inputs() -> None:
    stage, report = _stages()[STAGE], _stages()[REPORT]
    assert stage["cmd"] == "python -m goldenhour.evaluation.key_secondary"
    assert report["cmd"] == "python -m goldenhour.evaluation.key_secondary_report"
    assert {
        "data/features/collisions.parquet",
        "data/predictions/lightgbm_validation.parquet",
        "data/predictions/baselines_validation.parquet",
        "reports/metrics/lightgbm_validation.json",
        "reports/metrics/baselines.json",
        "ml/src/goldenhour/evaluation/bootstrap.py",
        "ml/src/goldenhour/evaluation/metrics.py",
        "uv.lock",
    } <= set(stage["deps"])
    assert stage["params"] == ["seeds", "splits.validation_years", "evaluation"]
    assert {OUTPUT, "reports/metrics/lightgbm_subgroups.json", "uv.lock"} <= set(report["deps"])


# The committed outputs


def test_the_committed_outputs_are_of_the_published_comparison_and_s1() -> None:
    payload = json.loads(key_secondary.DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    primary = json.loads(PRIMARY_METRICS.read_text(encoding="utf-8"))
    baselines = json.loads(BASELINES_METRICS.read_text(encoding="utf-8"))
    subgroups = json.loads(SUBGROUPS_METRICS.read_text(encoding="utf-8"))
    whole = payload[WHOLE_YEAR]
    published = key_secondary.published_comparison(primary, baselines, payload["metric"])
    assert {key: whole[key] for key in published} == published
    assert (whole["collisions"], whole["ksi"]) == (primary["collisions"], primary["ksi"])
    assert (payload["year"], payload["bootstrap"]) == (primary["year"], primary["bootstrap"])
    eda = json.loads((ROOT / "reports" / "metrics" / "eda.json").read_text(encoding="utf-8"))
    (regime,) = [
        row
        for row in eda["rates_by_regime"]
        if (row["collision_year"], row["regime"]) == (payload["year"], "injury-based")
    ]
    group = payload[INJURY_BASED]
    assert group["collisions"] == regime["collisions"]
    assert group["ksi_rate"] == pytest.approx(regime["ksi_rate"], abs=1e-12)
    # The premise (protocol §3): DfT adjusts almost none of these collisions.
    assert regime["dft_adjusted_share"] < 0.001
    table = key_secondary_report.DEFAULT_TABLE_PATH.read_text(encoding="utf-8")
    assert table == key_secondary_report.table_of(payload, subgroups)
