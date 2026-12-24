"""Tests for the fatal-only model's evaluation (issue #19, ADR-0026). Synthetic data only, but for
the tests of the committed outputs."""

from __future__ import annotations

import ast
import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from goldenhour.evaluation import (
    fatal_model,
    fatal_model_report,
    figures,
    metrics,
    subgroups,
    suite,
)
from goldenhour.evaluation.bootstrap import paired_bootstrap
from goldenhour.evaluation.fatal_model import COMPARED, DIFFERENCE, KSI_MODEL, MODEL
from goldenhour.evaluation.fatal_model_report import conclusion
from goldenhour.evaluation.lightgbm_validation import DEFAULT_METRICS_PATH as PRIMARY_METRICS
from goldenhour.evaluation.lightgbm_validation import StageError
from goldenhour.evaluation.validation import MODELS as BASELINES
from goldenhour.models import baselines, refit
from goldenhour.models.boosting import load_config
from goldenhour.models.fatal_tuning import DEFAULT_TUNING_PATH
from variant_fixtures import (
    ALLOWLIST,
    BASE,
    BEST,
    CONFIG,
    SMALL,
    SPLITS,
    prepare,
)
from variant_fixtures import (
    PARAMS as FIXTURE_PARAMS,
)

ROOT = Path(__file__).resolve().parents[2]
STAGE = "validate_fatal_lightgbm"
REPORT = "report_fatal_lightgbm"
MODULE = "ml/src/goldenhour/evaluation/fatal_model.py"
OUTPUT = "reports/metrics/lightgbm_fatal.json"
TABLE = "reports/tables/lightgbm_fatal.md"

# The synthetic year is small: the protocol's minimum sizes would leave no group to report.
PARAMS = FIXTURE_PARAMS.model_copy(
    update={
        "evaluation": FIXTURE_PARAMS.evaluation.model_copy(
            update={"subgroup_min_collisions": 60, "subgroup_min_ksi": 12}
        )
    }
)
EVALUATION = PARAMS.evaluation
SETTINGS = suite.Settings.from_params(PARAMS)
HOW = {
    "resamples": SETTINGS.resamples,
    "confidence": SETTINGS.confidence,
    "seed": SETTINGS.seed,
}
SEED = PARAMS.seeds[0]
(YEAR,) = SPLITS.validation_years
FATAL_CONFIG = fatal_model.load_fatal_config()
GROUPS = subgroups.load_config()
RECALLS = ("recall_at_10", "recall_at_20", "recall_at_30")

type Stage = tuple[dict[str, Any], dict[str, Path]]


def _with_fatal(table: pd.DataFrame) -> pd.DataFrame:
    """The fixtures' collisions with the columns this stage also reads. Fatal ones follow speed."""
    rng = np.random.default_rng(3)
    size = len(table)
    fatal = table["ksi"].to_numpy() & (
        rng.random(size) < np.where(table["speed_limit"].to_numpy() >= 60.0, 0.7, 0.25)
    )
    return table.assign(
        fatal=fatal,
        ksi_adjusted=np.where(fatal, 1.0, 0.3),
        cyclist_involved=rng.random(size) < 0.2,
        police_force=pd.Series(
            rng.choice(["1", "20", "60", "99"], size, p=[0.5, 0.3, 0.02, 0.18]),
            index=table.index,
            dtype="string",
        ),
    )


def _fatal_as_ksi(table: pd.DataFrame) -> pd.DataFrame:
    """The same collisions, with the fatal label where the primary's pipeline reads KSI."""
    extended = _with_fatal(table)
    return extended.assign(ksi=extended["fatal"])


def _search(directory: Path, **changes: Any) -> Path:
    path = directory / "lightgbm_fatal_tuning.json"
    record = {
        "target": "fatal",
        "config": CONFIG.model_dump(mode="json"),
        "seed": SEED,
        "years": {
            "train": list(SPLITS.inner_train_years),
            "validation": list(SPLITS.inner_validation_years),
        },
        "collisions": {"train": 1200, "validation": 400},
        "fatal": {"train": 290, "validation": 97},
        "best": BEST,
        **changes,
    }
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def _run(paths: dict[str, Path], directory: Path, **changes: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "params": PARAMS,
        "allowlist": SMALL,
        "config": CONFIG,
        "fatal_config": FATAL_CONFIG,
        "subgroup_config": GROUPS,
        "primary_predictions_path": paths["primary_predictions"],
        "primary_metrics_path": paths["primary_metrics"],
        "metrics_path": directory / "lightgbm_fatal.json",
        **({} if "tuning_path" in changes else {"tuning_path": _search(directory)}),
        **changes,
    }
    return fatal_model.run(paths["features"], **arguments)


@pytest.fixture(scope="module")
def stage(tmp_path_factory: pytest.TempPathFactory) -> Stage:
    """The stage's output, on the inputs that the primary's own pipeline makes."""
    paths = prepare(tmp_path_factory.mktemp("inputs"), extend=_with_fatal)
    directory = tmp_path_factory.mktemp("fatal")
    payload = _run(paths, directory)
    return payload, {**paths, "output": directory / "lightgbm_fatal.json"}


@pytest.fixture(scope="module")
def primary_on_fatal(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The primary's own pipeline, on a table whose KSI label is the fatal one."""
    return prepare(tmp_path_factory.mktemp("relabelled"), extend=_fatal_as_ksi)


def _read(path: Path) -> dict[str, Any]:
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return payload


def _year(paths: dict[str, Path]) -> pd.DataFrame:
    """The validation year's true rows, each with the KSI model's score."""
    table = pd.read_parquet(paths["features"])
    scores = pd.read_parquet(paths["primary_predictions"])
    held_out = table[table["collision_year"] == YEAR].sort_values("collision_index")
    merged = held_out.merge(
        scores[["collision_index", f"seed_{SEED}_score"]], on="collision_index", validate="1:1"
    )
    assert len(merged) == len(held_out) == len(scores)
    return merged


# The models


def test_every_model_is_the_primary_pipeline_s_on_the_fatal_label(
    stage: Stage, primary_on_fatal: dict[str, Path]
) -> None:
    """The refit, the seeds, the baselines and their comparisons, number for number."""
    payload, _ = stage
    record, primary = _read(primary_on_fatal["record"]), _read(primary_on_fatal["primary_metrics"])
    published = _read(primary_on_fatal["baseline_metrics"])
    for key in ("trial", "rounds", "params", "positive_weight", "pr_auc", "chosen"):
        assert payload["refit"][key] == record[key], key
    assert payload["models"][MODEL] == primary["primary"]["metrics"]
    for ours, theirs in zip(payload["by_seed"], primary["by_seed"], strict=True):
        assert ours == {key: theirs[key] for key in ours}
    assert payload["across_seeds"] == primary["across_seeds"]
    for name in BASELINES:
        assert payload["models"][name] == published["models"][name]["metrics"], name
    for name in ("prior_rate", "logistic_regression"):
        assert payload["calibration"][name] == published["models"][name]["calibration"]
    for name in ("heuristic", "logistic_regression"):
        theirs = primary["comparisons"][f"lightgbm_minus_{name}"]
        assert {m: payload["comparisons"][f"{MODEL}_minus_{name}"][m] for m in theirs} == theirs
    curves = _read(primary_on_fatal["primary_curves"])
    assert payload["calibration_curve"] == curves["calibration_curve"]["lightgbm"]


def test_the_subgroups_are_the_primary_stage_s_on_the_fatal_label(
    stage: Stage, primary_on_fatal: dict[str, Path], tmp_path: Path
) -> None:
    payload, _ = stage
    found = subgroups.run(
        primary_on_fatal["features"],
        params=PARAMS,
        config=GROUPS,
        predictions_path=primary_on_fatal["primary_predictions"],
        primary_metrics_path=primary_on_fatal["primary_metrics"],
        metrics_path=tmp_path / "subgroups.json",
    )["dimensions"]
    names = {"ksi": "fatal", "ksi_rate": "fatal_rate"}
    for dimension in found.values():
        dimension["groups"] = {
            name: {names.get(key, key): value for key, value in group.items()}
            for name, group in dimension["groups"].items()
        }
    assert payload["dimensions"] == found
    reported = {
        group["reported"]
        for dimension in payload["dimensions"].values()
        for group in dimension["groups"].values()
    }
    assert reported == {True, False}


def test_the_ksi_model_is_ranked_on_fatal_collisions_with_its_saved_scores(stage: Stage) -> None:
    payload, paths = stage
    rows = _year(paths)
    fatal = rows["fatal"].to_numpy(dtype=np.float64)
    score = rows[f"seed_{SEED}_score"].to_numpy()
    values = payload["models"][KSI_MODEL]
    assert values["pr_auc"]["estimate"] == metrics.pr_auc(fatal, score)
    for budget in SETTINGS.budgets:
        name = suite.budget_name(budget)
        expected = metrics.matched_budget(fatal, score, budget)
        assert values[f"recall_at_{name}"]["estimate"] == expected.recall
        assert values[f"precision_at_{name}"]["estimate"] == expected.precision
    # Its probabilities are of KSI, so it has no probability metric here.
    assert set(values) == set(suite.ranking_metrics(SETTINGS.budgets))


def test_the_differences_are_paired_and_the_fatal_only_model_comes_first(
    stage: Stage, primary_on_fatal: dict[str, Path]
) -> None:
    payload, paths = stage
    rows = _year(paths)
    # The fatal-only model's scores are not saved. The primary's pipeline, run on the fatal label,
    # fitted the same model and saved them.
    ours = pd.read_parquet(primary_on_fatal["primary_predictions"])
    ours = rows[["collision_index"]].merge(ours, on="collision_index", validate="1:1")
    fatal_only = ours[f"seed_{SEED}_score"].to_numpy()
    ksi_model = rows[f"seed_{SEED}_score"].to_numpy()
    compared = ("pr_auc", "roc_auc", *RECALLS)
    assert list(payload["comparisons"]) == [f"{MODEL}_minus_{name}" for name in COMPARED]
    assert all(tuple(values) == compared for values in payload["comparisons"].values())
    recall = partial(suite.recall_at, budget=EVALUATION.primary_alert_budget)
    for label, found in {
        "fatal": payload["comparisons"][DIFFERENCE]["recall_at_20"],
        "ksi": payload["ksi_recall"][DIFFERENCE]["recall_at_20"],
    }.items():
        y = rows[label].to_numpy(dtype=np.float64)
        assert found == asdict(paired_bootstrap(recall, y, fatal_only, ksi_model, **HOW)), label
        assert found["estimate"] == pytest.approx(recall(y, fatal_only) - recall(y, ksi_model))


def test_ksi_recall_uses_the_true_ksi_label(stage: Stage) -> None:
    payload, paths = stage
    primary = _read(paths["primary_metrics"])["primary"]["metrics"]
    recalls = payload["ksi_recall"]
    assert list(recalls) == [MODEL, KSI_MODEL, DIFFERENCE]
    assert recalls[KSI_MODEL] == {name: primary[name] for name in RECALLS}
    assert recalls[KSI_MODEL] != {name: payload["models"][KSI_MODEL][name] for name in RECALLS}


def test_the_counts_name_the_label_they_count(stage: Stage) -> None:
    payload, paths = stage
    table = pd.read_parquet(paths["features"])
    year = table[table["collision_year"] == YEAR]
    train = table[table["collision_year"].isin(SPLITS.train_years)]
    assert payload["target"] == "fatal"
    assert (payload["collisions"], payload["fatal"], payload["ksi"]) == (
        len(year),
        int(year["fatal"].sum()),
        int(year["ksi"].sum()),
    )
    assert payload["fatal"] < payload["ksi"]
    assert payload["fatal_rate"] == pytest.approx(year["fatal"].mean())
    assert payload["ksi_rate"] == pytest.approx(year["ksi"].mean())
    assert payload["train"] == {
        "years": list(SPLITS.train_years),
        "collisions": len(train),
        "fatal": int(train["fatal"].sum()),
    }
    groups = payload["dimensions"]["area"]["groups"]
    assert sum(group["fatal"] for group in groups.values()) == payload["fatal"]
    assert not any(key.startswith("ksi") for group in groups.values() for key in group)


def test_the_decision_curve_covers_the_fatal_range(stage: Stage) -> None:
    payload, paths = stage
    curve = payload["decision_curve"]
    grid = curve["thresholds"]
    assert (grid[0], grid[-1], len(grid)) == (0.003, 0.035, 33)
    assert np.allclose(np.diff(grid), 0.001)
    rows = _year(paths)
    fatal = rows["fatal"].to_numpy(dtype=np.float64)
    score = baselines.heuristic_score(
        rows[[feature.name for feature in SMALL.features]],
        SMALL,
        PARAMS.baselines.heuristic_min_speed_limit_mph,
    )
    flagged = np.asarray(score) >= 1
    for name, alert in {
        "heuristic": flagged,
        "treat_all": np.ones_like(flagged),
        "treat_none": np.zeros_like(flagged),
    }.items():
        for threshold, value in zip(grid, curve[name], strict=True):
            hits, misses = np.mean(alert & (fatal == 1)), np.mean(alert & (fatal == 0))
            assert value == pytest.approx(hits - misses * threshold / (1 - threshold)), name
    assert len(curve[MODEL]) == len(grid)
    assert set(curve) == {"thresholds", MODEL, "heuristic", "treat_all", "treat_none"}


# What the stage reads and writes


def test_it_reads_only_the_training_and_validation_years(
    stage: Stage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, Any]] = []
    original = pd.read_parquet

    def spy(source: Path, **kwargs: Any) -> pd.DataFrame:
        calls.append((Path(source).name, kwargs.get("filters")))
        return original(source, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    payload, paths = stage
    assert _run(paths, tmp_path) == payload
    years = [*SPLITS.train_years, YEAR]
    assert calls == [
        ("features.parquet", [("collision_year", "in", years)]),
        ("lightgbm_validation.parquet", None),
    ]


def test_it_writes_one_file_and_the_same_bytes_again(stage: Stage, tmp_path: Path) -> None:
    """No model and no prediction is saved (ADR-0026)."""
    payload, paths = stage
    _run(paths, tmp_path, workers=2)
    assert {path.name for path in tmp_path.iterdir()} == {
        "lightgbm_fatal.json",
        "lightgbm_fatal_tuning.json",
    }
    assert (tmp_path / "lightgbm_fatal.json").read_bytes() == paths["output"].read_bytes()
    assert _read(paths["output"]) == payload
    assert "collision_index" not in paths["output"].read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"target": "ksi"}, "not of the fatal target"),
        ({"target": None}, "not of the fatal target"),
        ({"config": {}}, "config differs"),
        ({"seed": SEED + 1}, "first seed differs"),
    ],
)
def test_another_search_is_refused(
    stage: Stage, tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(StageError, match=message):
        _run(stage[1], tmp_path, tuning_path=_search(tmp_path, **changes))


def _change_scores(paths: dict[str, Path], directory: Path) -> dict[str, Path]:
    saved = pd.read_parquet(paths["primary_predictions"])
    column = f"seed_{SEED}_score"
    changed = directory / "changed.parquet"
    saved.assign(**{column: saved[column].to_numpy()[::-1]}).to_parquet(changed, index=False)
    return {"primary_predictions_path": changed}


def _drop_a_collision(paths: dict[str, Path], directory: Path) -> dict[str, Path]:
    changed = directory / "changed.parquet"
    pd.read_parquet(paths["primary_predictions"]).iloc[1:].to_parquet(changed, index=False)
    return {"primary_predictions_path": changed}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_change_scores, "KSI recall is not the published one"),
        (_drop_a_collision, "not the feature table's collisions"),
    ],
)
def test_other_scores_of_the_ksi_model_are_refused(
    stage: Stage,
    tmp_path: Path,
    change: Callable[[dict[str, Path], Path], dict[str, Path]],
    message: str,
) -> None:
    with pytest.raises(StageError, match=message):
        _run(stage[1], tmp_path, **change(stage[1], tmp_path))


def test_it_scores_exactly_one_validation_year(stage: Stage, tmp_path: Path) -> None:
    splits = PARAMS.splits.model_copy(update={"validation_years": (2022, 2023)})
    with pytest.raises(ValueError, match="exactly one validation year"):
        _run(stage[1], tmp_path, params=PARAMS.model_copy(update={"splits": splits}))


def test_weighting_reaches_every_seed_when_it_is_kept(
    stage: Stage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whichever refit the validation year prefers, the seeds are fitted with it."""
    payload, paths = stage
    seen = []
    original = fatal_model.fit_seeds

    def spy(*args: Any, chosen: Any, **kwargs: Any) -> Any:
        seen.append(chosen)
        return original(*args, chosen=chosen, **kwargs)

    monkeypatch.setattr(fatal_model, "fit_seeds", spy)
    kept = payload["refit"]["chosen"]
    monkeypatch.setattr(refit, "weighting_wins", lambda *_: kept != refit.WEIGHTED)
    other = _run(paths, tmp_path)
    (chosen,) = seen
    assert chosen.weighting == other["refit"]["chosen"] != kept
    weight = other["refit"]["positive_weight"]
    negatives = payload["train"]["collisions"] - payload["train"]["fatal"]
    assert weight == pytest.approx(negatives / payload["train"]["fatal"])
    assert chosen.weight == (weight if chosen.weighting == refit.WEIGHTED else None)
    assert chosen.pr_auc == other["refit"]["pr_auc"][chosen.weighting]
    assert other["models"][MODEL]["pr_auc"]["estimate"] == chosen.pr_auc


def test_the_config_is_adr_0026_s_range() -> None:
    assert FATAL_CONFIG.decision_curve.model_dump() == {
        "min_threshold": 0.003,
        "max_threshold": 0.035,
        "step": 0.001,
    }
    with pytest.raises(ValidationError):
        fatal_model.FatalConfig.model_validate({"decision_curve": {}, "extra": 1})


def test_the_command_runs_the_project_s_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []

    def fake(features_path: Path, **kwargs: Any) -> dict[str, Any]:
        seen.append({**kwargs, "features": features_path})
        return {}

    monkeypatch.setattr(fatal_model, "run", fake)
    assert fatal_model.main(["--workers", "3"]) == 0
    assert seen == [
        {
            "features": fatal_model.DEFAULT_FEATURES_PATH,
            "params": BASE,
            "allowlist": ALLOWLIST,
            "config": load_config(),
            "fatal_config": FATAL_CONFIG,
            "subgroup_config": GROUPS,
            "workers": 3,
        }
    ]


# The report


def _interval(estimate: float, lower: float, upper: float) -> dict[str, float]:
    return {"estimate": estimate, "lower": lower, "upper": upper}


def _verdict(
    payload: dict[str, Any],
    difference: tuple[float, float, float],
    *,
    ksi: tuple[float, float, float] = (-0.1, -0.12, -0.08),
    heuristic: tuple[float, float, float] = (0.1, 0.05, 0.15),
    regression: tuple[float, float, float] = (0.0, -0.01, 0.01),
) -> str:
    changed = deepcopy(payload)
    changed["comparisons"][DIFFERENCE]["recall_at_20"] = _interval(*difference)
    changed["comparisons"][f"{MODEL}_minus_heuristic"]["recall_at_20"] = _interval(*heuristic)
    changed["comparisons"][f"{MODEL}_minus_logistic_regression"]["recall_at_20"] = _interval(
        *regression
    )
    changed["ksi_recall"][DIFFERENCE]["recall_at_20"] = _interval(*ksi)
    # The other budgets must not be read.
    for name in ("recall_at_10", "recall_at_30"):
        changed["comparisons"][DIFFERENCE][name] = _interval(-0.9, -0.95, -0.85)
    changed["ksi"] = 1000
    return conclusion(changed)


@pytest.mark.parametrize(
    ("difference", "useful", "fewer"),
    [
        ((0.05, 0.001, 0.1), True, False),
        ((0.05, 0.0, 0.1), False, False),
        ((0.05, -0.001, 0.1), False, False),
        ((-0.05, -0.1, 0.0), False, False),
        ((-0.05, -0.1, -0.001), False, True),
    ],
)
def test_the_conclusion_follows_the_rule_fixed_in_advance(
    stage: Stage, difference: tuple[float, float, float], useful: bool, fewer: bool
) -> None:
    text = _verdict(stage[0], difference)
    finds = "The fatal-only model finds more fatal collisions on 2023 than the KSI model"
    assert (finds in text) is useful
    assert ("not shown to be useful" in text) is not useful
    assert ("It finds fewer fatal collisions on 2023 than the KSI model" in text) is fewer
    # Whichever it is: the KSI collisions lost, in the sentence of the fatal recalls.
    (sentence,) = (part for part in text.split(". ") if "its KSI recall is" in part)
    assert "its recall of fatal collisions is" in sentence
    assert "-0.1000 (-0.1200 to -0.0800), or about 100 fewer of the year's 1,000 KSI" in sentence
    assert "not a significance claim" in text
    assert "untested on 2024" in text


def test_the_conclusion_names_each_baseline_it_does_not_beat(stage: Stage) -> None:
    above, across, below = (0.1, 0.05, 0.15), (0.0, -0.01, 0.01), (-0.1, -0.15, -0.05)
    for heuristic, regression in ((above, across), (across, above), (below, (0.1, 0.0, 0.2))):
        text = _verdict(stage[0], above, heuristic=heuristic, regression=regression)
        for name, interval in {
            "rule heuristic": heuristic,
            "logistic regression": regression,
        }.items():
            beats = f"It finds more fatal collisions than the {name}" in text
            assert beats is (interval[1] > 0), name
            assert (f"is not shown to find more fatal collisions than the {name}" in text) is (
                not beats
            )


def test_the_conclusion_says_when_ksi_collisions_are_gained(stage: Stage) -> None:
    assert "about 20 more of the year's 1,000 KSI" in _verdict(
        stage[0], (0.05, 0.01, 0.1), ksi=(0.02, 0.01, 0.03)
    )


def test_the_table_is_the_metrics_file_s(stage: Stage) -> None:
    payload, _ = stage
    table = fatal_model_report.table_of(payload)
    assert conclusion(payload) in table
    for name, label in fatal_model_report.LABELS.items():
        assert f"| {label} |" in table, name
    ours = payload["models"][MODEL]["recall_at_20"]
    assert f"{ours['estimate']:.3f} ({ours['lower']:.3f} to {ours['upper']:.3f})" in table
    small = [
        group
        for dimension in payload["dimensions"].values()
        for group in dimension["groups"].values()
        if not group["reported"]
    ]
    assert small
    for group in small:
        assert f"{group['collisions']:,} collisions, {group['fatal']:,} fatal)" in table
    # As many synthetic collisions are fatal as could fill every alert. In the real year, few are.
    assert payload["fatal_rate"] > EVALUATION.primary_alert_budget
    assert "at most 100.0% of the alerts can be fatal collisions" in table
    rare = fatal_model_report.table_of({**payload, "fatal_rate": 0.018})
    assert "at most 9.0% of the alerts can be fatal collisions" in rare
    assert "| Highest possible | 0.180 | 0.090 | 0.060 |" in rare
    assert "deviation from protocol §6" in table
    assert "undefined" in table  # The prior rate's calibration slope and ECE.
    assert " nan" not in table


def test_the_report_writes_the_table_and_the_same_figure_twice(
    stage: Stage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload, paths = stage
    written = [
        fatal_model_report.run(
            config=figures.load_config(),
            metrics_path=paths["output"],
            figure_path=tmp_path / f"{n}.png",
            table_path=tmp_path / f"{n}.md",
        )
        for n in range(2)
    ]
    assert written[0][0].read_bytes() == written[1][0].read_bytes()
    assert written[0][1].read_text(encoding="utf-8") == fatal_model_report.table_of(payload)
    calls = []
    monkeypatch.setattr(fatal_model_report, "run", lambda **kwargs: calls.append(kwargs))
    assert fatal_model_report.main([]) == 0
    assert calls == [{"config": figures.load_config()}]


def test_the_figure_draws_the_file_s_numbers(stage: Stage) -> None:
    payload, _ = stage
    figure = fatal_model_report.figure_of(payload)
    recalls, calibration, decisions = figure.axes
    lines = {line.get_label(): line for line in recalls.lines}
    assert set(lines) == {fatal_model_report.LABELS[name] for name in (MODEL, *COMPARED)}
    for name in (MODEL, *COMPARED):
        expected = [payload["models"][name][recall]["estimate"] for recall in RECALLS]
        drawn = lines[fatal_model_report.LABELS[name]].get_ydata()
        assert np.allclose(np.asarray(drawn, dtype=np.float64), expected), name
    points = {line.get_label(): line for line in calibration.lines}["Fatal-only LightGBM"]
    assert np.allclose(np.asarray(points.get_xdata()), payload["calibration_curve"]["predicted"])
    assert np.allclose(np.asarray(points.get_ydata()), payload["calibration_curve"]["observed"])
    net = {line.get_label(): line for line in decisions.lines}["Fatal-only LightGBM"]
    assert np.allclose(np.asarray(net.get_ydata()), payload["decision_curve"][MODEL])


# The pipeline and the committed outputs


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


def _outputs(stage: dict[str, Any]) -> set[str]:
    listed = [*stage.get("outs", []), *stage.get("metrics", [])]
    return {name for item in listed for name in ([item] if isinstance(item, str) else item)}


@pytest.mark.parametrize("name", [STAGE, REPORT])
def test_the_stages_depend_on_what_they_import(name: str) -> None:
    stage = _stages()[name]
    module = "fatal_model" if name == STAGE else "fatal_model_report"
    path = f"ml/src/goldenhour/evaluation/{module}.py"
    assert stage["cmd"] == f"python -m goldenhour.evaluation.{module}"
    assert _imports(ROOT / path) | {path, "uv.lock"} <= set(stage["deps"])


def test_the_stage_depends_on_everything_the_stages_it_repeats_do() -> None:
    """It refits, calibrates and scores with their code, so what reruns them must rerun it."""
    stages = _stages()
    repeated = ("refit_lightgbm", "validate_lightgbm", "validate_baselines", "subgroups_lightgbm")
    needed = {dep for name in repeated for dep in stages[name]["deps"]}
    # The primary's own records, the baselines' KSI results, and the frozen files' classes.
    unused = {
        "data/predictions/baselines_validation.parquet",
        "reports/metrics/baselines.json",
        "reports/metrics/lightgbm.json",
        "reports/metrics/lightgbm_tuning.json",
        "ml/src/goldenhour/models/frozen.py",
    }
    assert needed - unused <= set(stages[STAGE]["deps"])
    params = {param for name in repeated for param in stages[name]["params"]}
    assert params == set(stages[STAGE]["params"])


def test_nothing_in_the_primary_model_s_development_reads_the_results() -> None:
    stages = _stages()
    assert _outputs(stages[STAGE]) == {OUTPUT}
    assert _outputs(stages[REPORT]) == {TABLE, "reports/figures/lightgbm_fatal.png"}
    ours = {OUTPUT, *_outputs(stages[REPORT])}
    readers = {name for name, stage in stages.items() if ours & set(stage["deps"])}
    assert readers == {REPORT}
    sources = sorted((ROOT / "ml" / "src").rglob("*.py"))
    importers = {path.name for path in sources if MODULE in _imports(path)}
    assert importers == {"fatal_model_report.py"}
    for name in ("ml/configs/registry.yaml", "models/registry.json"):
        assert "lightgbm_fatal" not in (ROOT / name).read_text(encoding="utf-8")


def test_the_committed_results_agree_with_the_published_ones() -> None:
    payload = _read(ROOT / OUTPUT)
    search = _read(DEFAULT_TUNING_PATH)
    for key in ("params", "rounds"):
        assert payload["refit"][key] == search["best"][key]
    assert payload["refit"]["trial"] == search["best"]["number"]
    for key in ("years", "collisions", "fatal"):
        assert payload["search"][key] == search[key]
    primary = _read(PRIMARY_METRICS)
    assert payload["collisions"] == primary["collisions"]
    assert payload["ksi"] == primary["ksi"]
    assert payload["bootstrap"] == primary["bootstrap"]
    assert payload["ksi_recall"][KSI_MODEL] == {
        n: primary["primary"]["metrics"][n] for n in RECALLS
    }
    # The KSI model's fatal recall is one minus the share it misses, published to three decimals.
    missed = _read(ROOT / "reports" / "metrics" / "lightgbm_missed_ksi.json")
    fatal = missed["dimensions"]["severity"]["groups"]["fatal"]
    assert payload["fatal"] == fatal["collisions"]
    found = payload["models"][KSI_MODEL]["recall_at_20"]
    for ours, theirs in {"estimate": "estimate", "lower": "upper", "upper": "lower"}.items():
        assert found[ours] == pytest.approx(1 - fatal["missed_share"][theirs], abs=6e-4), ours
    table = (ROOT / TABLE).read_text(encoding="utf-8")
    assert table == fatal_model_report.table_of(payload)
