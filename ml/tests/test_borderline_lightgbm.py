"""Tests for the model with the borderline tier (issue #17, ADR-0023, decision E7).

The stage runs on synthetic data only.
"""

from __future__ import annotations

import json
import pickle
import shutil
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from goldenhour.evaluation import ablation, borderline_lightgbm, borderline_report, suite
from goldenhour.evaluation.bootstrap import bootstrap, paired_bootstrap
from goldenhour.evaluation.calibration import Platt, choose_calibrator
from goldenhour.evaluation.lightgbm_validation import DEFAULT_METRICS_PATH as PRIMARY_METRICS
from goldenhour.evaluation.lightgbm_validation import (
    StageError,
    collisions_at,
    point_estimates,
    priority_levels,
    thresholds,
)
from goldenhour.evaluation.validation import outcomes, read_years
from goldenhour.evaluation.variants import fit_variant, load_primary, variant_risk
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.features.borderline import with_borderline
from goldenhour.features.table import FeatureBuildError
from goldenhour.models import gate, refit
from goldenhour.models.boosting import load_config as load_boosting_config
from goldenhour.models.frozen_variant import FrozenVariant
from goldenhour.params import load_params
from variant_fixtures import ALLOWLIST, CONFIG, FEATURES, INPUTS, PARAMS, READ, SPLITS, prepare

BORDERLINE = ("number_of_casualties", "vehicle_manoeuvres")
"""A numeric and a set-valued feature of the borderline tier."""
WITH: Allowlist = ALLOWLIST.model_copy(
    update={"features": tuple(f for f in ALLOWLIST.features if f.name in (*FEATURES, *BORDERLINE))}
)
"""The synthetic stage's allowlist: the analyses' small allowed set and two borderline features."""
SETTINGS = suite.Settings.from_params(PARAMS)
METRICS = ["pr_auc", "roc_auc", "recall_at_10", "recall_at_20", "recall_at_30"]
COMMITTED_PRIMARY = {"trial": 59, "rounds": 646, "weighting": "unweighted", "seed": 0}
"""The primary model's frozen configuration (ADR-0023, E3), as parts 1 and 2 check it."""
MANOEUVRES = np.array(["none", "turning", "going_ahead", "turning+going_ahead", "-1"])


def write_borderline(features_path: Path, path: Path) -> None:
    """Every synthetic collision's borderline features, in another order than the feature table.

    The number of casualties rises with KSI, so the borderline tier adds information.
    """
    table = pd.read_parquet(features_path, columns=["collision_index", "collision_year", "ksi"])
    generator = np.random.default_rng(1)
    size = len(table)
    casualties = (
        1.0 + generator.poisson(0.4, size) + table["ksi"].to_numpy() * generator.poisson(0.8, size)
    )
    frame = pd.DataFrame(
        {
            "collision_index": table["collision_index"],
            "collision_year": table["collision_year"],
            "number_of_casualties": np.where(generator.random(size) < 0.05, np.nan, casualties),
            "vehicle_manoeuvres": pd.Series(
                generator.choice(MANOEUVRES, size), dtype="string"
            ).to_numpy(),
        }
    )
    frame["vehicle_manoeuvres"] = frame["vehicle_manoeuvres"].astype("string")
    frame.sample(frac=1.0, random_state=1).to_parquet(path, index=False)


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    directory = tmp_path_factory.mktemp("borderline-inputs")
    paths = prepare(directory)
    paths["borderline"] = directory / "borderline.parquet"
    write_borderline(paths["features"], paths["borderline"])
    return paths


def _run(
    inputs: dict[str, Path], directory: Path, *, workers: int = 1, params: Any = PARAMS
) -> tuple[dict[str, Any], Path, Path]:
    metrics_path = directory / "lightgbm_borderline.json"
    model_path = directory / "lightgbm_borderline_frozen.pkl"
    payload = borderline_lightgbm.run(
        inputs["features"],
        params=params,
        allowlist=WITH,
        config=CONFIG,
        borderline_path=inputs["borderline"],
        record_path=inputs["record"],
        tuning_path=inputs["tuning"],
        primary_metrics_path=inputs["primary_metrics"],
        metrics_path=metrics_path,
        model_path=model_path,
        workers=workers,
    )
    return payload, metrics_path, model_path


@pytest.fixture(scope="module")
def stage(
    inputs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict[str, Any], Path, Path]:
    return _run(inputs, tmp_path_factory.mktemp("borderline"))


@pytest.fixture(scope="module")
def expected(inputs: dict[str, Path]) -> dict[str, Any]:
    """The model refitted independently of the stage, with the shared code."""
    frame = with_borderline(
        read_years(inputs["features"], READ), read_years(inputs["borderline"], READ)
    )
    in_validation = frame["collision_year"].isin(SPLITS.validation_years)
    train = frame.loc[~in_validation].reset_index(drop=True)
    validation = frame.loc[in_validation].reset_index(drop=True)
    primary = load_primary(
        PARAMS, CONFIG, record_path=inputs["record"], tuning_path=inputs["tuning"]
    )
    model = fit_variant(train, WITH, primary, include_borderline=True)
    risk = variant_risk(model, validation, WITH, include_borderline=True)
    reference = variant_risk(fit_variant(train, WITH, primary), validation, WITH)
    calibration = PARAMS.evaluation.calibration
    choice = choose_calibrator(
        outcomes(validation),
        risk,
        folds=calibration.cv_folds,
        seed=PARAMS.seeds[0],
        epsilon=calibration.probability_epsilon,
    )
    return {
        "validation": validation,
        "y": outcomes(validation),
        "risk": risk,
        "reference": reference.values,
        "choice": choice,
        "train": train,
    }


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
        raise AssertionError("a table was read")

    monkeypatch.setattr(pd, "read_parquet", refuse)


def test_the_stage_reads_only_the_training_and_validation_years_of_both_tables(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, dict[str, Any]]] = []
    original = pd.read_parquet

    def spy(source: Path, **kwargs: Any) -> pd.DataFrame:
        calls.append((Path(source), kwargs))
        return original(source, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    _run(inputs, tmp_path)
    filters = {"filters": [("collision_year", "in", READ)]}
    assert calls == [(inputs["features"], filters), (inputs["borderline"], filters)]


def test_the_primary_is_the_frozen_primary_on_the_same_resamples(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], Path, Path]
) -> None:
    payload, _, _ = stage
    committed = json.loads(inputs["primary_metrics"].read_text(encoding="utf-8"))
    saved = {name: committed["primary"]["metrics"][name] for name in METRICS}
    assert payload["primary"]["metrics"] == saved
    primary = load_primary(
        PARAMS, CONFIG, record_path=inputs["record"], tuning_path=inputs["tuning"]
    )
    assert payload["configuration"] == primary.describe()
    assert payload["bootstrap"] == committed["bootstrap"]
    assert payload["train_years"] == list(SPLITS.train_years)


def test_the_header_counts_the_validation_year_and_the_training_rows(
    stage: tuple[dict[str, Any], Path, Path], expected: dict[str, Any]
) -> None:
    payload, _, _ = stage
    y = expected["y"]
    (year,) = SPLITS.validation_years
    assert (payload["year"], payload["collisions"], payload["ksi"]) == (year, y.size, int(y.sum()))
    assert payload["train_collisions"] == len(expected["train"])
    assert payload["budgets"] == list(SETTINGS.budgets)
    assert payload["primary_alert_budget"] == PARAMS.evaluation.primary_alert_budget


def test_the_model_adds_the_borderline_tier_to_the_primary_s_features(
    stage: tuple[dict[str, Any], Path, Path],
) -> None:
    payload, _, _ = stage
    assert payload["features"] == {
        "primary": len(WITH.permitted()),
        "added": [name for name in WITH.permitted(include_borderline=True) if name in BORDERLINE],
    }
    assert sorted(payload["features"]["added"]) == sorted(BORDERLINE)


def test_the_model_is_the_shared_fit_compared_with_the_primary_on_its_resamples(
    stage: tuple[dict[str, Any], Path, Path], expected: dict[str, Any]
) -> None:
    payload, _, _ = stage
    y, score = expected["y"], expected["risk"].values
    entry = payload["borderline"]
    ranking = suite.ranking_metrics(SETTINGS.budgets)
    for name in METRICS:
        common = {
            "resamples": SETTINGS.resamples,
            "confidence": SETTINGS.confidence,
            "seed": SETTINGS.seed,
        }
        assert entry["metrics"][name] == asdict(bootstrap(ranking[name], y, score, **common))
        difference = paired_bootstrap(ranking[name], y, score, expected["reference"], **common)
        assert entry["minus_primary"][name] == asdict(difference)


def test_the_calibrator_and_the_thresholds_are_the_primary_model_s_rules(
    stage: tuple[dict[str, Any], Path, Path], expected: dict[str, Any]
) -> None:
    payload, _, _ = stage
    choice, risk, y = expected["choice"], expected["risk"], expected["y"]
    entry = payload["borderline"]
    assert entry["calibration"] == {
        "method": choice.method,
        "platt_log_loss": choice.platt_log_loss,
        "isotonic_log_loss": choice.isotonic_log_loss,
    }
    predictions = suite.Predictions(score=risk.values, calibrated=choice.cross_fitted)
    assert entry["point_estimates"] == point_estimates(y, predictions, SETTINGS)
    assert entry["before_calibration"] == suite.point_estimates(y, risk.values, SETTINGS)
    cutoffs = thresholds(choice.calibrator, risk, PARAMS.evaluation.alert_budgets)
    at = collisions_at(choice.calibrator, risk, cutoffs)
    assert entry["thresholds"] == {
        name: {
            "score": cut.score,
            "tied_fraction": cut.tied_fraction,
            "collisions_at_cutoff": at[name],
        }
        for name, cut in cutoffs.items()
    }
    assert list(entry["thresholds"]) == ["10", "20", "30"]
    assert payload["priority_levels"] == priority_levels(PARAMS)


def test_each_threshold_records_the_collisions_at_its_own_cut_off(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On the synthetic year each cut-off holds one collision, so the counts are made to differ."""
    original = borderline_lightgbm.collisions_at
    counts: dict[str, int] = {}

    def distinct(*args: Any, **kwargs: Any) -> dict[str, int]:
        found = original(*args, **kwargs)
        counts.update({name: found[name] + 10 * (index + 1) for index, name in enumerate(found)})
        return dict(counts)

    monkeypatch.setattr(borderline_lightgbm, "collisions_at", distinct)
    payload, _, _ = _run(inputs, tmp_path)
    recorded = {
        name: cut["collisions_at_cutoff"]
        for name, cut in payload["borderline"]["thresholds"].items()
    }
    assert recorded == counts
    assert len(set(recorded.values())) == len(recorded)


def test_the_frozen_model_scores_later_years_as_it_was_fitted(
    stage: tuple[dict[str, Any], Path, Path], expected: dict[str, Any]
) -> None:
    """The test run unpickles the frozen model and scores with its own run settings."""
    payload, _, model_path = stage
    with model_path.open("rb") as handle:
        frozen = pickle.load(handle)  # noqa: S301 - the test's own synthetic file
    assert isinstance(frozen, FrozenVariant)
    assert (frozen.name, frozen.include_borderline, frozen.drop_groups) == ("borderline", True, ())
    assert frozen.frozen.seed == PARAMS.seeds[0]
    risk = variant_risk(
        frozen.frozen.model,
        expected["validation"],
        WITH,
        include_borderline=frozen.include_borderline,
        drop_groups=frozen.drop_groups,
    )
    np.testing.assert_array_equal(risk.values, expected["risk"].values)
    calibrated = gate.calibrate(frozen.frozen.calibrator, risk).values
    np.testing.assert_array_equal(
        calibrated, gate.calibrate(expected["choice"].calibrator, expected["risk"]).values
    )
    cutoffs = {name: asdict(cut) for name, cut in frozen.frozen.thresholds.items()}
    saved = payload["borderline"]["thresholds"]
    assert cutoffs == {
        name: {"score": cut["score"], "tied_fraction": cut["tied_fraction"]}
        for name, cut in saved.items()
    }
    assert set(BORDERLINE) <= set(frozen.frozen.model.columns_)
    assert frozen.priority_levels == payload["priority_levels"]
    assert (frozen.lightgbm_version, frozen.sklearn_version) == (
        payload["versions"]["lightgbm"],
        payload["versions"]["scikit-learn"],
    )


def test_a_constant_model_stops_the_stage(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = borderline_lightgbm.choose_calibrator

    def constant(*args: Any, **kwargs: Any) -> Any:
        return replace(original(*args, **kwargs), method="constant")

    monkeypatch.setattr(borderline_lightgbm, "choose_calibrator", constant)
    with pytest.raises(StageError, match="is constant"):
        _run(inputs, tmp_path)
    assert not (tmp_path / "lightgbm_borderline_frozen.pkl").exists()


def test_a_calibrator_that_reverses_the_ranking_stops_the_stage(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = borderline_lightgbm.choose_calibrator

    def reversing(*args: Any, **kwargs: Any) -> Any:
        reverse = Platt(intercept=0.0, slope=-1.0, epsilon=1e-6)
        return replace(original(*args, **kwargs), method="platt", calibrator=reverse)

    monkeypatch.setattr(borderline_lightgbm, "choose_calibrator", reversing)
    with pytest.raises(RuntimeError, match="the borderline calibrator reverses the ranking"):
        _run(inputs, tmp_path)
    assert not (tmp_path / "lightgbm_borderline_frozen.pkl").exists()


def test_a_borderline_table_of_other_collisions_stops_the_stage(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    table = pd.read_parquet(inputs["borderline"])
    shorter = tmp_path / "borderline.parquet"
    table.iloc[1:].to_parquet(shorter, index=False)
    with pytest.raises(FeatureBuildError, match="not the feature table's"):
        _run({**inputs, "borderline": shorter}, tmp_path)
    assert not (tmp_path / "lightgbm_borderline_frozen.pkl").exists()


def test_a_primary_refit_that_differs_from_the_record_stops_the_stage(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    copies = _copy_inputs(inputs, tmp_path)

    def shift(record: dict[str, Any]) -> None:
        record["pr_auc"][record["chosen"]] += 1e-12

    _edit_json(copies["record"], shift)
    with pytest.raises(StageError, match="is not the refit's"):
        _run({**inputs, **copies}, tmp_path)
    assert not (tmp_path / "lightgbm_borderline_frozen.pkl").exists()


def test_primary_intervals_that_differ_from_the_committed_ones_stop_the_stage(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    copies = _copy_inputs(inputs, tmp_path)

    def shift(saved: dict[str, Any]) -> None:
        saved["primary"]["metrics"]["roc_auc"]["upper"] += 1e-12

    _edit_json(copies["primary_metrics"], shift)
    with pytest.raises(StageError, match="roc_auc interval"):
        _run({**inputs, **copies}, tmp_path)
    assert not (tmp_path / "lightgbm_borderline_frozen.pkl").exists()


def test_primary_metrics_of_another_model_are_refused_before_any_read(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copies = _copy_inputs(inputs, tmp_path)
    _edit_json(copies["primary_metrics"], lambda saved: saved["refit"].update(rounds=1))
    _refuse_reads(monkeypatch)
    with pytest.raises(StageError, match=r"lightgbm_validation\.json"):
        _run({**inputs, **copies}, tmp_path)


def test_more_than_one_validation_year_is_refused(inputs: dict[str, Path], tmp_path: Path) -> None:
    splits = SPLITS.model_copy(update={"validation_years": (2022, 2023)})
    with pytest.raises(ValueError, match="exactly one validation year"):
        _run(inputs, tmp_path, params=PARAMS.model_copy(update={"splits": splits}))


def test_two_runs_with_any_number_of_workers_write_the_same_bytes(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], Path, Path], tmp_path: Path
) -> None:
    _, first, _ = stage
    _, second, _ = _run(inputs, tmp_path, workers=2)
    assert second.read_bytes() == first.read_bytes()


def test_the_command_runs_the_stage_on_the_given_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(features: Path, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs, features=features)
        return {}

    monkeypatch.setattr(borderline_lightgbm, "run", fake)
    argv = ["--features", "f.parquet", "--borderline", "b.parquet", "--workers", "3"]
    assert borderline_lightgbm.main(argv) == 0
    assert (seen["features"], seen["borderline_path"], seen["workers"]) == (
        Path("f.parquet"),
        Path("b.parquet"),
        3,
    )
    assert seen["allowlist"].permitted(include_borderline=True)


def test_the_table_comes_from_the_metrics_file_alone(
    stage: tuple[dict[str, Any], Path, Path], tmp_path: Path
) -> None:
    payload, metrics_path, _ = stage
    table = borderline_report.run(metrics_path=metrics_path, table_path=tmp_path / "t.md")
    text = table.read_text(encoding="utf-8")
    assert text == borderline_report.table_of(payload)
    primary = " | ".join(
        borderline_report._interval(payload["primary"]["metrics"][name]) for name in METRICS
    )
    assert f"| The primary model | {primary} |" in text
    model = payload["borderline"]
    row = " | ".join(borderline_report._interval(model["metrics"][name]) for name in METRICS)
    assert f"| With the borderline tier | {row} |" in text
    difference = " | ".join(
        borderline_report._interval(model["minus_primary"][name], 4) for name in METRICS
    )
    assert f"| Difference (with minus without) | {difference} |" in text
    for name, cut in model["thresholds"].items():
        cells = (
            f"| {name}% | {borderline_report._number(cut['score'])} | "
            f"{cut['collisions_at_cutoff']:,} | {borderline_report._number(cut['tied_fraction'])} |"
        )
        assert cells in text
    chosen = model["calibration"]["method"]
    assert f": {borderline_report.METHODS[chosen]}, whose pooled" in text
    assert "`number_of_casualties`" in text
    ksi, collisions = payload["ksi"], payload["collisions"]
    assert f"{collisions:,} collisions, of which {ksi:,} KSI ({ksi / collisions:.1%})" in text
    assert f"fitted on 2019 to 2022's {payload['train_collisions']:,} collisions" in text
    assert "`vehicle_manoeuvres`" in text
    assert "P1 above the 10% cut-off, P2 above the 20% cut-off" in text
    for label, key in (
        ("Calibrated (cross-fitted)", "point_estimates"),
        ("Before calibration (diagnostic)", "before_calibration"),
    ):
        cells = " | ".join(
            borderline_report._number(model[key][name]) for name in borderline_report.CALIBRATED
        )
        assert f"| {label} | {cells} |" in text
    for caveat in (
        "the protocol's pre-specified sensitivity run, and the primary model is unchanged",
        "The comparison is descriptive, without a significance claim (protocol §7)",
        "so they are likely too narrow",
        "so the calibrated results on 2023 are slightly optimistic",
        "ECE is a mean of absolute gaps, so sampling noise only adds to it: it is biased upward",
    ):
        assert caveat in text


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_the_table_names_the_chosen_calibrator_and_the_other(
    stage: tuple[dict[str, Any], Path, Path], method: str
) -> None:
    payload, _, _ = stage
    edited = json.loads(json.dumps(payload))
    edited["borderline"]["calibration"]["method"] = method
    text = borderline_report.table_of(edited)
    (other,) = (name for name in borderline_report.METHODS if name != method)
    losses = edited["borderline"]["calibration"]
    chosen = borderline_report._number(losses[f"{method}_log_loss"], 5)
    rival = borderline_report._number(losses[f"{other}_log_loss"], 5)
    assert (
        f": {borderline_report.METHODS[method]}, whose pooled cross-fitted log loss was "
        f"{chosen}, against {rival} for {borderline_report.METHODS[other]}."
    ) in text
    lines = text.splitlines()
    assert all(line == line.rstrip() for line in lines), "a line ends in whitespace"
    assert lines[lines.index(next(x for x in lines if x.startswith("| Predictions |"))) - 1] == ""
    by_construction = "calibration intercept and slope are close to 0 and 1 by construction"
    assert (by_construction in text) == (method == "platt")


def test_an_undefined_metric_is_reported_as_undefined(
    stage: tuple[dict[str, Any], Path, Path],
) -> None:
    payload, _, _ = stage
    edited = json.loads(json.dumps(payload))
    edited["borderline"]["before_calibration"]["calibration_slope"] = None
    row = next(
        line
        for line in borderline_report.table_of(edited).splitlines()
        if line.startswith("| Before calibration (diagnostic) |")
    )
    assert row.split(" | ")[4] == "undefined"


def test_the_report_command_writes_from_the_default_file(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(borderline_report, "run", lambda **kwargs: seen.append(kwargs))
    assert borderline_report.main([]) == 0
    assert seen == [{}]


def test_the_stages_are_wired_to_their_inputs_and_outputs() -> None:
    root = Path(__file__).resolve().parents[2]
    stages = yaml.safe_load((root / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    stage = stages["borderline_lightgbm"]
    for dependency in (
        "data/features/borderline.parquet",
        "ml/src/goldenhour/evaluation/ablation.py",
        "ml/src/goldenhour/features/borderline.py",
        "ml/src/goldenhour/models/frozen_variant.py",
        "ml/src/goldenhour/evaluation/calibration.py",
    ):
        assert dependency in stage["deps"]
    relative = borderline_lightgbm.DEFAULT_MODEL_PATH.relative_to(root).as_posix()
    assert stage["outs"] == [relative]
    metrics = borderline_lightgbm.DEFAULT_METRICS_PATH.relative_to(root).as_posix()
    assert stage["metrics"] == [{metrics: {"cache": False}}]
    assert stage["params"] == [
        "seeds",
        "splits.train_years",
        "splits.validation_years",
        "evaluation",
    ]
    report = stages["report_borderline"]
    assert "ml/src/goldenhour/evaluation/stability_report.py" in report["deps"]
    table = borderline_report.DEFAULT_TABLE_PATH.relative_to(root).as_posix()
    assert report["outs"] == [{table: {"cache": False}}]


def test_the_frozen_model_scores_a_later_synthetic_year_through_the_gate(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], Path, Path]
) -> None:
    """As the test run will: both tables' rows of a later year, the run settings, the gate."""
    _, _, model_path = stage
    with model_path.open("rb") as handle:
        frozen = pickle.load(handle)  # noqa: S301 - the test's own synthetic file
    later = [SPLITS.test_years[0]]
    frame = with_borderline(
        read_years(inputs["features"], later), read_years(inputs["borderline"], later)
    )
    risk = variant_risk(
        frozen.frozen.model,
        frame,
        WITH,
        include_borderline=frozen.include_borderline,
        drop_groups=frozen.drop_groups,
    )
    calibrated = gate.calibrate(frozen.frozen.calibrator, risk).values
    assert calibrated.shape == (len(frame),)
    assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))
    flagged = calibrated > frozen.frozen.thresholds["10"].score
    assert 0 < flagged.sum() < len(frame)


def test_the_stage_is_set_up_for_the_committed_primary_model() -> None:
    """ADR-0023, E3: the configuration is the refit's, on its year, budgets and resamples."""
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
    ablation.check_committed(committed, primary, suite.Settings.from_params(params), year)
    assert set(load_allowlist().permitted(include_borderline=True)) - set(
        load_allowlist().permitted()
    )


def test_a_payload_that_is_not_valid_json_leaves_no_frozen_model(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = borderline_lightgbm.point_estimates

    def undefined(*args: Any, **kwargs: Any) -> dict[str, float]:
        return original(*args, **kwargs) | {"brier": float("nan")}

    monkeypatch.setattr(borderline_lightgbm, "point_estimates", undefined)
    with pytest.raises(ValueError, match="not JSON compliant"):
        _run(inputs, tmp_path)
    assert not (tmp_path / "lightgbm_borderline_frozen.pkl").exists()
    assert not (tmp_path / "lightgbm_borderline.json").exists()


def test_the_committed_borderline_is_of_the_committed_primary_model() -> None:
    """The committed run refitted the committed primary model (E3) and compared the model on its
    resamples; the committed table is generated from the committed file."""
    payload = json.loads(borderline_lightgbm.DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    saved = json.loads(PRIMARY_METRICS.read_text(encoding="utf-8"))
    record = json.loads(refit.DEFAULT_RECORD_PATH.read_text(encoding="utf-8"))
    assert payload["configuration"] == COMMITTED_PRIMARY
    assert (payload["year"], payload["bootstrap"]) == (saved["year"], saved["bootstrap"])
    reported = payload["primary"]["metrics"]
    assert reported == {name: saved["primary"]["metrics"][name] for name in reported}
    assert reported["pr_auc"]["estimate"] == record["pr_auc"][record["chosen"]]
    allowlist = load_allowlist()
    added = [
        name
        for name in allowlist.permitted(include_borderline=True)
        if name not in allowlist.permitted()
    ]
    assert payload["features"] == {"primary": len(allowlist.permitted()), "added": added}
    assert len(added) == 5
    assert payload["borderline"]["calibration"]["method"] in borderline_report.METHODS
    assert list(payload["borderline"]["thresholds"]) == ["10", "20", "30"]
    table = borderline_report.DEFAULT_TABLE_PATH.read_text(encoding="utf-8")
    assert table == borderline_report.table_of(payload)
