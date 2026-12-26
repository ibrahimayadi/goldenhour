"""Tests for S3 and S4a (issue #61, ADR-0025, protocol §3).

The stage runs on synthetic data only.
"""

from __future__ import annotations

import ast
import json
import pickle
import re
import shutil
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from goldenhour.eda import load_config as load_eda_config
from goldenhour.evaluation import (
    ablation,
    metrics,
    regime_variants,
    regime_variants_report,
    suite,
)
from goldenhour.evaluation.bootstrap import bootstrap, paired_bootstrap
from goldenhour.evaluation.calibration import Platt, choose_calibrator
from goldenhour.evaluation.lightgbm_validation import DEFAULT_CURVES_PATH as PRIMARY_CURVES
from goldenhour.evaluation.lightgbm_validation import DEFAULT_METRICS_PATH as PRIMARY_METRICS
from goldenhour.evaluation.lightgbm_validation import (
    StageError,
    collisions_at,
    point_estimates,
    priority_levels,
    thresholds,
)
from goldenhour.evaluation.regime_variants import FLAG_MONTHS, REGIME, WITHOUT_REGIME
from goldenhour.evaluation.validation import outcomes, read_years
from goldenhour.evaluation.variants import fit_variant, load_primary, variant_risk
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.models import gate, refit
from goldenhour.models.boosting import load_config as load_boosting_config
from goldenhour.models.frozen_variant import FrozenVariant
from goldenhour.params import load_params
from variant_fixtures import ALLOWLIST, CONFIG, FEATURES, INPUTS, PARAMS, READ, SPLITS, prepare

ROOT = Path(__file__).resolve().parents[2]
SMALL: Allowlist = ALLOWLIST.model_copy(
    update={
        "features": tuple(
            f for f in ALLOWLIST.features if f.name in (*FEATURES, "police_force", "month")
        )
    }
)
"""The analyses' small allowed set, with what the regime is made from."""
SETTINGS = suite.Settings.from_params(PARAMS)
METRICS = ["pr_auc", "roc_auc", "recall_at_10", "recall_at_20", "recall_at_30"]
VARIANTS = [WITHOUT_REGIME, FLAG_MONTHS]
MODEL_FILES = {WITHOUT_REGIME: "no_regime.pkl", FLAG_MONTHS: "flag_months.pkl"}
COMMITTED_PRIMARY = {"trial": 59, "rounds": 646, "weighting": "unweighted", "seed": 0}
"""The primary model's frozen configuration (ADR-0023, E3), as #17's analyses check it."""
ADOPTION = {
    "47": ("Sussex", date(2019, 4, 1)),
    "97": ("Police Scotland", date(2019, 6, 1)),
    "99": ("Police Scotland", date(2019, 6, 1)),
    "31": ("Nottinghamshire", date(2021, 2, 1)),
    "63": ("Dyfed-Powys", date(2023, 6, 1)),
    "1": ("Metropolitan Police", date(2015, 11, 1)),
    "33": ("Leicestershire", date(2024, 4, 1)),
    "5": ("Merseyside", None),
}
"""DfT's dates for the four corrected forces, one that switched before the data, one that switches
in the sealed year, and one that never does. Code 97 is a former force: the feature table has 99."""
FORCES = ["47", "99", "31", "63", "1", "33", "5"]
DFT = {"47": "2019-04", "99": "2019-06", "31": "2021-02", "63": "2023-06"}
FLAG = {"47": "2019-06", "99": "2019-07", "31": "2022-01", "63": "2023-05"}
"""Protocol §3's table of S4a's months, by code, written out here rather than read from the code."""


def expected_regime(table: pd.DataFrame, starts: dict[str, str]) -> np.ndarray[Any, Any]:
    """The regime by comparing ``YYYY-MM`` strings, without the stage's code."""
    start = table["police_force"].map(
        {"1": "2015-11", "33": "2024-04", "5": "9999-12", **starts}  # 5 never switches
    )
    month = table["month"].str.zfill(2)
    return np.asarray(table["collision_year"].astype(str) + "-" + month >= start)


def with_forces(table: pd.DataFrame) -> pd.DataFrame:
    """Give every synthetic collision a force and a month, and the regime DfT's dates give it.

    Months are written as the real feature table has them, without a leading zero. Half of the
    collisions under injury-based reporting become KSI, so the feature is informative.
    """
    generator = np.random.default_rng(2)
    size = len(table)
    out = table.assign(
        police_force=pd.Series(generator.choice(FORCES, size), index=table.index, dtype="string"),
        month=pd.Series(
            [str(m) for m in generator.integers(1, 13, size)], index=table.index, dtype="string"
        ),
    )
    regime = expected_regime(out, DFT)
    return out.assign(
        reporting_regime=regime, ksi=out["ksi"] | (regime & (generator.random(size) < 0.5))
    )


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return prepare(tmp_path_factory.mktemp("regime-inputs"), allowlist=SMALL, extend=with_forces)


def _run(
    inputs: dict[str, Path],
    directory: Path,
    *,
    workers: int = 1,
    params: Any = PARAMS,
    adoption: Any = ADOPTION,
) -> tuple[dict[str, Any], Path, dict[str, Path]]:
    metrics_path = directory / "lightgbm_regime_variants.json"
    model_paths = {name: directory / file for name, file in MODEL_FILES.items()}
    payload = regime_variants.run(
        inputs["features"],
        params=params,
        allowlist=SMALL,
        config=CONFIG,
        adoption=adoption,
        record_path=inputs["record"],
        tuning_path=inputs["tuning"],
        primary_metrics_path=inputs["primary_metrics"],
        primary_curves_path=inputs["primary_curves"],
        metrics_path=metrics_path,
        model_paths=model_paths,
        workers=workers,
    )
    return payload, metrics_path, model_paths


@pytest.fixture(scope="module")
def stage(
    inputs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict[str, Any], Path, dict[str, Path]]:
    return _run(inputs, tmp_path_factory.mktemp("regime"))


@pytest.fixture(scope="module")
def expected(inputs: dict[str, Path]) -> dict[str, Any]:
    """Both variants refitted without the stage, with the regime computed another way."""
    frame = read_years(inputs["features"], READ)
    primary = load_primary(
        PARAMS, CONFIG, record_path=inputs["record"], tuning_path=inputs["tuning"]
    )

    def split(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        later = table["collision_year"].isin(SPLITS.validation_years)
        return table[~later].reset_index(drop=True), table[later].reset_index(drop=True)

    train, validation = split(frame)
    y = outcomes(validation)
    flagged = split(frame.assign(reporting_regime=expected_regime(frame, FLAG)))
    risks = {}
    choices = {}
    for name, (rows, scored), dropped in (
        (WITHOUT_REGIME, (train, validation), ("reporting",)),
        (FLAG_MONTHS, flagged, ()),
    ):
        model = fit_variant(rows, SMALL, primary, drop_groups=dropped)
        risks[name] = variant_risk(model, scored, SMALL, drop_groups=dropped)
        calibration = PARAMS.evaluation.calibration
        choices[name] = choose_calibrator(
            y,
            risks[name],
            folds=calibration.cv_folds,
            seed=PARAMS.seeds[0],
            epsilon=calibration.probability_epsilon,
        )
    return {
        "y": y,
        "train": train,
        "validation": {WITHOUT_REGIME: validation, FLAG_MONTHS: flagged[1]},
        "reference": variant_risk(fit_variant(train, SMALL, primary), validation, SMALL).values,
        "risks": risks,
        "choices": choices,
    }


def _copy_inputs(inputs: dict[str, Path], directory: Path) -> dict[str, Path]:
    copies = {key: directory / inputs[key].name for key in (*INPUTS, "primary_curves")}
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


def _nothing_written(directory: Path) -> bool:
    outputs = [*MODEL_FILES.values(), "lightgbm_regime_variants.json"]
    return not any((directory / name).exists() for name in outputs)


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
    assert calls == [(inputs["features"], {"filters": [("collision_year", "in", READ)]})]
    assert not {*SPLITS.test_years, *SPLITS.drift_years} & set(READ)


def test_the_primary_is_the_frozen_primary_with_its_published_estimates(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], Path, dict[str, Path]]
) -> None:
    payload, _, _ = stage
    committed = json.loads(inputs["primary_metrics"].read_text(encoding="utf-8"))
    (first,) = [entry for entry in committed["by_seed"] if entry["seed"] == PARAMS.seeds[0]]
    curves = json.loads(inputs["primary_curves"].read_text(encoding="utf-8"))
    assert payload["primary"] == {
        "features": len(SMALL.permitted()),
        "metrics": {name: committed["primary"]["metrics"][name] for name in METRICS},
        "point_estimates": first["metrics"],
        "before_calibration": first["before_calibration"],
        "calibration_curve": curves["calibration_curve"]["lightgbm"],
        "net_benefit": curves["decision_curve"]["lightgbm"],
    }
    assert payload["decision_thresholds"] == curves["decision_curve"]["thresholds"]
    assert payload["bootstrap"] == committed["bootstrap"]
    assert payload["configuration"]["seed"] == PARAMS.seeds[0]


def test_the_header_counts_the_validation_year_and_the_training_rows(
    stage: tuple[dict[str, Any], Path, dict[str, Path]], expected: dict[str, Any]
) -> None:
    payload, _, _ = stage
    y = expected["y"]
    assert [payload["year"]] == list(SPLITS.validation_years)
    assert (payload["collisions"], payload["ksi"]) == (y.size, int(y.sum()))
    assert payload["train_years"] == list(SPLITS.train_years)
    assert payload["train_collisions"] == len(expected["train"])
    assert payload["budgets"] == list(SETTINGS.budgets)


def test_s3_leaves_out_the_regime_alone_and_s4a_leaves_out_nothing(
    stage: tuple[dict[str, Any], Path, dict[str, Path]],
) -> None:
    payload, _, model_paths = stage
    variants = payload["variants"]
    assert list(variants) == VARIANTS
    assert variants[WITHOUT_REGIME]["dropped_groups"] == ["reporting"]
    assert variants[FLAG_MONTHS]["dropped_groups"] == []
    every = SMALL.permitted()
    columns = {}
    for name, path in model_paths.items():
        frozen = pickle.loads(path.read_bytes())  # noqa: S301 - the test's own synthetic file
        columns[name] = list(frozen.frozen.model.columns_)
        assert variants[name]["features"] == len(columns[name])
    assert columns[FLAG_MONTHS] == list(every)
    assert columns[WITHOUT_REGIME] == [name for name in every if name != REGIME]


def test_the_allowlist_s_reporting_group_is_the_regime_alone() -> None:
    """So S3 removes one feature, and the police force stays (ADR-0025)."""
    allowlist = load_allowlist()
    kept = allowlist.permitted(drop_groups=(ablation.S3_GROUP,))
    assert set(allowlist.permitted()) - set(kept) == {REGIME}
    assert "police_force" in kept


@pytest.mark.parametrize("name", VARIANTS)
def test_each_variant_is_the_shared_fit_compared_with_the_primary_on_its_resamples(
    stage: tuple[dict[str, Any], Path, dict[str, Path]], expected: dict[str, Any], name: str
) -> None:
    payload, _, _ = stage
    y, score = expected["y"], expected["risks"][name].values
    entry = payload["variants"][name]
    ranking = suite.ranking_metrics(SETTINGS.budgets)
    common = {
        "resamples": SETTINGS.resamples,
        "confidence": SETTINGS.confidence,
        "seed": SETTINGS.seed,
    }
    assert list(entry["metrics"]) == list(entry["minus_primary"]) == METRICS
    for metric in METRICS:
        assert entry["metrics"][metric] == asdict(bootstrap(ranking[metric], y, score, **common))
        difference = paired_bootstrap(ranking[metric], y, score, expected["reference"], **common)
        assert entry["minus_primary"][metric] == asdict(difference)
    assert not np.array_equal(score, expected["reference"]), "the change must change the scores"


@pytest.mark.parametrize("name", VARIANTS)
def test_each_calibrator_and_its_thresholds_follow_the_primary_model_s_rules(
    stage: tuple[dict[str, Any], Path, dict[str, Path]], expected: dict[str, Any], name: str
) -> None:
    payload, _, _ = stage
    choice, risk, y = expected["choices"][name], expected["risks"][name], expected["y"]
    entry = payload["variants"][name]
    assert entry["calibration"] == {
        "method": choice.method,
        "platt_log_loss": choice.platt_log_loss,
        "isotonic_log_loss": choice.isotonic_log_loss,
    }
    predictions = suite.Predictions(score=risk.values, calibrated=choice.cross_fitted)
    assert entry["point_estimates"] == point_estimates(y, predictions, SETTINGS)
    assert entry["before_calibration"] == suite.point_estimates(y, risk.values, SETTINGS)
    curve = metrics.calibration_curve(y, choice.cross_fitted, PARAMS.evaluation.calibration_bins)
    assert entry["calibration_curve"] == {
        "count": curve.count.tolist(),
        "predicted": curve.predicted.tolist(),
        "observed": curve.observed.tolist(),
    }
    grid = payload["decision_thresholds"]
    assert entry["net_benefit"] == metrics.decision_curve(y, choice.cross_fitted, grid).tolist()
    assert len(entry["net_benefit"]) == len(grid)
    cutoffs = thresholds(choice.calibrator, risk, PARAMS.evaluation.alert_budgets)
    at = collisions_at(choice.calibrator, risk, cutoffs)
    assert entry["thresholds"] == {
        budget: {
            "score": cut.score,
            "tied_fraction": cut.tied_fraction,
            "collisions_at_cutoff": at[budget],
        }
        for budget, cut in cutoffs.items()
    }
    assert payload["priority_levels"] == priority_levels(PARAMS)


@pytest.mark.parametrize("name", VARIANTS)
def test_each_frozen_model_scores_a_later_synthetic_year_as_it_was_fitted(
    inputs: dict[str, Path],
    stage: tuple[dict[str, Any], Path, dict[str, Path]],
    expected: dict[str, Any],
    name: str,
) -> None:
    """As the test run will: the frozen model, its own run settings, the gate."""
    payload, _, model_paths = stage
    frozen = pickle.loads(model_paths[name].read_bytes())  # noqa: S301 - synthetic, as above
    assert isinstance(frozen, FrozenVariant)
    dropped = ("reporting",) if name == WITHOUT_REGIME else ()
    assert (frozen.name, frozen.include_borderline, frozen.drop_groups) == (name, False, dropped)
    assert frozen.frozen.seed == PARAMS.seeds[0]

    def score(frame: pd.DataFrame) -> gate.Risk:
        return variant_risk(
            frozen.frozen.model,
            frame,
            SMALL,
            include_borderline=frozen.include_borderline,
            drop_groups=frozen.drop_groups,
        )

    risk = score(expected["validation"][name])
    np.testing.assert_array_equal(risk.values, expected["risks"][name].values)
    np.testing.assert_array_equal(
        gate.calibrate(frozen.frozen.calibrator, risk).values,
        gate.calibrate(expected["choices"][name].calibrator, expected["risks"][name]).values,
    )
    saved = payload["variants"][name]["thresholds"]
    assert {budget: asdict(cut) for budget, cut in frozen.frozen.thresholds.items()} == {
        budget: {"score": cut["score"], "tied_fraction": cut["tied_fraction"]}
        for budget, cut in saved.items()
    }
    assert frozen.priority_levels == payload["priority_levels"]
    assert (frozen.lightgbm_version, frozen.sklearn_version) == (
        payload["versions"]["lightgbm"],
        payload["versions"]["scikit-learn"],
    )
    later = read_years(inputs["features"], [SPLITS.test_years[0]])
    calibrated = gate.calibrate(frozen.frozen.calibrator, score(later)).values
    assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))
    assert 0 < (calibrated > frozen.frozen.thresholds["10"].score).sum() < len(later)


def test_dft_s_dates_give_the_feature_and_the_months_change_only_the_four_forces(
    inputs: dict[str, Path],
) -> None:
    frame = read_years(inputs["features"], READ)
    months = PARAMS.sensitivity.adoption_dates.evidence_months()
    np.testing.assert_array_equal(regime_variants.regime_of(frame, ADOPTION), frame[REGIME])
    flagged, changed = regime_variants.with_flag_regime(frame, ADOPTION, months)
    np.testing.assert_array_equal(flagged[REGIME], expected_regime(frame, FLAG))
    np.testing.assert_array_equal(changed, flagged[REGIME] != frame[REGIME])
    assert flagged[REGIME].dtype == frame[REGIME].dtype
    pd.testing.assert_frame_equal(flagged.drop(columns=REGIME), frame.drop(columns=REGIME))
    month = frame["collision_year"].astype(str) + "-" + frame["month"].str.zfill(2)
    windows = {
        "47": ("2019-04", "2019-06"),
        "99": ("2019-06", "2019-07"),
        "31": ("2021-02", "2022-01"),
        "63": ("2023-05", "2023-06"),
    }
    inside = np.zeros(len(frame), dtype=bool)
    for code, (start, end) in windows.items():
        own = (frame["police_force"] == code) & (month >= start) & (month < end)
        assert own.any()
        inside |= own.to_numpy()
        # Dyfed-Powys's flag switched a month before DfT's date, the others' after it.
        assert set(flagged.loc[own, REGIME]) == {code == "63"}
    np.testing.assert_array_equal(changed, inside)


def test_the_output_counts_each_force_s_changed_collisions(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], Path, dict[str, Path]]
) -> None:
    payload, _, _ = stage
    frame = read_years(inputs["features"], READ)
    changed = expected_regime(frame, FLAG) != expected_regime(frame, DFT)
    later = frame["collision_year"].isin(SPLITS.validation_years)
    names = {"47": "Sussex", "99": "Police Scotland", "31": "Nottinghamshire", "63": "Dyfed-Powys"}
    assert payload["flag_switch_months"] == {
        force: {
            "dft_month": DFT[code],
            "flag_switch_month": FLAG[code],
            "train_collisions": int((changed & ~later & (frame["police_force"] == code)).sum()),
            "validation_collisions": int((changed & later & (frame["police_force"] == code)).sum()),
        }
        for code, force in names.items()
    }
    counted = sum(
        entry["train_collisions"] + entry["validation_collisions"]
        for entry in payload["flag_switch_months"].values()
    )
    assert counted == changed.sum() > 0


def test_a_force_s_month_replaces_its_date_under_every_code() -> None:
    months = PARAMS.sensitivity.adoption_dates.evidence_months()
    replaced = regime_variants.with_flag_months(ADOPTION, months)
    assert replaced["97"] == replaced["99"] == ("Police Scotland", date(2019, 7, 1))
    kept = {code: ADOPTION[code] for code in ("1", "33", "5")}
    assert {code: replaced[code] for code in kept} == kept
    assert list(replaced) == list(ADOPTION)


@pytest.mark.parametrize(
    ("months", "message"),
    [
        ({"Kent": "2021-01"}, "Kent has no DfT date"),
        ({"Merseyside": "2021-01"}, "Merseyside has no DfT date"),
        ({"Sussex": "2019-04"}, "is DfT's own date"),
    ],
)
def test_a_month_that_replaces_nothing_is_refused(months: dict[str, str], message: str) -> None:
    with pytest.raises(StageError, match=message):
        regime_variants.with_flag_months(ADOPTION, months)


def test_a_table_whose_regime_is_not_dft_s_stops_the_stage(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    """DfT's dates one month off for a force S4a does not touch: the months would not be the only
    change."""
    adoption = {**ADOPTION, "5": ("Merseyside", date(2023, 12, 1))}
    with pytest.raises(StageError, match="is not the feature table's"):
        _run(inputs, tmp_path, adoption=adoption)
    assert _nothing_written(tmp_path)


def test_a_month_that_changes_no_collision_stops_the_stage(inputs: dict[str, Path]) -> None:
    frame = read_years(inputs["features"], READ)
    frame = frame[frame["police_force"] != "63"].reset_index(drop=True)
    months = PARAMS.sensitivity.adoption_dates.evidence_months()
    _, changed = regime_variants.with_flag_regime(frame, ADOPTION, months)
    (year,) = SPLITS.validation_years
    with pytest.raises(StageError, match="Dyfed-Powys's flag-derived switch month changes no"):
        regime_variants.changes_by_force(frame, changed, ADOPTION, months, year)


@pytest.mark.parametrize("missing", ["calibration", "thresholds", "seed"])
def test_the_stage_runs_only_after_the_primary_model_is_frozen(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    """Protocol §3: refused before any data is read."""
    copies = _copy_inputs(inputs, tmp_path)

    def unfreeze(saved: dict[str, Any]) -> None:
        first = saved["by_seed"][0]
        if missing == "seed":
            saved["by_seed"].remove(first)
        else:
            first[missing] = {}

    _edit_json(copies["primary_metrics"], unfreeze)
    _refuse_reads(monkeypatch)
    with pytest.raises(StageError, match="the primary model is not frozen"):
        _run({**inputs, **copies}, tmp_path)


@pytest.mark.parametrize("changed", ["year", "seed", "thresholds"])
def test_primary_curves_that_are_not_the_variants_are_refused_before_any_read(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    copies = _copy_inputs(inputs, tmp_path)

    def change(curves: dict[str, Any]) -> None:
        if changed == "thresholds":
            curves["decision_curve"]["thresholds"][0] += 0.01
        else:
            curves[changed] += 1

    _edit_json(copies["primary_curves"], change)
    _refuse_reads(monkeypatch)
    with pytest.raises(StageError, match=r"lightgbm_curves\.json is of another"):
        _run({**inputs, **copies}, tmp_path)


def test_a_constant_model_stops_the_stage(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = regime_variants.choose_calibrator

    def constant(*args: Any, **kwargs: Any) -> Any:
        return replace(original(*args, **kwargs), method="constant")

    monkeypatch.setattr(regime_variants, "choose_calibrator", constant)
    with pytest.raises(StageError, match="the model without_regime is constant"):
        _run(inputs, tmp_path)
    assert _nothing_written(tmp_path)


def test_a_calibrator_that_reverses_the_ranking_stops_the_stage(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = regime_variants.choose_calibrator

    def reversing(*args: Any, **kwargs: Any) -> Any:
        reverse = Platt(intercept=0.0, slope=-1.0, epsilon=1e-6)
        return replace(original(*args, **kwargs), method="platt", calibrator=reverse)

    monkeypatch.setattr(regime_variants, "choose_calibrator", reversing)
    with pytest.raises(RuntimeError, match="reverses the ranking"):
        _run(inputs, tmp_path)
    assert _nothing_written(tmp_path)


def test_a_payload_that_is_not_valid_json_leaves_no_frozen_model(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = regime_variants.point_estimates

    def undefined(*args: Any, **kwargs: Any) -> dict[str, float]:
        return original(*args, **kwargs) | {"brier": float("nan")}

    monkeypatch.setattr(regime_variants, "point_estimates", undefined)
    with pytest.raises(ValueError, match="not JSON compliant"):
        _run(inputs, tmp_path)
    assert _nothing_written(tmp_path)


def test_a_primary_refit_that_differs_from_the_record_stops_the_stage(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    copies = _copy_inputs(inputs, tmp_path)

    def shift(record: dict[str, Any]) -> None:
        record["pr_auc"][record["chosen"]] += 1e-12

    _edit_json(copies["record"], shift)
    with pytest.raises(StageError, match="is not the refit's"):
        _run({**inputs, **copies}, tmp_path)
    assert _nothing_written(tmp_path)


def test_primary_intervals_that_differ_from_the_committed_ones_stop_the_stage(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    copies = _copy_inputs(inputs, tmp_path)

    def shift(saved: dict[str, Any]) -> None:
        saved["primary"]["metrics"]["recall_at_20"]["lower"] += 1e-12

    _edit_json(copies["primary_metrics"], shift)
    with pytest.raises(StageError, match="recall_at_20 interval"):
        _run({**inputs, **copies}, tmp_path)
    assert _nothing_written(tmp_path)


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
    inputs: dict[str, Path], stage: tuple[dict[str, Any], Path, dict[str, Path]], tmp_path: Path
) -> None:
    _, first, models = stage
    _, second, again = _run(inputs, tmp_path, workers=2)
    assert second.read_bytes() == first.read_bytes()
    assert {name: path.read_bytes() for name, path in again.items()} == {
        name: path.read_bytes() for name, path in models.items()
    }


def test_the_command_runs_the_stage_with_dft_s_dates(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(features: Path, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs, features=features)
        return {}

    class Loaded:
        adoption = ADOPTION

    monkeypatch.setattr(regime_variants, "run", fake)
    monkeypatch.setattr(regime_variants, "read_codebook", lambda: "guide")
    monkeypatch.setattr(regime_variants, "load_forces", lambda *paths: Loaded)
    assert regime_variants.main(["--features", "f.parquet", "--workers", "3"]) == 0
    assert (seen["features"], seen["workers"]) == (Path("f.parquet"), 3)
    assert seen["adoption"] is ADOPTION
    assert "reporting_regime" in seen["allowlist"].permitted()


def _cells(values: Any, decimals: int = 3) -> str:
    return " | ".join(regime_variants_report._interval(values[name], decimals) for name in METRICS)


def test_the_table_comes_from_the_metrics_file_alone(
    stage: tuple[dict[str, Any], Path, dict[str, Path]], tmp_path: Path
) -> None:
    payload, metrics_path, _ = stage
    path = regime_variants_report.run(metrics_path=metrics_path, table_path=tmp_path / "t.md")
    text = path.read_text(encoding="utf-8")
    assert text == regime_variants_report.table_of(payload)
    lines = text.splitlines()
    assert all(line == line.rstrip() for line in lines), "a line ends in whitespace"
    variants = payload["variants"]
    assert f"| The primary model | {_cells(payload['primary']['metrics'])} |" in lines
    for short, label, name in (
        ("S3", "S3, without the regime", WITHOUT_REGIME),
        ("S4a", "S4a, flag-derived switch months", FLAG_MONTHS),
    ):
        entry = variants[name]
        assert f"| {label} | {_cells(entry['metrics'])} |" in lines
        assert f"| {short} minus the primary | {_cells(entry['minus_primary'], 4)} |" in lines
        for budget, cut in entry["thresholds"].items():
            assert (
                f"| {label} | {budget}% | {cut['score']:.3f} | {cut['collisions_at_cutoff']:,} | "
                f"{cut['tied_fraction']:.3f} |"
            ) in lines
    for force, entry in payload["flag_switch_months"].items():
        assert (
            f"| {force} | {entry['dft_month']} | {entry['flag_switch_month']} | "
            f"{entry['train_collisions']:,} | {entry['validation_collisions']:,} |"
        ) in lines
    totals = [
        sum(entry[part] for entry in payload["flag_switch_months"].values())
        for part in ("train_collisions", "validation_collisions")
    ]
    assert f"| All | | | {totals[0]:,} | {totals[1]:,} |" in lines


def test_the_table_gives_every_other_metric_of_the_protocol(
    stage: tuple[dict[str, Any], Path, dict[str, Path]],
) -> None:
    payload, _, _ = stage
    lines = regime_variants_report.table_of(payload).splitlines()
    models = [payload["primary"], *(payload["variants"][name] for name in VARIANTS)]
    calibrated = {
        "Brier score": "brier",
        "Log loss": "log_loss",
        "Calibration intercept": "calibration_intercept",
        "Calibration slope": "calibration_slope",
        "ECE": "ece",
    }
    rows = [
        (f"Precision at {budget}%", "point_estimates", f"precision_at_{budget}")
        for budget in (10, 20, 30)
    ]
    rows += [(label, "point_estimates", key) for label, key in calibrated.items()]
    rows += [
        (f"{label}, before calibration", "before_calibration", key)
        for label, key in calibrated.items()
    ]
    for label, part, key in rows:
        values = " | ".join(f"{round(model[part][key], 4) + 0.0:.4f}" for model in models)
        assert f"| {label} | {values} |" in lines
    shown = {key for _, _, key in rows} | set(METRICS)
    assert shown == set(payload["primary"]["point_estimates"]), "a metric of §6 is missing"
    # §6's two curves: every bin, and every fifth threshold of the grid.
    curves = [model["calibration_curve"] for model in models]
    for index in range(PARAMS.evaluation.calibration_bins):
        cells = " | ".join(
            f"{curve['predicted'][index]:.3f} / {curve['observed'][index]:.3f}" for curve in curves
        )
        assert f"| {index + 1} | {cells} |" in lines
    grid = payload["decision_thresholds"]
    for index in range(0, len(grid), 5):
        cells = " | ".join(f"{round(m['net_benefit'][index], 4) + 0.0:.4f}" for m in models)
        assert f"| {round(grid[index] * 100)}% | {cells} |" in lines


def test_a_model_with_fewer_bins_leaves_the_others_empty(
    stage: tuple[dict[str, Any], Path, dict[str, Path]],
) -> None:
    """Tied predictions share a bin, so isotonic regression can give fewer than ten."""
    payload, _, _ = stage
    edited = json.loads(json.dumps(payload))
    curve = edited["variants"][FLAG_MONTHS]["calibration_curve"]
    for values in curve.values():
        values.pop()
    (last,) = [
        line
        for line in regime_variants_report.table_of(edited).splitlines()
        if line.startswith(f"| {PARAMS.evaluation.calibration_bins} | ")
    ]
    assert last.split(" | ")[3] == "none |"


def test_the_table_states_the_protocol_s_limits(
    stage: tuple[dict[str, Any], Path, dict[str, Path]],
) -> None:
    payload, _, _ = stage
    text = regime_variants_report.table_of(payload)
    majority = load_eda_config().injury_based_majority
    for sentence in (
        "Recorded KSI reflects both how severe a collision was and how its police force records",
        "The months are flag-derived switch months, never verified adoption dates.",
        "a roll-out can be gradual, and records can be entered late.",
        f"* The majority threshold, {majority}, is a convention, fixed before any model.",
        "* The resolution is one month.",
        "* Only these four forces are corrected. Every other force keeps DfT's date",
        "S4a will show only what training with these months changes.",
        "S3 does not remove recording practice from the model. The police force stays",
        "not automatically a better identification of severe injuries",
        "without a significance claim (protocol §7)",
        "so they are likely too narrow",
        "Neither analysis changes the primary model or any development decision.",
        "scored on 2024 only in the single test run, and S3 on 2025 too (protocol §10).",
    ):
        assert sentence in text, sentence
    changed = payload["flag_switch_months"]["Dyfed-Powys"]["validation_collisions"]
    assert f"the inputs of {changed} collisions of 2023 (Dyfed-Powys), and the month" in text
    assert "both variants inherit it" in text
    assert "evidence" not in text
    assert len(payload["flag_switch_months"]) == 4


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_the_table_names_each_calibrator_and_the_other(
    stage: tuple[dict[str, Any], Path, dict[str, Path]], method: str
) -> None:
    payload, _, _ = stage
    edited = json.loads(json.dumps(payload))
    names = {"platt": "Platt scaling", "isotonic": "isotonic regression"}
    (other,) = (name for name in names if name != method)
    edited["variants"][FLAG_MONTHS]["calibration"]["method"] = method
    losses = edited["variants"][FLAG_MONTHS]["calibration"]
    assert (
        f"* S4a, flag-derived switch months: {names[method]}, whose pooled cross-fitted log loss "
        f"was {losses[f'{method}_log_loss']:.5f}, against {losses[f'{other}_log_loss']:.5f} for "
        f"{names[other]}."
    ) in regime_variants_report.table_of(edited).splitlines()


def test_an_undefined_metric_is_reported_as_undefined(
    stage: tuple[dict[str, Any], Path, dict[str, Path]],
) -> None:
    payload, _, _ = stage
    edited = json.loads(json.dumps(payload))
    edited["variants"][WITHOUT_REGIME]["before_calibration"]["calibration_slope"] = None
    (row,) = [
        line
        for line in regime_variants_report.table_of(edited).splitlines()
        if line.startswith("| Calibration slope, before calibration |")
    ]
    assert row.split(" | ")[2] == "undefined"


def test_the_report_command_writes_from_the_default_file(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(regime_variants_report, "run", lambda **kwargs: seen.append(kwargs))
    assert regime_variants_report.main([]) == 0
    assert seen == [{}]


def _stages() -> dict[str, dict[str, Any]]:
    stages: dict[str, dict[str, Any]] = yaml.safe_load(
        (ROOT / "dvc.yaml").read_text(encoding="utf-8")
    )["stages"]
    return stages


def _outputs(stage: dict[str, Any]) -> set[str]:
    listed = [*stage.get("outs", []), *stage.get("metrics", []), *stage.get("plots", [])]
    return {out if isinstance(out, str) else next(iter(out)) for out in listed}


def _downstream(stages: dict[str, dict[str, Any]], name: str) -> set[str]:
    """Every stage that depends on ``name``'s outputs, directly or through others."""
    found: set[str] = set()
    outputs = _outputs(stages[name])
    while True:
        new = {
            other
            for other, stage in stages.items()
            if other not in found
            and any(
                dep == out or dep.startswith(f"{out}/") for dep in stage["deps"] for out in outputs
            )
        }
        if not new:
            return found
        found |= new
        outputs |= {out for other in new for out in _outputs(stages[other])}


def test_no_development_stage_depends_on_a_sensitivity_analysis() -> None:
    """Protocol §3: nothing but its own table reads what S3 and S4a write."""
    stages = _stages()
    assert _downstream(stages, "regime_variants_lightgbm") == {"report_regime_variants"}
    # The walk finds real dependants: the tuning reaches the analyses through the refit.
    assert "regime_variants_lightgbm" in _downstream(stages, "tune_lightgbm")


def test_the_sensitivity_analyses_run_after_the_primary_model_is_frozen() -> None:
    stages = _stages()
    assert "models/lightgbm_frozen.pkl" in _outputs(stages["validate_lightgbm"])
    assert "regime_variants_lightgbm" in _downstream(stages, "validate_lightgbm")


def test_only_the_stage_its_table_and_four_other_tools_name_the_sensitivity_outputs() -> None:
    """The same rule in the code. The release tool lists the files a release publishes, the registry
    the versions merged, and the test run's approval the files it freezes. The test run's rehearsal
    compares S3 with its published metrics (ADR-0028). None is a stage's input, so none can reach
    development."""
    names = [
        regime_variants.DEFAULT_METRICS_PATH.stem,
        *(path.stem for path in regime_variants.DEFAULT_MODEL_PATHS.values()),
    ]
    found = {
        path.name
        for path in (ROOT / "ml" / "src").rglob("*.py")
        if any(name in path.read_text(encoding="utf-8") for name in names)
    }
    others = {"release_assets.py", "registry.py", "approval.py", "rehearse.py"}
    assert found == {"regime_variants.py", "regime_variants_report.py"} | others
    deps = {dep for stage in _stages().values() for dep in stage["deps"]}
    assert not others & {Path(dep).name for dep in deps}
    # The registry's file holds both models' metrics on 2023: no stage may read it, and only the
    # tracking command, which is not a stage, may import the module that names it.
    assert not {"models", "models/registry.json"} & deps
    module = "ml/src/goldenhour/models/registry.py"
    package = ROOT / "ml" / "src" / "goldenhour"
    importers = {path.name for path in package.rglob("*.py") if module in _imports(path)}
    assert importers == {"tracking.py"}
    assert "ml/src/goldenhour/tracking.py" not in deps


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


def test_only_the_table_imports_the_sensitivity_stage() -> None:
    """A module could read the results through this one's paths, without naming a file."""
    stage = "ml/src/goldenhour/evaluation/regime_variants.py"
    table = "ml/src/goldenhour/evaluation/regime_variants_report.py"
    sources = {
        path.relative_to(ROOT).as_posix(): _imports(path)
        for path in (ROOT / "ml" / "src").rglob("*.py")
    }
    assert {path for path, imported in sources.items() if stage in imported} == {table}
    assert not [path for path, imported in sources.items() if table in imported]


@pytest.mark.parametrize(
    ("stage", "module"),
    [
        ("regime_variants_lightgbm", "regime_variants"),
        ("report_regime_variants", "regime_variants_report"),
    ],
)
def test_each_stage_depends_on_every_module_it_imports(stage: str, module: str) -> None:
    path = f"ml/src/goldenhour/evaluation/{module}.py"
    assert _imports(ROOT / path) | {path} <= set(_stages()[stage]["deps"])


S4B_CALLERS = {"test_run/shifts.py"}
"""The one module that may use S4b's date offsets: the test run's (protocol §3 and §10, ADR-0025 and
ADR-0028). ``params.py`` defines the offsets."""


def test_nothing_but_the_test_run_performs_s4b() -> None:
    """S4b shifts the test-year switchers' dates by the offsets in ``params.yaml``, only inside the
    authorised test run. No other module and no stage may use them."""
    uses = re.compile(r"\bshifts\(|\b(?:min|max)_shift_months\b")
    package = ROOT / "ml" / "src" / "goldenhour"
    found = {
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if uses.search(path.read_text(encoding="utf-8"))
    }
    assert found == {"params.py"} | S4B_CALLERS
    allowed = "sensitivity.adoption_dates.evidence_switch_months"
    for name, stage in _stages().items():
        used = [
            param
            for param in stage.get("params", [])
            if isinstance(param, dict) or param.startswith("sensitivity")
        ]
        expected = [allowed] if name == "regime_variants_lightgbm" else []
        assert used == expected, f"{name} depends on S4's settings: {used}"


def test_the_stages_are_wired_to_their_inputs_and_outputs() -> None:
    stages = _stages()
    stage = stages["regime_variants_lightgbm"]
    for dependency in (
        "data/features/collisions.parquet",
        "data/reference/reporting_systems.csv",
        "data/raw/data-guide.xlsx",
        "ml/configs/reporting_systems.yaml",
        "ml/configs/codebook.yaml",
        "ml/configs/features_allowlist.yaml",
        "ml/configs/lightgbm.yaml",
        "reports/metrics/lightgbm.json",
        "reports/metrics/lightgbm_tuning.json",
        "reports/metrics/lightgbm_validation.json",
        "reports/metrics/lightgbm_curves.json",
        "uv.lock",
    ):
        assert dependency in stage["deps"]
    models = [path.relative_to(ROOT).as_posix() for path in _default_models()]
    assert stage["outs"] == models
    metrics_file = regime_variants.DEFAULT_METRICS_PATH.relative_to(ROOT).as_posix()
    assert stage["metrics"] == [{metrics_file: {"cache": False}}]
    assert stage["params"] == [
        "seeds",
        "splits.train_years",
        "splits.validation_years",
        "evaluation",
        "sensitivity.adoption_dates.evidence_switch_months",
    ]
    report = stages["report_regime_variants"]
    assert metrics_file in report["deps"]
    table = regime_variants_report.DEFAULT_TABLE_PATH.relative_to(ROOT).as_posix()
    assert report["outs"] == [{table: {"cache": False}}]


def _default_models() -> list[Path]:
    return [regime_variants.DEFAULT_MODEL_PATHS[name] for name in VARIANTS]


def test_the_stage_is_set_up_for_the_committed_primary_model() -> None:
    """The configuration is the refit's, and the primary model is frozen on 2023."""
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
    published = regime_variants.published_estimates(committed, primary.seed)
    curves = json.loads(PRIMARY_CURVES.read_text(encoding="utf-8"))
    regime_variants.published_curves(curves, year=year, seed=primary.seed, params=params)
    pr_auc = committed["primary"]["metrics"]["pr_auc"]["estimate"]
    assert published["point_estimates"]["pr_auc"] == pr_auc
    assert params.sensitivity.adoption_dates.evidence_months() == {
        ADOPTION[code][0]: month for code, month in FLAG.items()
    }


def test_the_committed_outputs_are_of_the_committed_primary_model_and_the_eda_s_months() -> None:
    """The committed run refitted the committed primary model on its resamples; the regime changes
    for the collisions the EDA found, counted from the same population; and the committed table is
    generated from the committed file."""
    payload = json.loads(regime_variants.DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    saved = json.loads(PRIMARY_METRICS.read_text(encoding="utf-8"))
    record = json.loads(refit.DEFAULT_RECORD_PATH.read_text(encoding="utf-8"))
    assert payload["configuration"] == COMMITTED_PRIMARY
    assert (payload["year"], payload["bootstrap"]) == (saved["year"], saved["bootstrap"])
    assert (payload["collisions"], payload["ksi"]) == (saved["collisions"], saved["ksi"])
    reported = payload["primary"]["metrics"]
    assert reported == {name: saved["primary"]["metrics"][name] for name in METRICS}
    assert reported["pr_auc"]["estimate"] == record["pr_auc"][record["chosen"]]
    allowlist = load_allowlist()
    every = len(allowlist.permitted())
    counts = [
        payload["primary"]["features"],
        *(e["features"] for e in payload["variants"].values()),
    ]
    assert counts == [every, every - 1, every]
    eda = json.loads((ROOT / "reports" / "metrics" / "eda.json").read_text(encoding="utf-8"))
    mismatches = {row["force"]: row for row in eda["switch_month_mismatches"]}
    assert set(payload["flag_switch_months"]) == set(mismatches)
    for force, entry in payload["flag_switch_months"].items():
        row = mismatches[force]
        later = int(row["first_month"][:4]) == payload["year"]
        expected = (0, row["collisions"]) if later else (row["collisions"], 0)
        assert (entry["train_collisions"], entry["validation_collisions"]) == expected, force
    table = regime_variants_report.DEFAULT_TABLE_PATH.read_text(encoding="utf-8")
    assert table == regime_variants_report.table_of(payload)
