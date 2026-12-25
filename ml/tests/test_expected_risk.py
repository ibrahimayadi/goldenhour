"""Tests for the spatial layer's expected risks (issue #20, ADR-0027). Synthetic data only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from goldenhour.evaluation import metrics, variants
from goldenhour.evaluation.lightgbm_validation import StageError
from goldenhour.features.allowlist import LeakageError
from goldenhour.models import gate
from goldenhour.params import load_params
from goldenhour.spatial import authority_report, excess, expected_risk
from goldenhour.spatial.expected_risk import (
    AUTHORITY,
    LEFT_OUT,
    assign_folds,
    matched,
    without_country,
)
from variant_fixtures import ALLOWLIST, CONFIG, FEATURES, PARAMS, READ, SPLITS, prepare

ROOT = Path(__file__).resolve().parents[2]
SPATIAL = expected_risk.load_spatial_config()
EPSILON = PARAMS.evaluation.calibration.probability_epsilon
LOCATION = {f.name for f in ALLOWLIST.features if f.group == "location"}
WITH_PLACES = ALLOWLIST.model_copy(
    update={
        "features": tuple(
            f for f in ALLOWLIST.features if f.name in {*FEATURES, *LOCATION, *LEFT_OUT}
        ),
    }
)
CODES = [f"E{number:08d}" for number in range(1, 13)]
(YEAR,) = SPLITS.validation_years


def _with_places(table: pd.DataFrame) -> pd.DataFrame:
    """The fixtures' collisions in twelve authorities of unequal size, a few without one."""
    rng = np.random.default_rng(5)
    shares = np.arange(1, len(CODES) + 1, dtype=float)
    codes = rng.choice([*CODES, "-1"], len(table), p=[*(0.98 * shares / shares.sum()), 0.02])
    return table.assign(
        longitude=rng.normal(-1.5, 1.0, len(table)),
        police_force=pd.Series(rng.choice(["1", "20"], len(table)), dtype="string").to_numpy(),
        local_authority=pd.Series(codes, index=table.index, dtype="string"),
        # As in the data: missing for the "country" of the last authorities.
        trunk_road_flag=pd.Series(
            np.where(np.isin(codes, CODES[8:]), "-1", rng.choice(["1", "2"], len(table))),
            index=table.index,
            dtype="string",
        ),
    )


@pytest.fixture(scope="module")
def paths(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return prepare(tmp_path_factory.mktemp("expected"), allowlist=WITH_PLACES, extend=_with_places)


def _run(paths: dict[str, Path], directory: Path, **changes: Any) -> tuple[Any, pd.DataFrame]:
    arguments: dict[str, Any] = {
        "params": PARAMS,
        "allowlist": WITH_PLACES,
        "config": CONFIG,
        "spatial": SPATIAL,
        "record_path": paths["record"],
        "tuning_path": paths["tuning"],
        "predictions_path": directory / "new" / "expected_risk.parquet",
        "metrics_path": directory / "new" / "expected_risk.json",
    } | changes
    features = arguments.pop("features_path", paths["features"])
    payload = expected_risk.run(features, **arguments)
    return payload, pd.read_parquet(arguments["predictions_path"])


@pytest.fixture(scope="module")
def stage(
    paths: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> tuple[Any, pd.DataFrame]:
    return _run(paths, tmp_path_factory.mktemp("stage"))


def _table(paths: dict[str, Path]) -> pd.DataFrame:
    table = pd.read_parquet(paths["features"])
    return (
        table[table["collision_year"].isin(READ)]
        .sort_values(["collision_year", "collision_index"])
        .reset_index(drop=True)
    )


# --- the folds ----------------------------------------------------------------------------------


def test_folds_balance_collisions_and_break_ties_by_code() -> None:
    counts = {"D": 5, "B": 3, "A": 3, "C": 2, "E": 1}
    codes = pd.Series([code for code, count in counts.items() for _ in range(count)])
    fold = pd.Series(assign_folds(codes, 2)).groupby(codes).first().to_dict()
    # D (5) goes to fold 0, A (3) to 1, B (3) to 1, C (2) to 0, E (1) to 1 (6 against 7).
    assert fold == {"D": 0, "A": 1, "B": 1, "C": 0, "E": 1}
    # Of two authorities of the same size, the first code goes to the first fold.
    assert assign_folds(pd.Series(["B", "B", "A", "A"]), 2).tolist() == [1, 1, 0, 0]


def test_folds_give_an_authority_one_fold_whatever_the_order_of_the_rows() -> None:
    rng = np.random.default_rng(1)
    codes = pd.Series(rng.choice(CODES, 500))
    fold = assign_folds(codes, 5)
    assert pd.Series(fold).groupby(codes).nunique().eq(1).all()
    assert set(fold.tolist()) == set(range(5))
    order = rng.permutation(len(codes))
    np.testing.assert_array_equal(assign_folds(codes.iloc[order], 5), fold[order])


def test_folds_need_a_code_for_every_row_and_enough_authorities() -> None:
    with pytest.raises(ValueError, match="no authority code"):
        assign_folds(pd.Series(["A", None, "B"]), 2)
    with pytest.raises(ValueError, match="fewer authorities than folds"):
        assign_folds(pd.Series(["A", "A", "B"]), 3)
    assert set(assign_folds(pd.Series(["A", "A", "B"]), 2).tolist()) == {0, 1}


# --- who trains on what -------------------------------------------------------------------------


def test_no_authority_is_scored_by_a_model_that_saw_it(
    paths: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fits: list[pd.DataFrame] = []
    scores: list[pd.DataFrame] = []
    inputs: list[list[str]] = []
    real_fit, real_risk, real_gate = (
        expected_risk.fit_variant,
        expected_risk.variant_risk,
        gate.fit,
    )

    def fit(train: pd.DataFrame, *args: Any, **kwargs: Any) -> Any:
        fits.append(train)
        return real_fit(train, *args, **kwargs)

    def risk(model: Any, frame: pd.DataFrame, *args: Any, **kwargs: Any) -> Any:
        scores.append(frame)
        return real_risk(model, frame, *args, **kwargs)

    def through_gate(model: Any, features: pd.DataFrame, *args: Any, **kwargs: Any) -> Any:
        inputs.append(list(features.columns))
        return real_gate(model, features, *args, **kwargs)

    monkeypatch.setattr(expected_risk, "fit_variant", fit)
    monkeypatch.setattr(expected_risk, "variant_risk", risk)
    monkeypatch.setattr(variants, "fit", through_gate)
    _run(paths, tmp_path)

    table = _table(paths)
    assert len(fits) == len(scores) == SPATIAL.folds
    for fitted, scored in zip(fits, scores, strict=True):
        authorities = set(scored[AUTHORITY])
        assert not set(fitted[AUTHORITY]) & authorities
        # The fit has every other authority's training years; the score, all of its own years.
        others = table[~table[AUTHORITY].isin(authorities) & (table["collision_year"] != YEAR)]
        assert set(fitted["collision_index"]) == set(others["collision_index"])
        assert set(scored["collision_year"]) == set(READ)
    assert sum(len(scored) for scored in scores) == len(table)
    # No fit sees the validation year, a location feature or the country; every fit sees the regime.
    assert all(set(fitted["collision_year"]) == set(SPLITS.train_years) for fitted in fits)
    assert len(inputs) == SPATIAL.folds
    for columns in inputs:
        assert not set(columns) & {*LOCATION, *LEFT_OUT}
        assert "reporting_regime" in columns


def test_an_authoritys_own_outcomes_do_not_change_its_risks(
    paths: dict[str, Path], stage: tuple[Any, pd.DataFrame], tmp_path: Path
) -> None:
    code = CODES[-1]
    table = pd.read_parquet(paths["features"])
    changed = table[AUTHORITY] == code
    table.loc[changed, "ksi"] = ~table.loc[changed, "ksi"]
    table.to_parquet(tmp_path / "features.parquet", index=False)
    _, after = _run(paths, tmp_path, features_path=tmp_path / "features.parquet")
    before = stage[1]
    own = (before[AUTHORITY] == code).to_numpy()
    assert set(before.loc[own, "collision_year"]) == set(READ)
    np.testing.assert_array_equal(after["risk"][own], before["risk"][own])
    # The change does reach the other authorities' risks, so the check is not empty.
    assert not np.array_equal(after["risk"][~own], before["risk"][~own])


def test_the_validation_years_outcomes_change_no_risk(
    paths: dict[str, Path], stage: tuple[Any, pd.DataFrame], tmp_path: Path
) -> None:
    table = pd.read_parquet(paths["features"])
    changed = table["collision_year"] == YEAR
    table.loc[changed, "ksi"] = ~table.loc[changed, "ksi"]
    table.to_parquet(tmp_path / "features.parquet", index=False)
    _, after = _run(paths, tmp_path, features_path=tmp_path / "features.parquet")
    np.testing.assert_array_equal(after["risk"], stage[1]["risk"])
    # Only that year's matching constant follows them.
    earlier = (after["collision_year"] != YEAR).to_numpy()
    np.testing.assert_array_equal(after["expected"][earlier], stage[1]["expected"][earlier])
    assert not np.array_equal(after["expected"][~earlier], stage[1]["expected"][~earlier])


def test_each_risk_is_its_own_collisions_risk(
    paths: dict[str, Path], stage: tuple[Any, pd.DataFrame]
) -> None:
    """A direct refit of one fold's model gives the same numbers."""
    table, (_, found) = _table(paths), stage
    pd.testing.assert_series_equal(found["collision_index"], table["collision_index"])
    primary = variants.load_primary(
        PARAMS, CONFIG, record_path=paths["record"], tuning_path=paths["tuning"]
    )
    scored = assign_folds(table[AUTHORITY], SPATIAL.folds) == 2
    fitted = ~scored & (table["collision_year"] != YEAR).to_numpy()
    permitted = without_country(WITH_PLACES)
    model = variants.fit_variant(
        table[fitted].reset_index(drop=True), permitted, primary, drop_groups=("location",)
    )
    rows = table[scored].reset_index(drop=True)
    direct = variants.variant_risk(model, rows, permitted, drop_groups=("location",))
    np.testing.assert_array_equal(found.loc[scored, "risk"], direct.values)


def test_an_excess_shared_by_a_country_is_not_absorbed(
    paths: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the flag, the model learns the country's level from its other authorities."""
    table = pd.read_parquet(paths["features"])
    country = table["trunk_road_flag"] == "-1"
    rng = np.random.default_rng(6)
    table["ksi"] = rng.random(len(table)) < np.where(country, 0.55, 0.25)
    table.to_parquet(tmp_path / "features.parquet", index=False)

    def shared_excess() -> float:
        _, found = _run(paths, tmp_path, features_path=tmp_path / "features.parquet")
        rows = found[found[AUTHORITY].isin(CODES[8:])]
        return float((rows["ksi"] - rows["expected"]).mean())

    assert shared_excess() > 0.10
    monkeypatch.setattr(expected_risk, "without_country", lambda allowlist: allowlist)
    assert abs(shared_excess()) < 0.05


# --- the matching -------------------------------------------------------------------------------


def test_each_years_expected_ksi_is_its_recorded_ksi(stage: tuple[Any, pd.DataFrame]) -> None:
    payload, found = stage
    for year, rows in found.groupby("collision_year"):
        assert rows["expected"].sum() == pytest.approx(rows["ksi"].sum(), rel=1e-9)
        # One constant on the logit scale, the same for every collision of the year.
        shift = metrics.logit(rows["expected"].to_numpy()) - metrics.logit(rows["risk"].to_numpy())
        np.testing.assert_allclose(shift, payload["years"][str(year)]["shift"], atol=1e-8)
    assert found["expected"].between(0.0, 1.0, inclusive="neither").all()


def test_matching_moves_the_level_only() -> None:
    rng = np.random.default_rng(2)
    risk = rng.uniform(0.02, 0.9, 4000)
    y = (rng.random(4000) < metrics.sigmoid(metrics.logit(risk) + 0.7)).astype(float)
    values, shift = matched(y, risk, EPSILON)
    assert shift == pytest.approx(0.7, abs=0.1)
    assert values.sum() == pytest.approx(y.sum(), rel=1e-9)
    np.testing.assert_array_equal(np.argsort(values), np.argsort(risk))


# --- the outputs --------------------------------------------------------------------------------


def test_the_outputs_hold_the_training_and_validation_years_only(
    paths: dict[str, Path], stage: tuple[Any, pd.DataFrame]
) -> None:
    payload, found = stage
    # The synthetic table has the test and drift years too.
    assert {*SPLITS.test_years, *SPLITS.drift_years} <= set(
        pd.read_parquet(paths["features"])["collision_year"]
    )
    assert sorted(found["collision_year"].unique()) == sorted(READ)
    assert list(payload["years"]) == [str(year) for year in READ]
    assert payload["train_years"] == list(SPLITS.train_years)
    assert list(found.columns) == [
        "collision_index",
        "collision_year",
        "ksi",
        "local_authority",
        "reporting_regime",
        "risk",
        "expected",
    ]


def test_the_stage_never_reads_another_year(
    paths: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The filter is applied while the file is decoded: a later year never reaches memory."""
    asked: list[tuple[int, ...]] = []
    real = expected_risk.read_years

    def read(path: Path, years: Any) -> pd.DataFrame:
        asked.append(tuple(years))
        return real(path, years)

    def refuse(*args: Any, **kwargs: Any) -> pd.DataFrame:
        raise AssertionError("the stage reads the table through read_years only")

    monkeypatch.setattr(expected_risk, "read_years", read)
    whole = pd.read_parquet

    def filtered(path: Any, *args: Any, **kwargs: Any) -> pd.DataFrame:
        if "filters" not in kwargs:
            refuse()
        return whole(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", filtered)
    expected_risk.run(
        paths["features"],
        params=PARAMS,
        allowlist=WITH_PLACES,
        config=CONFIG,
        spatial=SPATIAL,
        record_path=paths["record"],
        tuning_path=paths["tuning"],
        predictions_path=tmp_path / "p.parquet",
        metrics_path=tmp_path / "m.json",
    )
    assert asked == [tuple(READ)]


def test_the_command_runs_the_project_s_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(
        expected_risk, "run", lambda path, **kwargs: calls.append({"features": path} | kwargs)
    )
    assert expected_risk.main([]) == 0
    assert calls == [
        {
            "features": expected_risk.DEFAULT_FEATURES_PATH,
            "params": load_params(),
            "allowlist": ALLOWLIST,
            "config": CONFIG,
            "spatial": SPATIAL,
        }
    ]


def test_the_three_stages_run_in_a_chain(
    paths: dict[str, Path], stage: tuple[Any, pd.DataFrame], tmp_path: Path
) -> None:
    risk, found = stage
    found.to_parquet(tmp_path / "p.parquet", index=False)
    payload = excess.run(
        tmp_path / "p.parquet",
        params=PARAMS,
        spatial=SPATIAL,
        metrics_path=tmp_path / "excess.json",
    )
    # The smallest synthetic authority has too few collisions to be shown.
    assert payload["too_small"]
    assert sorted([*payload["places"], *payload["too_small"]]) == CODES
    text = authority_report.table_of(payload, risk)
    assert all(f"| {code} | " in text for code in payload["places"])
    assert all(f"| {year} | " in text for year in READ)


def test_the_metrics_describe_the_run(
    paths: dict[str, Path], stage: tuple[Any, pd.DataFrame]
) -> None:
    payload, found = stage
    assert payload["dropped_groups"] == ["location"]
    assert payload["left_out"] == ["trunk_road_flag"]
    assert not set(payload["features"]) & {*LOCATION, *LEFT_OUT}
    assert "reporting_regime" in payload["features"]
    training = found["collision_year"] != YEAR
    number = assign_folds(found[AUTHORITY], SPATIAL.folds)
    for i, fold in enumerate(payload["folds"]):
        rows = found[number == i]
        assert fold["collisions"] == len(rows)
        assert fold["authorities"] == rows[AUTHORITY].nunique()
        assert fold["ksi"] == rows["ksi"].sum()
        assert fold["expected_ksi"] == pytest.approx(rows["expected"].sum())
        assert fold["train_collisions"] == (training & (number != i)).sum()
    # The collisions without an authority are a group of their own.
    assert sum(fold["authorities"] for fold in payload["folds"]) == len(CODES) + 1
    for year, rows in found.groupby("collision_year"):
        entry, y = payload["years"][str(year)], rows["ksi"].to_numpy(dtype=float)
        risk = rows["risk"].to_numpy()
        assert (entry["collisions"], entry["ksi"]) == (len(rows), int(y.sum()))
        assert entry["ksi_rate"] == pytest.approx(y.mean())
        assert entry["mean_risk_before_matching"] == pytest.approx(risk.mean())
        assert entry["roc_auc"] == pytest.approx(metrics.roc_auc(y, risk))
        assert entry["calibration_slope"] == pytest.approx(
            metrics.calibration_slope(y, risk, EPSILON)
        )


def test_a_rerun_gives_the_same_files(
    paths: dict[str, Path], stage: tuple[Any, pd.DataFrame], tmp_path: Path
) -> None:
    payload, found = _run(paths, tmp_path)
    assert payload == stage[0]
    pd.testing.assert_frame_equal(found, stage[1])
    text = (tmp_path / "new" / "expected_risk.json").read_bytes()
    assert json.loads(text) == payload
    assert text.endswith(b"}\n")
    assert b"\r" not in text


def test_the_stage_refuses_another_configuration(paths: dict[str, Path], tmp_path: Path) -> None:
    other = CONFIG.model_copy(update={"max_rounds": CONFIG.max_rounds + 1})
    with pytest.raises((StageError, ValueError), match="config"):
        _run(paths, tmp_path, config=other)
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("name", ["latitude", "trunk_road_flag"])
def test_the_gate_refuses_the_place_and_the_country(paths: dict[str, Path], name: str) -> None:
    """The run settings, and not only the selection, keep them out."""
    table = _table(paths)
    with pytest.raises(LeakageError, match=name):
        gate.fit(
            variants.Boosting({"seed": 0}, 1),
            table[["speed_limit", name]],
            table["ksi"],
            without_country(WITH_PLACES),
            drop_groups=expected_risk.DROPPED,
        )


def test_leaving_out_the_country_keeps_every_other_feature() -> None:
    kept = without_country(ALLOWLIST)
    names = [feature.name for feature in ALLOWLIST.features]
    assert [feature.name for feature in kept.features] == [n for n in names if n not in LEFT_OUT]
    # A renamed feature cannot pass unnoticed.
    with pytest.raises(ValueError, match="cannot be left out"):
        without_country(kept)


# --- the config ---------------------------------------------------------------------------------


def test_the_config_holds_the_values_adr_0027_fixed() -> None:
    assert SPATIAL.model_dump() == {
        "folds": 5,
        "min_collisions": 30,
        "funnel_levels": (0.95, 0.998),
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"folds": 1},
        {"min_collisions": 0},
        {"funnel_levels": []},
        {"funnel_levels": [0.998, 0.95]},
        {"funnel_levels": [0.95, 0.95]},
        {"funnel_levels": [0.95, 1.0]},
        {"funnel_levels": [0.0, 0.95]},
        {"years": [2024]},
    ],
)
def test_the_config_refuses_bad_values(changes: dict[str, Any], tmp_path: Path) -> None:
    values = {"folds": 5, "min_collisions": 30, "funnel_levels": [0.95, 0.998]} | changes
    path = tmp_path / "spatial.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    with pytest.raises(ValidationError):
        expected_risk.load_spatial_config(path)
