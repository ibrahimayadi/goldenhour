"""Tests of the missed KSI analysis and its report (#18, ADR-0024), on synthetic collisions."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import pickle
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from goldenhour.data.codebook import DEFAULT_GUIDE_PATH, read_codebook
from goldenhour.evaluation import (
    explanations,
    figures,
    metrics,
    missed_ksi,
    missed_ksi_report,
    subgroups,
    suite,
)
from goldenhour.evaluation.calibration import fit_platt
from goldenhour.evaluation.lightgbm_validation import StageError, thresholds
from goldenhour.evaluation.missed_ksi import MissedConfig
from goldenhour.evaluation.subgroups import NONE, OTHER, ROAD_USERS, Year
from goldenhour.evaluation.validation import DECIMALS, outcomes
from goldenhour.features.allowlist import load_allowlist
from goldenhour.features.table import select
from goldenhour.models import gate
from goldenhour.models.boosting import Boosting
from goldenhour.models.frozen import FrozenLightGBM, FrozenSeed
from goldenhour.models.frozen_files import FrozenFileError
from goldenhour.params import load_params

REPO_ROOT = missed_ksi.REPO_ROOT
BASE = load_params()
RESAMPLES = 25
PARAMS = BASE.model_copy(
    update={"evaluation": BASE.evaluation.model_copy(update={"bootstrap_resamples": RESAMPLES})}
)
EVALUATION = PARAMS.evaluation
SETTINGS = suite.Settings.from_params(PARAMS)
BUDGET = EVALUATION.primary_alert_budget
SEED = PARAMS.seeds[0]
ALLOWLIST = load_allowlist()
CONFIG = missed_ksi.load_config()
PROTOCOL = subgroups.load_config()
WORDS = explanations.load_config().model_copy(update={"sample_size": 2000})
"""The explanations' own configuration, with a sample that fits the synthetic year."""
(YEAR,) = PARAMS.splits.validation_years
SEALED = (*PARAMS.splits.test_years, *PARAMS.splits.drift_years)
SIZE = 6000
NAMES = list(ALLOWLIST.permitted())
CODES: dict[str, tuple[list[str], list[float]]] = {
    "police_force": (["1", "20", "99", "60"], [0.5, 0.3, 0.17, 0.03]),
    "urban_or_rural_area": (["1", "2", "3"], [0.6, 0.38, 0.02]),
    "road_type": (["1", "3", "6", "9", "-1"], [0.15, 0.2, 0.6, 0.03, 0.02]),
    "light_conditions": (["1", "4", "5", "6", "7"], [0.55, 0.2, 0.01, 0.12, 0.12]),
}
"""The codes of the features that make groups, and their shares; some groups are too small."""
FLAGS = [name for name in NAMES if name.endswith(("_involved", "_casualty", "_regime"))]
SEVERITY = "severity"


def _table(year: int, seed: int) -> pd.DataFrame:
    """A year's collisions in the feature table's types; KSI depends on several features."""
    rng = np.random.default_rng(seed)
    columns: dict[str, Any] = {}
    for name in NAMES:
        if name in FLAGS:
            columns[name] = rng.random(SIZE) < 0.3
        elif name == "speed_limit":
            limits = [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, np.nan]
            columns[name] = rng.choice(limits, SIZE, p=[0.2, 0.4, 0.1, 0.02, 0.16, 0.1, 0.02])
        elif name == "number_of_vehicles":
            columns[name] = rng.choice([1.0, 2.0, 3.0, 4.0, 7.0], SIZE, p=[0.3, 0.4, 0.1, 0.1, 0.1])
        elif name in {"latitude", "longitude"}:
            columns[name] = rng.normal(52.0, 1.0, SIZE)
        else:
            codes, shares = CODES.get(name, (["1", "2"], [0.5, 0.5]))
            columns[name] = pd.Series(rng.choice(codes, SIZE, p=shares), dtype="string")
    table = pd.DataFrame(columns)
    eta = (
        -2.0
        + 0.03 * table["speed_limit"].fillna(30.0)
        + 1.2 * table["motorcycle_involved"]
        + 0.5 * (table["light_conditions"] == "6").astype(float)
    )
    ksi = rng.random(SIZE) < metrics.sigmoid(eta.to_numpy(dtype=np.float64))
    return table.assign(
        # Not in the row order, so an order by key is another order.
        collision_index=[f"{year}{n:06d}" for n in rng.permutation(SIZE)],
        collision_year=year,
        ksi=ksi,
        fatal=ksi & (rng.random(SIZE) < 0.3),
    )


def _model(train: pd.DataFrame) -> FrozenLightGBM:
    """A small model: with few leaves, many collisions share a score, also at the cut-off."""
    settings = {
        "objective": "binary",
        "learning_rate": 0.3,
        "num_leaves": 5,
        "min_data_in_leaf": 50,
        "num_threads": 1,
        "deterministic": True,
        "verbosity": -1,
        "seed": SEED,
    }
    values = select(train, ALLOWLIST)
    model = gate.fit(Boosting(settings, 6), values, train["ksi"], ALLOWLIST)
    risk = gate.predict_risk(model, values, ALLOWLIST)
    calibrator = fit_platt(outcomes(train), risk, SETTINGS.epsilon)
    cutoffs = thresholds(calibrator, risk, EVALUATION.alert_budgets)
    return FrozenLightGBM(
        seeds=(FrozenSeed(seed=SEED, model=model, calibrator=calibrator, thresholds=cutoffs),),
        priority_levels={"P1": "10", "P2": "20"},
        lightgbm_version=version("lightgbm"),
        sklearn_version=version("scikit-learn"),
    )


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    """The validation year as the stage reads it: ordered by the collision's index."""
    return _table(YEAR, 2).sort_values("collision_index").reset_index(drop=True)


@pytest.fixture(scope="module")
def frozen() -> FrozenLightGBM:
    return _model(_table(YEAR - 1, 1))


@pytest.fixture(scope="module")
def year(frame: pd.DataFrame, frozen: FrozenLightGBM) -> Year:
    model = frozen.primary
    risk = gate.predict_risk(model.model, select(frame, ALLOWLIST), ALLOWLIST)
    probability = gate.calibrate(model.calibrator, risk).values
    # A cross-fitted probability ranks the year in another order than the score.
    probability = np.where(np.arange(SIZE) % 2 == 0, probability, 0.8 * probability)
    bins = EVALUATION.calibration_bins
    return Year.of(outcomes(frame), risk.values, probability, budget=BUDGET, bins=bins)


@pytest.fixture(scope="module")
def sample() -> np.ndarray[Any, Any]:
    """``explain_lightgbm``'s sample (K6), drawn here on its own."""
    rng = np.random.default_rng(SEED)
    return np.sort(rng.choice(SIZE, size=WORDS.sample_size, replace=False))


@pytest.fixture(scope="module")
def contents(
    frame: pd.DataFrame, frozen: FrozenLightGBM, year: Year, sample: np.ndarray[Any, Any]
) -> dict[str, Any]:
    """Every file the stage reads, as the earlier stages write them."""
    results, _ = suite.evaluate(
        year.y, {"model": suite.Predictions(year.score, year.probability)}, SETTINGS
    )
    contributions = gate.explain_risk(
        frozen.primary.model, select(frame.iloc[sample], ALLOWLIST), ALLOWLIST
    ).contributions
    shuffled = pd.concat([frame, *(_table(n, n) for n in (YEAR - 1, *SEALED))])
    return {
        "features": shuffled.sample(frac=1, random_state=0).reset_index(drop=True),
        "predictions": frame[["collision_index", "collision_year", "ksi"]].assign(
            **{f"seed_{SEED}_score": year.score, f"seed_{SEED}_calibrated": year.probability}
        ),
        "model": frozen,
        "metrics": {
            "year": YEAR,
            "collisions": SIZE,
            "ksi": int(year.y.sum()),
            "bootstrap": subgroups.bootstrap_settings(SETTINGS),
            "primary_alert_budget": BUDGET,
            "primary": {
                "seed": SEED,
                "metrics": {
                    name: asdict(interval)
                    for name, interval in results["model"].items()
                    if interval is not None
                },
            },
        },
        "shap": {
            "sample": {"collisions": WORDS.sample_size, "seed": SEED},
            "primary": {
                "importance": {
                    "features": {
                        name: {"mean_absolute": float(np.abs(values).mean())}
                        for name, values in contributions.items()
                    }
                }
            },
        },
    }


def _write(directory: Path, contents: dict[str, Any]) -> Path:
    for name, content in contents.items():
        if isinstance(content, pd.DataFrame):
            content.to_parquet(directory / f"{name}.parquet", index=False)
        elif isinstance(content, dict):
            (directory / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")
        else:
            (directory / f"{name}.pkl").write_bytes(pickle.dumps(content))
    written = (directory / "model.pkl").read_bytes()
    md5 = hashlib.md5(written, usedforsecurity=False).hexdigest()
    lock = {explanations.PRIMARY_STAGE: {"outs": [{"path": "model.pkl", "md5": md5}]}}
    (directory / "dvc.lock").write_text(yaml.safe_dump({"stages": lock}), encoding="utf-8")
    return directory


@pytest.fixture(scope="module")
def inputs(contents: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write(tmp_path_factory.mktemp("missed"), contents)


def _run(directory: Path, output: Path, **changes: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "params": PARAMS,
        "allowlist": ALLOWLIST,
        "config": CONFIG,
        "protocol": PROTOCOL,
        "words": WORDS,
        "model_path": directory / "model.pkl",
        "lock_path": directory / "dvc.lock",
        "predictions_path": directory / "predictions.parquet",
        "primary_metrics_path": directory / "metrics.json",
        "shap_path": directory / "shap.json",
        "metrics_path": output,
    }
    return missed_ksi.run(directory / "features.parquet", **(arguments | changes))


@pytest.fixture(scope="module")
def stage(inputs: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    output = tmp_path_factory.mktemp("output") / "reports" / "lightgbm_missed_ksi.json"
    return _run(inputs, output), output


def _rows(frame: pd.DataFrame) -> dict[tuple[str, str], np.ndarray[Any, Any]]:
    """Each group's collisions, written out here from the columns alone."""
    speed, vehicles = frame["speed_limit"], frame["number_of_vehicles"]
    light, road = frame["light_conditions"], frame["road_type"]
    users = frame[["pedestrian_casualty", "cyclist_involved", "motorcycle_involved"]]
    rows = {
        (SEVERITY, "fatal"): frame["fatal"],
        (SEVERITY, "serious"): frame["ksi"] & ~frame["fatal"],
        ("country", "england"): frame["police_force"].isin(["1", "20"]),
        ("country", "scotland"): frame["police_force"] == "99",
        ("country", "wales"): frame["police_force"] == "60",
        ("reporting_regime", "injury_based"): frame["reporting_regime"],
        ("reporting_regime", "severity_based"): ~frame["reporting_regime"],
        ("area", "urban"): frame["urban_or_rural_area"] == "1",
        ("area", "rural"): frame["urban_or_rural_area"] == "2",
        ("area", OTHER): frame["urban_or_rural_area"] == "3",
        ("light", "day"): light == "1",
        ("light", "night"): light != "1",
        **{("speed_limit", f"{n}"): speed == n for n in range(20, 80, 10)},
        ("speed_limit", OTHER): speed.isna(),
        ("road_type", "roundabout"): road == "1",
        ("road_type", "one_way"): road == "2",
        ("road_type", "dual"): road == "3",
        ("road_type", "single"): road == "6",
        ("road_type", "slip_road"): road == "7",
        ("road_type", OTHER): road.isin(["9", "-1"]),
        ("lighting", "daylight"): light == "1",
        ("lighting", "lit"): light == "4",
        ("lighting", "unlit"): light == "5",
        ("lighting", "no_lighting"): light == "6",
        ("lighting", "lighting_unknown"): light == "7",
        ("vehicles", "1"): vehicles == 1,
        ("vehicles", "2"): vehicles == 2,
        ("vehicles", "3"): vehicles == 3,
        ("vehicles", "4"): vehicles >= 4,
        (ROAD_USERS, "pedestrian"): users["pedestrian_casualty"],
        (ROAD_USERS, "cyclist"): users["cyclist_involved"],
        (ROAD_USERS, "motorcycle"): users["motorcycle_involved"],
        (ROAD_USERS, NONE): ~users.any(axis="columns"),
    }
    return {key: mask.to_numpy(dtype=np.bool_) for key, mask in rows.items()}


def _missed(y: Any, score: Any, rows: Any) -> tuple[float, float]:
    """A group's expected number of missed KSI collisions and its share, from the definition.

    The budget's alerts go to the highest scores; those tied at the last one share what is left.
    """
    wanted = BUDGET * len(score)
    cut = sorted(score, reverse=True)[math.ceil(round(wanted, 9)) - 1]
    left = (wanted - np.sum(score > cut)) / np.sum(score == cut)
    own = score[rows & (y == 1)]
    missed = np.sum(own < cut) + (1 - left) * np.sum(own == cut)
    return float(missed), float(missed / own.size)


# --- the configuration ---


def test_the_values_shown_are_the_approved_ones() -> None:
    """ADR-0024: speed limit, road type, light conditions and number of vehicles."""
    columns = {name: dimension.column for name, dimension in CONFIG.dimensions.items()}
    assert columns == {
        "speed_limit": "speed_limit",
        "road_type": "road_type",
        "lighting": "light_conditions",
        "vehicles": "number_of_vehicles",
    }
    assert set(columns.values()) <= set(NAMES)
    codes = {
        name: [code for group in dimension.groups.values() for code in group.codes]
        for name, dimension in CONFIG.dimensions.items()
    }
    assert codes == {
        "speed_limit": ["20", "30", "40", "50", "60", "70"],
        "road_type": ["1", "2", "3", "6", "7"],
        "lighting": ["1", "4", "5", "6", "7"],
        "vehicles": ["1", "2", "3", "4"],
    }
    assert CONFIG.caps == {"number_of_vehicles": 4}
    assert CONFIG.dimensions["vehicles"].groups["4"].label == "Four or more"


@pytest.mark.skipif(not DEFAULT_GUIDE_PATH.is_file(), reason="needs the downloaded data guide")
def test_the_codes_have_the_data_guides_labels() -> None:
    codebook = read_codebook()
    for name in ("road_type", "lighting"):
        dimension = CONFIG.dimensions[name]
        labels = codebook.field("collision", dimension.column).codes
        for group in dimension.groups.values():
            (code,) = group.codes
            assert group.label == labels[code]
    # What no group lists is unknown, missing, or a code the guide keeps for older records.
    roads = codebook.field("collision", "road_type").codes
    listed = {code for g in CONFIG.dimensions["road_type"].groups.values() for code in g.codes}
    assert {roads[code] for code in set(roads) - listed} == {
        "Unknown",
        "One way street/Slip road",
        "Data missing or out of range",
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c["caps"].update(month=3), "no dimension reads"),
        (lambda c: c.update(minimum=1), "Extra inputs"),
    ],
)
def test_an_invalid_configuration_is_refused(
    change: Callable[[dict[str, Any]], None], message: str
) -> None:
    content = CONFIG.model_dump(mode="json")
    change(content)
    with pytest.raises(ValidationError, match=message):
        MissedConfig.model_validate(content)


def test_the_protocols_subgroups_come_first_and_keep_their_names() -> None:
    both = CONFIG.beside(PROTOCOL)
    assert list(both.dimensions) == [*PROTOCOL.dimensions, *CONFIG.dimensions]
    assert both.road_users == PROTOCOL.road_users
    twice = MissedConfig(dimensions={"light": CONFIG.dimensions["lighting"]}, caps={})
    with pytest.raises(ValueError, match="already have"):
        twice.beside(PROTOCOL)


# --- how many are missed ---


def test_the_synthetic_year_has_ties_at_the_cut_off(year: Year) -> None:
    """Otherwise the tests below would not see how a tie is counted."""
    tied = (year.alert > 0.0) & (year.alert < 1.0)
    assert tied.sum() > 1
    assert (year.y[tied] == 1.0).any()


def test_every_group_has_its_own_collisions_and_missed_share(
    frame: pd.DataFrame, year: Year, stage: tuple[dict[str, Any], Path]
) -> None:
    payload, _ = stage
    rows = _rows(frame)
    found = {
        (name, key): group
        for name, dimension in payload["dimensions"].items()
        for key, group in dimension["groups"].items()
    }
    assert set(found) == set(rows)
    assert next(iter(payload["dimensions"])) == SEVERITY
    small = set()
    for key, group in found.items():
        severe = int((rows[key] & (year.y == 1.0)).sum())
        assert (group["collisions"], group["ksi"]) == (rows[key].sum(), severe), key
        if group["reported"]:
            _, share = _missed(year.y, year.score, rows[key])
            assert group["missed_share"]["estimate"] == round(share, 3), key
        else:
            assert group["collisions"] < 500 or severe < 50, key
            small.add(key)
    assert {("country", "wales"), ("speed_limit", "50"), ("road_type", "one_way")} <= small
    assert {(SEVERITY, "fatal"), (SEVERITY, "serious"), ("vehicles", "4")}.isdisjoint(small)


def test_the_year_misses_what_its_recall_leaves(
    year: Year, contents: dict[str, Any], stage: tuple[dict[str, Any], Path]
) -> None:
    payload, _ = stage
    recall = contents["metrics"]["primary"]["metrics"]["recall_at_20"]
    assert payload["missed_share"] == {
        "estimate": 1.0 - recall["estimate"],
        "lower": 1.0 - recall["upper"],
        "upper": 1.0 - recall["lower"],
    }
    missed, share = _missed(year.y, year.score, np.ones(SIZE, dtype=np.bool_))
    assert payload["missed"] == pytest.approx(missed, rel=1e-12)
    assert payload["missed_share"]["estimate"] == pytest.approx(share, rel=1e-12)
    severity = payload["dimensions"][SEVERITY]["groups"].values()
    assert sum(group["ksi"] for group in severity) == payload["ksi"] == year.y.sum()


def test_the_intervals_resample_the_whole_year_with_its_own_cut_off(
    frame: pd.DataFrame, year: Year, stage: tuple[dict[str, Any], Path]
) -> None:
    payload, _ = stage
    rng = np.random.default_rng(SEED)
    resamples = [rng.integers(0, SIZE, size=SIZE) for _ in range(RESAMPLES)]
    rows = _rows(frame)
    for name, key in ((SEVERITY, "fatal"), ("speed_limit", "30"), (ROAD_USERS, "motorcycle")):
        draws = [_missed(year.y[r], year.score[r], rows[name, key][r])[1] for r in resamples]
        interval = payload["dimensions"][name]["groups"][key]["missed_share"]
        lower, upper = np.quantile(draws, [0.025, 0.975])
        assert (interval["lower"], interval["upper"]) == (round(lower, 3), round(upper, 3)), key
        assert interval["lower"] < interval["upper"]


def test_the_minimum_size_is_enough_and_one_less_is_not(frame: pd.DataFrame, year: Year) -> None:
    fatal = int(frame["fatal"].sum())
    for collisions, ksi, reported in (
        (fatal, fatal, True),
        (fatal + 1, 1, False),
        (1, fatal + 1, False),
    ):
        _, dimensions = missed_ksi.analyse(
            year,
            missed_ksi.with_codes(frame, CONFIG),
            CONFIG.beside(PROTOCOL),
            SETTINGS,
            budget=BUDGET,
            min_collisions=collisions,
            min_ksi=ksi,
        )
        assert dimensions[SEVERITY]["groups"]["fatal"]["reported"] is reported


@pytest.mark.parametrize("end", ["estimate", "lower", "upper"])
def test_a_recall_other_than_the_published_one_stops_the_stage(
    contents: dict[str, Any], tmp_path: Path, end: str
) -> None:
    changed = deepcopy(contents["metrics"])
    changed["primary"]["metrics"]["recall_at_20"][end] += 1e-6
    with pytest.raises(StageError, match="missed share"):
        _run(_write(tmp_path, contents | {"metrics": changed}), tmp_path / "output.json")
    assert not (tmp_path / "output.json").exists()


def test_a_fatal_collision_that_is_not_ksi_is_refused(frame: pd.DataFrame, year: Year) -> None:
    changed = frame.assign(fatal=~frame["ksi"])
    with pytest.raises(StageError, match="not a KSI"):
        missed_ksi.severities(changed, year.y == 1.0)


# --- what sets them apart ---


def test_a_tied_collision_counts_partly_in_each_mean() -> None:
    contributions = pd.DataFrame(
        {"speed_limit": [1.0, 2.0, 4.0], "road_type": [0.5, -0.5, 0.0], "month": [0.0, 1.0, 2.0]}
    )
    missed = np.array([1.0, 0.25, 0.0])
    found = missed_ksi.compare(contributions, -1.0, missed, ALLOWLIST, WORDS)
    assert found["collisions"] == {"missed": 1.25, "caught": 1.75}
    speed = found["features"]["speed_limit"]
    assert speed == {
        "label": "Speed limit",
        "group": "road",
        "missed": pytest.approx((1.0 + 0.25 * 2.0) / 1.25),
        "caught": pytest.approx((0.75 * 2.0 + 4.0) / 1.75),
    }
    assert list(found["groups"]) == ["temporal", "road"]
    road, kind = found["groups"]["road"], found["features"]["road_type"]
    assert road["label"] == "Road and junction"
    for name in ("missed", "caught"):
        assert road[name] == pytest.approx(speed[name] + kind[name])
        total = sum(feature[name] for feature in found["features"].values())
        assert found["log_odds"][name] == pytest.approx(-1.0 + total)


def test_the_comparison_is_of_the_sampled_ksi_collisions(
    frame: pd.DataFrame,
    frozen: FrozenLightGBM,
    year: Year,
    sample: np.ndarray[Any, Any],
    stage: tuple[dict[str, Any], Path],
) -> None:
    compared = stage[0]["contributions"]
    assert compared["sample"] == {"collisions": WORDS.sample_size, "seed": SEED}
    rows = sample[year.y[sample] == 1.0]
    weights = {"missed": 1.0 - year.alert[rows], "caught": year.alert[rows]}
    explained = gate.explain_risk(
        frozen.primary.model, select(frame.iloc[rows], ALLOWLIST), ALLOWLIST
    )
    assert compared["base"] == pytest.approx(explained.base)
    assert list(compared["features"]) == NAMES
    log_odds = np.log(year.score[rows] / (1.0 - year.score[rows]))
    for kind, weight in weights.items():
        assert compared["collisions"][kind] == pytest.approx(weight.sum())
        # The contributions and the base value add up to the model's own scores.
        expected = (weight * log_odds).sum() / weight.sum()
        assert compared["log_odds"][kind] == pytest.approx(expected, abs=1e-9)
        for name in NAMES:
            own = explained.contributions[name].to_numpy()
            mean = (weight * own).sum() / weight.sum()
            assert compared["features"][name][kind] == pytest.approx(mean, abs=1e-12)
        for group, item in compared["groups"].items():
            members = [f for f in compared["features"].values() if f["group"] == group]
            assert item[kind] == pytest.approx(sum(member[kind] for member in members))
    assert compared["log_odds"]["missed"] < compared["log_odds"]["caught"]
    # The model learned from the speed limit and motorcycles, so these set the two apart.
    gaps = {n: f["caught"] - f["missed"] for n, f in compared["features"].items()}
    assert set(sorted(gaps, key=lambda n: -gaps[n])[:2]) == {"speed_limit", "motorcycle_involved"}


# --- no single collision (K7, as amended) ---


def _check_only_summaries(payload: dict[str, Any]) -> None:
    """Every key of the output is a known summary of the year, the sample or a large group."""
    assert set(payload) == {
        "description",
        "year",
        "collisions",
        "ksi",
        "seed",
        "bootstrap",
        "primary_alert_budget",
        "minimum",
        "missed",
        "missed_share",
        "dimensions",
        "contributions",
    }
    interval = {"estimate", "lower", "upper"}
    assert set(payload["bootstrap"]) == {"resamples", "confidence", "seed"}
    assert payload["minimum"] == {"collisions": 500, "ksi": 50}
    assert set(payload["missed_share"]) == interval
    for dimension in payload["dimensions"].values():
        assert set(dimension) == {"label", "groups"}
        for group in dimension["groups"].values():
            enough = group["collisions"] >= 500 and group["ksi"] >= 50
            assert group["reported"] is enough
            summary = {"missed_share"} if enough else set()
            assert set(group) == {"label", "collisions", "ksi", "reported"} | summary
            share = group.get("missed_share", dict.fromkeys(interval, 0.0))
            assert set(share) == interval
            # Exact shares would give, by subtraction, the number missed in a small group.
            assert all(round(value, 3) == value for value in share.values())
    compared = payload["contributions"]
    kinds = {"missed", "caught"}
    assert set(compared) == {"sample", "base", "collisions", "log_odds", "groups", "features"}
    assert set(compared["sample"]) == {"collisions", "seed"}
    assert set(compared["collisions"]) == set(compared["log_odds"]) == kinds
    assert min(compared["collisions"].values()) >= 100
    assert all(set(item) == {"label"} | kinds for item in compared["groups"].values())
    assert all(set(item) == {"label", "group"} | kinds for item in compared["features"].values())


@pytest.mark.parametrize(
    "place",
    [
        (),
        ("minimum",),
        ("missed_share",),
        ("dimensions", SEVERITY),
        ("dimensions", SEVERITY, "groups", "fatal"),
        ("dimensions", "country", "groups", "wales"),
        ("dimensions", "speed_limit", "groups", "30"),
        ("dimensions", "speed_limit", "groups", "30", "missed_share"),
        ("contributions",),
        ("contributions", "sample"),
        ("contributions", "log_odds"),
        ("contributions", "groups", "road"),
        ("contributions", "features", "speed_limit"),
    ],
)
def test_a_single_collisions_value_would_be_found_anywhere(
    stage: tuple[dict[str, Any], Path], place: tuple[str, ...]
) -> None:
    payload = deepcopy(stage[0])
    part = payload
    for key in place:
        part = part[key]
    part["one"] = 0.5
    with pytest.raises(AssertionError):
        _check_only_summaries(payload)


def test_an_exact_share_of_a_group_would_be_found(stage: tuple[dict[str, Any], Path]) -> None:
    payload = deepcopy(stage[0])
    payload["dimensions"]["area"]["groups"]["urban"]["missed_share"]["estimate"] += 1e-6
    with pytest.raises(AssertionError):
        _check_only_summaries(payload)


def test_the_output_describes_no_single_collision(
    stage: tuple[dict[str, Any], Path], frame: pd.DataFrame
) -> None:
    payload, path = stage
    _check_only_summaries(payload)
    for text in (path.read_text(encoding="utf-8"), missed_ksi_report.table_of(payload)):
        assert not any(index in text for index in frame["collision_index"])


def _missed_ranges(payload: dict[str, Any]) -> dict[str, tuple[float, float, int]]:
    """What subtraction leaves for the small groups of each dimension without overlaps.

    Per dimension: the lowest and the highest number missed in its small groups together that agree
    with the year's number and the other groups' rounded shares, and their KSI collisions.
    """

    def missed(groups: list[dict[str, Any]]) -> tuple[float, float]:
        """The groups' missed number by their rounded shares, and how far off it can be."""
        number = sum(group["missed_share"]["estimate"] * group["ksi"] for group in groups)
        return number, 0.0005 * sum(group["ksi"] for group in groups)

    dimensions, ranges = payload["dimensions"], {}
    for name, dimension in dimensions.items():
        groups = dimension["groups"]
        ksi = sum(group["ksi"] for group in groups.values() if not group["reported"])
        if name == "road_users" or not ksi:
            continue
        reported = {key: group for key, group in groups.items() if group["reported"]}
        number, error = missed(list(reported.values()))
        low, high = payload["missed"] - number - error, payload["missed"] - number + error
        dark = dimensions["light"]["groups"]["night"]
        if name == "lighting" and "daylight" in reported and dark["reported"]:
            # The darkness codes also add up to the subgroup analysis's own "Darkness" group.
            total, wider = missed([dark])
            number, error = missed([g for key, g in reported.items() if key != "daylight"])
            low = max(low, total - number - error - wider)
            high = min(high, total - number + error + wider)
        ranges[name] = (max(0.0, low), min(float(ksi), high), ksi)
    return ranges


def _check_nothing_pinned(payload: dict[str, Any]) -> None:
    """More than one whole number stays possible for every dimension's small groups."""
    for name, (low, high, _) in _missed_ranges(payload).items():
        assert np.floor(high + 1e-9) - np.ceil(low - 1e-9) >= 1, name


def _tiny_payload(ksi: int) -> dict[str, Any]:
    """A year with one large group, one of 4 KSI collisions, and nothing else."""

    def group(size: int, share: float | None) -> dict[str, Any]:
        entry: dict[str, Any] = {"ksi": size, "reported": share is not None}
        return entry if share is None else entry | {"missed_share": {"estimate": share}}

    return {
        "missed": 0.6 * ksi + 3.0,
        "dimensions": {
            "light": {"groups": {"night": group(ksi, 0.6)}},
            "area": {"groups": {"urban": group(ksi, 0.6), "other": group(4, None)}},
        },
    }


def test_a_small_groups_number_found_by_subtraction_would_be_noticed() -> None:
    # Over 100 KSI collisions, rounding hides 0.05 of one: subtraction gives the 3 missed.
    low, high, ksi = _missed_ranges(_tiny_payload(100))["area"]
    assert (low, high, ksi) == (pytest.approx(2.95), pytest.approx(3.05), 4)
    with pytest.raises(AssertionError, match="area"):
        _check_nothing_pinned(_tiny_payload(100))
    # Over 20,000, it hides 10: any number from 0 to 4 stays possible.
    assert _missed_ranges(_tiny_payload(20_000))["area"] == (0.0, 4.0, 4)
    _check_nothing_pinned(_tiny_payload(20_000))


def test_the_darkness_group_narrows_what_a_lighting_code_could_be() -> None:
    payload = _tiny_payload(20_000)
    share = {"missed_share": {"estimate": 0.6}, "reported": True}
    darkness = {"missed_share": {"estimate": 0.606}}
    payload["dimensions"] = {
        "light": {"groups": {"night": share | {"ksi": 104} | darkness}},
        "lighting": {
            "groups": {
                "daylight": {"ksi": 19_900} | share,
                "lit": {"ksi": 100} | share,
                "unlit": {"ksi": 4, "reported": False},
            }
        },
    }
    low, high, _ = _missed_ranges(payload)["lighting"]
    assert (low, high) == (pytest.approx(63.024 - 60 - 0.102), pytest.approx(63.024 - 60 + 0.102))
    with pytest.raises(AssertionError, match="lighting"):
        _check_nothing_pinned(payload)


def test_the_committed_results_describe_no_single_collision() -> None:
    """The published file itself, not only the synthetic one, keeps to K7 as amended."""
    published = json.loads(missed_ksi.DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    _check_only_summaries(published)
    _check_nothing_pinned(published)
    assert set(_missed_ranges(published)) == {"area", "road_type"}
    assert (published["year"], published["seed"]) == (2023, 0)
    drawn = missed_ksi_report.DEFAULT_FIGURES_DIR.glob("lightgbm_missed_*")
    assert {path.name for path in drawn} == set(missed_ksi_report.FIGURES)


# --- the stage ---


def test_only_the_validation_year_is_read(
    contents: dict[str, Any],
    stage: tuple[dict[str, Any], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The file also holds the sealed years; no row of theirs is loaded or changes a byte."""
    features = contents["features"]
    assert set(SEALED) < set(features["collision_year"])
    read: list[set[int]] = []
    real = pd.read_parquet

    def spy(*args: Any, **kwargs: Any) -> pd.DataFrame:
        frame = real(*args, **kwargs)
        read.append(set(frame["collision_year"]))
        return frame

    monkeypatch.setattr(pd, "read_parquet", spy)
    alone = features[features["collision_year"] == YEAR]
    for name, table in (("all", features), ("alone", alone)):
        directory = tmp_path / name
        directory.mkdir()
        _run(_write(directory, contents | {"features": table}), directory / "output.json")
        assert (directory / "output.json").read_bytes() == stage[1].read_bytes()
    assert read == [{YEAR}] * 4


def test_the_file_holds_what_the_stage_returns(stage: tuple[dict[str, Any], Path]) -> None:
    payload, path = stage
    assert json.loads(path.read_text(encoding="utf-8")) == payload
    assert b"\r" not in path.read_bytes()
    assert (payload["year"], payload["collisions"], payload["seed"]) == (YEAR, SIZE, SEED)


def _other_scores(contents: dict[str, Any]) -> dict[str, Any]:
    """Another model with the same ranking, so with the same published metrics."""
    changed = contents["predictions"].copy()
    changed[f"seed_{SEED}_score"] *= 1.0 + 1e-6
    return {"predictions": changed}


def _other_sample(contents: dict[str, Any]) -> dict[str, Any]:
    changed = deepcopy(contents["shap"])
    changed["sample"]["seed"] += 1
    return {"shap": changed}


def _other_importance(contents: dict[str, Any]) -> dict[str, Any]:
    changed = deepcopy(contents["shap"])
    changed["primary"]["importance"]["features"]["month"]["mean_absolute"] += 1e-6
    return {"shap": changed}


def _other_features(contents: dict[str, Any]) -> dict[str, Any]:
    changed = deepcopy(contents["shap"])
    del changed["primary"]["importance"]["features"]["month"]
    return {"shap": changed}


def _other_metrics(contents: dict[str, Any]) -> dict[str, Any]:
    changed = deepcopy(contents["metrics"])
    changed["primary"]["metrics"]["pr_auc"]["estimate"] += 1e-6
    return {"metrics": changed}


def _other_seed(contents: dict[str, Any]) -> dict[str, Any]:
    frozen: FrozenLightGBM = contents["model"]
    (own,) = frozen.seeds
    other = FrozenSeed(SEED + 1, own.model, own.calibrator, own.thresholds)
    changed = FrozenLightGBM(
        seeds=(other,),
        priority_levels=frozen.priority_levels,
        lightgbm_version=frozen.lightgbm_version,
        sklearn_version=frozen.sklearn_version,
    )
    return {"model": changed}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_other_scores, "saved scores"),
        (_other_sample, "another sample"),
        (_other_importance, "importance"),
        (_other_features, "importance"),
        (_other_metrics, "pr_auc"),
        (_other_seed, "first seed's"),
    ],
)
def test_anything_but_the_published_model_and_sample_stops_the_stage(
    contents: dict[str, Any],
    tmp_path: Path,
    change: Callable[[dict[str, Any]], dict[str, Any]],
    message: str,
) -> None:
    with pytest.raises(StageError, match=message):
        _run(_write(tmp_path, contents | change(contents)), tmp_path / "output.json")
    assert not (tmp_path / "output.json").exists()


def test_a_model_file_the_lock_does_not_record_is_never_loaded(
    contents: dict[str, Any], tmp_path: Path
) -> None:
    directory = _write(tmp_path, contents)
    with (directory / "model.pkl").open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(FrozenFileError):
        _run(directory, tmp_path / "output.json")


def test_another_number_of_validation_years_is_refused(inputs: Path, tmp_path: Path) -> None:
    splits = PARAMS.splits.model_copy(update={"validation_years": (YEAR - 1, YEAR)})
    with pytest.raises(ValueError, match="exactly one"):
        _run(inputs, tmp_path / "output.json", params=PARAMS.model_copy(update={"splits": splits}))


def test_the_command_runs_the_stage_with_the_projects_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(missed_ksi, "run", lambda **kwargs: calls.append(kwargs))
    assert missed_ksi.main([]) == 0
    assert calls == [
        {
            "params": BASE,
            "allowlist": ALLOWLIST,
            "config": CONFIG,
            "protocol": PROTOCOL,
            "words": explanations.load_config(),
        }
    ]


# --- the report ---


def _percent(share: dict[str, float]) -> str:
    estimate, lower, upper = (100 * share[end] for end in ("estimate", "lower", "upper"))
    return f"{estimate:.1f}% ({lower:.1f} to {upper:.1f})"


def test_the_table_quotes_the_metrics_file(stage: tuple[dict[str, Any], Path]) -> None:
    payload, _ = stage
    table = missed_ksi_report.table_of(payload)
    whole = f"| All of {YEAR} | {payload['ksi']:,} | {_percent(payload['missed_share'])} |"
    assert whole in table
    assert f"* {payload['missed']:,.0f} KSI collisions were missed in all." in table
    odds = payload["contributions"]["log_odds"]
    assert odds["missed"] < 0.0 < odds["caught"]
    assert (
        f"mean log-odds of {odds['missed']:+.3f} for the missed collisions and "
        f"{odds['caught']:+.3f} for the caught ones"
    ) in table
    for dimension in payload["dimensions"].values():
        for group in dimension["groups"].values():
            name = f"{dimension['label']}: {group['label']}"
            if group["reported"]:
                assert f"| {name} | {group['ksi']:,} | {_percent(group['missed_share'])} |" in table
            else:
                size = f"({group['collisions']:,} collisions, {group['ksi']:,} KSI)"
                assert f"{name} {size}" in table
                assert f"| {name} |" not in table
    for kind in ("groups", "features"):
        items = payload["contributions"][kind].values()
        ordered = sorted(items, key=lambda item: -abs(item["missed"] - item["caught"]))
        lines = []
        for item in ordered:
            values = (item["missed"], item["caught"], item["missed"] - item["caught"])
            cells = [f"{round(value, DECIMALS) + 0.0:+.{DECIMALS}f}" for value in values]
            lines.append(f"| {item['label']} | {' | '.join(cells)} |\n")
        places = [table.index(line) for line in lines]
        assert places == sorted(places)


def test_the_table_says_what_no_ranking_could_catch(stage: tuple[dict[str, Any], Path]) -> None:
    """With more KSI collisions than alerts, a perfect ranking misses some too."""
    payload = deepcopy(stage[0])
    payload |= {"collisions": 1000, "ksi": 250}
    table = missed_ksi_report.table_of(payload)
    assert "a perfect ranking would miss 20.0% of the KSI collisions" in table
    assert "more KSI collisions (250) than the 20% budget has alerts (200)" in table
    assert "A random ranking would miss 80% on average." in table
    table = missed_ksi_report.table_of(payload | {"ksi": 150})
    assert "A perfect ranking would miss no KSI collision at this budget." in table
    assert "more KSI collisions" not in table


def test_the_table_says_what_the_numbers_are_not(stage: tuple[dict[str, Any], Path]) -> None:
    table = missed_ksi_report.table_of(stage[0])
    for words in (
        "lower scores by definition",
        "is a hypothesis",
        "may come from recording",
        "without significance claims",
        "slightly optimistic",
        "likely too narrow",
        "No single collision is described",
    ):
        assert words in table


def _figure(name: str, payload: dict[str, Any]) -> Any:
    with plt.style.context("default"):
        figure = missed_ksi_report.FIGURES[name](payload)
        figure.set_dpi(figures.load_config().figure_dpi)
        figure.canvas.draw()
    return figure


FIGURES = list(missed_ksi_report.FIGURES)


def test_the_groups_figure_shows_every_reported_group(stage: tuple[dict[str, Any], Path]) -> None:
    payload, _ = stage
    figure = _figure(FIGURES[0], payload)
    expected = [
        (dimension["label"], f"{group['label']} ({group['ksi']:,})", group["missed_share"])
        for dimension in payload["dimensions"].values()
        for group in dimension["groups"].values()
        if group["reported"]
    ]
    shown = []
    for axis in figure.get_axes():
        year, points = axis.get_lines()
        assert year.get_xdata()[0] == pytest.approx(100 * payload["missed_share"]["estimate"])
        (bars,) = axis.collections
        names = {text.get_position()[1]: text for text in axis.get_yticklabels()}
        titles = {y: text for y, text in names.items() if text.get_fontweight() == "bold"}
        for x, y, bar in zip(
            points.get_xdata(), points.get_ydata(), bars.get_segments(), strict=True
        ):
            assert bar[0][1] == bar[1][1] == y
            share = {"estimate": x / 100, "lower": bar[0][0] / 100, "upper": bar[1][0] / 100}
            # A group belongs to the nearest title above it.
            title = titles[max(top for top in titles if top < y)]
            shown.append((title.get_text(), names[y].get_text(), share))
        assert len(names) == len(titles) + len(points.get_xdata())
    assert [found[:2] for found in shown] == [wanted[:2] for wanted in expected]
    for (*_, share), (_, name, wanted) in zip(shown, expected, strict=True):
        assert share == pytest.approx(wanted, abs=1e-8), name
    plt.close(figure)


def test_the_contributions_figure_shows_both_means_from_the_largest_gap(
    stage: tuple[dict[str, Any], Path],
) -> None:
    payload, _ = stage
    figure = _figure(FIGURES[1], payload)
    for axis, kind in zip(figure.get_axes(), ("groups", "features"), strict=True):
        items = sorted(
            payload["contributions"][kind].values(),
            key=lambda item: -abs(item["missed"] - item["caught"]),
        )
        assert [text.get_text() for text in axis.get_yticklabels()] == [i["label"] for i in items]
        _, missed, caught = axis.get_lines()
        assert missed.get_label() == "Missed (P3)"
        assert missed.get_xdata() == pytest.approx([i["missed"] for i in items], abs=1e-8)
        assert caught.get_label() == "Caught (P1 or P2)"
        assert caught.get_xdata() == pytest.approx([i["caught"] for i in items], abs=1e-8)
        assert "before calibration" in axis.get_xlabel()
    plt.close(figure)


@pytest.mark.parametrize("name", FIGURES)
def test_the_figures_ignore_the_float_noise_between_machines(
    stage: tuple[dict[str, Any], Path], name: str
) -> None:
    def noisy(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: noisy(item) for key, item in value.items()}
        return value * (1 + 4e-16) if isinstance(value, float) else value

    def drawn(payload: dict[str, Any]) -> tuple[list[Any], bytes]:
        """The values drawn, because noise seldom moves a pixel, and the pixels."""
        figure = _figure(name, payload)
        axes = figure.get_axes()
        lines = [np.asarray(line.get_xdata()).tolist() for a in axes for line in a.get_lines()]
        ends = [s[:, 0].tolist() for a in axes for c in a.collections for s in c.get_segments()]
        pixels = bytes(figure.canvas.buffer_rgba())
        plt.close(figure)
        return [lines, ends], pixels

    payload, _ = stage
    assert noisy(payload) != payload
    assert drawn(noisy(payload)) == drawn(payload)


@pytest.mark.parametrize("name", FIGURES)
def test_the_figures_labels_and_legends_hide_nothing(
    stage: tuple[dict[str, Any], Path], name: str
) -> None:
    payload = deepcopy(stage[0])
    # The most rows that can appear: every group large enough.
    some = payload["dimensions"][SEVERITY]["groups"]["fatal"]
    for dimension in payload["dimensions"].values():
        for group in dimension["groups"].values():
            group |= {"reported": True, "missed_share": some["missed_share"], "ksi": 22_964}
    figure = _figure(name, payload)
    page = figure.bbox
    plots = [axis.get_window_extent() for axis in figure.get_axes()]
    (legend,) = figure.legends
    box = legend.get_window_extent()
    assert page.x0 <= box.x0 < box.x1 <= page.x1
    assert page.y0 <= box.y0 < box.y1 <= page.y1
    labels = [axis.xaxis.label.get_window_extent() for axis in figure.get_axes()]
    assert all(box.y1 <= other.y0 for other in (*plots, *labels))
    for axis, plot in zip(figure.get_axes(), plots, strict=True):
        assert plot.width > 0.2 * page.width
        texts = [axis.title, *axis.get_yticklabels(), axis.xaxis.label, figure.texts[0]]
        for box in (text.get_window_extent() for text in texts if text.get_text()):
            assert page.x0 <= box.x0 < box.x1 <= page.x1
            assert page.y0 <= box.y0 < box.y1 <= page.y1
        left, right = axis.get_xlim()
        ticks = [t for t in axis.get_xticklabels() if left <= t.get_position()[0] <= right]
        shown = [t.get_window_extent() for t in ticks if t.get_text()]
        assert all(following.x0 > one.x1 for one, following in pairwise(shown))
        rows = sorted((t.get_window_extent() for t in axis.get_yticklabels()), key=lambda b: b.y0)
        assert all(above.y0 >= below.y1 for below, above in pairwise(rows))
    left_panel, right_panel = plots
    tight = [t.get_window_extent().x0 for t in figure.get_axes()[1].get_yticklabels()]
    assert left_panel.x1 < min(tight) < right_panel.x0
    plt.close(figure)


def test_the_report_is_written_from_the_file_with_the_same_bytes(
    stage: tuple[dict[str, Any], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload, path = stage
    first, second = (
        missed_ksi_report.run(
            config=figures.load_config(),
            metrics_path=path,
            figures_dir=tmp_path / name / "figures",
            table_path=tmp_path / name / "tables" / "table.md",
        )
        for name in ("first", "second")
    )
    assert [file.name for file in first] == [*FIGURES, "table.md"]
    assert [file.read_bytes() for file in first] == [file.read_bytes() for file in second]
    assert first[-1].read_text(encoding="utf-8") == missed_ksi_report.table_of(payload)
    assert b"\r" not in first[-1].read_bytes()
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(missed_ksi_report, "run", lambda **kwargs: calls.append(kwargs))
    assert missed_ksi_report.main([]) == 0
    assert calls == [{"config": figures.load_config()}]


def _own_code(module: str) -> set[str]:
    """The file of ``module`` and those of the project's modules it imports itself."""
    source = REPO_ROOT / "ml" / "src"
    path = source.joinpath(*module.split(".")).with_suffix(".py")
    files = {path}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("goldenhour"):
            package = source.joinpath(*str(node.module).split("."))
            named = [package.with_suffix(".py"), *(package / f"{a.name}.py" for a in node.names)]
            files |= {file for file in named if file.is_file()}
    return {file.relative_to(REPO_ROOT).as_posix() for file in files}


@pytest.mark.parametrize(
    ("stage_name", "module"),
    [
        ("missed_ksi_lightgbm", "goldenhour.evaluation.missed_ksi"),
        ("report_missed_ksi", "goldenhour.evaluation.missed_ksi_report"),
        ("report_decision_curve", "goldenhour.evaluation.decision_curve_report"),
    ],
)
def test_a_change_in_a_stages_code_reruns_it(stage_name: str, module: str) -> None:
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    code = _own_code(module)
    assert len(code) > 3
    assert code <= set(stages[stage_name]["deps"])
    assert "uv.lock" in stages[stage_name]["deps"]


def test_the_stages_are_wired_to_their_inputs_and_outputs() -> None:
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]

    def relative(*paths: Path) -> set[str]:
        return {path.relative_to(REPO_ROOT).as_posix() for path in paths}

    analysis, report = stages["missed_ksi_lightgbm"], stages["report_missed_ksi"]
    assert analysis["cmd"] == "python -m goldenhour.evaluation.missed_ksi"
    assert relative(
        missed_ksi.DEFAULT_FEATURES_PATH,
        missed_ksi.PRIMARY_PREDICTIONS_PATH,
        missed_ksi.PRIMARY_PATH,
        missed_ksi.PRIMARY_METRICS_PATH,
        missed_ksi.SHAP_PATH,
        missed_ksi.DEFAULT_CONFIG_PATH,
        subgroups.DEFAULT_CONFIG_PATH,
        explanations.DEFAULT_CONFIG_PATH,
    ) <= set(analysis["deps"])
    assert set(analysis["params"]) == {"seeds", "splits.validation_years", "evaluation"}
    assert analysis["metrics"] == [
        {path: {"cache": False}} for path in relative(missed_ksi.DEFAULT_METRICS_PATH)
    ]
    assert report["cmd"] == "python -m goldenhour.evaluation.missed_ksi_report"
    assert relative(missed_ksi.DEFAULT_METRICS_PATH) <= set(report["deps"])
    outputs = relative(
        *(missed_ksi_report.DEFAULT_FIGURES_DIR / name for name in FIGURES),
        missed_ksi_report.DEFAULT_TABLE_PATH,
    )
    assert {path for out in report["outs"] for path in out} == outputs
