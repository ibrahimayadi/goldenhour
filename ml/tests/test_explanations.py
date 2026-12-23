"""Tests of the SHAP explanations and their report (#18, ADR-0024), on synthetic collisions."""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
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

from goldenhour.data.codebook import DEFAULT_GUIDE_PATH, Codebook, FieldSpec, read_codebook
from goldenhour.evaluation import explanation_report, explanations, figures, metrics
from goldenhour.evaluation.calibration import fit_platt
from goldenhour.evaluation.explanations import ExplanationConfig, Labels, Panel
from goldenhour.evaluation.lightgbm_validation import StageError, thresholds
from goldenhour.evaluation.validation import DECIMALS, outcomes, read_years
from goldenhour.features.allowlist import load_allowlist
from goldenhour.features.borderline import NONE, SEPARATOR, with_borderline
from goldenhour.features.borderline import load_config as load_borderline_config
from goldenhour.features.table import select
from goldenhour.models import gate
from goldenhour.models.boosting import Boosting
from goldenhour.models.frozen import FrozenLightGBM, FrozenSeed
from goldenhour.models.frozen_files import FrozenFileError
from goldenhour.models.frozen_variant import FrozenVariant
from goldenhour.params import load_params

REPO_ROOT = explanations.REPO_ROOT
PARAMS = load_params()
ALLOWLIST = load_allowlist()
REAL = explanations.load_config()
CONFIG = REAL.model_copy(update={"sample_size": 1500})
"""The stage's own configuration, with a sample that fits the synthetic year."""
(YEAR,) = PARAMS.splits.validation_years
TRAIN = YEAR - 1
SEALED = (*PARAMS.splits.test_years, *PARAMS.splits.drift_years)
SIZE = 2500
LEVELS = {"P1": "10", "P2": "20"}
PRIMARY_NAMES = list(ALLOWLIST.permitted())
AGE = "child_or_older_casualty"
SETTINGS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.1,
    "num_leaves": 15,
    "min_data_in_leaf": 20,
    "num_threads": 1,
    "deterministic": True,
    "verbosity": -1,
}
CODES: dict[str, dict[str, str]] = {
    "road_type": {"3": "Dual carriageway", "6": "Single carriageway", "7": "Slip road"},
    "light_conditions": {"1": "Daylight", "4": "Darkness - lights lit", "6": "Darkness"},
}
"""The codes of the features drawn value by value; every other categorical feature has two."""
RARE = {"road_type": "7", AGE: "child+older"}
"""Values that too few of the synthetic collisions have."""


def _codes_of(name: str) -> dict[str, str]:
    return CODES.get(name, {"1": f"{name} one", "2": f"{name} two"}) | {"-1": "Missing"}


CATEGORICAL = [
    name
    for name in PRIMARY_NAMES
    if name not in {"latitude", "longitude", "speed_limit", "number_of_vehicles"}
    and not name.endswith(("_involved", "_casualty", "_regime"))
]
CODEBOOK = Codebook(
    {
        ("collision", name): FieldSpec("collision", name, "categorical", codes=_codes_of(name))
        for name in CATEGORICAL
    },
    (),
    {},
)
"""Stands for DfT's data guide, which CI's unit tests do not have."""


def _pick(rng: np.random.Generator, name: str, codes: list[str], size: int) -> pd.Series:
    """Random codes, each equally likely but the rare ones."""
    weights = np.array([0.02 if RARE.get(name) == code else 1.0 for code in codes])
    return pd.Series(rng.choice(codes, size, p=weights / weights.sum()), dtype="string")


def _tables(year: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A year's collisions in both tables' types: a KSI risk that speed, users and age raise."""
    rng = np.random.default_rng(seed)
    columns: dict[str, Any] = {}
    for name in PRIMARY_NAMES:
        if name in CATEGORICAL:
            columns[name] = _pick(rng, name, list(_codes_of(name)), SIZE)
        elif name == "speed_limit":
            columns[name] = rng.choice([20.0, 30.0, 60.0, np.nan], SIZE, p=[0.3, 0.4, 0.28, 0.02])
        elif name == "number_of_vehicles":
            columns[name] = rng.integers(1, 4, SIZE).astype(np.float64)
        elif name in {"latitude", "longitude"}:
            columns[name] = rng.normal(52.0, 1.0, SIZE)
        else:
            columns[name] = rng.random(SIZE) < 0.3
    table = pd.DataFrame(columns)
    wider = {
        name: rng.integers(1, 4, SIZE).astype(np.float64)
        if name == "number_of_casualties"
        else _pick(rng, name, ["none", "child", "older", "child+older", "-1"], SIZE)
        for name in ALLOWLIST.permitted(include_borderline=True)
        if name not in PRIMARY_NAMES
    }
    borderline = pd.DataFrame(wider)
    eta = (
        -2.2
        + 0.03 * table["speed_limit"].fillna(30.0)
        + 1.0 * table["motorcycle_involved"]
        + 0.6 * table["pedestrian_casualty"]
        + 0.4 * (table["light_conditions"] == "6").astype(float)
        + 0.8 * borderline[AGE].str.contains("older").astype(float)
    )
    keys = {
        # Not in the row order, so an order by key is another order.
        "collision_index": [f"{year}{n:06d}" for n in rng.permutation(SIZE)],
        "collision_year": year,
    }
    ksi = pd.Series(rng.random(SIZE) < metrics.sigmoid(eta.to_numpy(dtype=np.float64)))
    return table.assign(**keys, ksi=ksi), borderline.assign(**keys)


def _fitted(table: pd.DataFrame, seed: int, *, wide: bool) -> Boosting:
    return gate.fit(
        Boosting({**SETTINGS, "seed": seed, "feature_fraction": 0.7}, 30),
        select(table, ALLOWLIST, include_borderline=wide),
        table["ksi"],
        ALLOWLIST,
        include_borderline=wide,
    )


def _frozen(model: Boosting, table: pd.DataFrame, seed: int, *, wide: bool) -> FrozenSeed:
    values = select(table, ALLOWLIST, include_borderline=wide)
    risk = gate.predict_risk(model, values, ALLOWLIST, include_borderline=wide)
    calibrator = fit_platt(outcomes(table), risk, PARAMS.evaluation.calibration.probability_epsilon)
    cutoffs = thresholds(calibrator, risk, PARAMS.evaluation.alert_budgets)
    return FrozenSeed(seed=seed, model=model, calibrator=calibrator, thresholds=cutoffs)


def _vouch(directory: Path) -> None:
    """A ``dvc.lock`` for the directory's two frozen models, as DVC writes it."""
    stages = {
        explanations.PRIMARY_STAGE: "primary.pkl",
        explanations.VARIANT_STAGE: "variant.pkl",
    }
    lock = {
        stage: {
            "outs": [
                {
                    "path": name,
                    "md5": hashlib.md5(
                        (directory / name).read_bytes(), usedforsecurity=False
                    ).hexdigest(),
                }
            ]
        }
        for stage, name in stages.items()
    }
    (directory / "dvc.lock").write_text(yaml.safe_dump({"stages": lock}), encoding="utf-8")


def _write(directory: Path, **contents: Any) -> None:
    """Write what the stage reads, and the lock that vouches for the models."""
    for name, content in contents.items():
        if isinstance(content, pd.DataFrame):
            content.to_parquet(directory / f"{name}.parquet", index=False)
        elif isinstance(content, dict):
            (directory / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")
        else:
            (directory / f"{name}.pkl").write_bytes(pickle.dumps(content))
    _vouch(directory)


def _published(name: str, model: FrozenSeed, table: pd.DataFrame, *, wide: bool) -> dict[str, Any]:
    values = select(table, ALLOWLIST, include_borderline=wide)
    risk = gate.predict_risk(model.model, values, ALLOWLIST, include_borderline=wide)
    estimate = metrics.pr_auc(outcomes(table), risk.values)
    return {name: {"metrics": {"pr_auc": {"estimate": estimate}}}}


@pytest.fixture(scope="module")
def contents() -> dict[str, Any]:
    """Every file the stage reads: two models fitted on one year, frozen from the next."""
    train = with_borderline(*_tables(TRAIN, 1))
    parts = {year: _tables(year, year) for year in (TRAIN, YEAR, *SEALED)}
    features, borderline = (
        pd.concat([part[n] for part in parts.values()]).reset_index(drop=True) for n in (0, 1)
    )
    # As the stage reads them: one year, ordered by the collision's index.
    year = with_borderline(
        *(part.sort_values("collision_index").reset_index(drop=True) for part in parts[YEAR])
    )
    seeds = tuple(
        _frozen(_fitted(train, seed, wide=False), year, seed, wide=False) for seed in (0, 1)
    )
    wide = _frozen(_fitted(train, 0, wide=True), year, 0, wide=True)
    versions = {
        "lightgbm_version": version("lightgbm"),
        "sklearn_version": version("scikit-learn"),
    }
    return {
        "features": features,
        "borderline": borderline,
        "primary": FrozenLightGBM(seeds=seeds, priority_levels=LEVELS, **versions),
        "variant": FrozenVariant(
            name="borderline",
            include_borderline=True,
            drop_groups=(),
            frozen=wide,
            priority_levels=LEVELS,
            **versions,
        ),
        "primary_metrics": _published("primary", seeds[0], year, wide=False),
        "variant_metrics": _published("borderline", wide, year, wide=True),
    }


@pytest.fixture(scope="module")
def inputs(contents: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("explanations")
    _write(directory, **contents)
    return directory


def _run(directory: Path, output: Path, **changes: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "params": PARAMS,
        "allowlist": ALLOWLIST,
        "config": CONFIG,
        "codebook": CODEBOOK,
        "borderline_path": directory / "borderline.parquet",
        "primary_path": directory / "primary.pkl",
        "variant_path": directory / "variant.pkl",
        "primary_metrics_path": directory / "primary_metrics.json",
        "variant_metrics_path": directory / "variant_metrics.json",
        "lock_path": directory / "dvc.lock",
        "metrics_path": output,
    }
    return explanations.run(directory / "features.parquet", **(arguments | changes))


@pytest.fixture(scope="module")
def stage(inputs: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    output = tmp_path_factory.mktemp("output") / "reports" / "lightgbm_shap.json"
    return _run(inputs, output), output


@pytest.fixture(scope="module")
def year(inputs: Path) -> pd.DataFrame:
    """The validation year as the stage reads it."""
    tables = (read_years(inputs / f"{name}.parquet", [YEAR]) for name in ("features", "borderline"))
    return with_borderline(*tables)


@pytest.fixture(scope="module")
def sample() -> np.ndarray[Any, Any]:
    """The sampled rows: drawn without replacement with the first seed."""
    rng = np.random.default_rng(PARAMS.seeds[0])
    return np.sort(rng.choice(SIZE, size=CONFIG.sample_size, replace=False))


def _contributions(
    model: FrozenSeed, frame: pd.DataFrame, *, wide: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    values = select(frame, ALLOWLIST, include_borderline=wide)
    explained = gate.explain_risk(model.model, values, ALLOWLIST, include_borderline=wide)
    return values, explained.contributions


# --- the configuration ---


def test_the_configuration_is_what_the_owner_approved() -> None:
    assert REAL.sample_size == 20_000  # K6
    # K7: no date and no location, nor the values that would point to them (ADR-0024).
    assert set(REAL.hidden_groups) == {"temporal", "location"}
    assert set(REAL.hidden_features) == {
        "trunk_road_flag",
        "pedestrian_crossing",
        "reporting_regime",
    }
    primary = [name for panel in REAL.dependence.primary.values() for name in panel.features]
    # Spec §4: speed limit, lighting, road type and vulnerable road users.
    assert primary == [
        "speed_limit",
        "light_conditions",
        "road_type",
        "pedestrian_casualty",
        "cyclist_involved",
        "motorcycle_involved",
    ]
    assert set(primary) <= set(PRIMARY_NAMES)
    # K4: age comes from the model with the borderline tier only.
    assert [p.features for p in REAL.dependence.borderline.values()] == [(AGE,)]
    assert AGE not in PRIMARY_NAMES


def test_every_feature_and_group_has_its_own_plain_name() -> None:
    assert set(REAL.features) == {*PRIMARY_NAMES, AGE}
    assert len(set(REAL.features.values())) == len(REAL.features)
    assert set(REAL.groups) == {feature.group for feature in ALLOWLIST.features}
    assert len(set(REAL.groups.values())) == len(REAL.groups)


def test_the_ages_named_are_the_borderline_tables_values() -> None:
    groups = list(load_borderline_config()[AGE].groups)
    both = SEPARATOR.join(groups)
    assert list(REAL.values[AGE]) == [*groups, both, NONE, "-1"]


@pytest.mark.skipif(not DEFAULT_GUIDE_PATH.is_file(), reason="needs the downloaded data guide")
def test_the_data_guide_names_the_codes_of_every_feature_shown() -> None:
    codebook = read_codebook()
    hidden = {f.name for f in ALLOWLIST.features if f.group in REAL.hidden_groups}
    for name in set(CATEGORICAL) - hidden:
        assert len(codebook.field("collision", name).codes) > 2, name


def _changed(change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    content = REAL.model_dump(mode="json")
    change(content)
    return content


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c.update(quantiles=[0.05, 0.25, 0.25, 0.95]), "must increase"),
        (lambda c: c.update(quantiles=[0.0, 0.25, 0.75, 0.95]), "must increase"),
        (lambda c: c.update(quantiles=[0.05, 0.5, 0.95]), "quantiles"),
        (lambda c: c.update(quantiles=[0.05, 0.25, 0.75, 0.9]), "must be symmetric"),
        (lambda c: c.update(quantiles=[0.05, 0.2, 0.75, 0.95]), "must be symmetric"),
        (lambda c: c.update(sample_size=0), "greater than 0"),
        (lambda c: c.update(min_collisions=0), "greater than 0"),
        (lambda c: c["flags"].pop("False"), "flags must name"),
        (lambda c: c["features"].pop("speed_limit"), "without a plain name"),
        (lambda c: c.update(hidden_groups=["place"]), "hidden_groups"),
        (lambda c: c.update(hidden_features=["trunk_road"]), "without a plain name"),
        (lambda c: c.update(extra=1), "extra"),
    ],
)
def test_an_invalid_configuration_is_refused(
    change: Callable[[dict[str, Any]], None], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        ExplanationConfig.model_validate(_changed(change))


# --- the labels ---


def test_codes_are_written_as_in_the_table_and_numbers_without_decimals() -> None:
    numbers = explanations.codes_of(pd.Series([30.0, np.nan, 2.5]))
    assert numbers.tolist() == ["30", "-1", "2.5"]
    assert explanations.codes_of(pd.Series([True, False])).tolist() == ["True", "False"]
    assert explanations.codes_of(pd.Series(["6", "-1"], dtype="string")).tolist() == ["6", "-1"]


def test_labels_come_from_the_config_then_the_guide_in_a_fixed_order() -> None:
    labels = Labels(CONFIG, CODEBOOK)
    speed = labels.of("speed_limit", pd.Series([60.0, np.nan, 100.0, 20.0]))
    assert list(speed.items()) == [
        ("20", "20 mph"),
        ("60", "60 mph"),
        ("100", "100 mph"),
        ("-1", "Data missing or out of range"),
    ]
    assert labels.of("number_of_vehicles", pd.Series([2.0])) == {"2": "2"}
    assert labels.of("hgv_involved", pd.Series([False, True])) == {"True": "Yes", "False": "No"}
    age = labels.of(AGE, pd.Series(["none", "child+older"], dtype="string"))
    assert list(age.items()) == [("child+older", "Both"), ("none", "Neither")]
    road = labels.of("road_type", pd.Series(["6", "3"], dtype="string"))
    assert list(road.items()) == [("3", "Dual carriageway"), ("6", "Single carriageway")]


@pytest.mark.parametrize("name", ["road_type", AGE])
def test_a_code_without_a_label_stops_the_stage(name: str) -> None:
    with pytest.raises(StageError, match=rf"{name} has codes without a label: \['12'\]"):
        Labels(CONFIG, CODEBOOK).of(name, pd.Series(["12", "-1"], dtype="string"))


# --- importance and dependence ---


def test_importance_adds_a_groups_features_within_each_collision_first() -> None:
    contributions = pd.DataFrame(
        {"latitude": [1.0, -2.0], "longitude": [-1.0, 1.0], "speed_limit": [0.5, -0.5]}
    )
    found = explanations.importance(contributions, ALLOWLIST, CONFIG)
    assert {k: v["mean_absolute"] for k, v in found["features"].items()} == {
        "latitude": 1.5,
        "longitude": 1.0,
        "speed_limit": 0.5,
    }
    # (|1 - 1| + |-2 + 1|) / 2, not 1.5 + 1.0: the two coordinates partly cancel out.
    assert found["groups"] == {
        "location": {"label": "Place", "features": 2, "mean_absolute": 0.5},
        "road": {"label": "Road and junction", "features": 1, "mean_absolute": 0.5},
    }
    assert found["features"]["latitude"]["group"] == "location"
    assert found["features"]["latitude"]["label"] == "Latitude"


def test_dependence_describes_each_value_and_only_counts_the_rare_ones() -> None:
    config = CONFIG.model_copy(update={"min_collisions": 3, "quantiles": (0.1, 0.25, 0.75, 0.9)})
    values = pd.DataFrame({"speed_limit": [30.0, 30.0, 30.0, 60.0, 60.0]})
    contributions = pd.DataFrame({"speed_limit": [0.0, 1.0, 5.0, 7.0, 8.0]})
    panels = {"speed": Panel(title="Speed", features=("speed_limit",))}
    found = explanations.dependence(panels, values, contributions, Labels(config, CODEBOOK))
    assert found["speed"]["title"] == "Speed"
    levels = found["speed"]["features"]["speed_limit"]["values"]
    assert levels["60"] == {"label": "60 mph", "collisions": 2, "reported": False}
    assert levels["30"]["mean"] == 2.0
    assert levels["30"]["quantiles"] == pytest.approx(
        {"p10": 0.2, "p25": 0.5, "p75": 3.0, "p90": 4.2}
    )


def test_the_sample_is_drawn_with_the_first_seed_and_explains_the_primary_model(
    stage: tuple[dict[str, Any], Path],
    contents: dict[str, Any],
    year: pd.DataFrame,
    sample: np.ndarray[Any, Any],
) -> None:
    payload, _ = stage
    assert payload["sample"] == {"collisions": len(sample), "seed": 0}
    assert (payload["year"], payload["collisions"]) == (YEAR, SIZE)
    values, own = _contributions(contents["primary"].seeds[0], year.iloc[sample])
    primary = payload["primary"]
    features = primary["importance"]["features"]
    assert list(features) == PRIMARY_NAMES
    for name, item in features.items():
        assert item["mean_absolute"] == pytest.approx(np.abs(own[name]).mean(), rel=1e-12)
    place = [f.name for f in ALLOWLIST.features if f.group == "location" and f.name in own]
    expected = np.abs(own[place].to_numpy().sum(axis=1)).mean()
    assert primary["importance"]["groups"]["location"]["mean_absolute"] == pytest.approx(expected)
    fast = own.loc[values["speed_limit"] == 60.0, "speed_limit"]
    level = primary["dependence"]["speed_limit"]["features"]["speed_limit"]["values"]["60"]
    assert level["collisions"] == len(fast)
    assert level["mean"] == pytest.approx(fast.mean(), rel=1e-12)
    # The synthetic risk rises with the speed limit, and so do its contributions.
    slow = primary["dependence"]["speed_limit"]["features"]["speed_limit"]["values"]["20"]
    assert slow["mean"] < 0.0 < level["mean"]


def test_age_is_the_borderline_models_and_nothing_else_is(
    stage: tuple[dict[str, Any], Path],
    contents: dict[str, Any],
    year: pd.DataFrame,
    sample: np.ndarray[Any, Any],
) -> None:
    payload, _ = stage
    assert AGE not in json.dumps(payload["primary"])
    borderline = payload["borderline"]
    assert set(borderline) == {"pr_auc", "base", "dependence"}
    assert list(borderline["dependence"]) == ["age"]
    values, own = _contributions(contents["variant"].frozen, year.iloc[sample], wide=True)
    levels = borderline["dependence"]["age"]["features"][AGE]["values"]
    older = own.loc[values[AGE] == "older", AGE]
    assert levels["older"]["mean"] == pytest.approx(older.mean(), rel=1e-12)
    assert levels["older"]["label"] == "Older person"
    assert levels["child+older"]["reported"] is False


# --- the examples ---


def test_priority_levels_follow_the_frozen_cutoffs() -> None:
    cutoffs = {"10": metrics.Cutoff(0.5, 0.4), "20": metrics.Cutoff(0.3, 0.4)}
    frozen = FrozenSeed(0, model=None, calibrator=None, thresholds=cutoffs)  # type: ignore[arg-type]
    calibrated = np.array([0.6, 0.5, 0.4, 0.3, 0.1])
    levels = explanations.priority_of(calibrated, frozen, LEVELS)
    # A collision exactly at a cut-off is not above it.
    assert levels.tolist() == ["P1", "P2", "P2", "P3", "P3"]


def test_the_median_is_the_lower_one_and_ties_follow_the_index() -> None:
    risk = np.array([0.9, 0.2, 0.4, 0.4, 0.4, 0.8])
    keys = np.array(["f", "e", "d", "b", "c", "a"])
    every = np.arange(6)
    # In order: e (0.2), b, c, d (0.4 each), a (0.8), f (0.9); the third of six is c.
    assert explanations.median_row(risk, keys, every) == 4
    assert explanations.median_row(risk, keys, np.array([0, 1, 5])) == 5
    assert explanations.median_row(risk, keys, np.array([3])) == 3


def test_each_example_is_at_its_levels_median_over_the_whole_year(
    stage: tuple[dict[str, Any], Path], contents: dict[str, Any], year: pd.DataFrame
) -> None:
    frozen = contents["primary"].seeds[0]
    values, own = _contributions(frozen, year)
    risk = gate.predict_risk(frozen.model, values, ALLOWLIST)
    calibrated = gate.calibrate(frozen.calibrator, risk).values
    high, low = (frozen.thresholds[budget].score for budget in ("10", "20"))
    members = {
        "P1": calibrated > high,
        "P2": (calibrated > low) & (calibrated <= high),
        "P3": calibrated <= low,
    }
    examples = stage[0]["primary"]["examples"]
    assert list(examples) == ["P1", "P2", "P3"]
    assert sum(example["collisions"] for example in examples.values()) == SIZE
    for level, example in examples.items():
        rows = np.flatnonzero(members[level])
        ordered = sorted(rows, key=lambda r: (calibrated[r], year["collision_index"].iloc[r]))
        row = ordered[(len(ordered) - 1) // 2]
        assert example["collisions"] == len(rows)
        assert example["risk"] == pytest.approx(calibrated[row], rel=1e-12)
        assert example["risk_before_calibration"] == pytest.approx(risk.values[row], rel=1e-12)
        found = {name: item["contribution"] for name, item in example["features"].items()}
        assert found == pytest.approx(own.iloc[row].to_dict(), rel=1e-9, abs=1e-12)
        # The contributions and the base value add up to the risk's log-odds.
        total = stage[0]["primary"]["base"] + sum(found.values())
        before = example["risk_before_calibration"]
        assert total == pytest.approx(math.log(before / (1.0 - before)), abs=1e-9)


def test_the_examples_show_no_index_and_no_value_of_time_or_place(
    stage: tuple[dict[str, Any], Path], year: pd.DataFrame
) -> None:
    payload, path = stage
    hidden = {
        "hour_of_day",
        "day_of_week",
        "month",
        "latitude",
        "longitude",
        "police_force",
        "local_authority",
        "trunk_road_flag",
        "pedestrian_crossing",
        "reporting_regime",
    }
    for example in payload["primary"]["examples"].values():
        for name, item in example["features"].items():
            assert (item["value"] is None) == (name in hidden), name
            assert set(item) == {"label", "value", "contribution"}
    texts = [path.read_text(encoding="utf-8"), explanation_report.table_of(payload)]
    for text in texts:
        assert not any(index in text for index in year["collision_index"])


def test_the_committed_examples_hide_the_same_values() -> None:
    """The published file itself, not only a synthetic one, keeps to K7."""
    published = json.loads(explanations.DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    hidden = {f.name for f in ALLOWLIST.features if f.group in REAL.hidden_groups}
    hidden |= set(REAL.hidden_features)
    examples = published["primary"]["examples"]
    assert list(examples) == ["P1", "P2", "P3"]
    for example in examples.values():
        assert set(example) == {"collisions", "risk", "risk_before_calibration", "features"}
        assert list(example["features"]) == PRIMARY_NAMES
        found = {name for name, item in example["features"].items() if item["value"] is None}
        assert found == hidden
    assert published["sample"] == {"collisions": REAL.sample_size, "seed": PARAMS.seeds[0]}


def test_a_level_without_a_collision_stops_the_stage(
    contents: dict[str, Any], year: pd.DataFrame
) -> None:
    seed = contents["primary"].seeds[0]
    frozen = replace(seed, thresholds={**seed.thresholds, "10": metrics.Cutoff(1.0, 0.0)})
    values = select(year, ALLOWLIST)
    risk = gate.predict_risk(frozen.model, values, ALLOWLIST)
    keys = year["collision_index"].to_numpy(dtype=str)
    with pytest.raises(StageError, match="no collision has priority level P1"):
        explanations.examples(
            frozen, LEVELS, values, keys, risk, ALLOWLIST, Labels(CONFIG, CODEBOOK)
        )


# --- the stage ---


def test_the_stage_reads_the_validation_year_only(
    contents: dict[str, Any],
    stage: tuple[dict[str, Any], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[Any] = []
    original = pd.read_parquet

    def spy(path: Path, **kwargs: Any) -> pd.DataFrame:
        asked.append(kwargs["filters"])
        return original(path, **kwargs)

    only = {
        name: contents[name][contents[name]["collision_year"] == YEAR]
        for name in ("features", "borderline")
    }
    _write(tmp_path, **(contents | only))
    monkeypatch.setattr(pd, "read_parquet", spy)
    _run(tmp_path, tmp_path / "shap.json")
    assert asked == [[("collision_year", "in", [YEAR])]] * 2
    assert (tmp_path / "shap.json").read_bytes() == stage[1].read_bytes()


def test_two_runs_write_the_same_bytes(
    inputs: Path, stage: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    payload = _run(inputs, tmp_path / "again.json")
    assert payload == stage[0]
    written = (tmp_path / "again.json").read_bytes()
    assert written == stage[1].read_bytes()
    assert json.loads(written) == payload
    assert b"\r" not in written


def test_the_outcomes_change_nothing_but_the_check(
    contents: dict[str, Any], stage: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    features = contents["features"].assign(ksi=~contents["features"]["ksi"])
    _write(tmp_path, **(contents | {"features": features}))
    with pytest.raises(StageError, match="the primary model has PR-AUC"):
        _run(tmp_path, tmp_path / "shap.json")
    assert not (tmp_path / "shap.json").exists()
    year = features[features["collision_year"] == YEAR].merge(
        contents["borderline"], on=["collision_index", "collision_year"], validate="one_to_one"
    )
    published = {
        "primary_metrics": _published("primary", contents["primary"].seeds[0], year, wide=False),
        "variant_metrics": _published("borderline", contents["variant"].frozen, year, wide=True),
    }
    _write(tmp_path, **(contents | {"features": features} | published))
    found, expected = _run(tmp_path, tmp_path / "shap.json"), deepcopy(stage[0])
    for name in ("primary", "borderline"):
        assert found[name].pop("pr_auc") != expected[name].pop("pr_auc")
    assert found == expected


@pytest.mark.parametrize("name", ["primary", "borderline"])
def test_a_model_that_is_not_the_published_one_is_never_explained(
    contents: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    key = {"primary": "primary_metrics", "borderline": "variant_metrics"}[name]
    published = deepcopy(contents[key])
    published[name]["metrics"]["pr_auc"]["estimate"] += 1e-7
    _write(tmp_path, **(contents | {key: published}))
    monkeypatch.setattr(gate, "explain_risk", lambda *_, **__: pytest.fail("explained unchecked"))
    with pytest.raises(StageError, match=f"the {name} model has PR-AUC"):
        _run(tmp_path, tmp_path / "shap.json")


@pytest.mark.parametrize("name", ["primary", "variant"])
def test_a_model_file_the_lock_does_not_record_stops_the_stage(
    contents: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    _write(tmp_path, **contents)
    with (tmp_path / f"{name}.pkl").open("ab") as handle:
        handle.write(b"\0")
    monkeypatch.setattr(pd, "read_parquet", lambda *_, **__: pytest.fail("the data was read"))
    with pytest.raises(FrozenFileError, match="is not loaded"):
        _run(tmp_path, tmp_path / "shap.json")


@pytest.mark.parametrize("name", ["primary", "variant"])
def test_a_model_of_another_seed_stops_the_stage(
    contents: dict[str, Any], tmp_path: Path, name: str
) -> None:
    model = contents[name]
    if name == "primary":
        other = replace(model, seeds=model.seeds[::-1])
    else:
        other = replace(model, frozen=replace(model.frozen, seed=1))
    _write(tmp_path, **(contents | {name: other}))
    with pytest.raises(StageError, match="must be the first seed's"):
        _run(tmp_path, tmp_path / "shap.json")


def test_another_number_of_years_or_a_small_year_is_refused(inputs: Path, tmp_path: Path) -> None:
    splits = PARAMS.splits.model_copy(update={"validation_years": [TRAIN, YEAR]})
    two = PARAMS.model_copy(update={"splits": splits})
    with pytest.raises(ValueError, match="exactly one validation year"):
        _run(inputs, tmp_path / "shap.json", params=two)
    large = CONFIG.model_copy(update={"sample_size": SIZE + 1})
    with pytest.raises(ValueError, match="fewer than"):
        _run(inputs, tmp_path / "shap.json", config=large)


def test_the_command_runs_the_stage_with_the_projects_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(explanations, "run", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(explanations, "read_codebook", lambda: CODEBOOK)
    assert explanations.main([]) == 0
    assert calls == [
        {"params": PARAMS, "allowlist": ALLOWLIST, "config": REAL, "codebook": CODEBOOK}
    ]


# --- the report ---


def test_the_table_quotes_the_metrics_file(stage: tuple[dict[str, Any], Path]) -> None:
    payload, _ = stage
    lines = explanation_report.table_of(payload).splitlines()
    assert all(line == line.rstrip() for line in lines)
    features = payload["primary"]["importance"]["features"].values()
    rows = [f"| {item['label']} | {item['mean_absolute']:.{DECIMALS}f} |" for item in features]
    listed = [line for line in lines if line in set(rows)]
    assert sorted(listed) == sorted(rows)
    sizes = [float(line.split("|")[2]) for line in listed]
    assert sizes == sorted(sizes, reverse=True)
    level = payload["primary"]["dependence"]["speed_limit"]["features"]["speed_limit"]["values"][
        "60"
    ]
    mean, low, high = (
        f"{value:+.{DECIMALS}f}"
        for value in (level["mean"], level["quantiles"]["p5"], level["quantiles"]["p95"])
    )
    row = f"| Speed limit | 60 mph | {level['collisions']:,} | {mean} | {low} to {high} | "
    row += f"{math.exp(level['mean']):.2f} |"
    assert row in lines
    rare = payload["primary"]["dependence"]["road_type"]["features"]["road_type"]["values"]["7"]
    few = next(line for line in lines if line.startswith("**Too few collisions"))
    assert f"Road type: Slip road ({rare['collisions']})" in few
    assert sum(line.endswith("| not shown |") for line in lines) == 0
    # In each example: 3 values of time, 4 of place and the 3 that would point to them.
    assert sum("| not shown |" in line for line in lines) == 3 * 10


def test_the_table_says_what_the_numbers_are_not(stage: tuple[dict[str, Any], Path]) -> None:
    text = explanation_report.table_of(stage[0])
    assert "not what causes a severe collision" in text
    assert "how a police force records" in text
    assert "before calibration" in text
    assert "Groups may share credit too" in text
    assert "can still hint at it" in text
    assert "The hour, day, month, coordinates, police force and local authority are not" in text
    assert "P1 is the top 10% by risk, P2 the rest of the top 20%, P3 all others." in text
    assert "## Age (the model with the borderline tier, not the primary model)" in text


def _figure(name: str, payload: dict[str, Any]) -> Any:
    (draw,) = [draw for file, draw in explanation_report.FIGURES.items() if name in file]
    figure = draw(payload)
    figure.canvas.draw()
    return figure


def test_the_importance_figure_shows_every_group_and_feature_in_order(
    stage: tuple[dict[str, Any], Path],
) -> None:
    payload, _ = stage
    figure = _figure("importance", payload)
    for axis, kind in zip(figure.get_axes(), ("groups", "features"), strict=True):
        items = payload["primary"]["importance"][kind].values()
        shown = {
            label.get_text(): bar.get_width()
            for label, bar in zip(axis.get_yticklabels(), axis.patches, strict=True)
        }
        assert shown == pytest.approx({i["label"]: i["mean_absolute"] for i in items}, abs=1e-9)
        assert list(shown.values()) == sorted(shown.values(), reverse=True)
        assert axis.yaxis_inverted()  # the largest is at the top
    plt.close(figure)


def test_the_dependence_figures_show_every_described_value(
    stage: tuple[dict[str, Any], Path],
) -> None:
    payload, _ = stage
    for name, model in (("dependence", "primary"), ("age", "borderline")):
        figure = _figure(name, payload)
        panels = payload[model]["dependence"].values()
        for axis, panel in zip(figure.get_axes(), panels, strict=True):
            levels = [
                level
                for feature in panel["features"].values()
                for level in feature["values"].values()
                if level["reported"]
            ]
            assert axis.get_title() == panel["title"]
            texts = [label.get_text() for label in axis.get_yticklabels()]
            for text, level in zip(texts, levels, strict=True):
                assert text.endswith(f"{level['label']} ({level['collisions']:,})")
            means = next(line for line in axis.get_lines() if line.get_label() == "Mean")
            assert list(means.get_xdata()) == pytest.approx([v["mean"] for v in levels], abs=1e-9)
            wide, middle = axis.collections
            for lines, ends in ((wide, ("p5", "p95")), (middle, ("p25", "p75"))):
                found = [segment[:, 0].tolist() for segment in lines.get_segments()]
                expected = [[level["quantiles"][end] for end in ends] for level in levels]
                assert np.array(found) == pytest.approx(np.array(expected), abs=1e-9)
        plt.close(figure)


@pytest.mark.parametrize("name", ["importance", "dependence", "age", "examples"])
def test_every_figure_says_that_contributions_are_before_calibration(
    stage: tuple[dict[str, Any], Path], name: str
) -> None:
    figure = _figure(name, stage[0])
    labels = [axis.get_xlabel() for axis in figure.get_axes()]
    assert all("before calibration" in label for label in labels if label)
    assert any(labels)
    plt.close(figure)


def test_the_examples_figure_names_its_model_year_and_levels(
    stage: tuple[dict[str, Any], Path],
) -> None:
    figure = _figure("examples", stage[0])
    title = figure.get_suptitle().replace("\n", " ")
    for part in ("primary LightGBM", str(YEAR), "P1 is the top 10% by risk", "top 20%"):
        assert part in title
    plt.close(figure)


def test_the_age_figure_names_its_model(stage: tuple[dict[str, Any], Path]) -> None:
    figure = _figure("age", stage[0])
    title = figure.get_suptitle()
    assert "borderline tier" in title
    assert "not the primary model" in title
    plt.close(figure)


def test_the_example_figures_bars_add_up_to_the_prediction(
    stage: tuple[dict[str, Any], Path],
) -> None:
    payload, _ = stage
    figure = _figure("examples", payload)
    examples = payload["primary"]["examples"]
    for axis, (level, example) in zip(figure.get_axes(), examples.items(), strict=True):
        before = f"{example['risk_before_calibration']:.1%} before calibration"
        assert axis.get_title() == f"{level}: risk {example['risk']:.1%} ({before})"
        raises, lowers = axis.containers
        assert all(bar.get_width() >= 0.0 for bar in raises)
        assert all(bar.get_width() <= 0.0 for bar in lowers)
        drawn = sum(bar.get_width() for bar in (*raises, *lowers))
        total = sum(item["contribution"] for item in example["features"].values())
        assert drawn == pytest.approx(total, abs=1e-7)
        texts = [label.get_text().replace("\n", " ") for label in axis.get_yticklabels()]
        assert len(texts) == explanation_report.SHOWN + 1
        others = len(example["features"]) - explanation_report.SHOWN
        assert texts[-1] == f"The {others} other features together"
        for item in example["features"].values():
            for text in texts:
                if text.startswith(f"{item['label']}: "):
                    assert text == f"{item['label']}: {item['value'] or 'not shown'}"
    plt.close(figure)


@pytest.mark.parametrize("name", ["importance", "dependence", "age", "examples"])
def test_the_figures_ignore_the_float_noise_between_machines(
    stage: tuple[dict[str, Any], Path], name: str
) -> None:
    def noisy(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: noisy(item) for key, item in value.items()}
        return value * (1 + 4e-16) if isinstance(value, float) else value

    def drawn(payload: dict[str, Any]) -> tuple[list[Any], bytes]:
        figure = _figure(name, payload)
        axes = figure.get_axes()
        lines = [np.asarray(line.get_xdata()).tolist() for a in axes for line in a.get_lines()]
        bars = [bar.get_width() for a in axes for bar in a.patches]
        ends = [s[:, 0].tolist() for a in axes for c in a.collections for s in c.get_segments()]
        pixels = bytes(figure.canvas.buffer_rgba())
        plt.close(figure)
        return [lines, bars, ends], pixels

    payload, _ = stage
    assert noisy(payload) != payload
    assert drawn(noisy(payload)) == drawn(payload)


@pytest.mark.parametrize("name", ["importance", "dependence", "age", "examples"])
def test_the_figures_labels_and_legends_hide_nothing(
    stage: tuple[dict[str, Any], Path], name: str
) -> None:
    payload = deepcopy(stage[0])
    # DfT's longest labels, in the places where they can appear.
    light = payload["primary"]["dependence"]["light"]["features"]["light_conditions"]["values"]
    light["6"]["label"] = "Darkness - lighting unknown"
    light["-1"]["label"] = "Data missing or out of range"
    for example in payload["primary"]["examples"].values():
        surface = example["features"]["road_surface_conditions"]
        surface["value"] = "Data missing or out of range"
        surface["contribution"] = 0.5
        control = example["features"]["junction_control"]
        control["value"] = "Not at junction or within 20 metres"
        control["contribution"] = 0.5
        junction = example["features"]["junction_detail"]
        junction["value"] = "Junction with more than four arms (not roundabout)"
        junction["contribution"] = -0.5
    figure = _figure(name, payload)
    page = figure.bbox
    plots = [axis.get_window_extent() for axis in figure.get_axes()]
    for legend in figure.legends:
        box = legend.get_window_extent()
        assert page.x0 <= box.x0 < box.x1 <= page.x1
        assert page.y0 <= box.y0 < box.y1 <= page.y1
        labels = [axis.xaxis.label.get_window_extent() for axis in figure.get_axes()]
        assert all(box.y1 <= other.y0 for other in (*plots, *labels) if other.height > 0)
    for axis, plot in zip(figure.get_axes(), plots, strict=True):
        assert plot.width > 0.3 * page.width / len({round(p.x0) for p in plots})
        texts = [axis.title, *axis.get_yticklabels(), axis.xaxis.label, figure.texts[0]]
        for box in (text.get_window_extent() for text in texts if text.get_text()):
            assert page.x0 <= box.x0 < box.x1 <= page.x1
            assert page.y0 <= box.y0 < box.y1 <= page.y1
        left, right = axis.get_xlim()
        ticks = [t for t in axis.get_xticklabels() if left <= t.get_position()[0] <= right]
        shown = [t.get_window_extent() for t in ticks if t.get_visible() and t.get_text()]
        assert all(following.x0 > one.x1 for one, following in pairwise(shown))
        rows = sorted((t.get_window_extent() for t in axis.get_yticklabels()), key=lambda b: b.y0)
        assert all(above.y0 >= below.y1 for below, above in pairwise(rows))
    plt.close(figure)


def test_the_report_is_written_from_the_file_with_the_same_bytes(
    stage: tuple[dict[str, Any], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload, path = stage
    first, second = (
        explanation_report.run(
            config=figures.load_config(),
            metrics_path=path,
            figures_dir=tmp_path / name / "figures",
            table_path=tmp_path / name / "tables" / "table.md",
        )
        for name in ("first", "second")
    )
    assert [file.name for file in first] == [*explanation_report.FIGURES, "table.md"]
    assert [file.read_bytes() for file in first] == [file.read_bytes() for file in second]
    assert first[-1].read_text(encoding="utf-8") == explanation_report.table_of(payload)
    assert b"\r" not in first[-1].read_bytes()
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(explanation_report, "run", lambda **kwargs: calls.append(kwargs))
    assert explanation_report.main([]) == 0
    assert calls == [{"config": figures.load_config()}]


def test_the_stages_are_wired_to_their_inputs_and_outputs() -> None:
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]

    def relative(*paths: Path) -> set[str]:
        return {path.relative_to(REPO_ROOT).as_posix() for path in paths}

    explain, report = stages["explain_lightgbm"], stages["report_explanations"]
    assert explain["cmd"] == "python -m goldenhour.evaluation.explanations"
    assert relative(
        explanations.PRIMARY_PATH,
        explanations.VARIANT_PATH,
        explanations.PRIMARY_METRICS_PATH,
        explanations.VARIANT_METRICS_PATH,
        explanations.DEFAULT_FEATURES_PATH,
        explanations.DEFAULT_BORDERLINE_PATH,
        explanations.DEFAULT_CONFIG_PATH,
        DEFAULT_GUIDE_PATH,
    ) <= set(explain["deps"])
    assert explain["metrics"] == [
        {path: {"cache": False}} for path in relative(explanations.DEFAULT_METRICS_PATH)
    ]
    # The lock vouches for the files that these stages write.
    for stage_name, path in (
        (explanations.PRIMARY_STAGE, explanations.PRIMARY_PATH),
        (explanations.VARIANT_STAGE, explanations.VARIANT_PATH),
    ):
        assert relative(path) <= {str(out) for out in stages[stage_name]["outs"]}
    assert report["cmd"] == "python -m goldenhour.evaluation.explanation_report"
    assert relative(explanations.DEFAULT_METRICS_PATH) <= set(report["deps"])
    figures_dir = explanation_report.DEFAULT_FIGURES_DIR
    outputs = relative(
        *(figures_dir / name for name in explanation_report.FIGURES),
        explanation_report.DEFAULT_TABLE_PATH,
    )
    assert {path for out in report["outs"] for path in out} == outputs
