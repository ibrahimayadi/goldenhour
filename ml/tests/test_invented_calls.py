"""Tests of the invented calls and their report (#18, ADR-0024), with a made-up model."""

from __future__ import annotations

import ast
import hashlib
import json
import pickle
import sys
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from datetime import date
from importlib.metadata import version
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.dataset as dataset
import pyarrow.parquet as parquet
import pytest
import yaml
from matplotlib.colors import to_rgba
from pydantic import ValidationError

from goldenhour.data import reporting_systems
from goldenhour.data.codebook import DEFAULT_GUIDE_PATH, read_codebook
from goldenhour.evaluation import (
    explanations,
    figures,
    invented_calls,
    invented_calls_report,
    suite,
)
from goldenhour.evaluation.calibration import fit_platt
from goldenhour.evaluation.invented_calls import CallsConfig
from goldenhour.evaluation.lightgbm_validation import StageError, thresholds
from goldenhour.evaluation.metrics import Cutoff, sigmoid
from goldenhour.evaluation.validation import DECIMALS
from goldenhour.features.allowlist import load_allowlist
from goldenhour.features.table import Forces, feature_specs, load_forces
from goldenhour.models import gate
from goldenhour.models.boosting import Boosting
from goldenhour.models.frozen import FrozenLightGBM, FrozenSeed
from goldenhour.models.frozen_files import FrozenFileError
from goldenhour.params import load_params

REPO_ROOT = invented_calls.REPO_ROOT
PARAMS = load_params()
SEED = PARAMS.seeds[0]
(YEAR,) = PARAMS.splits.validation_years
ALLOWLIST = load_allowlist()
NAMES = list(ALLOWLIST.permitted())
CONFIG = invented_calls.load_config()
WORDS = explanations.load_config()
FRAME = invented_calls.frame_of(CONFIG.calls, ALLOWLIST)
ADOPTED = {
    "13": ("West Yorkshire", date(2021, 4, 1)),
    "36": ("Norfolk", date(2016, 2, 1)),
    "37": ("Suffolk", date(2016, 2, 1)),
    "12": ("North Yorkshire", None),
}
FORCES = Forces(codes={code: code for code in ADOPTED}, adoption=ADOPTED)
SIZE = 4000

needs_guide = pytest.mark.skipif(
    not DEFAULT_GUIDE_PATH.exists(), reason="the data guide is a pipeline output"
)
needs_table = pytest.mark.skipif(
    not (DEFAULT_GUIDE_PATH.exists() and reporting_systems.DEFAULT_TABLE_PATH.exists()),
    reason="the adoption table is a pipeline output",
)


class _Opened:
    """The files Python opens while ``files`` is a set."""

    files: set[Path] | None = None

    @classmethod
    def hook(cls, event: str, arguments: tuple[Any, ...]) -> None:
        if cls.files is None or event != "open" or not isinstance(arguments[0], str | Path):
            return
        cls.files.add(Path(arguments[0]).resolve())


sys.addaudithook(_Opened.hook)


class Guide:
    """A data guide that names every code as itself, for the fields the calls use."""

    def field(self, table: str, name: str) -> Any:
        assert table == "collision"

        class Field:
            codes = {str(code): f"{name} {code}" for code in range(-1, 100)}  # noqa: RUF012

        return Field


def _train(seed: int = 0) -> pd.DataFrame:
    """Made-up training rows that hold every code of the calls, and others."""
    rng = np.random.default_rng(seed)
    columns: dict[str, Any] = {}
    for name in NAMES:
        column = FRAME[name]
        if isinstance(column.dtype, pd.StringDtype):
            codes = sorted({*column, "another"})
            columns[name] = pd.Series(rng.choice(codes, SIZE), dtype="string")
        elif column.dtype == bool:
            columns[name] = rng.random(SIZE) < 0.2
        else:
            columns[name] = rng.choice([*column.unique(), column.mean() + 1.0], SIZE)
    return pd.DataFrame(columns)


def _model(seed: int = SEED) -> FrozenLightGBM:
    """A small model whose risk depends on the features that separate the calls."""
    train = _train()
    eta = -2.0 + 2.5 * train["motorcycle_involved"] + 1.5 * train["pedestrian_casualty"]
    eta += 0.02 * (train["speed_limit"] - 40.0) + 0.6 * (train["hour_of_day"] == "22").astype(float)
    ksi = pd.Series(np.random.default_rng(1).random(SIZE) < sigmoid(eta.to_numpy(dtype=float)))
    settings = {
        "objective": "binary",
        "learning_rate": 0.2,
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "num_threads": 1,
        "deterministic": True,
        "verbosity": -1,
        "seed": SEED,
    }
    model = gate.fit(Boosting(settings, 40), train, ksi, ALLOWLIST)
    risk = gate.predict_risk(model, train, ALLOWLIST)
    epsilon = suite.Settings.from_params(PARAMS).epsilon
    calibrator = fit_platt(ksi.to_numpy(dtype=np.float64), risk, epsilon)
    cutoffs = thresholds(calibrator, risk, PARAMS.evaluation.alert_budgets)
    return FrozenLightGBM(
        seeds=(FrozenSeed(seed=seed, model=model, calibrator=calibrator, thresholds=cutoffs),),
        priority_levels={"P1": "10", "P2": "20"},
        lightgbm_version=version("lightgbm"),
        sklearn_version=version("scikit-learn"),
    )


@pytest.fixture(scope="module")
def frozen() -> FrozenLightGBM:
    return _model()


def _write(directory: Path, frozen: FrozenLightGBM) -> Path:
    """The model's file and a lock that records it."""
    data = pickle.dumps(frozen)
    (directory / "model.pkl").write_bytes(data)
    md5 = hashlib.md5(data, usedforsecurity=False).hexdigest()
    lock = {explanations.PRIMARY_STAGE: {"outs": [{"path": "model.pkl", "md5": md5}]}}
    (directory / "dvc.lock").write_text(yaml.safe_dump({"stages": lock}), encoding="utf-8")
    return directory


def _run(directory: Path, output: Path, **changes: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "params": PARAMS,
        "allowlist": ALLOWLIST,
        "config": CONFIG,
        "words": WORDS,
        "codebook": Guide(),
        "forces": FORCES,
        "model_path": directory / "model.pkl",
        "lock_path": directory / "dvc.lock",
        "metrics_path": output,
    }
    return invented_calls.run(**(arguments | changes))


@pytest.fixture(scope="module")
def inputs(frozen: FrozenLightGBM, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write(tmp_path_factory.mktemp("calls"), frozen)


@pytest.fixture(scope="module")
def stage(inputs: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    output = tmp_path_factory.mktemp("output") / "reports" / "lightgbm_calls.json"
    return _run(inputs, output), output


def _changed(key: str, **features: Any) -> CallsConfig:
    """The calls with some features of one of them changed; ``None`` leaves a feature out."""
    call = CONFIG.calls[key]
    new = {k: v for k, v in (call.features | features).items() if v is not None}
    calls = CONFIG.calls | {key: call.model_copy(update={"features": new})}
    return CONFIG.model_copy(update={"calls": calls})


FIRST, RURAL, SHUNT = CONFIG.calls


# --- the calls ---


def test_there_are_three_calls_of_the_kinds_the_owner_chose() -> None:
    kinds = ["pedestrian_casualty", "motorcycle_involved", "speed_limit", "number_of_vehicles"]
    assert FRAME[kinds].to_numpy().tolist() == [
        [True, False, 30.0, 1.0],
        [False, True, 60.0, 2.0],
        [False, False, 30.0, 2.0],
    ]
    assert FRAME["light_conditions"].tolist() == ["4", "1", "1"]
    assert FRAME["urban_or_rural_area"].tolist() == ["1", "2", "1"]


def test_what_a_story_does_not_mention_has_its_simplest_value() -> None:
    simplest = {
        "road_type": "6",
        "weather_conditions": "1",
        "road_surface_conditions": "1",
        "pedestrian_crossing": "0",
        "trunk_road_flag": "2",
        "cyclist_involved": False,
        "hgv_involved": False,
        "bus_or_coach_involved": False,
    }
    for name, value in simplest.items():
        assert (FRAME[name] == value).all(), name


def test_each_title_heads_its_own_story() -> None:
    assert [call.title for call in CONFIG.calls.values()] == [
        "Pedestrian hit on a city street at night",
        "Motorcycle and car at a rural junction by day",
        "Two-car shunt in a town by day",
    ]
    openings = ["A car hit a pedestrian", "A motorcycle and a car collided", "A car ran into"]
    for opening, call in zip(openings, CONFIG.calls.values(), strict=True):
        assert f"00. {opening}" in call.story


def test_each_call_is_in_the_area_its_story_names() -> None:
    """The force, the authority and the coordinates agree with each other."""
    places = FRAME[["police_force", "local_authority", "latitude", "longitude"]]
    assert places.to_numpy().tolist() == [
        ["13", "E08000035", 53.8, -1.5],
        ["36", "E10000020", 52.7, 1.0],
        ["37", "E10000029", 52.1, 1.2],
    ]


@pytest.mark.parametrize(
    ("phrase", "name", "code"),
    [
        ("away from any junction", "junction_detail", "0"),
        ("side road", "junction_detail", "13"),
        ("crossroads", "junction_detail", "16"),
        ("side road", "junction_control", "4"),
        ("traffic lights", "junction_control", "2"),
        ("main road", "first_road_class", "3"),
        ("B road", "first_road_class", "4"),
        ("street lights are on", "light_conditions", "4"),
        ("rural", "urban_or_rural_area", "2"),
    ],
)
def test_a_story_has_a_phrase_exactly_when_the_call_has_its_code(
    phrase: str, name: str, code: str
) -> None:
    told = [phrase in call.story for call in CONFIG.calls.values()]
    assert told == (FRAME[name] == code).tolist()
    assert any(told)


def test_the_junction_fields_agree_with_each_other() -> None:
    """Away from a junction, there is no second road and DfT's form leaves the control blank."""
    away = FRAME["junction_detail"] == "0"
    assert away.tolist() == [True, False, False]
    assert FRAME["second_road_class"].tolist() == ["0", "6", "6"]
    assert (FRAME["junction_control"] == "-1").tolist() == away.tolist()


@needs_guide
def test_only_the_missing_junction_control_has_words_of_its_own() -> None:
    codes = read_codebook().field("collision", "junction_control").codes
    own = dict(CONFIG.words["junction_control"])
    assert own.pop("-1") == "Not recorded (no junction)"
    assert own == {code: codes[code] for code in own}


def test_no_call_names_an_exact_place_or_date() -> None:
    for name in ("latitude", "longitude"):
        assert (FRAME[name].round(1) == FRAME[name]).all()
    for call in CONFIG.calls.values():
        assert not any(str(year) in call.story for year in range(2000, 2100))


@needs_guide
def test_each_story_says_what_the_model_is_given() -> None:
    codebook = read_codebook()
    days = codebook.field("collision", "day_of_week").codes
    for call in CONFIG.calls.values():
        features = call.features
        hour = int(str(features["hour_of_day"]))
        month = CONFIG.words["month"][str(features["month"])]
        opening = f"{days[str(features['day_of_week'])]} in {month}, between {hour:02d}:00 and "
        assert call.story.startswith(f"{opening}{hour + 1:02d}:00."), call.title
        assert f"{features['speed_limit']:g} mph" in call.story
        assert CONFIG.words["local_authority"][str(features["local_authority"])] in call.story
        assert ("pedestrian" in call.story) is features["pedestrian_casualty"]
        assert ("motorcycle" in call.story) is features["motorcycle_involved"]


def test_the_types_are_the_feature_tables() -> None:
    kinds = {"categorical": "string", "numeric": "float64", "binary": "bool"}
    expected = {name: kinds[spec.kind] for name, spec in feature_specs(FORCES).items()}
    assert {name: str(dtype) for name, dtype in FRAME.dtypes.items()} == expected
    assert list(FRAME.columns) == NAMES


@needs_table
def test_the_real_lookups_accept_the_calls() -> None:
    """The data guide names every code, and the forces had the reporting system given."""
    codebook = read_codebook()
    forces = load_forces(
        codebook, reporting_systems.DEFAULT_CONFIG_PATH, reporting_systems.DEFAULT_TABLE_PATH
    )
    invented_calls.check_reporting(FRAME, forces, YEAR)
    named = WORDS.model_copy(update={"values": {**WORDS.values, **CONFIG.words}})
    labels = explanations.Labels(named, codebook)
    for name in NAMES:
        assert len(labels.of(name, FRAME[name])) == FRAME[name].nunique()


@pytest.mark.parametrize(
    "change", [{"shown": 0}, {"calls": {}}, {"score": 1.0}, {"calls": {"one": {"title": "One"}}}]
)
def test_a_wrong_configuration_is_refused(change: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        CallsConfig.model_validate(CONFIG.model_dump() | change)


# --- what stops the stage ---


@pytest.mark.parametrize(
    ("features", "message"),
    [
        ({"speed_limit": None}, r"exactly the primary model's features: \['speed_limit'\]"),
        ({"ksi": True}, r"exactly the primary model's features: \['ksi'\]"),
        ({"child_or_older_casualty": "none"}, "child_or_older_casualty"),
        ({"speed_limit": "30"}, "speed_limit has values of different types"),
        ({"road_type": "77"}, r"never saw these codes of road_type in training: \['77'\]"),
        ({"reporting_regime": False}, rf"reporting system in {YEAR}: \['{FIRST}'\]"),
    ],
)
def test_a_wrong_call_stops_the_stage(
    inputs: Path, tmp_path: Path, features: dict[str, Any], message: str
) -> None:
    output = tmp_path / "output.json"
    with pytest.raises(StageError, match=message):
        _run(inputs, output, config=_changed(FIRST, **features))
    assert not output.exists()


def test_a_feature_of_another_type_than_in_training_is_refused() -> None:
    categories = {n: [*FRAME[n]] for n in NAMES if isinstance(FRAME[n].dtype, pd.StringDtype)}
    invented_calls.check_seen(FRAME, categories)
    with pytest.raises(StageError, match=r"not of the type in training: \['month'\]"):
        invented_calls.check_seen(FRAME.assign(month=11.0), categories)


def test_a_force_reports_as_it_did_in_the_calls_month_of_the_validation_year() -> None:
    adopted = {**ADOPTED, "13": ("West Yorkshire", date(YEAR, 11, 1))}
    forces = Forces(codes=FORCES.codes, adoption=adopted)
    invented_calls.check_reporting(FRAME, forces, YEAR)
    for later in (
        Forces(FORCES.codes, {**ADOPTED, "13": ("West Yorkshire", date(YEAR, 12, 1))}),
        Forces(FORCES.codes, {**ADOPTED, "13": ("West Yorkshire", None)}),
    ):
        with pytest.raises(StageError, match=FIRST):
            invented_calls.check_reporting(FRAME, later, YEAR)


def test_a_code_without_a_label_stops_the_stage(inputs: Path, tmp_path: Path) -> None:
    words = {**CONFIG.words, "local_authority": {"E08000035": "Leeds"}}
    config = CONFIG.model_copy(update={"words": words})
    with pytest.raises(StageError, match="local_authority has codes without a label"):
        _run(inputs, tmp_path / "output.json", config=config)


def test_a_file_the_lock_does_not_record_is_never_unpickled(
    inputs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pickle, "loads", lambda data: pytest.fail("unpickled"))
    (tmp_path / "dvc.lock").write_bytes((inputs / "dvc.lock").read_bytes())
    (tmp_path / "model.pkl").write_bytes((inputs / "model.pkl").read_bytes() + b" ")
    with pytest.raises(FrozenFileError, match="not the file the pipeline wrote"):
        _run(tmp_path, tmp_path / "output.json")


def test_another_seeds_model_is_refused(tmp_path: Path) -> None:
    with pytest.raises(StageError, match="must be the first seed's"):
        _run(_write(tmp_path, _model(seed=SEED + 1)), tmp_path / "output.json")


def test_no_collision_data_is_read(
    inputs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scoring opens the model, its lock and the output alone, and calls no table reader.

    The audit hook sees every file that Python opens; the code and the installed packages are left
    out. A reader written in C++ opens its own files, so pyarrow's for Parquet are replaced too.
    """
    readers = [(pd, "read_parquet"), (pd, "read_csv"), (pd, "read_excel")]
    readers += [(parquet, "read_table"), (parquet, "ParquetFile"), (dataset, "dataset")]
    for module, name in readers:
        monkeypatch.setattr(module, name, lambda *args, **kwargs: pytest.fail("read a table"))
    monkeypatch.setattr(_Opened, "files", set())
    _run(inputs, tmp_path / "output.json")
    folders = [REPO_ROOT, inputs.resolve(), tmp_path.resolve()]
    opened = {
        path
        for path in _Opened.files or set()
        if any(path.is_relative_to(folder) for folder in folders)
        and not path.is_relative_to(Path(sys.prefix).resolve())
        and path.suffix not in {".py", ".pyc"}
    }
    expected = [inputs / "model.pkl", inputs / "dvc.lock", tmp_path / "output.json"]
    assert opened == {path.resolve() for path in expected}
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    data = {dep for dep in stages["explain_calls"]["deps"] if dep.startswith(("data/", "reports/"))}
    assert data == {"data/raw/data-guide.xlsx", "data/reference/reporting_systems.csv"}


# --- the results ---


@pytest.mark.parametrize(
    ("risk", "level"), [(0.9, "P1"), (0.51, "P1"), (0.49, "P2"), (0.31, "P2"), (0.29, "P3")]
)
def test_a_call_gets_the_first_level_whose_cutoff_it_exceeds(risk: float, level: str) -> None:
    assert invented_calls.level_of(risk, {"P1": 0.5, "P2": 0.3}) == level


def test_cutoffs_in_another_order_stop_the_stage() -> None:
    with pytest.raises(StageError, match="do not run from the highest"):
        invented_calls.level_of(0.4, {"P1": 0.3, "P2": 0.5})


@pytest.mark.parametrize("risk", [0.5, 0.3])
def test_a_risk_exactly_at_a_cutoff_stops_the_stage(risk: float) -> None:
    with pytest.raises(StageError, match="exactly at a priority threshold"):
        invented_calls.level_of(risk, {"P1": 0.5, "P2": 0.3})


def test_each_call_has_its_own_risk_level_and_contributions(
    stage: tuple[dict[str, Any], Path], frozen: FrozenLightGBM
) -> None:
    payload, _ = stage
    primary = frozen.primary
    assert payload["cutoffs"] == {
        "P1": primary.thresholds["10"].score,
        "P2": primary.thresholds["20"].score,
    }
    assert list(payload["calls"]) == list(CONFIG.calls)
    booster = primary.model.booster_
    assert booster is not None
    for key, call in payload["calls"].items():
        alone = FRAME.loc[[key]]
        risk = gate.predict_risk(primary.model, alone, ALLOWLIST)
        calibrated = float(gate.calibrate(primary.calibrator, risk).values[0])
        assert call["risk_before_calibration"] == pytest.approx(risk.values[0], rel=1e-12)
        assert call["risk"] == pytest.approx(calibrated, rel=1e-12)
        assert call["risk"] != pytest.approx(call["risk_before_calibration"], rel=1e-3)
        flagged = [b for b in ("10", "20") if calibrated > primary.thresholds[b].score]
        assert call["level"] == {2: "P1", 1: "P2", 0: "P3"}[len(flagged)]
        assert sigmoid(np.array([call["log_odds"]]))[0] == pytest.approx(risk.values[0], rel=1e-9)
        shap = primary.model.predict_contributions(alone)[0]
        found = [call["features"][name]["contribution"] for name in NAMES]
        assert found == pytest.approx(shap[:-1].tolist(), rel=1e-9, abs=1e-12)
        assert payload["base"] == pytest.approx(shap[-1], rel=1e-12)
        assert payload["base"] + sum(found) == pytest.approx(call["log_odds"], rel=1e-9)
        for group, item in call["groups"].items():
            members = [f.name for f in ALLOWLIST.features if f.group == group and f.name in NAMES]
            total = sum(call["features"][name]["contribution"] for name in members)
            assert item["contribution"] == pytest.approx(total, rel=1e-9, abs=1e-12)
        assert set(call["groups"]) == set(WORDS.groups)
    levels = [call["level"] for call in payload["calls"].values()]
    assert len(set(levels)) > 1


def test_the_level_comes_from_the_calibrated_risk(
    frozen: FrozenLightGBM, stage: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    """With P2's cut-off between a call's two risks, only the calibrated one gives its level."""
    for number, (key, call) in enumerate(stage[0]["calls"].items()):
        cutoffs = {
            "10": Cutoff(score=0.9999, tied_fraction=1.0),
            "20": Cutoff(
                score=(call["risk"] + call["risk_before_calibration"]) / 2, tied_fraction=1.0
            ),
        }
        model = replace(frozen, seeds=(replace(frozen.primary, thresholds=cutoffs),))
        (tmp_path / str(number)).mkdir()
        payload = _run(_write(tmp_path / str(number), model), tmp_path / "output.json")
        above = call["risk"] > call["risk_before_calibration"]
        assert payload["calls"][key]["level"] == ("P2" if above else "P3")


def test_the_values_are_given_in_words(stage: tuple[dict[str, Any], Path]) -> None:
    features = stage[0]["calls"][RURAL]["features"]
    expected = {
        "hour_of_day": ("Hour of day", "14:00 to 14:59"),
        "local_authority": ("Local authority", "Norfolk"),
        "speed_limit": ("Speed limit", "60 mph"),
        "number_of_vehicles": ("Number of vehicles", "2"),
        "motorcycle_involved": ("Motorcycle involved", "Yes"),
        "cyclist_involved": ("Cyclist involved", "No"),
        "road_type": ("Road type", "road_type 6"),
        "longitude": ("Longitude", "1"),
    }
    found = {name: (features[name]["label"], features[name]["value"]) for name in expected}
    assert found == expected
    assert stage[0]["calls"][FIRST]["features"]["hour_of_day"]["value"] == "22:00 to 22:59"


def test_the_output_is_the_payload_and_a_rerun_gives_the_same_bytes(
    inputs: Path, stage: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    payload, path = stage
    assert json.loads(path.read_text(encoding="utf-8")) == payload
    _run(inputs, tmp_path / "again.json")
    assert (tmp_path / "again.json").read_bytes() == path.read_bytes()
    assert "None is a real collision" in payload["description"]


def test_the_committed_results_are_the_committed_calls() -> None:
    """The results describe the calls as they are now, with the primary model's published values."""
    reports = REPO_ROOT / "reports" / "metrics"
    payload, validation, shap = (
        json.loads((reports / f"lightgbm_{name}.json").read_text(encoding="utf-8"))
        for name in ("calls", "validation", "shap")
    )
    primary = validation["by_seed"][0]
    assert payload["seed"] == primary["seed"] == SEED
    assert payload["base"] == pytest.approx(shap["primary"]["base"], abs=1e-9)
    levels = {"P1": "10", "P2": "20"}
    assert payload["cutoffs"] == pytest.approx(
        {level: primary["thresholds"][budget]["score"] for level, budget in levels.items()},
        abs=1e-9,
    )
    assert payload["shown"] == CONFIG.shown
    assert list(payload["calls"]) == list(CONFIG.calls)
    flags = {True: WORDS.flags["True"], False: WORDS.flags["False"]}
    for key, call in payload["calls"].items():
        given = CONFIG.calls[key]
        assert (call["title"], call["story"]) == (given.title, given.story)
        assert call["level"] == invented_calls.level_of(call["risk"], payload["cutoffs"])
        assert list(call["features"]) == NAMES
        for name, item in call["features"].items():
            value = given.features[name]
            if isinstance(value, bool):
                assert item["value"] == flags[value]
            elif isinstance(value, float):
                assert item["value"].split()[0] == f"{value:g}"
            elif name in CONFIG.words:
                assert item["value"] == CONFIG.words[name][value]


# --- the report ---


def _noisy(payload: dict[str, Any]) -> dict[str, Any]:
    """The payload with the float noise another machine could give."""
    noisy = deepcopy(payload)
    for call in noisy["calls"].values():
        call["risk"] += 1e-13
        for items in (call["features"], call["groups"]):
            for n, item in enumerate(items.values()):
                item["contribution"] += (-1) ** n * 1e-13
    return noisy


def test_the_bars_are_the_largest_contributions_then_the_rest(
    stage: tuple[dict[str, Any], Path],
) -> None:
    call = stage[0]["calls"][SHUNT]
    bars = invented_calls_report.bars_of(call, 3)
    features = [
        (f"{item['label']}: {item['value']}", item["contribution"])
        for item in call["features"].values()
    ]
    ordered = sorted(features, key=lambda bar: abs(bar[1]), reverse=True)
    assert bars[:3] == ordered[:3]
    label, rest = bars[3]
    assert label == f"The other {len(NAMES) - 3} features together"
    assert rest == pytest.approx(sum(length for _, length in ordered[3:]), abs=1e-12)
    assert len(bars) == 4


def test_the_figure_draws_each_calls_bars(stage: tuple[dict[str, Any], Path]) -> None:
    payload = stage[0]
    figure = invented_calls_report.calls_figure(_noisy(payload))
    try:
        for axis, call in zip(figure.axes, payload["calls"].values(), strict=True):
            bars = invented_calls_report.bars_of(
                invented_calls_report.rounded(call), payload["shown"]
            )
            drawn = [patch.get_width() for patch in axis.patches]
            assert drawn == [length for _, length in bars]
            assert [text.get_text() for text in axis.get_yticklabels()] == [
                name for name, _ in bars
            ]
            colours = {True: to_rgba("C1"), False: to_rgba("C0")}
            for patch in axis.patches:
                assert patch.get_facecolor() == colours[patch.get_width() > 0]
            title = f"{call['title']}: {call['level']}, estimated risk {call['risk']:.0%}"
            assert axis.get_title() == title
            low, high = axis.get_ylim()
            assert low > high
        legend = [text.get_text() for text in figure.legends[0].get_texts()]
        assert legend == ["Raises the risk", "Lowers the risk"]
        shown = [handle.get_facecolor() for handle in figure.legends[0].get_patches()]
        assert shown == [to_rgba("C1"), to_rgba("C0")]
    finally:
        plt.close(figure)


def _signed(value: float) -> str:
    return f"{round(value, DECIMALS) + 0.0:+.{DECIMALS}f}"


def test_the_table_quotes_the_metrics_file(stage: tuple[dict[str, Any], Path]) -> None:
    payload = stage[0]
    table = invented_calls_report.table_of(payload)
    sections = table.split("\n## ")[1:]
    assert len(sections) == len(payload["calls"])
    for section, call in zip(sections, payload["calls"].values(), strict=True):
        assert section.startswith(f"{call['title']}\n\n{call['story']}\n")
        total = call["log_odds"] - payload["base"]
        summary = (
            f"**Priority {call['level']}, estimated risk {call['risk']:.1%}** (calibrated). Before "
            f"calibration, the model's risk is {call['risk_before_calibration']:.1%}: the base "
            f"value ({_signed(payload['base'])}) and the contributions ({_signed(total)}) add up "
            f"to log-odds of {_signed(call['log_odds'])}."
        )
        assert summary in section
        for items, line in (
            (call["groups"], "| {label} | {number} |"),
            (call["features"], "| {label} | {value} | {number} |"),
        ):
            ordered = sorted(items.values(), key=lambda item: -abs(item["contribution"]))
            places = [
                section.index(line.format(**item, number=_signed(item["contribution"])))
                for item in ordered
            ]
            assert places == sorted(places)
    cutoffs = payload["cutoffs"]
    assert f"P1 is an estimated risk above {cutoffs['P1']:.1%}" in table
    assert f"and P2 one above {cutoffs['P2']:.1%} that is not P1" in table
    assert "No call below is a real collision." in table
    assert "-0.000" not in table


def test_a_contribution_that_rounds_to_zero_has_no_minus_sign(
    stage: tuple[dict[str, Any], Path],
) -> None:
    payload = deepcopy(stage[0])
    payload["calls"][FIRST]["features"]["month"]["contribution"] = -1e-5
    assert "| Month | November | +0.000 |" in invented_calls_report.table_of(payload)


def test_the_report_is_written_the_same_twice_and_despite_float_noise(
    stage: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    payload, path = stage
    noisy = tmp_path / "noisy.json"
    noisy.write_text(json.dumps(_noisy(payload)), encoding="utf-8")
    written = []
    for name, source in (("one", path), ("two", path), ("noisy", noisy)):
        figure, table = tmp_path / name / "calls.png", tmp_path / name / "tables" / "calls.md"
        found = invented_calls_report.run(
            config=figures.load_config(), metrics_path=source, figure_path=figure, table_path=table
        )
        assert found == [figure, table]
        written.append((figure.read_bytes(), table.read_bytes()))
    assert written[0] == written[1] == written[2]


# --- the pipeline ---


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
    ("stage_name", "module", "outputs"),
    [
        ("explain_calls", "goldenhour.evaluation.invented_calls", ["DEFAULT_METRICS_PATH"]),
        (
            "report_calls",
            "goldenhour.evaluation.invented_calls_report",
            ["DEFAULT_FIGURE_PATH", "DEFAULT_TABLE_PATH"],
        ),
    ],
)
def test_the_stages_are_wired(stage_name: str, module: str, outputs: list[str]) -> None:
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    stage = stages[stage_name]
    assert stage["cmd"] == f"python -m {module}"
    assert _own_code(module) | {"uv.lock"} <= set(stage["deps"])
    source = {"explain_calls": invented_calls, "report_calls": invented_calls_report}[stage_name]
    written: list[Mapping[str, Any]] = [*stage.get("metrics", []), *stage.get("outs", [])]
    expected = {getattr(source, n).relative_to(REPO_ROOT).as_posix() for n in outputs}
    assert {path for item in written for path in item} == expected
    assert all(options == {"cache": False} for item in written for options in item.values())
    configs = {dep for dep in stage["deps"] if dep.startswith("ml/configs/")}
    if stage_name == "explain_calls":
        assert set(stage["params"]) == {"seeds", "splits.validation_years"}
        names = ["invented_calls", "explanations", "features_allowlist", "codebook"]
        assert configs == {f"ml/configs/{n}.yaml" for n in [*names, "reporting_systems"]}
        assert "models/lightgbm_frozen.pkl" in stage["deps"]
    else:
        assert configs == {"ml/configs/figures.yaml"}
        assert "reports/metrics/lightgbm_calls.json" in stage["deps"]


def test_the_command_lines_run_their_stages(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[Mapping[str, Any]] = []
    monkeypatch.setattr(invented_calls, "read_codebook", Guide)
    monkeypatch.setattr(invented_calls, "load_forces", lambda *paths: paths)
    monkeypatch.setattr(invented_calls, "run", lambda **kwargs: called.append(kwargs))
    monkeypatch.setattr(invented_calls_report, "run", lambda **kwargs: called.append(kwargs))
    assert invented_calls.main([]) == invented_calls_report.main([]) == 0
    scored, drawn = called
    assert (scored["config"], scored["words"], scored["params"]) == (CONFIG, WORDS, PARAMS)
    assert scored["forces"][1:] == (
        reporting_systems.DEFAULT_CONFIG_PATH,
        reporting_systems.DEFAULT_TABLE_PATH,
    )
    assert drawn == {"config": figures.load_config()}
