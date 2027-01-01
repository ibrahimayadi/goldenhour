"""Tests of the export stage (#22, ADR-0032), with a made-up model."""

from __future__ import annotations

import hashlib
import json
import pickle
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import date
from importlib.metadata import version
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from goldenhour.data import reporting_systems
from goldenhour.evaluation import explanations, invented_calls, suite
from goldenhour.evaluation.calibration import Isotonic, fit_platt
from goldenhour.evaluation.lightgbm_validation import StageError, thresholds
from goldenhour.evaluation.metrics import sigmoid
from goldenhour.features.allowlist import load_allowlist
from goldenhour.features.table import MISSING_CODE, Forces, feature_specs
from goldenhour.models import bundle, gate
from goldenhour.models.boosting import Boosting
from goldenhour.models.frozen import FrozenLightGBM, FrozenSeed
from goldenhour.models.frozen_files import FrozenFileError
from goldenhour.params import load_params

REPO_ROOT = bundle.REPO_ROOT
PARAMS = load_params()
SEED = PARAMS.seeds[0]
ALLOWLIST = load_allowlist()
NAMES = list(ALLOWLIST.permitted())
CONFIG = bundle.load_config()
CALLS = invented_calls.load_config()
WORDS = explanations.load_config()
ADOPTED = {
    "13": ("West Yorkshire", date(2021, 4, 1)),
    "36": ("Norfolk", date(2016, 2, 1)),
    "37": ("Suffolk", None),
    "12": ("Not in the model", None),
}
FORCES = Forces(codes={code: code for code in ADOPTED}, adoption=ADOPTED)
KINDS = {name: str(spec.kind) for name, spec in feature_specs(FORCES).items()}
CALLED = invented_calls.frame_of(CALLS.calls, ALLOWLIST)
NEVER_UNKNOWN = {"hour_of_day", "day_of_week", "month", "police_force", "number_of_vehicles"}
SIZE = 3000


class Guide:
    """A data guide that has a label for every code from -1 to 99."""

    def field(self, table: str, name: str) -> Any:
        assert table == "collision"

        class Field:
            codes = {str(code): f"{name} {code}" for code in range(-1, 100)}  # noqa: RUF012

        return Field


def _unknown(name: str) -> bool:
    return KINDS[name] != "binary" and name not in NEVER_UNKNOWN


def _train() -> pd.DataFrame:
    """Made-up training rows with every code of the invented calls, and unknown values."""
    generator = np.random.default_rng(0)
    columns: dict[str, pd.Series] = {}
    for name in NAMES:
        values: list[Any] = list(CALLED[name].unique())
        if KINDS[name] == "binary":
            values = [False, True]
        elif KINDS[name] == "numeric":
            values = [*values, values[0] + 1.0, *([np.nan] if _unknown(name) else [])]
        elif _unknown(name):
            values = sorted({*values, MISSING_CODE})
        columns[name] = pd.Series(generator.choice(values, SIZE), dtype=CALLED[name].dtype)
    return pd.DataFrame(columns)


@pytest.fixture(scope="module")
def frozen() -> FrozenLightGBM:
    """A small model whose risk depends on numbers, codes and flags."""
    train = _train()
    eta = (
        -1.5
        + 2.0 * train["motorcycle_involved"]
        + 1.0 * (train["junction_detail"] == "0").astype(float)
    )
    eta += 0.03 * (train["speed_limit"].fillna(20.0) - 40.0)
    ksi = pd.Series(np.random.default_rng(1).random(SIZE) < sigmoid(eta.to_numpy(dtype=float)))
    settings = {
        "objective": "binary",
        "num_leaves": 8,
        "min_data_in_leaf": 20,
        "num_threads": 1,
        "deterministic": True,
        "verbosity": -1,
        "seed": SEED,
    }
    model = gate.fit(Boosting(settings, 30), train, ksi, ALLOWLIST)
    risk = gate.predict_risk(model, train, ALLOWLIST)
    epsilon = suite.Settings.from_params(PARAMS).epsilon
    calibrator = fit_platt(ksi.to_numpy(dtype=np.float64), risk, epsilon)
    cutoffs = thresholds(calibrator, risk, PARAMS.evaluation.alert_budgets)
    return FrozenLightGBM(
        seeds=(FrozenSeed(seed=SEED, model=model, calibrator=calibrator, thresholds=cutoffs),),
        priority_levels={"P1": "10", "P2": "20"},
        lightgbm_version=version("lightgbm"),
        sklearn_version=version("scikit-learn"),
    )


def _write(directory: Path, frozen: FrozenLightGBM) -> Path:
    """The model's file, a lock that records it, and the report of missing values."""
    data = pickle.dumps(frozen)
    (directory / "model.pkl").write_bytes(data)
    md5 = hashlib.md5(data, usedforsecurity=False).hexdigest()
    lock = {explanations.PRIMARY_STAGE: {"outs": [{"path": "model.pkl", "md5": md5}]}}
    (directory / "dvc.lock").write_text(yaml.safe_dump({"stages": lock}), encoding="utf-8")
    shares = {name: 0.01 if _unknown(name) else 0.0 for name in NAMES}
    years = {str(year): {"missing_share": shares} for year in PARAMS.splits.train_years}
    (directory / "quality.json").write_text(json.dumps({"years": years}), encoding="utf-8")
    return directory


def _run(inputs: Path, output: Path, **changes: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "params": PARAMS,
        "allowlist": ALLOWLIST,
        "config": CONFIG,
        "calls": CALLS,
        "words": WORDS,
        "codebook": Guide(),
        "forces": FORCES,
        "quality_path": inputs / "quality.json",
        "model_path": inputs / "model.pkl",
        "lock_path": inputs / "dvc.lock",
        "directory": output / "export",
        "answers_path": output / "reports" / "answers.json",
    }
    return bundle.run(**(arguments | changes))


@pytest.fixture(scope="module")
def inputs(frozen: FrozenLightGBM, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write(tmp_path_factory.mktemp("frozen"), frozen)


@pytest.fixture(scope="module")
def written(inputs: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("written")
    payload = _run(inputs, output)
    answers = output / "reports" / "answers.json"
    assert json.loads(answers.read_text(encoding="utf-8")) == payload
    return output


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# --- the files ---


def test_the_stage_writes_its_four_files_and_the_answers(written: Path) -> None:
    assert {path.name for path in (written / "export").iterdir()} == set(bundle.FILES)
    for path in written.rglob("*.*"):
        data = path.read_bytes()
        assert data.isascii(), path
        assert b"\r" not in data, path
        assert data.endswith(b"\n"), path
        assert not data.endswith(b"\n\n"), path


def test_a_second_run_writes_the_same_bytes(inputs: Path, written: Path, tmp_path: Path) -> None:
    _run(inputs, tmp_path)
    for path in written.rglob("*.*"):
        assert (tmp_path / path.relative_to(written)).read_bytes() == path.read_bytes(), path


def test_the_files_alone_give_the_answers(written: Path) -> None:
    """Read as the API will: no pandas, no project code, one row of numbers per call."""
    export = written / "export"
    payload = _json(written / "reports" / "answers.json")
    features = _json(export / "metadata.json")["features"]
    columns = []
    for feature in features:
        values = payload["inputs"][feature["name"]]
        if feature["kind"] == "categorical":
            values = [feature["codes"].index(value) for value in values]
        columns.append([np.nan if value is None else float(value) for value in values])
    matrix = np.array(columns, dtype=np.float64).T
    booster = lightgbm.Booster(model_str=(export / "model.txt").read_text(encoding="utf-8"))
    before = np.asarray(booster.predict(matrix))
    assert before.tolist() == payload["answers"]["risk_before_calibration"]
    contributions = np.asarray(booster.predict(matrix, pred_contrib=True))
    expected = payload["answers"]["contributions"]
    assert list(expected) == [feature["name"] for feature in features]
    assert contributions[:, :-1].T.tolist() == list(expected.values())
    assert set(contributions[:, -1]) == {payload["answers"]["base"]}

    platt = _json(export / "calibration.json")
    clipped = np.clip(before, platt["epsilon"], 1 - platt["epsilon"])
    risk = 1 / (1 + np.exp(-platt["intercept"] - platt["slope"] * np.log(clipped / (1 - clipped))))
    assert risk == pytest.approx(payload["answers"]["risk"], rel=1e-12)
    rule = _json(export / "thresholds.json")
    levels = [
        next((x["level"] for x in rule["levels"] if r >= x["at_or_above"]), rule["otherwise"])
        for r in payload["answers"]["risk"]
    ]
    assert levels == payload["answers"]["level"]
    assert set(levels) == {"P1", "P2", "P3"}


def test_the_thresholds_are_the_frozen_ones(written: Path, frozen: FrozenLightGBM) -> None:
    cutoffs = frozen.primary.thresholds
    assert _json(written / "export" / "thresholds.json")["levels"] == [
        {"level": "P1", "at_or_above": cutoffs["10"].score, "alert_budget": 10},
        {"level": "P2", "at_or_above": cutoffs["20"].score, "alert_budget": 20},
    ]


def test_the_metadata_says_which_model_it_is_and_how_to_encode_a_call(
    written: Path, inputs: Path, frozen: FrozenLightGBM
) -> None:
    metadata = _json(written / "export" / "metadata.json")
    md5 = hashlib.md5((inputs / "model.pkl").read_bytes(), usedforsecurity=False).hexdigest()
    assert metadata["model"] == {
        "seed": SEED,
        "rounds": frozen.primary.model.best_iteration_,
        "lightgbm_version": version("lightgbm"),
        "source": {"stage": explanations.PRIMARY_STAGE, "path": "model.pkl", "md5": md5},
    }
    assert metadata["years"] == {
        "train": list(PARAMS.splits.train_years),
        "calibration_and_thresholds": list(PARAMS.splits.validation_years),
    }
    features = {feature["name"]: feature for feature in metadata["features"]}
    assert list(features) == NAMES
    for name, codes in frozen.primary.model.categories_.items():
        assert features[name]["codes"] == list(codes)
    assert {name for name, f in features.items() if f["missing_in_training"]} == {
        name for name in NAMES if _unknown(name)
    }
    assert features["road_type"]["labels"] == {
        code: f"road_type {code}" for code in features["road_type"]["codes"]
    }
    assert features["local_authority"]["labels"] == {}
    assert features["local_authority"]["codes_are"].startswith("ONS code")
    assert features["junction_control"]["note"].startswith("Away from a junction, the code is -1")
    assert metadata["encoding"] == bundle.ENCODING
    # Every kind of input has its rule, and so has the one input that the caller does not give.
    assert {feature["kind"] for feature in features.values()} <= set(bundle.ENCODING)
    assert "reporting_regime" in features
    # Only the forces the model knows, with the first day of their adoption month.
    assert metadata["injury_based_reporting_from"] == {
        "13": "2021-04-01",
        "36": "2016-02-01",
        "37": None,
    }


def test_the_attribution_is_the_one_the_data_licence_asks_for() -> None:
    text = (REPO_ROOT / "DATA_LICENSE.md").read_text(encoding="utf-8")
    assert f"> {CONFIG.data.attribution}\n" in text
    assert f"[{CONFIG.data.licence}]" in text


# --- the priority level ---


def test_a_risk_exactly_at_a_cutoff_gets_the_more_urgent_level() -> None:
    levels = {"P1": 0.5, "P2": 0.3}
    below = {cutoff: float(np.nextafter(cutoff, 0.0)) for cutoff in levels.values()}
    risks = [1.0, 0.5, below[0.5], 0.3, below[0.3], 0.0]
    found = [bundle.level_of(risk, levels) for risk in risks]
    assert found == ["P1", "P1", "P2", "P2", "P3", "P3"]


# --- the calls ---


def test_the_made_up_calls_use_every_value(written: Path, frozen: FrozenLightGBM) -> None:
    payload = _json(written / "reports" / "answers.json")
    invented = len(CALLS.calls)
    assert payload["calls"][:invented] == list(CALLS.calls)
    assert len(payload["calls"]) == invented + CONFIG.made_up_calls
    for name, column in payload["inputs"].items():
        made_up = column[invented:]
        assert len(made_up) == CONFIG.made_up_calls
        if name in frozen.primary.model.categories_:
            assert set(made_up) == set(frozen.primary.model.categories_[name])
        elif KINDS[name] == "binary":
            assert set(made_up) == {False, True}
        else:
            assert (None in made_up) is _unknown(name), name


def test_the_calls_must_be_enough_and_the_numbers_named() -> None:
    features = [
        {"name": "speed_limit", "kind": "numeric", "missing_in_training": True, "codes": []},
        {"name": "road_type", "kind": "categorical", "codes": ["1", "2", "3"]},
    ]
    numbers = {"speed_limit": (30.0,)}
    config = CONFIG.model_copy(update={"made_up_calls": 3, "ranges": {}, "numbers": numbers})
    calls = bundle.made_up_calls(features, config, SEED)
    assert sorted(calls["road_type"]) == ["1", "2", "3"]  # type: ignore[type-var]
    assert calls["speed_limit"].count(None) == 2
    with pytest.raises(StageError, match="2 calls are too few for the 3 values of road_type"):
        bundle.made_up_calls(features, config.model_copy(update={"made_up_calls": 2}), SEED)
    with pytest.raises(StageError, match="must name the numeric features"):
        bundle.made_up_calls(features, config.model_copy(update={"numbers": {}}), SEED)


def test_the_configuration_refuses_an_unknown_key() -> None:
    text = bundle.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    with pytest.raises(ValidationError, match="another"):
        bundle.ExportConfig.model_validate({**yaml.safe_load(text), "another": 1})


# --- what stops the stage ---


def _refused(match: str, inputs: Path, output: Path, **changes: Any) -> None:
    with pytest.raises(StageError, match=match):
        _run(inputs, output, **changes)
    assert not list(output.iterdir()), "a refused export must write nothing"


def _altered(name: str, change: Callable[[Any], None]) -> Callable[[dict[str, str]], None]:
    def alter(files: dict[str, str]) -> None:
        payload = json.loads(files[name])
        change(payload)
        files[name] = json.dumps(payload)

    return alter


def _reverse_codes(metadata: Any) -> None:
    (codes,) = [f["codes"] for f in metadata["features"] if f["name"] == "junction_detail"]
    codes.reverse()


def _nudge_a_leaf(files: dict[str, str]) -> None:
    lines = files[bundle.MODEL].splitlines(keepends=True)
    place = next(n for n, line in enumerate(lines) if line.startswith("leaf_value="))
    first, rest = lines[place].removeprefix("leaf_value=").split(" ", 1)
    lines[place] = f"leaf_value={float(np.nextafter(float(first), 1.0))!r} {rest}"
    # LightGBM reads the trees by the sizes in the header.
    text = "".join(lines)
    start = text.index("Tree=0\n")
    size = text.index("Tree=1\n") - start
    sizes = next(line for line in lines if line.startswith("tree_sizes="))
    others = sizes.removeprefix("tree_sizes=").split(" ", 1)[1]
    files[bundle.MODEL] = text.replace(sizes, f"tree_sizes={size} {others}")


WRONG = "do not give the frozen model's exact answers"
OTHER = "calibration or cut-offs are not the frozen model's"


def _nudge_the_cutoff(thresholds: Any) -> None:
    second = thresholds["levels"][1]
    second["at_or_above"] = float(np.nextafter(second["at_or_above"], 1.0))


@pytest.mark.parametrize(
    ("alter", "match"),
    [
        pytest.param(
            _altered(bundle.CALIBRATION, lambda c: c.update(slope=np.nextafter(c["slope"], 9))),
            OTHER,
            id="slope",
        ),
        # No call reaches the clipping bound, so the answers would not show this one.
        pytest.param(
            _altered(bundle.CALIBRATION, lambda c: c.update(epsilon=2 * c["epsilon"])),
            OTHER,
            id="epsilon",
        ),
        # Nor this one: no call's risk is that near.
        pytest.param(_altered(bundle.THRESHOLDS, _nudge_the_cutoff), OTHER, id="cut-off"),
        pytest.param(
            _altered(bundle.THRESHOLDS, lambda t: t["levels"].reverse()), OTHER, id="levels"
        ),
        pytest.param(
            _altered(bundle.METADATA, lambda m: m["model"].update(rounds=m["model"]["rounds"] - 1)),
            WRONG,
            id="rounds",
        ),
        pytest.param(_nudge_a_leaf, WRONG, id="one leaf"),
        # LightGBM would hide this one from the answers, so the text itself is checked.
        pytest.param(
            _altered(bundle.METADATA, _reverse_codes), "does not have the line", id="codes"
        ),
    ],
)
def test_files_that_do_not_describe_the_model_exactly_stop_the_stage(
    alter: Callable[[dict[str, str]], None],
    match: str,
    inputs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even a change in the last digit of one number."""
    original = bundle.files_of

    def files_of(*args: Any, **kwargs: Any) -> dict[str, str]:
        files = original(*args, **kwargs)
        alter(files)
        return files

    monkeypatch.setattr(bundle, "files_of", files_of)
    _refused(match, inputs, tmp_path)


def test_a_file_the_lock_does_not_record_is_not_loaded(inputs: Path, tmp_path: Path) -> None:
    changed, output = tmp_path / "changed", tmp_path / "output"
    changed.mkdir()
    output.mkdir()
    for name in ("dvc.lock", "quality.json"):
        (changed / name).write_bytes((inputs / name).read_bytes())
    (changed / "model.pkl").write_bytes((inputs / "model.pkl").read_bytes() + b"\0")
    with pytest.raises(FrozenFileError, match="not the file the pipeline wrote"):
        _run(changed, output)
    assert not list(output.iterdir())


def test_only_the_first_seeds_platt_scaled_model_is_exported(frozen: FrozenLightGBM) -> None:
    with pytest.raises(StageError, match="must be the first seed's"):
        bundle.primary_of(frozen, SEED + 1)
    knots = np.array([0.0, 1.0])
    isotonic = replace(frozen.primary, calibrator=Isotonic(knots=knots, values=knots))
    with pytest.raises(StageError, match="only Platt scaling is exported, not Isotonic"):
        bundle.primary_of(replace(frozen, seeds=(isotonic,)), SEED)
    with pytest.raises(StageError, match="do not run from the highest"):
        bundle.primary_of(replace(frozen, priority_levels={"P1": "20", "P2": "10"}), SEED)


def test_a_model_that_was_not_fitted_is_refused(
    frozen: FrozenLightGBM, inputs: Path, written: Path, tmp_path: Path
) -> None:
    empty = Boosting({"seed": SEED}, 1)
    files = {name: (written / "export" / name).read_text(encoding="utf-8") for name in bundle.FILES}
    with pytest.raises(StageError, match="is not fitted"):
        bundle.rebuilt(files, empty)
    scorer = replace(bundle.primary_of(frozen, SEED), model=empty)
    features = _json(written / "export" / "metadata.json")["features"]
    with pytest.raises(StageError, match="is not fitted"):
        bundle.files_of(
            frozen,
            scorer,
            features,
            params=PARAMS,
            config=CONFIG,
            words=WORDS,
            forces=FORCES,
            source={},
        )


def test_a_code_without_a_label_stops_the_stage(inputs: Path, tmp_path: Path) -> None:
    own = {name: text for name, text in CONFIG.own_codes.items() if name != "local_authority"}
    config = CONFIG.model_copy(update={"own_codes": own})
    _refused("local_authority has codes without a label", inputs, tmp_path, config=config)


@pytest.mark.parametrize("kind", ["own_codes", "notes"])
def test_the_configuration_may_describe_only_the_models_inputs(
    inputs: Path, tmp_path: Path, kind: str
) -> None:
    config = CONFIG.model_copy(update={kind: {**getattr(CONFIG, kind), "weekday": "text"}})
    _refused(r"what is not an input: \['weekday'\]", inputs, tmp_path, config=config)


def test_the_report_and_the_model_must_agree_on_missing_values(
    inputs: Path, tmp_path: Path
) -> None:
    quality = _json(inputs / "quality.json")
    for year in quality["years"].values():
        year["missing_share"]["road_type"] = 0.0
    path, output = tmp_path / "quality.json", tmp_path / "output"
    path.write_text(json.dumps(quality), encoding="utf-8")
    output.mkdir()
    _refused("road_type: the model and the data report disagree", inputs, output, quality_path=path)


def test_one_training_year_with_missing_values_is_enough() -> None:
    years = {"2019": {"missing_share": {"a": 0.0, "b": 0.0}}}
    years["2020"] = {"missing_share": {"a": 0.0, "b": 0.001}}
    years["2023"] = {"missing_share": {"a": 0.5, "b": 0.0}}
    assert bundle.missing_in_training({"years": years}, [2019, 2020]) == {"a": False, "b": True}


def test_the_models_text_must_have_the_metadatas_inputs() -> None:
    features: list[Mapping[str, Any]] = [
        {"name": "a", "codes": ["1", "2"]},
        {"name": "b", "codes": []},
        {"name": "c", "codes": ["x"]},
    ]
    text = 'tree\nfeature_names=a b c\n\npandas_categorical:[["1", "2"], ["x"]]\n'
    bundle.check_text(text, features)
    for old, new in (("a b c", "b a c"), ('"1", "2"', '"2", "1"')):
        with pytest.raises(StageError, match="does not have the line"):
            bundle.check_text(text.replace(old, new), features)


# --- the pipeline ---


def test_the_stage_is_wired() -> None:
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    stage = stages["export_model"]
    assert stage["cmd"] == "python -m goldenhour.models.bundle"
    assert set(stage["params"]) == {"seeds", "splits.train_years", "splits.validation_years"}
    # The invented calls' stage loads the same model in the same way.
    code = {dep for dep in stages["explain_calls"]["deps"] if dep.startswith("ml/src/")}
    own = "ml/src/goldenhour/models/bundle.py"
    assert {dep for dep in stage["deps"] if dep.startswith("ml/src/")} == code | {own}
    names = ["export", "invented_calls", "explanations", "features_allowlist", "codebook"]
    configs = {f"ml/configs/{name}.yaml" for name in [*names, "reporting_systems"]}
    assert {dep for dep in stage["deps"] if dep.startswith("ml/configs/")} == configs
    others = {dep for dep in stage["deps"] if not dep.startswith("ml/")}
    # No collision data, and not the registry, which holds results of the test year.
    assert others == {
        "data/raw/data-guide.xlsx",
        "data/reference/reporting_systems.csv",
        "models/lightgbm_frozen.pkl",
        "reports/data_quality/features.json",
        "uv.lock",
    }
    directory = bundle.DEFAULT_DIRECTORY.relative_to(REPO_ROOT).as_posix()
    answers = bundle.DEFAULT_ANSWERS_PATH.relative_to(REPO_ROOT).as_posix()
    files = [f"{directory}/{name}" for name in bundle.FILES]
    assert stage["outs"] == [*files, {answers: {"cache": False}}]
    # As metrics, the answers would fill the pull request's comment.
    assert "metrics" not in stage


def test_the_command_line_runs_the_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[Mapping[str, Any]] = []
    monkeypatch.setattr(bundle, "read_codebook", Guide)
    monkeypatch.setattr(bundle, "load_forces", lambda *paths: paths)
    monkeypatch.setattr(bundle, "run", lambda **kwargs: called.append(kwargs))
    assert bundle.main([]) == 0
    (arguments,) = called
    assert (arguments["config"], arguments["calls"], arguments["words"]) == (CONFIG, CALLS, WORDS)
    assert (arguments["params"], arguments["allowlist"]) == (PARAMS, ALLOWLIST)
    assert arguments["forces"][1:] == (
        reporting_systems.DEFAULT_CONFIG_PATH,
        reporting_systems.DEFAULT_TABLE_PATH,
    )
