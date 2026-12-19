"""Tests for the baselines' frozen thresholds (ADR-0021, D3), on synthetic data only."""

from __future__ import annotations

import dataclasses
import json
import pickle
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from goldenhour.evaluation import baseline_thresholds as stage_module
from goldenhour.evaluation import metrics, suite, validation
from goldenhour.evaluation.baseline_thresholds import StageError
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.features.table import select
from goldenhour.models import baselines, gate
from goldenhour.params import load_params

BASE = load_params()
PARAMS = BASE.model_copy(
    update={"evaluation": BASE.evaluation.model_copy(update={"bootstrap_resamples": 30})}
)
SPLITS = PARAMS.splits
ALLOWLIST = load_allowlist()
SMALL = ALLOWLIST.model_copy(
    update={
        "features": tuple(
            feature
            for feature in ALLOWLIST.features
            if feature.name in baselines.HEURISTIC_FEATURES
        )
    }
)
(YEAR,) = SPLITS.validation_years
# The test and drift years are in the synthetic table too: the stage must not read them.
ALL_YEARS = sorted({*SPLITS.train_years, YEAR, *SPLITS.test_years, *SPLITS.drift_years})
ROWS_PER_YEAR = 400
BUDGETS = [suite.budget_name(budget) for budget in PARAMS.evaluation.alert_budgets]


def _write_table(path: Path, *, flip_labels: bool = False) -> None:
    generator = np.random.default_rng(0)
    frames = []
    for year in ALL_YEARS:
        pedestrian = generator.random(ROWS_PER_YEAR) < 0.2
        speed = generator.choice([20.0, 30.0, 60.0, 70.0, np.nan], ROWS_PER_YEAR)
        eta = -1.5 + 1.5 * pedestrian + 0.03 * np.nan_to_num(speed, nan=30.0)
        ksi = generator.random(ROWS_PER_YEAR) < 1.0 / (1.0 + np.exp(-eta))
        frames.append(
            pd.DataFrame(
                {
                    "collision_index": [f"{year}{n:09d}" for n in range(ROWS_PER_YEAR)],
                    "collision_year": year,
                    "ksi": ~ksi if flip_labels and year == YEAR else ksi,
                    "pedestrian_casualty": pedestrian,
                    "motorcycle_involved": generator.random(ROWS_PER_YEAR) < 0.1,
                    "speed_limit": speed,
                    "light_conditions": pd.Series(
                        generator.choice(["1", "4", "6", "-1"], ROWS_PER_YEAR), dtype="string"
                    ),
                }
            )
        )
    pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=0).to_parquet(
        path, index=False
    )


def _write_lock(lock: Path, outs: list[dict[str, Any]]) -> None:
    stages = {"validate_baselines": {"cmd": "python -m goldenhour.evaluation.validation"}}
    stages["validate_baselines"]["outs"] = outs  # type: ignore[assignment]
    lock.write_text(yaml.safe_dump({"schema": "2.0", "stages": stages}), encoding="utf-8")


def _vouch(paths: dict[str, Path]) -> None:
    """Record the frozen file's MD5 in the directory's lock, as DVC does after the stage."""
    entry = {"path": paths["models"].name, "md5": stage_module.md5(paths["models"]), "size": 1}
    _write_lock(paths["lock"], [{"path": "baselines_validation.parquet", "md5": "0" * 32}, entry])


def _prepare(directory: Path, *, params: Any = PARAMS) -> dict[str, Path]:
    """The stage's inputs, made by the baselines' own stage, and a lock that vouches for them."""
    paths = {
        "features": directory / "features.parquet",
        "models": directory / "baselines.pkl",
        "predictions": directory / "baselines_validation.parquet",
        "lock": directory / "dvc.lock",
    }
    _write_table(paths["features"])
    validation.run(
        paths["features"],
        params=params,
        allowlist=SMALL,
        metrics_path=directory / "baselines.json",
        curves_path=directory / "baselines_curves.json",
        table_path=directory / "baselines_validation.md",
        predictions_path=paths["predictions"],
        models_path=paths["models"],
    )
    _vouch(paths)
    return paths


def _run(
    paths: dict[str, Path], output: Path, *, params: Any = PARAMS, allowlist: Allowlist = SMALL
) -> dict[str, Any]:
    return stage_module.run(
        paths["features"],
        params=params,
        allowlist=allowlist,
        models_path=paths["models"],
        lock_path=paths["lock"],
        predictions_path=paths["predictions"],
        thresholds_path=output,
    )


def _load(path: Path) -> baselines.FrozenBaselines:
    with path.open("rb") as handle:
        frozen = pickle.load(handle)  # noqa: S301 - written by this test's own stage run
    assert isinstance(frozen, baselines.FrozenBaselines)
    return frozen


def _copy(paths: dict[str, Path], directory: Path) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    copies = {key: directory / path.name for key, path in paths.items()}
    for key, path in paths.items():
        shutil.copyfile(path, copies[key])
    return copies


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return _prepare(tmp_path_factory.mktemp("inputs"))


@pytest.fixture(scope="module")
def stage(
    inputs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict[str, Any], Path]:
    output = tmp_path_factory.mktemp("stage") / "baselines_thresholds.json"
    return _run(inputs, output), output


def _validation_features(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = validation.read_years(path, [YEAR])
    return frame, select(frame, SMALL)


def _assert_flags_the_budget(
    values: np.ndarray[Any, Any], threshold: dict[str, Any], budget: float
) -> None:
    """Independently of ``budget_cutoff``: those above, plus the tied share, are the budget."""
    above = np.count_nonzero(values > threshold["score"])
    tied = threshold["tied_fraction"] * threshold["collisions_at_cutoff"]
    assert 0.0 < threshold["tied_fraction"] <= 1.0
    assert above + tied == pytest.approx(budget * values.size)


def test_each_cutoff_is_a_quantile_of_the_refit_calibrators_risk(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], Path]
) -> None:
    payload, _ = stage
    frozen = _load(inputs["models"])
    _, features = _validation_features(inputs["features"])
    pairs = {
        "prior_rate": (frozen.prior_rate, frozen.prior_rate_calibrator),
        "logistic_regression": (frozen.logistic_regression, frozen.logistic_regression_calibrator),
    }
    for name, (model, calibrator) in pairs.items():
        calibrated = gate.calibrate(calibrator, gate.predict_risk(model, features, SMALL)).values
        for budget in PARAMS.evaluation.alert_budgets:
            cut = metrics.budget_cutoff(calibrated, budget)
            threshold = payload["models"][name]["thresholds"][suite.budget_name(budget)]
            assert threshold == {
                "score": cut.score,
                "tied_fraction": cut.tied_fraction,
                "collisions_at_cutoff": int(np.count_nonzero(calibrated == cut.score)),
            }
            _assert_flags_the_budget(calibrated, threshold, budget)
    assert payload["models"]["logistic_regression"]["calibrator"] == "platt"
    # The prior rate gives every collision the same risk: each budget flags its share of them all.
    assert payload["models"]["prior_rate"]["calibrator"] == "constant"
    for budget in PARAMS.evaluation.alert_budgets:
        prior = payload["models"]["prior_rate"]["thresholds"][suite.budget_name(budget)]
        assert prior["collisions_at_cutoff"] == ROWS_PER_YEAR
        assert prior["tied_fraction"] == pytest.approx(budget)


def test_the_heuristics_cutoffs_are_on_its_score_with_the_frozen_speed_limit(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    payload, _ = stage
    frozen = _load(inputs["models"])
    _, features = _validation_features(inputs["features"])
    score = baselines.heuristic_score(features, SMALL, frozen.min_speed_limit).astype(np.float64)
    heuristic = payload["models"]["heuristic"]
    assert heuristic["min_speed_limit_mph"] == frozen.min_speed_limit
    for budget in PARAMS.evaluation.alert_budgets:
        cut = metrics.budget_cutoff(score, budget)
        threshold = heuristic["thresholds"][suite.budget_name(budget)]
        assert threshold == {
            "score": cut.score,
            "tied_fraction": cut.tied_fraction,
            "collisions_at_cutoff": int(np.count_nonzero(score == cut.score)),
        }
        _assert_flags_the_budget(score, threshold, budget)
    # The frozen limit is used, not the parameter: baselines frozen with another limit keep it.
    limit = 30
    assert limit != PARAMS.baselines.heuristic_min_speed_limit_mph
    other = PARAMS.model_copy(
        update={
            "baselines": PARAMS.baselines.model_copy(
                update={"heuristic_min_speed_limit_mph": limit}
            )
        }
    )
    frozen_other = _run(_prepare(tmp_path, params=other), tmp_path / "other.json")
    assert frozen_other["models"]["heuristic"]["min_speed_limit_mph"] == limit
    score = baselines.heuristic_score(features, SMALL, limit).astype(np.float64)
    for budget in PARAMS.evaluation.alert_budgets:
        cut = metrics.budget_cutoff(score, budget)
        threshold = frozen_other["models"]["heuristic"]["thresholds"][suite.budget_name(budget)]
        assert (threshold["score"], threshold["tied_fraction"]) == (cut.score, cut.tied_fraction)
    assert frozen_other["models"]["heuristic"] != payload["models"]["heuristic"]


def test_the_stage_reads_only_the_validation_year_and_no_saved_label(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, dict[str, Any]]] = []
    original = pd.read_parquet

    def spy(source: Path, **kwargs: Any) -> pd.DataFrame:
        calls.append((Path(source), kwargs))
        return original(source, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    payload = _run(inputs, tmp_path / "thresholds.json")
    # The feature table is read once, through the year filter: the other years' rows are dropped
    # as the file is decoded; its label is read but unused (see the flipped-label test). From the
    # baselines' predictions, only the keys and the scores: not their saved label.
    assert calls == [
        (inputs["features"], {"filters": [("collision_year", "in", [YEAR])]}),
        (
            inputs["predictions"],
            {
                "columns": [
                    "collision_index",
                    "prior_rate_score",
                    "heuristic_score",
                    "logistic_regression_score",
                ]
            },
        ),
    ]
    assert payload["year"] == YEAR
    assert payload["collisions"] == ROWS_PER_YEAR


def test_no_outcome_reaches_the_thresholds(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    """The same models, with every validation-year label flipped, give the same thresholds."""
    copies = _copy(inputs, tmp_path)
    _write_table(copies["features"], flip_labels=True)
    assert validation.read_years(copies["features"], [YEAR])["ksi"].tolist() != (
        validation.read_years(inputs["features"], [YEAR])["ksi"].tolist()
    )
    assert _run(copies, tmp_path / "thresholds.json") == stage[0]


def test_every_prediction_goes_through_the_gate(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    predicted: list[object] = []
    calibrated: list[object] = []

    def predict(model: Any, features: pd.DataFrame, allowlist: Allowlist) -> gate.Risk:
        predicted.append(model)
        return gate.predict_risk(model, features, allowlist)

    def calibrate(calibrator: Any, risk: gate.Risk) -> gate.Risk:
        calibrated.append(calibrator)
        return gate.calibrate(calibrator, risk)

    monkeypatch.setattr(stage_module, "predict_risk", predict)
    monkeypatch.setattr(stage_module, "calibrate", calibrate)
    _run(inputs, tmp_path / "thresholds.json")
    frozen = _load(inputs["models"])
    # Each run loads its own copy of the models: compare their kinds, and the calibrators' values.
    assert [type(model) for model in predicted] == [
        type(frozen.prior_rate),
        type(frozen.logistic_regression),
    ]
    assert calibrated == [frozen.prior_rate_calibrator, frozen.logistic_regression_calibrator]


def test_a_model_the_lock_does_not_vouch_for_is_not_loaded(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copies = _copy(inputs, tmp_path)
    with copies["models"].open("ab") as handle:
        handle.write(b"\0")
    loads: list[object] = []
    monkeypatch.setattr(pickle, "loads", lambda *args: loads.append(args))
    monkeypatch.setattr(pickle, "load", lambda *args: loads.append(args))
    with pytest.raises(StageError, match="not the file the pipeline wrote"):
        _run(copies, tmp_path / "thresholds.json")
    assert loads == []
    assert not (tmp_path / "thresholds.json").exists()


def test_a_model_linked_to_a_cache_is_found_where_the_lock_records_it(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    # DVC can link an output to its cache: the lock records the link's path, not the target's.
    copies = _copy(inputs, tmp_path / "pipeline")
    cached = tmp_path / "pipeline" / "cache" / "baselines.pkl"
    cached.parent.mkdir()
    copies["models"].replace(cached)
    try:
        copies["models"].symlink_to(cached)
    except OSError:  # Windows without the symlink privilege; CI runs on Linux
        pytest.skip("cannot create a symbolic link here")
    _vouch(copies)
    assert _run(copies, tmp_path / "thresholds.json") == stage[0]


@pytest.mark.parametrize(
    "lock",
    [
        {"schema": "2.0", "stages": {}},
        {"schema": "2.0", "stages": {"validate_baselines": {"cmd": "x"}}},
        {"schema": "2.0", "stages": {"validate_baselines": {"outs": []}}},
        {"schema": "2.0", "stages": {"validate_baselines": {"outs": [{"path": "baselines.pkl"}]}}},
        {
            "schema": "2.0",
            "stages": {
                "validate_baselines": {
                    "outs": [
                        {"path": "baselines.pkl", "md5": "a" * 32},
                        {"path": "baselines.pkl", "md5": "b" * 32},
                    ]
                }
            },
        },
        None,
        {"schema": "2.0", "stages": {"validate_baselines": {"outs": None}}},
        {"schema": "2.0", "stages": {"validate_baselines": {"outs": ["baselines.pkl"]}}},
    ],
)
def test_a_lock_without_one_md5_for_the_model_is_refused(
    inputs: dict[str, Path], tmp_path: Path, lock: dict[str, Any] | None
) -> None:
    copies = _copy(inputs, tmp_path)
    copies["lock"].write_text(yaml.safe_dump(lock), encoding="utf-8")
    with pytest.raises(StageError, match="record"):
        _run(copies, tmp_path / "thresholds.json")


def test_a_model_outside_the_pipeline_is_refused(inputs: dict[str, Path], tmp_path: Path) -> None:
    copies = _copy(inputs, tmp_path / "elsewhere")
    copies["lock"] = inputs["lock"]
    with pytest.raises(StageError, match="is not a pipeline output"):
        _run(copies, tmp_path / "thresholds.json")


def test_a_vouched_file_that_is_not_the_frozen_baselines_is_refused(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    copies = _copy(inputs, tmp_path)
    copies["models"].write_bytes(pickle.dumps({"not": "the baselines"}))
    _vouch(copies)
    with pytest.raises(StageError, match="does not hold the frozen baselines"):
        _run(copies, tmp_path / "thresholds.json")


def test_baselines_fitted_with_another_scikit_learn_are_refused(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    copies = _copy(inputs, tmp_path)
    older = dataclasses.replace(_load(inputs["models"]), sklearn_version="0.0")
    copies["models"].write_bytes(pickle.dumps(older))
    _vouch(copies)
    with pytest.raises(StageError, match=r"scikit-learn 0\.0, .*needs the owner's decision"):
        _run(copies, tmp_path / "thresholds.json")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda frame: frame.assign(
                logistic_regression_score=frame["logistic_regression_score"] + 1e-12
            ),
            "the frozen logistic_regression does not reproduce",
        ),
        (
            lambda frame: frame.assign(heuristic_score=frame["heuristic_score"].iloc[::-1].values),
            "the frozen heuristic does not reproduce",
        ),
        (lambda frame: frame.iloc[::-1], "the same collisions in the same order"),
        (lambda frame: frame.iloc[1:], "the same collisions in the same order"),
    ],
)
def test_scores_that_differ_from_the_saved_ones_stop_the_stage(
    inputs: dict[str, Path], tmp_path: Path, change: Any, message: str
) -> None:
    copies = _copy(inputs, tmp_path)
    change(pd.read_parquet(copies["predictions"])).to_parquet(copies["predictions"], index=False)
    with pytest.raises(StageError, match=message):
        _run(copies, tmp_path / "thresholds.json")


def test_more_than_one_validation_year_is_refused(inputs: dict[str, Path], tmp_path: Path) -> None:
    two = PARAMS.model_copy(
        update={
            "splits": SPLITS.model_copy(
                update={"validation_years": [*SPLITS.validation_years, *SPLITS.train_years[-1:]]}
            )
        }
    )
    with pytest.raises(ValueError, match="exactly one validation year"):
        _run(inputs, tmp_path / "thresholds.json", params=two)


def test_the_file_lists_every_baseline_and_budget_and_runs_reproduce(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    payload, output = stage
    assert json.loads(output.read_text(encoding="utf-8")) == payload
    assert list(payload["models"]) == list(validation.MODELS)
    for entry in payload["models"].values():
        assert list(entry["thresholds"]) == BUDGETS
    assert payload["budgets"] == list(PARAMS.evaluation.alert_budgets)
    assert payload["versions"] == {"scikit-learn": _load(inputs["models"]).sklearn_version}
    again = tmp_path / "again.json"
    _run(inputs, again)
    assert again.read_bytes() == output.read_bytes()


def test_the_frozen_baselines_file_is_not_changed(inputs: dict[str, Path], tmp_path: Path) -> None:
    before = inputs["models"].read_bytes()
    _run(inputs, tmp_path / "thresholds.json")
    assert inputs["models"].read_bytes() == before


def test_the_command_runs_the_stage_on_the_given_table(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(features_path: Path, **kwargs: Any) -> dict[str, Any]:
        seen["features"] = features_path
        return {}

    monkeypatch.setattr(stage_module, "run", fake)
    assert stage_module.main(["--features", "table.parquet"]) == 0
    assert seen == {"features": Path("table.parquet")}


def test_the_committed_thresholds_are_the_committed_baselines() -> None:
    """The committed file covers the baselines' own year and collisions, with their calibrators."""
    payload = json.loads(stage_module.DEFAULT_THRESHOLDS_PATH.read_text(encoding="utf-8"))
    record = json.loads(validation.DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    assert (payload["year"], payload["collisions"]) == (record["year"], record["collisions"])
    assert payload["budgets"] == record["budgets"] == list(BASE.evaluation.alert_budgets)
    for name in ("prior_rate", "logistic_regression"):
        assert (
            payload["models"][name]["calibrator"] == record["models"][name]["calibration"]["method"]
        )
    assert (
        payload["models"]["heuristic"]["min_speed_limit_mph"]
        == BASE.baselines.heuristic_min_speed_limit_mph
    )
    prior = payload["models"]["prior_rate"]["thresholds"]
    heuristic = payload["models"]["heuristic"]["thresholds"]
    scores = {
        row["score"]: row["collisions"]
        for row in record["models"]["heuristic"]["score_distribution"]
    }
    for budget in BASE.evaluation.alert_budgets:
        name = suite.budget_name(budget)
        # The prior rate's single value is the 2023 rate, shared by every collision.
        assert prior[name]["score"] == pytest.approx(record["ksi_rate"], abs=1e-9)
        assert prior[name]["collisions_at_cutoff"] == record["collisions"]
        # The heuristic's tie is its whole score group; those above it and the tied share
        # flagged are the budget.
        cut = heuristic[name]
        assert cut["collisions_at_cutoff"] == scores[cut["score"]]
        above = sum(count for score, count in scores.items() if score > cut["score"])
        flagged = above + cut["tied_fraction"] * cut["collisions_at_cutoff"]
        assert flagged == pytest.approx(budget * record["collisions"])
