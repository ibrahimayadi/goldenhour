"""Tests for LightGBM's five seeds on the validation year (ADR-0021), on synthetic data only."""

from __future__ import annotations

import json
import pickle
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from goldenhour.evaluation import lightgbm_validation as stage_module
from goldenhour.evaluation import metrics, suite, validation
from goldenhour.evaluation.bootstrap import Interval
from goldenhour.evaluation.calibration import (
    CalibrationChoice,
    Calibrator,
    Constant,
    Isotonic,
    Platt,
    choose_calibrator,
)
from goldenhour.evaluation.lightgbm_validation import StageError
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.features.table import select
from goldenhour.models import baselines, gate, refit
from goldenhour.models.boosting import Boosting, load_config
from goldenhour.models.frozen import FrozenLightGBM
from goldenhour.params import load_params

BASE = load_params()
PARAMS = BASE.model_copy(
    update={"evaluation": BASE.evaluation.model_copy(update={"bootstrap_resamples": 30})}
)
SPLITS = PARAMS.splits
SETTINGS = suite.Settings.from_params(PARAMS)
CONFIG = load_config()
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
READ = [*SPLITS.train_years, *SPLITS.validation_years]
# The test and drift years are in the synthetic table too: the stage must not read them.
ALL_YEARS = sorted({*READ, *SPLITS.test_years, *SPLITS.drift_years})
ROWS_PER_YEAR = 400
BEST: dict[str, Any] = {
    "number": 7,
    "params": {
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "lambda_l1": 0.01,
        "lambda_l2": 0.01,
        "cat_smooth": 10.0,
    },
    "rounds": 25,
    "pr_auc": 0.5,
}
INPUTS = ("features", "tuning", "record", "baseline_predictions", "baseline_metrics")
OUTPUTS = ("metrics", "curves", "table", "predictions", "models")


def _write_table(path: Path) -> None:
    generator = np.random.default_rng(0)
    frames = []
    for year in ALL_YEARS:
        pedestrian = generator.random(ROWS_PER_YEAR) < 0.2
        speed = generator.choice([20.0, 30.0, 60.0, 70.0, np.nan], ROWS_PER_YEAR)
        eta = -1.5 + 1.5 * pedestrian + 0.03 * np.nan_to_num(speed, nan=30.0)
        frames.append(
            pd.DataFrame(
                {
                    "collision_index": [f"{year}{n:09d}" for n in range(ROWS_PER_YEAR)],
                    "collision_year": year,
                    "ksi": generator.random(ROWS_PER_YEAR) < 1.0 / (1.0 + np.exp(-eta)),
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


def _paths(directory: Path) -> dict[str, Path]:
    names = {
        "features": "features.parquet",
        "tuning": "tuning.json",
        "record": "lightgbm.json",
        "refit_model": "lightgbm.pkl",
        "baseline_predictions": "baselines_validation.parquet",
        "baseline_metrics": "baselines.json",
        "baseline_curves": "baselines_curves.json",
        "baseline_table": "baselines_validation.md",
        "baseline_models": "baselines.pkl",
        "metrics": "lightgbm_validation.json",
        "curves": "lightgbm_curves.json",
        "table": "lightgbm_validation.md",
        "predictions": "lightgbm_validation.parquet",
        "models": "lightgbm_frozen.pkl",
    }
    return {key: directory / name for key, name in names.items()}


def _prepare(directory: Path) -> dict[str, Path]:
    """The stage's inputs, made by the search's record, the refit and the baselines' stage."""
    paths = _paths(directory)
    _write_table(paths["features"])
    search = {"config": CONFIG.model_dump(mode="json"), "seed": PARAMS.seeds[0], "best": BEST}
    paths["tuning"].write_text(json.dumps(search), encoding="utf-8")
    refit.run(
        paths["features"],
        params=PARAMS,
        allowlist=SMALL,
        config=CONFIG,
        tuning_path=paths["tuning"],
        record_path=paths["record"],
        model_path=paths["refit_model"],
    )
    validation.run(
        paths["features"],
        params=PARAMS,
        allowlist=SMALL,
        metrics_path=paths["baseline_metrics"],
        curves_path=paths["baseline_curves"],
        table_path=paths["baseline_table"],
        predictions_path=paths["baseline_predictions"],
        models_path=paths["baseline_models"],
    )
    return paths


def _run(inputs: dict[str, Path], directory: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    outputs = _paths(directory)
    payload = stage_module.run(
        inputs["features"],
        params=PARAMS,
        allowlist=SMALL,
        config=CONFIG,
        record_path=inputs["record"],
        tuning_path=inputs["tuning"],
        baselines_predictions_path=inputs["baseline_predictions"],
        baselines_metrics_path=inputs["baseline_metrics"],
        metrics_path=outputs["metrics"],
        curves_path=outputs["curves"],
        table_path=outputs["table"],
        predictions_path=outputs["predictions"],
        models_path=outputs["models"],
    )
    return payload, outputs


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return _prepare(tmp_path_factory.mktemp("inputs"))


@pytest.fixture(scope="module")
def stage(
    inputs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict[str, Any], dict[str, Path]]:
    return _run(inputs, tmp_path_factory.mktemp("stage"))


def _copy_inputs(inputs: dict[str, Path], directory: Path) -> dict[str, Path]:
    copies = _paths(directory)
    for key in INPUTS:
        shutil.copyfile(inputs[key], copies[key])
    return copies


def _edit_json(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    content = json.loads(path.read_text(encoding="utf-8"))
    change(content)
    path.write_text(json.dumps(content), encoding="utf-8")


def _validation_rows(paths: dict[str, Path]) -> pd.DataFrame:
    return validation.read_years(paths["features"], SPLITS.validation_years)


def _chosen_weight(record_path: Path) -> float | None:
    record = json.loads(record_path.read_text(encoding="utf-8"))
    return record["positive_weight"] if record["chosen"] == refit.WEIGHTED else None


def _frozen(paths: dict[str, Path]) -> FrozenLightGBM:
    with paths["models"].open("rb") as handle:
        frozen = pickle.load(handle)  # noqa: S301 - the test's own file, written above
    assert isinstance(frozen, FrozenLightGBM)
    return frozen


def test_the_stage_reads_only_the_training_and_validation_years(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, dict[str, Any]]] = []
    original = pd.read_parquet

    def spy(source: Path, **kwargs: Any) -> pd.DataFrame:
        calls.append((Path(source), kwargs))
        return original(source, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    payload, _ = _run(inputs, tmp_path)
    # The feature table is read once, through the year filter: the test and drift years' rows are
    # dropped as the file is decoded. The other file read is the baselines' 2023 predictions.
    assert [source for source, _ in calls] == [
        inputs["features"],
        inputs["baseline_predictions"],
    ]
    assert calls[0][1] == {"filters": [("collision_year", "in", READ)]}
    assert payload["year"] == SPLITS.validation_years[0]
    assert payload["collisions"] == ROWS_PER_YEAR


def test_every_seed_refits_the_best_trial_through_the_gate(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fitted: list[tuple[Boosting, pd.DataFrame]] = []
    scored: list[pd.DataFrame] = []
    original_fit, original_predict = gate.fit, gate.predict_risk

    def fit_spy(model: Boosting, features: pd.DataFrame, target: Any, allowlist: Allowlist) -> Any:
        fitted.append((model, features.copy()))
        return original_fit(model, features, target, allowlist)

    def predict_spy(model: Boosting, features: pd.DataFrame, allowlist: Allowlist) -> Any:
        scored.append(features.copy())
        return original_predict(model, features, allowlist)

    monkeypatch.setattr(stage_module, "fit", fit_spy)
    monkeypatch.setattr(stage_module, "predict_risk", predict_spy)
    _run(inputs, tmp_path)

    weight = _chosen_weight(inputs["record"])
    assert [model.params for model, _ in fitted] == [
        refit.settings(CONFIG, BEST, seed=seed, weight=weight) for seed in PARAMS.seeds
    ]
    # Independently of refit.settings: each model has its own seed, and otherwise the same
    # settings, the config's and the best trial's, with the weight only if it was chosen.
    assert [model.params["seed"] for model, _ in fitted] == list(PARAMS.seeds)
    shared = {**CONFIG.fixed, **BEST["params"]}
    if weight is not None:
        shared["scale_pos_weight"] = weight
    for model, _ in fitted:
        assert {key: value for key, value in model.params.items() if key != "seed"} == shared
    assert [model.rounds for model, _ in fitted] == [BEST["rounds"]] * len(PARAMS.seeds)
    frame = validation.read_years(inputs["features"], READ)
    train = frame[frame["collision_year"].isin(SPLITS.train_years)].reset_index(drop=True)
    for _, features in fitted:
        pd.testing.assert_frame_equal(features, select(train, SMALL))
    assert len(scored) == len(PARAMS.seeds)
    for features in scored:
        pd.testing.assert_frame_equal(features, select(_validation_rows(inputs), SMALL))


def test_the_first_seed_is_the_refit_model(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], dict[str, Path]]
) -> None:
    payload, _ = stage
    record = json.loads(inputs["record"].read_text(encoding="utf-8"))
    assert payload["seeds"] == list(PARAMS.seeds)
    assert payload["primary"]["seed"] == payload["by_seed"][0]["seed"] == PARAMS.seeds[0]
    assert payload["refit"] == {
        "trial": BEST["number"],
        "rounds": BEST["rounds"],
        "weighting": record["chosen"],
    }
    assert payload["by_seed"][0]["metrics"]["pr_auc"] == record["pr_auc"][record["chosen"]]


def test_a_first_seed_that_differs_from_the_refit_stops_the_stage(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    copies = _copy_inputs(inputs, tmp_path)

    def shift(record: dict[str, Any]) -> None:
        record["pr_auc"][record["chosen"]] += 1e-12

    _edit_json(copies["record"], shift)
    with pytest.raises(StageError, match="first seed's PR-AUC"):
        _run(copies, tmp_path / "out")
    assert not any(
        path.exists() for key, path in _paths(tmp_path / "out").items() if key in OUTPUTS
    )


@pytest.mark.parametrize(
    ("file", "change", "message"),
    [
        ("tuning", lambda c: c["config"]["fixed"].update(num_threads=1), "config"),
        ("tuning", lambda c: c.update(seed=99), "first seed"),
        ("record", lambda c: c.update(trial=8), "best trial"),
        ("record", lambda c: c.update(rounds=26), "best trial"),
    ],
)
def test_records_that_differ_from_the_search_are_refused_before_any_data_is_read(
    inputs: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    file: str,
    change: Callable[[dict[str, Any]], None],
    message: str,
) -> None:
    copies = _copy_inputs(inputs, tmp_path)
    _edit_json(copies[file], change)
    reads: list[object] = []
    monkeypatch.setattr(pd, "read_parquet", lambda *args, **kwargs: reads.append(args))
    with pytest.raises(StageError, match=message):
        _run(copies, tmp_path / "out")
    assert reads == []


def test_more_than_one_validation_year_is_refused(inputs: dict[str, Path]) -> None:
    splits = SPLITS.model_copy(update={"validation_years": (2022, 2023)})
    with pytest.raises(ValueError, match="exactly one validation year"):
        stage_module.run(
            inputs["features"],
            params=PARAMS.model_copy(update={"splits": splits}),
            allowlist=SMALL,
            config=CONFIG,
        )


def test_the_weight_is_read_only_when_weighting_was_chosen(tmp_path: Path) -> None:
    tuning, record = tmp_path / "tuning.json", tmp_path / "record.json"
    search = {"config": CONFIG.model_dump(mode="json"), "seed": 0, "best": BEST}
    tuning.write_text(json.dumps(search), encoding="utf-8")
    base = {
        "seed": 0,
        "trial": BEST["number"],
        "rounds": BEST["rounds"],
        "params": BEST["params"],
        "positive_weight": 3.0,
        "pr_auc": {refit.UNWEIGHTED: 0.4, refit.WEIGHTED: 0.5},
    }
    for chosen, weight, pr_auc in ((refit.WEIGHTED, 3.0, 0.5), (refit.UNWEIGHTED, None, 0.4)):
        record.write_text(json.dumps({**base, "chosen": chosen}), encoding="utf-8")
        result = stage_module.read_refit(record, tuning, config=CONFIG, seed=0)
        assert (result.weighting, result.weight, result.pr_auc) == (chosen, weight, pr_auc)
        assert result.best == BEST


def test_each_seed_is_calibrated_and_thresholded_by_the_rules(
    stage: tuple[dict[str, Any], dict[str, Path]],
) -> None:
    payload, paths = stage
    predictions = pd.read_parquet(paths["predictions"])
    y = validation.outcomes(predictions)
    frozen = _frozen(paths)
    calibration = PARAMS.evaluation.calibration
    for entry, item in zip(payload["by_seed"], frozen.seeds, strict=True):
        risk = gate.Risk(predictions[f"seed_{entry['seed']}_score"].to_numpy())
        choice = choose_calibrator(
            y,
            risk,
            folds=calibration.cv_folds,
            seed=PARAMS.seeds[0],
            epsilon=calibration.probability_epsilon,
        )
        assert entry["calibration"] == {
            "method": choice.method,
            "platt_log_loss": choice.platt_log_loss,
            "isotonic_log_loss": choice.isotonic_log_loss,
        }
        np.testing.assert_array_equal(
            predictions[f"seed_{entry['seed']}_calibrated"], choice.cross_fitted
        )
        np.testing.assert_array_equal(predictions["calibration_fold"], choice.folds)
        _assert_same_calibrator(item.calibrator, choice.calibrator)
        calibrated = gate.calibrate(item.calibrator, risk).values
        for budget in PARAMS.evaluation.alert_budgets:
            name = suite.budget_name(budget)
            cutoff = metrics.budget_cutoff(calibrated, budget)
            assert item.thresholds[name] == cutoff
            assert entry["thresholds"][name] == {
                "score": cutoff.score,
                "tied_fraction": cutoff.tied_fraction,
                "collisions_at_cutoff": int(np.count_nonzero(calibrated == cutoff.score)),
            }
            flagged = metrics.alert_weights(calibrated, cutoff).sum()
            assert flagged == pytest.approx(budget * y.size)


def _assert_same_calibrator(frozen: Calibrator, refitted: Calibrator) -> None:
    assert type(frozen) is type(refitted)
    if isinstance(frozen, Isotonic) and isinstance(refitted, Isotonic):
        np.testing.assert_array_equal(frozen.knots, refitted.knots)
        np.testing.assert_array_equal(frozen.values, refitted.values)
    else:
        assert frozen == refitted


def test_thresholds_are_quantiles_of_the_calibrated_risk_with_the_tied_fraction() -> None:
    # Platt scaling with intercept 0 and slope 1 is the identity: the cut-offs are the risk's.
    identity = Platt(intercept=0.0, slope=1.0, epsilon=1e-6)
    risk = gate.Risk(np.array([0.1, 0.2, 0.2, 0.2, 0.9]))
    cutoffs = stage_module.thresholds(identity, risk, [0.2, 0.4])
    assert set(cutoffs) == {"20", "40"}
    assert cutoffs["20"].score == pytest.approx(0.9)
    assert cutoffs["20"].tied_fraction == 1.0
    # Two alerts out of five: 0.9, then one of the three collisions tied at 0.2.
    assert cutoffs["40"].score == pytest.approx(0.2)
    assert cutoffs["40"].tied_fraction == pytest.approx(1 / 3)
    assert stage_module.collisions_at(identity, risk, cutoffs) == {"20": 1, "40": 3}


def test_a_constant_seed_stops_the_stage(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    original = gate.predict_risk

    def second_constant(model: Boosting, features: pd.DataFrame, allowlist: Allowlist) -> Any:
        calls.append(1)
        if len(calls) == 1:
            return original(model, features, allowlist)
        return gate.Risk(np.full(len(features), 0.3))

    monkeypatch.setattr(stage_module, "predict_risk", second_constant)
    with pytest.raises(StageError, match=f"seed {PARAMS.seeds[1]}'s model is constant"):
        _run(inputs, tmp_path)


def test_the_first_seed_has_intervals_and_every_seed_point_estimates(
    stage: tuple[dict[str, Any], dict[str, Path]],
) -> None:
    payload, paths = stage
    predictions = pd.read_parquet(paths["predictions"])
    y = validation.outcomes(predictions)
    ranking = list(suite.ranking_metrics(SETTINGS.budgets))
    probability = list(suite.probability_metrics(SETTINGS, constant=False))
    assert list(payload["primary"]["metrics"]) == ranking + probability
    for entry in payload["by_seed"]:
        assert list(entry["metrics"]) == ranking + probability
        prediction = suite.Predictions(
            score=predictions[f"seed_{entry['seed']}_score"].to_numpy(),
            calibrated=predictions[f"seed_{entry['seed']}_calibrated"].to_numpy(),
        )
        assert entry["metrics"] == stage_module.point_estimates(y, prediction, SETTINGS)
        assert entry["before_calibration"] == suite.point_estimates(y, prediction.score, SETTINGS)
    for name, interval in payload["primary"]["metrics"].items():
        assert interval["estimate"] == pytest.approx(payload["by_seed"][0]["metrics"][name])
        assert interval["lower"] <= interval["estimate"] <= interval["upper"]
    for block in ("metrics", "before_calibration"):
        for name, value in payload["across_seeds"][block].items():
            values = [entry[block][name] for entry in payload["by_seed"]]
            assert value == {"mean": np.mean(values), "sd": np.std(values, ddof=1)}


def test_the_spread_is_the_mean_and_the_sample_standard_deviation() -> None:
    assert stage_module.spread([1.0, 2.0, 3.0]) == {"mean": 2.0, "sd": 1.0}
    with pytest.raises(ValueError, match="at least two"):
        stage_module.spread([1.0])
    with pytest.raises(StageError, match="ece is undefined"):
        stage_module.across([{"ece": 0.1}, {"ece": None}])


def test_the_comparisons_subtract_the_baselines_saved_scores(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], dict[str, Path]]
) -> None:
    payload, paths = stage
    predictions = pd.read_parquet(paths["predictions"])
    saved = pd.read_parquet(inputs["baseline_predictions"])
    y = validation.outcomes(predictions)
    budget = suite.budget_name(PARAMS.evaluation.primary_alert_budget)
    ranking = suite.ranking_metrics(SETTINGS.budgets)
    assert set(payload["comparisons"]) == {
        "lightgbm_minus_heuristic",
        "lightgbm_minus_logistic_regression",
    }
    for name in stage_module.COMPARED:
        intervals = payload["comparisons"][f"lightgbm_minus_{name}"]
        assert list(intervals) == [f"recall_at_{budget}", "pr_auc"]
        for metric, interval in intervals.items():
            model = ranking[metric](y, predictions["seed_0_score"].to_numpy())
            difference = model - ranking[metric](y, saved[f"{name}_score"].to_numpy())
            assert interval["estimate"] == pytest.approx(difference)


@pytest.mark.parametrize("change", ["label", "fold", "missing", "extra"])
def test_mismatched_baseline_predictions_are_refused(
    inputs: dict[str, Path], tmp_path: Path, change: str
) -> None:
    rows = _validation_rows(inputs)
    y = validation.outcomes(rows)
    saved = pd.read_parquet(inputs["baseline_predictions"])
    folds = saved["calibration_fold"].to_numpy()
    if change == "label":
        saved.loc[0, "ksi"] = not saved.loc[0, "ksi"]
    elif change == "fold":
        folds = np.roll(folds, 1)
    elif change == "missing":
        saved = saved.iloc[1:]
    else:
        saved = pd.concat([saved, saved.iloc[[0]].assign(collision_index="extra")])
    path = tmp_path / "saved.parquet"
    saved.to_parquet(path, index=False)
    with pytest.raises(StageError):
        stage_module.baseline_scores(path, rows, y, folds)


def test_baseline_intervals_that_differ_from_baselines_json_are_refused(
    inputs: dict[str, Path],
) -> None:
    saved = json.loads(inputs["baseline_metrics"].read_text(encoding="utf-8"))
    recomputed: dict[str, suite.Results] = {
        name: {
            metric: Interval(**saved["models"][name]["metrics"][metric])
            for metric in suite.ranking_metrics(SETTINGS.budgets)
        }
        for name in stage_module.COMPARED
    }
    stage_module.check_baseline_intervals(recomputed, saved)
    saved["models"]["heuristic"]["metrics"]["pr_auc"]["upper"] += 1e-12
    with pytest.raises(StageError, match="heuristic"):
        stage_module.check_baseline_intervals(recomputed, saved)


def test_seeds_with_different_folds_are_refused() -> None:
    seeded = [
        stage_module.Seeded(
            seed=seed,
            model=Boosting({"seed": seed}, 1),
            risk=gate.Risk([0.5, 0.5]),
            choice=CalibrationChoice(
                method="constant",
                platt_log_loss=0.0,
                isotonic_log_loss=0.0,
                folds=np.array(folds),
                cross_fitted=np.array([0.5, 0.5]),
                calibrator=Constant(rate=0.5),
            ),
            thresholds={},
            at_cutoff={},
        )
        for seed, folds in ((0, [0, 1]), (1, [1, 0]))
    ]
    with pytest.raises(StageError, match="folds differ"):
        stage_module.common_folds(seeded)


def test_the_table_is_generated_from_the_metrics_file_alone(
    stage: tuple[dict[str, Any], dict[str, Path]],
) -> None:
    _, paths = stage
    payload = json.loads(paths["metrics"].read_text(encoding="utf-8"))
    table = paths["table"].read_text(encoding="utf-8")
    assert stage_module.results_table(payload) == table
    assert "| PR-AUC |" in table
    assert "P1 above the 10% cut-off, P2 above the 20% cut-off" in table
    assert f"| {len(PARAMS.seeds)} seeds, mean ± sd |" in table


def test_the_table_gives_the_first_seeds_rank_and_the_platt_caveat(
    stage: tuple[dict[str, Any], dict[str, Path]],
) -> None:
    payload = json.loads(json.dumps(stage[0]))
    by_seed = payload["by_seed"]
    for rank, entry in enumerate(sorted(by_seed, key=lambda e: e["seed"])):
        entry["metrics"]["pr_auc"] = 0.5 - 0.01 * rank
        entry["calibration"]["method"] = "platt"
    by_seed[0]["metrics"]["pr_auc"] = 0.45
    table = stage_module.results_table(payload)
    # Seeds 1 to 4 score 0.49 to 0.46; the first seed's 0.45 is the lowest.
    assert f"the first seed's PR-AUC ranks {len(by_seed)} of {len(by_seed)}" in table
    assert "and so is their spread across seeds, since every seed is Platt-calibrated" in table
    by_seed[1]["calibration"]["method"] = "isotonic"
    assert "spread across seeds" not in stage_module.results_table(payload)


def test_the_curves_are_the_first_seeds_cross_fitted_predictions(
    stage: tuple[dict[str, Any], dict[str, Path]],
) -> None:
    _, paths = stage
    curves = json.loads(paths["curves"].read_text(encoding="utf-8"))
    predictions = pd.read_parquet(paths["predictions"])
    y = validation.outcomes(predictions)
    grid = PARAMS.evaluation.decision_curve.thresholds()
    calibrated = predictions["seed_0_calibrated"].to_numpy()
    assert curves["seed"] == PARAMS.seeds[0]
    assert curves["decision_curve"]["thresholds"] == list(grid)
    assert (
        curves["decision_curve"]["lightgbm"] == metrics.decision_curve(y, calibrated, grid).tolist()
    )
    assert curves["decision_curve"]["treat_none"] == [0.0] * len(grid)
    curve = metrics.calibration_curve(y, calibrated, PARAMS.evaluation.calibration_bins)
    assert curves["calibration_curve"]["lightgbm"]["observed"] == curve.observed.tolist()


def test_the_frozen_file_holds_every_seed_with_its_calibrator_and_thresholds(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], dict[str, Path]]
) -> None:
    payload, paths = stage
    frozen = _frozen(paths)
    assert [item.seed for item in frozen.seeds] == list(PARAMS.seeds)
    assert frozen.primary is frozen.seeds[0]
    assert frozen.priority_levels == {"P1": "10", "P2": "20"} == payload["priority_levels"]
    assert frozen.lightgbm_version == payload["versions"]["lightgbm"]
    assert frozen.sklearn_version == payload["versions"]["scikit-learn"]
    predictions = pd.read_parquet(paths["predictions"])
    features = select(_validation_rows(inputs), SMALL)
    for item in frozen.seeds:
        risk = gate.predict_risk(item.model, features, SMALL)
        np.testing.assert_array_equal(risk.values, predictions[f"seed_{item.seed}_score"])
        assert set(item.thresholds) == {"10", "20", "30"}


def test_the_priority_levels_are_the_smallest_and_the_primary_budgets() -> None:
    assert stage_module.priority_levels(PARAMS) == {"P1": "10", "P2": "20"}
    evaluation = PARAMS.evaluation.model_copy(update={"primary_alert_budget": 0.10})
    with pytest.raises(ValueError, match="P1's budget"):
        stage_module.priority_levels(PARAMS.model_copy(update={"evaluation": evaluation}))


def test_two_runs_write_the_same_outputs(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], dict[str, Path]], tmp_path: Path
) -> None:
    _, first = stage
    _, second = _run(inputs, tmp_path)
    for key in ("metrics", "curves", "table"):
        assert second[key].read_bytes() == first[key].read_bytes()
    pd.testing.assert_frame_equal(
        pd.read_parquet(second["predictions"]), pd.read_parquet(first["predictions"])
    )


def test_the_command_runs_the_stage_on_the_given_table(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(features_path: Path, **kwargs: Any) -> dict[str, Any]:
        seen["features"], seen["workers"] = features_path, kwargs["workers"]
        return {}

    monkeypatch.setattr(stage_module, "run", fake)
    assert stage_module.main(["--features", "table.parquet", "--workers", "2"]) == 0
    assert seen == {"features": Path("table.parquet"), "workers": 2}


def test_the_committed_first_seed_is_the_committed_refit() -> None:
    """ADR-0021: the frozen primary model is the refit's model, to the last bit of its PR-AUC."""
    payload = json.loads(stage_module.DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    record = json.loads(refit.DEFAULT_RECORD_PATH.read_text(encoding="utf-8"))
    assert payload["refit"]["weighting"] == record["chosen"]
    assert payload["by_seed"][0]["metrics"]["pr_auc"] == record["pr_auc"][record["chosen"]]
    assert payload["seeds"] == list(BASE.seeds)
