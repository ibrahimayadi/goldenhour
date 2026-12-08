"""Tests for the validation stage: the baselines fitted, calibrated and scored (ADR-0014)."""

from __future__ import annotations

import io
import json
import pickle
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from goldenhour.evaluation import metrics, validation
from goldenhour.evaluation.bootstrap import bootstrap
from goldenhour.evaluation.calibration import Constant, Isotonic, Platt, choose_calibrator
from goldenhour.features.allowlist import load_allowlist
from goldenhour.features.table import select
from goldenhour.models import baselines, gate
from goldenhour.params import load_params

BASE = load_params()
PARAMS = BASE.model_copy(
    update={"evaluation": BASE.evaluation.model_copy(update={"bootstrap_resamples": 30})}
)
YEARS = [*BASE.splits.train_years, *BASE.splits.validation_years]
(VALIDATION_YEAR,) = BASE.splits.validation_years
ALLOWLIST = load_allowlist()
# The heuristic's four inputs are the only features here: one of each kind the table holds.
SMALL = ALLOWLIST.model_copy(
    update={
        "features": tuple(
            feature
            for feature in ALLOWLIST.features
            if feature.name in baselines.HEURISTIC_FEATURES
        )
    }
)
ROWS_PER_YEAR = 400
# Every year in the synthetic table: the stage's years plus a (synthetic) test year and the
# drift year, which it must not read.
ALL_YEARS = [*YEARS, *BASE.splits.test_years, *BASE.splits.drift_years]
VALIDATION_SHIFT = 1.0
"""Added to the validation year's log-odds, so a fit that saw that year would show it."""


def _write_table(path: Path, years: list[int], seed: int = 0) -> None:
    """A feature table with the heuristic's inputs, a label that depends on them, and rows
    stored out of order."""
    generator = np.random.default_rng(seed)
    frames = []
    for year in years:
        pedestrian = generator.random(ROWS_PER_YEAR) < 0.2
        motorcycle = generator.random(ROWS_PER_YEAR) < 0.1
        speed = generator.choice([20.0, 30.0, 40.0, 60.0, 70.0, np.nan], ROWS_PER_YEAR)
        light = generator.choice(["1", "4", "5", "6", "7", "-1"], ROWS_PER_YEAR)
        eta = -1.6 + 1.2 * pedestrian + 0.9 * motorcycle + 0.02 * np.nan_to_num(speed, nan=30.0)
        eta += VALIDATION_SHIFT if year == VALIDATION_YEAR else 0.0
        frames.append(
            pd.DataFrame(
                {
                    "collision_index": [f"{year}{n:09d}" for n in range(ROWS_PER_YEAR)],
                    "collision_year": year,
                    "ksi": generator.random(ROWS_PER_YEAR) < 1.0 / (1.0 + np.exp(-eta)),
                    "pedestrian_casualty": pedestrian,
                    "motorcycle_involved": motorcycle,
                    "speed_limit": speed,
                    "light_conditions": pd.Series(light, dtype="string"),
                }
            )
        )
    table = pd.concat(frames, ignore_index=True)
    table.sample(frac=1.0, random_state=seed).to_parquet(path, index=False)


def _run(directory: Path, workers: int = 1) -> tuple[dict[str, Any], dict[str, Path]]:
    features = directory / "features.parquet"
    _write_table(features, ALL_YEARS)
    paths = {
        "features": features,
        "metrics": directory / "baselines.json",
        "curves": directory / "curves.json",
        "table": directory / "table.md",
        "predictions": directory / "predictions.parquet",
        "models": directory / "baselines.pkl",
    }
    payload = validation.run(
        features,
        params=PARAMS,
        allowlist=SMALL,
        metrics_path=paths["metrics"],
        curves_path=paths["curves"],
        table_path=paths["table"],
        predictions_path=paths["predictions"],
        models_path=paths["models"],
        workers=workers,
    )
    return payload, paths


@pytest.fixture(scope="module")
def stage(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], dict[str, Path]]:
    return _run(tmp_path_factory.mktemp("stage"))


def test_the_stage_reads_only_the_years_it_needs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "features.parquet"
    _write_table(path, ALL_YEARS)
    calls: list[dict[str, Any]] = []
    original = pd.read_parquet

    def spy(source: Path, **kwargs: Any) -> pd.DataFrame:
        calls.append(kwargs)
        return original(source, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    frame = validation.read_years(path, YEARS)
    # The reader drops the test and drift years' rows as it decodes the file.
    assert calls == [{"filters": [("collision_year", "in", sorted(YEARS))]}]
    assert sorted(frame["collision_year"].unique().tolist()) == YEARS
    assert frame["collision_index"].is_monotonic_increasing


def test_reading_fails_on_a_missing_or_an_unexpected_year(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "features.parquet"
    _write_table(path, YEARS[:-1])
    with pytest.raises(RuntimeError, match="expected the years"):
        validation.read_years(path, YEARS)
    _write_table(path, ALL_YEARS)
    original = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda source, **_: original(source))
    with pytest.raises(RuntimeError, match="expected the years"):
        validation.read_years(path, YEARS)


def test_the_stage_scores_exactly_one_validation_year(tmp_path: Path) -> None:
    splits = PARAMS.splits.model_copy(update={"validation_years": (2022, 2023)})
    with pytest.raises(ValueError, match="exactly one validation year"):
        validation.run(
            tmp_path / "unused.parquet",
            params=PARAMS.model_copy(update={"splits": splits}),
            allowlist=SMALL,
        )


def test_the_table_is_generated_from_the_metrics_file_alone(
    stage: tuple[dict[str, Any], dict[str, Path]],
) -> None:
    payload, paths = stage
    written = json.loads(paths["metrics"].read_text(encoding="utf-8"))
    assert written == payload
    assert paths["table"].read_text(encoding="utf-8") == validation.results_table(written)
    names = list(validation.MODELS.values())
    rows = [
        line.split(" | ")[0].removeprefix("| ")
        for line in paths["table"].read_text(encoding="utf-8").splitlines()
        if line.startswith("| ") and line.split(" | ")[0].removeprefix("| ") in names
    ]
    # Four tables of models (ranking, alerts, calibrated, before calibration), in a fixed order.
    assert rows == names * 4


def test_the_metrics_follow_adr_0014(stage: tuple[dict[str, Any], dict[str, Path]]) -> None:
    payload, _ = stage
    assert payload["collisions"] == ROWS_PER_YEAR
    assert payload["year"] == VALIDATION_YEAR
    prior, rule, regression = (payload["models"][name] for name in validation.MODELS)
    # The prior's ranking metrics are the no-skill values (PR-AUC in closed form, ADR-0014);
    # its calibration is the year's rate.
    n, ksi = payload["collisions"], payload["ksi"]
    q = (ksi - 1) / (n - 1)
    no_skill = q + (1 - q) * sum(1 / k for k in range(1, n + 1)) / n
    assert prior["metrics"]["pr_auc"]["estimate"] == pytest.approx(no_skill)
    assert prior["metrics"]["roc_auc"]["estimate"] == 0.5
    assert prior["metrics"]["recall_at_20"]["estimate"] == pytest.approx(0.2)
    assert prior["calibration"]["method"] == "constant"
    assert prior["metrics"]["calibration_slope"] is None
    assert prior["metrics"]["ece"] is None
    assert prior["before_calibration"]["calibration_slope"] is None
    # The heuristic is ranked only, and its scores cover every collision.
    assert "calibration" not in rule
    assert "brier" not in rule["metrics"]
    distribution = rule["score_distribution"]
    assert [row["score"] for row in distribution] == [0, 1, 2, 3]
    assert sum(row["collisions"] for row in distribution) == ROWS_PER_YEAR
    assert sum(row["ksi"] for row in distribution) == payload["ksi"]
    # The regression converged within its limit; its calibration is chosen, not assumed.
    solver = regression["solver"]
    assert 0 < solver["iterations"] < solver["max_iterations"]
    assert regression["calibration"]["method"] in {"platt", "isotonic"}
    assert set(payload["comparisons"]["logistic_regression_minus_heuristic"]) == {
        "recall_at_20",
        "pr_auc",
    }


def test_the_curves_cover_the_protocols_list(
    stage: tuple[dict[str, Any], dict[str, Path]],
) -> None:
    _, paths = stage
    curves = json.loads(paths["curves"].read_text(encoding="utf-8"))
    predictions = pd.read_parquet(paths["predictions"])
    y = predictions["ksi"].to_numpy(dtype=np.float64)
    decision = curves["decision_curve"]
    grid = list(PARAMS.evaluation.decision_curve.thresholds())
    assert decision["thresholds"] == grid
    assert set(decision) == {
        "thresholds",
        "logistic_regression",
        "heuristic",
        "treat_all",
        "treat_none",
    }
    rule = (predictions["heuristic_score"] >= 1).to_numpy(dtype=np.float64)
    assert decision["heuristic"] == [metrics.net_benefit(y, rule, t) for t in grid]
    assert decision["treat_none"] == [0.0] * len(grid)
    assert decision["treat_all"] == [metrics.net_benefit(y, np.ones_like(y), t) for t in grid]
    calibrated = predictions["logistic_regression_calibrated"].to_numpy()
    expected = metrics.decision_curve(y, calibrated, grid).tolist()
    assert decision["logistic_regression"] == expected
    assert list(curves["calibration_curve"]) == ["logistic_regression"]
    curve = metrics.calibration_curve(y, calibrated, PARAMS.evaluation.calibration_bins)
    assert curves["calibration_curve"]["logistic_regression"] == {
        "count": curve.count.tolist(),
        "predicted": curve.predicted.tolist(),
        "observed": curve.observed.tolist(),
    }


def test_the_frozen_baselines_reproduce_the_validation_predictions(
    stage: tuple[dict[str, Any], dict[str, Path]],
) -> None:
    payload, paths = stage
    predictions = pd.read_parquet(paths["predictions"])
    assert predictions["collision_year"].eq(VALIDATION_YEAR).all()
    assert predictions["collision_index"].is_monotonic_increasing
    assert len(predictions) == ROWS_PER_YEAR
    with paths["models"].open("rb") as handle:
        frozen = pickle.load(handle)  # noqa: S301 - written by this test's own stage run
    validation_rows = validation.read_years(paths["features"], [VALIDATION_YEAR])
    held_out = select(validation_rows, SMALL)
    for name in ("prior_rate", "logistic_regression"):
        risk = gate.predict_risk(getattr(frozen, name), held_out, SMALL)
        assert np.array_equal(risk.values, predictions[f"{name}_score"].to_numpy())
    prior = gate.predict_risk(frozen.prior_rate, held_out, SMALL)
    calibrated = gate.calibrate(frozen.prior_rate_calibrator, prior).values
    assert np.allclose(calibrated, payload["ksi_rate"])


def test_the_number_of_processes_changes_no_output(
    stage: tuple[dict[str, Any], dict[str, Path]], tmp_path: Path
) -> None:
    payload, paths = stage
    parallel, parallel_paths = _run(tmp_path, workers=2)
    assert parallel == payload
    assert parallel_paths["table"].read_text(encoding="utf-8") == paths["table"].read_text(
        encoding="utf-8"
    )


def test_the_table_never_shows_a_negative_zero() -> None:
    assert validation._number(-0.0001) == "0.000"
    assert validation._number(-0.0006) == "-0.001"


def test_main_runs_the_stage_with_the_repositorys_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, Any] = {}

    def fake_run(features: Path, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs, features=features)
        return {}

    monkeypatch.setattr(validation, "run", fake_run)
    assert validation.main(["--features", str(tmp_path / "f.parquet"), "--workers", "3"]) == 0
    assert seen["features"] == tmp_path / "f.parquet"
    assert seen["workers"] == 3
    assert seen["params"] == BASE
    assert seen["allowlist"] == ALLOWLIST


def test_the_frozen_baselines_load_outside_the_stage(
    stage: tuple[dict[str, Any], dict[str, Path]],
) -> None:
    # DVC runs the stage as `python -m goldenhour.evaluation.validation`: a class defined in that
    # module would be pickled as __main__.<class>, which the test-year run could not load.
    modules: set[str] = set()

    class Recorder(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            modules.add(module)
            return super().find_class(module, name)

    Recorder(io.BytesIO(stage[1]["models"].read_bytes())).load()
    assert validation.__name__ not in modules
    assert "__main__" not in modules
    assert "goldenhour.models.baselines" in modules


def test_the_predictions_file_refuses_calibrators_with_different_folds() -> None:
    # Both calibrators' folds come from the same outcomes and seed; a difference is a bug.
    choices = {name: SimpleNamespace(folds=np.array([0, 1, k])) for k, name in enumerate("ab")}
    scored = SimpleNamespace(choices=choices, predictions={})
    frame = pd.DataFrame({"collision_index": ["1", "2", "3"], "collision_year": 2023, "ksi": True})
    with pytest.raises(RuntimeError, match="folds differ"):
        validation.predictions_frame(frame, scored)  # type: ignore[arg-type]


def test_a_calibrator_that_reverses_the_ranking_is_refused() -> None:
    # The refit calibrator ranks the test and drift years, so it must keep the order (ADR-0014).
    for slope in (0.0, -0.5):
        with pytest.raises(RuntimeError, match="reverses the ranking"):
            validation.check_order_preserving("m", Platt(intercept=0.0, slope=slope, epsilon=1e-6))
    validation.check_order_preserving("m", Platt(intercept=0.0, slope=0.9, epsilon=1e-6))
    validation.check_order_preserving("m", Constant(rate=0.25))
    isotonic = Isotonic(knots=np.array([0.1, 0.9]), values=np.array([0.2, 0.3]))
    validation.check_order_preserving("m", isotonic)


def test_the_table_states_its_caveats(stage: tuple[dict[str, Any], dict[str, Path]]) -> None:
    table = stage[1]["table"].read_text(encoding="utf-8")
    assert "ECE is a mean of absolute gaps" in table
    assert "likely too narrow (protocol §7)" in table
    assert "expected average precision under random tie-breaking" in table
    assert "zero-width" in table
    assert "point estimates only" in table
    for name, model in stage[0]["models"].items():
        if "calibration" in model:
            method = validation.METHODS[model["calibration"]["method"]]
            assert f"{validation.MODELS[name]}, {method}" in table


def test_the_score_distribution_refuses_scores_it_would_leave_out() -> None:
    y = np.array([1.0, 0.0])
    for score in ([0, baselines.HEURISTIC_MAX_SCORE + 1], [-1, 0]):
        with pytest.raises(RuntimeError, match="outside"):
            validation.score_distribution(y, score)


def test_calibration_and_intervals_use_the_first_seed(
    stage: tuple[dict[str, Any], dict[str, Path]],
) -> None:
    payload, paths = stage
    predictions = pd.read_parquet(paths["predictions"])
    y = predictions["ksi"].to_numpy(dtype=np.float64)
    seed = BASE.seeds[0]
    settings = PARAMS.evaluation.calibration
    with paths["models"].open("rb") as handle:
        frozen = pickle.load(handle)  # noqa: S301 - written by this test's own stage run
    held_out = select(validation.read_years(paths["features"], [VALIDATION_YEAR]), SMALL)
    for name in ("prior_rate", "logistic_regression"):
        choice = choose_calibrator(
            y,
            gate.predict_risk(getattr(frozen, name), held_out, SMALL),
            folds=settings.cv_folds,
            seed=seed,
            epsilon=settings.probability_epsilon,
        )
        assert np.array_equal(choice.folds, predictions["calibration_fold"].to_numpy())
        assert np.array_equal(choice.cross_fitted, predictions[f"{name}_calibrated"].to_numpy())
    assert payload["bootstrap"]["seed"] == seed
    expected = bootstrap(
        metrics.pr_auc,
        y,
        predictions["logistic_regression_score"],
        resamples=PARAMS.evaluation.bootstrap_resamples,
        confidence=PARAMS.evaluation.confidence_level,
        seed=seed,
    )
    assert payload["models"]["logistic_regression"]["metrics"]["pr_auc"] == asdict(expected)


def _frozen(paths: dict[str, Path]) -> Any:
    with paths["models"].open("rb") as handle:
        return pickle.load(handle)  # noqa: S301 - written by this test's own stage run


def test_the_fit_sees_only_the_training_years(
    stage: tuple[dict[str, Any], dict[str, Path]],
) -> None:
    payload, paths = stage
    table = pd.read_parquet(paths["features"])
    train = table[table["collision_year"].isin(BASE.splits.train_years)]
    # The validation year's rate is shifted, so a fit that included it would differ here.
    assert abs(payload["ksi_rate"] - train["ksi"].mean()) > 0.05
    assert _frozen(paths).prior_rate.class_prior_[1] == pytest.approx(train["ksi"].mean())


def _same_calibrator(left: Any, right: Any) -> bool:
    if isinstance(left, Isotonic) and isinstance(right, Isotonic):
        return np.array_equal(left.knots, right.knots) and np.array_equal(left.values, right.values)
    return bool(left == right)


def test_the_frozen_calibrators_and_rule_are_the_ones_the_stage_used(
    stage: tuple[dict[str, Any], dict[str, Path]],
) -> None:
    _, paths = stage
    frozen = _frozen(paths)
    predictions = pd.read_parquet(paths["predictions"])
    y = predictions["ksi"].to_numpy(dtype=np.float64)
    settings = PARAMS.evaluation.calibration
    held_out = select(validation.read_years(paths["features"], [VALIDATION_YEAR]), SMALL)
    for name in ("prior_rate", "logistic_regression"):
        choice = choose_calibrator(
            y,
            gate.predict_risk(getattr(frozen, name), held_out, SMALL),
            folds=settings.cv_folds,
            seed=BASE.seeds[0],
            epsilon=settings.probability_epsilon,
        )
        assert _same_calibrator(getattr(frozen, f"{name}_calibrator"), choice.calibrator), name
    assert frozen.min_speed_limit == PARAMS.baselines.heuristic_min_speed_limit_mph
    rule = baselines.heuristic_score(held_out, SMALL, frozen.min_speed_limit)
    assert np.array_equal(rule.astype(np.float64), predictions["heuristic_score"].to_numpy())


def test_the_stage_refuses_a_calibrator_that_reverses_the_ranking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "features.parquet"
    _write_table(path, ALL_YEARS)
    frame = validation.read_years(path, YEARS)
    train = frame[frame["collision_year"] != VALIDATION_YEAR]
    held_out = frame[frame["collision_year"] == VALIDATION_YEAR].reset_index(drop=True)
    original = validation.choose_calibrator

    def reversed_platt(*args: Any, **kwargs: Any) -> Any:
        reverse = Platt(intercept=0.0, slope=-1.0, epsilon=1e-6)
        return replace(original(*args, **kwargs), calibrator=reverse)

    monkeypatch.setattr(validation, "choose_calibrator", reversed_platt)
    with pytest.raises(RuntimeError, match="reverses the ranking"):
        validation.score_baselines(train, held_out, SMALL, PARAMS)


def test_the_metrics_file_refuses_a_nan(tmp_path: Path) -> None:
    # json.dumps would write NaN, which is not JSON; the stage refuses it instead.
    with pytest.raises(ValueError, match="JSON compliant"):
        validation._write_json(tmp_path / "metrics.json", {"ece": float("nan")})


def test_every_model_is_fitted_on_the_training_rows_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every fit goes through the gate's `fit`; each must see the training rows and no others.
    path = tmp_path / "features.parquet"
    _write_table(path, ALL_YEARS)
    frame = validation.read_years(path, YEARS)
    train = frame[frame["collision_year"] != VALIDATION_YEAR].reset_index(drop=True)
    held_out = frame[frame["collision_year"] == VALIDATION_YEAR].reset_index(drop=True)
    sizes: list[int] = []
    original = validation.fit

    def spy(model: Any, features: pd.DataFrame, *args: Any, **kwargs: Any) -> Any:
        sizes.append(len(features))
        return original(model, features, *args, **kwargs)

    monkeypatch.setattr(validation, "fit", spy)
    validation.score_baselines(train, held_out, SMALL, PARAMS)
    assert sizes == [len(BASE.splits.train_years) * ROWS_PER_YEAR] * 2
