"""Tests for the shared fitting of #17's variants (ADR-0023), on synthetic data only."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from goldenhour.evaluation import metrics, suite, variants
from goldenhour.evaluation.bootstrap import bootstrap, paired_bootstrap
from goldenhour.evaluation.lightgbm_validation import Chosen, StageError
from goldenhour.evaluation.validation import read_years
from goldenhour.evaluation.variants import Primary, Task
from goldenhour.features.table import select
from goldenhour.models import gate, refit
from goldenhour.models.boosting import Boosting
from variant_fixtures import BEST, CONFIG, PARAMS, READ, SMALL, SPLITS, prepare

SETTINGS = suite.Settings.from_params(PARAMS)


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return prepare(tmp_path_factory.mktemp("variants"))


@pytest.fixture(scope="module")
def primary(inputs: dict[str, Path]) -> Primary:
    return variants.load_primary(
        PARAMS, CONFIG, record_path=inputs["record"], tuning_path=inputs["tuning"]
    )


@pytest.fixture(scope="module")
def years(inputs: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = read_years(inputs["features"], READ)
    in_validation = frame["collision_year"].isin(SPLITS.validation_years)
    return (
        frame.loc[~in_validation].reset_index(drop=True),
        frame.loc[in_validation].reset_index(drop=True),
    )


def test_the_reported_metrics_are_the_protocols_ranking_metrics() -> None:
    budgets = PARAMS.evaluation.alert_budgets
    reported = variants.reported_metrics(budgets)
    assert list(reported) == ["pr_auc", "roc_auc", "recall_at_10", "recall_at_20", "recall_at_30"]
    generator = np.random.default_rng(1)
    y = (generator.random(500) < 0.3).astype(np.float64)
    score = generator.random(500)
    ranking = suite.ranking_metrics(budgets)
    assert {name: metric(y, score) for name, metric in reported.items()} == {
        name: ranking[name](y, score) for name in reported
    }


def test_the_configuration_is_the_refits_best_trial_with_the_first_seed(
    inputs: dict[str, Path], primary: Primary
) -> None:
    record = json.loads(inputs["record"].read_text(encoding="utf-8"))
    weight = record["positive_weight"] if record["chosen"] == refit.WEIGHTED else None
    assert primary.describe() == {
        "trial": BEST["number"],
        "rounds": BEST["rounds"],
        "weighting": record["chosen"],
        "seed": PARAMS.seeds[0],
    }
    assert primary.settings() == refit.settings(CONFIG, BEST, seed=PARAMS.seeds[0], weight=weight)
    assert primary.chosen.pr_auc == record["pr_auc"][record["chosen"]]


def test_a_weighted_primary_gives_every_variant_its_weight() -> None:
    chosen = Chosen(best=BEST, weighting=refit.WEIGHTED, weight=2.5, pr_auc=0.5)
    primary = Primary(CONFIG, chosen, PARAMS.seeds[0])
    assert primary.settings()["scale_pos_weight"] == 2.5
    assert primary.describe()["weighting"] == refit.WEIGHTED


def test_a_refit_record_that_is_not_the_searchs_best_trial_is_refused(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    record = json.loads(inputs["record"].read_text(encoding="utf-8"))
    record["rounds"] += 1
    copy = tmp_path / "lightgbm.json"
    copy.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(StageError, match="not the search's best trial"):
        variants.load_primary(PARAMS, CONFIG, record_path=copy, tuning_path=inputs["tuning"])


def test_a_variant_with_no_change_is_the_refit_model(
    inputs: dict[str, Path], primary: Primary, years: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    train, validation = years
    model = variants.fit_variant(train, SMALL, primary)
    with inputs["refit_model"].open("rb") as handle:
        refitted = pickle.load(handle)  # noqa: S301 - the test's own file, written by prepare
    expected = gate.predict_risk(refitted, select(validation, SMALL), SMALL).values
    np.testing.assert_array_equal(variants.variant_risk(model, validation, SMALL).values, expected)


def test_every_fit_and_prediction_goes_through_the_gate_with_the_variants_settings(
    primary: Primary, years: tuple[pd.DataFrame, pd.DataFrame], monkeypatch: pytest.MonkeyPatch
) -> None:
    train, validation = years
    calls: list[tuple[Any, ...]] = []
    original_fit, original_predict = variants.fit, variants.predict_risk

    def spy_fit(model: Boosting, features: pd.DataFrame, *args: Any, **kwargs: Any) -> Boosting:
        calls.append(("fit", list(features), kwargs, model.params, model.rounds))
        assert model.early_stopping is None
        return original_fit(model, features, *args, **kwargs)

    def spy_predict(model: Boosting, features: pd.DataFrame, *args: Any, **kwargs: Any) -> Any:
        calls.append(("predict", list(features), kwargs))
        return original_predict(model, features, *args, **kwargs)

    monkeypatch.setattr(variants, "fit", spy_fit)
    monkeypatch.setattr(variants, "predict_risk", spy_predict)
    run = {"include_borderline": True, "drop_groups": ("road",)}
    model = variants.fit_variant(train, SMALL, primary, **run)
    variants.variant_risk(model, validation, SMALL, **run)
    columns = list(SMALL.permitted(**run))
    assert "speed_limit" not in columns
    assert calls == [
        ("fit", columns, run, primary.settings(), BEST["rounds"]),
        ("predict", columns, run),
    ]


def test_the_intervals_are_the_bootstrap_functions_whatever_the_workers() -> None:
    generator = np.random.default_rng(2)
    y = (generator.random(300) < 0.3).astype(np.float64)
    score, reference = generator.random(300), generator.random(300)
    tasks = {
        ("a", "pr_auc"): Task(metrics.pr_auc, score),
        ("a", "pr_auc_minus_b"): Task(metrics.pr_auc, score, reference),
    }
    options = {
        "resamples": SETTINGS.resamples,
        "confidence": SETTINGS.confidence,
        "seed": SETTINGS.seed,
    }
    one = variants.intervals(y, tasks, SETTINGS)
    assert list(one) == list(tasks)
    assert one["a", "pr_auc"] == bootstrap(metrics.pr_auc, y, score, **options)
    assert one["a", "pr_auc_minus_b"] == paired_bootstrap(
        metrics.pr_auc, y, score, reference, **options
    )
    assert variants.intervals(y, tasks, SETTINGS, workers=2) == one


@pytest.mark.parametrize(
    ("task", "workers", "message"),
    [
        (Task(metrics.pr_auc, np.zeros(9)), 1, "one score per collision"),
        (Task(metrics.pr_auc, np.zeros(10), np.zeros(9)), 1, "one score per collision"),
        (Task(metrics.pr_auc, np.zeros(10)), 0, "at least one worker"),
    ],
)
def test_scores_of_another_length_or_no_worker_are_refused(
    task: Task, workers: int, message: str
) -> None:
    y = np.array([0.0, 1.0] * 5)
    with pytest.raises(ValueError, match=message):
        variants.intervals(y, {"task": task}, SETTINGS, workers=workers)
