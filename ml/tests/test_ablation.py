"""Tests for the ablation and the run without 2020 (issue #17, ADR-0023).

The stage runs on synthetic data only; two tests read the committed records and outputs.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from goldenhour.evaluation import ablation, ablation_report, figures, metrics, suite
from goldenhour.evaluation.ablation import AblationConfig, Variant
from goldenhour.evaluation.bootstrap import Interval, paired_bootstrap
from goldenhour.evaluation.lightgbm_validation import DEFAULT_METRICS_PATH as PRIMARY_METRICS
from goldenhour.evaluation.lightgbm_validation import StageError
from goldenhour.evaluation.validation import outcomes, read_years
from goldenhour.evaluation.variants import fit_variant, load_primary, variant_risk
from goldenhour.features.allowlist import load_allowlist
from goldenhour.models import refit
from goldenhour.models.boosting import load_config as load_boosting_config
from goldenhour.params import load_params
from variant_fixtures import (
    CONFIG,
    INPUTS,
    PARAMS,
    READ,
    ROWS_PER_YEAR,
    SMALL,
    SPLITS,
    prepare,
)

ABLATION = AblationConfig(
    feature_groups=("temporal", "location", "area", "road", "environment", "involvement"),
    dropped_years=(2020,),
)
SETTINGS = suite.Settings.from_params(PARAMS)
COMMITTED_PRIMARY = {"trial": 59, "rounds": 646, "weighting": "unweighted", "seed": 0}
"""The frozen primary model's configuration, as ADR-0023 (E3) names it."""


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return prepare(tmp_path_factory.mktemp("ablation-inputs"))


def _run(
    inputs: dict[str, Path], directory: Path, *, workers: int = 1
) -> tuple[dict[str, Any], Path]:
    path = directory / "lightgbm_ablation.json"
    payload = ablation.run(
        inputs["features"],
        params=PARAMS,
        allowlist=SMALL,
        config=CONFIG,
        ablation=ABLATION,
        record_path=inputs["record"],
        tuning_path=inputs["tuning"],
        primary_metrics_path=inputs["primary_metrics"],
        metrics_path=path,
        workers=workers,
    )
    return payload, path


@pytest.fixture(scope="module")
def stage(
    inputs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict[str, Any], Path]:
    return _run(inputs, tmp_path_factory.mktemp("ablation"))


def _copy_inputs(inputs: dict[str, Path], directory: Path) -> dict[str, Path]:
    copies = {key: directory / inputs[key].name for key in INPUTS}
    for key in INPUTS:
        shutil.copyfile(inputs[key], copies[key])
    return copies


def _edit_json(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    content = json.loads(path.read_text(encoding="utf-8"))
    change(content)
    path.write_text(json.dumps(content), encoding="utf-8")


def test_the_configuration_is_the_six_groups_and_the_year_2020() -> None:
    assert ablation.load_config() == ABLATION
    assert [variant.name for variant in ablation.variants_of(ABLATION)] == [
        "without_temporal",
        "without_location",
        "without_area",
        "without_road",
        "without_environment",
        "without_involvement",
        "without_2020",
    ]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"feature_groups": ["road", "road"]}, "listed twice"),
        ({"feature_groups": ["reporting"]}, "S3"),
        ({"feature_groups": ["weather"]}, "feature_groups"),
        ({"feature_groups": []}, "feature_groups"),
        ({"dropped_years": [2020, 2020]}, "listed twice"),
        ({"dropped_years": ["2020"]}, "dropped_years"),
        ({"dropped_years": []}, "dropped_years"),
        ({"rounds": 100}, "rounds"),
    ],
)
def test_a_configuration_that_is_not_one_change_per_variant_is_refused(
    change: dict[str, Any], message: str
) -> None:
    body = {"feature_groups": ["road"], "dropped_years": [2020], **change}
    with pytest.raises(ValidationError, match=message):
        AblationConfig.model_validate(body)


def test_a_configuration_that_does_not_fit_the_split_or_the_allowlist_is_refused() -> None:
    def refused(config: AblationConfig, allowlist: Any = SMALL) -> str:
        with pytest.raises(ValueError, match=r".") as error:
            ablation.check_config(config, PARAMS, allowlist)
        return str(error.value)

    assert "must be training years: [2023]" in refused(
        AblationConfig(feature_groups=("road",), dropped_years=(2023,))
    )
    assert "at least one training year" in refused(
        AblationConfig(feature_groups=("road",), dropped_years=tuple(SPLITS.train_years))
    )
    only_road = SMALL.model_copy(
        update={"features": tuple(f for f in SMALL.features if f.group == "road")}
    )
    assert "leaves no feature" in refused(
        AblationConfig(feature_groups=("road",), dropped_years=(2020,)), only_road
    )
    assert "no permitted feature" in refused(
        AblationConfig(feature_groups=("temporal",), dropped_years=(2020,)), only_road
    )
    ablation.check_config(ABLATION, PARAMS, SMALL)


@pytest.mark.parametrize(
    ("config", "only_road", "message"),
    [
        (AblationConfig(feature_groups=("road",), dropped_years=(2023,)), False, "training years"),
        (AblationConfig(feature_groups=("temporal",), dropped_years=(2020,)), True, "no permitted"),
    ],
)
def test_the_stage_refuses_a_configuration_that_does_not_fit_before_any_read(
    inputs: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config: AblationConfig,
    only_road: bool,
    message: str,
) -> None:
    allowlist = SMALL
    if only_road:
        road = tuple(feature for feature in SMALL.features if feature.group == "road")
        allowlist = SMALL.model_copy(update={"features": road})

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the feature table was read")

    monkeypatch.setattr(pd, "read_parquet", refuse)
    with pytest.raises(ValueError, match=message):
        ablation.run(
            inputs["features"],
            params=PARAMS,
            allowlist=allowlist,
            config=CONFIG,
            ablation=config,
            record_path=inputs["record"],
            tuning_path=inputs["tuning"],
            primary_metrics_path=inputs["primary_metrics"],
            metrics_path=tmp_path / "out.json",
        )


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
    assert calls == [(inputs["features"], {"filters": [("collision_year", "in", READ)]})]
    assert payload["year"] == SPLITS.validation_years[0]
    assert payload["collisions"] == ROWS_PER_YEAR


def test_the_primary_is_the_frozen_primary_on_the_same_resamples(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], Path]
) -> None:
    payload, _ = stage
    committed = json.loads(inputs["primary_metrics"].read_text(encoding="utf-8"))
    reported = payload["primary"]["metrics"]
    assert list(reported) == ["pr_auc", "roc_auc", "recall_at_10", "recall_at_20", "recall_at_30"]
    assert reported == {name: committed["primary"]["metrics"][name] for name in reported}
    primary = load_primary(
        PARAMS, CONFIG, record_path=inputs["record"], tuning_path=inputs["tuning"]
    )
    assert payload["configuration"] == primary.describe()
    assert payload["bootstrap"] == committed["bootstrap"]
    assert payload["primary"]["features"] == list(SMALL.permitted())
    assert payload["primary"]["train_years"] == list(SPLITS.train_years)


def test_each_variant_changes_one_thing(stage: tuple[dict[str, Any], Path]) -> None:
    payload, _ = stage
    primary = payload["primary"]
    for group in ABLATION.feature_groups:
        entry = payload["variants"][f"without_{group}"]
        dropped = set(primary["features"]) - set(entry["features"])
        assert dropped == {f.name for f in SMALL.features if f.group == group}
        assert entry["features"] == list(SMALL.permitted(drop_groups=(group,)))
        assert (entry["train_years"], entry["train_collisions"]) == (
            primary["train_years"],
            primary["train_collisions"],
        )
        assert (entry["dropped_groups"], entry["dropped_years"]) == ([group], [])
        assert "material" not in entry
    entry = payload["variants"]["without_2020"]
    assert entry["features"] == primary["features"]
    assert entry["train_years"] == [2019, 2021, 2022]
    assert entry["train_collisions"] == 3 * ROWS_PER_YEAR
    assert (entry["dropped_groups"], entry["dropped_years"]) == ([], [2020])


@pytest.mark.parametrize(
    "variant",
    [
        Variant("without_road", drop_groups=("road",)),
        Variant("without_2020", dropped_years=(2020,)),
    ],
)
def test_a_variant_is_the_shared_fit_and_its_difference_the_paired_bootstrap(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], Path], variant: Variant
) -> None:
    payload, _ = stage
    frame = read_years(inputs["features"], READ)
    in_validation = frame["collision_year"].isin(SPLITS.validation_years)
    train = frame.loc[~in_validation].reset_index(drop=True)
    validation = frame.loc[in_validation].reset_index(drop=True)
    y = outcomes(validation)
    primary = load_primary(
        PARAMS, CONFIG, record_path=inputs["record"], tuning_path=inputs["tuning"]
    )
    reference = variant_risk(fit_variant(train, SMALL, primary), validation, SMALL).values
    rows = train[~train["collision_year"].isin(variant.dropped_years)].reset_index(drop=True)
    model = fit_variant(rows, SMALL, primary, drop_groups=variant.drop_groups)
    score = variant_risk(model, validation, SMALL, drop_groups=variant.drop_groups).values
    entry = payload["variants"][variant.name]
    assert entry["metrics"]["pr_auc"] == metrics.pr_auc(y, score)
    assert entry["minus_primary"]["pr_auc"] == asdict(
        paired_bootstrap(
            metrics.pr_auc,
            y,
            score,
            reference,
            resamples=SETTINGS.resamples,
            confidence=SETTINGS.confidence,
            seed=SETTINGS.seed,
        )
    )


def test_material_means_the_interval_of_the_pr_auc_difference_excludes_zero(
    stage: tuple[dict[str, Any], Path],
) -> None:
    assert ablation.material(Interval(0.02, 0.01, 0.03))
    assert ablation.material(Interval(-0.02, -0.03, -0.01))
    assert not ablation.material(Interval(0.01, -0.01, 0.03))
    assert not ablation.material(Interval(0.01, 0.0, 0.03))
    payload, _ = stage
    entry = payload["variants"]["without_2020"]
    assert entry["material"] == ablation.material(Interval(**entry["minus_primary"]["pr_auc"]))


@pytest.mark.parametrize("pr_auc_excludes_zero", [True, False])
def test_the_verdict_reads_the_pr_auc_difference_alone(
    inputs: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pr_auc_excludes_zero: bool,
) -> None:
    """Decision E6 reads the PR-AUC difference, whatever the other metrics' differences."""
    excludes, includes = Interval(0.02, 0.01, 0.03), Interval(0.0, -0.01, 0.01)
    original = ablation.intervals

    def crafted(y: Any, tasks: Any, settings: Any, **kwargs: Any) -> Any:
        if not all(isinstance(key, tuple) for key in tasks):
            return original(y, tasks, settings, **kwargs)
        pr_auc, other = (excludes, includes) if pr_auc_excludes_zero else (includes, excludes)
        return {key: pr_auc if key[1] == "pr_auc" else other for key in tasks}

    monkeypatch.setattr(ablation, "intervals", crafted)
    payload, _ = _run(inputs, tmp_path)
    assert payload["variants"]["without_2020"]["material"] is pr_auc_excludes_zero


def test_a_primary_refit_that_differs_from_the_record_stops_the_stage(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    copies = _copy_inputs(inputs, tmp_path)

    def shift(record: dict[str, Any]) -> None:
        record["pr_auc"][record["chosen"]] += 1e-12

    _edit_json(copies["record"], shift)
    with pytest.raises(StageError, match="is not the refit's"):
        _run({**inputs, **copies}, tmp_path)


def test_primary_intervals_that_differ_from_the_committed_ones_stop_the_stage(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    copies = _copy_inputs(inputs, tmp_path)

    def shift(saved: dict[str, Any]) -> None:
        saved["primary"]["metrics"]["roc_auc"]["lower"] -= 1e-12

    _edit_json(copies["primary_metrics"], shift)
    with pytest.raises(StageError, match="roc_auc interval is not"):
        _run({**inputs, **copies}, tmp_path)


@pytest.mark.parametrize(
    "change",
    [
        lambda saved: saved["refit"].update(rounds=saved["refit"]["rounds"] + 1),
        lambda saved: saved["primary"].update(seed=1),
        lambda saved: saved.update(year=2022),
        lambda saved: saved["bootstrap"].update(resamples=31),
        lambda saved: saved.update(budgets=saved["budgets"][:-1]),
    ],
)
def test_primary_metrics_of_another_model_year_budgets_or_bootstrap_are_refused_before_any_read(
    inputs: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[dict[str, Any]], None],
) -> None:
    copies = _copy_inputs(inputs, tmp_path)
    _edit_json(copies["primary_metrics"], change)

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the feature table was read")

    monkeypatch.setattr(pd, "read_parquet", refuse)
    with pytest.raises(StageError, match=r"lightgbm_validation\.json"):
        _run({**inputs, **copies}, tmp_path)


def test_more_than_one_validation_year_is_refused(inputs: dict[str, Path], tmp_path: Path) -> None:
    splits = SPLITS.model_copy(update={"validation_years": (2022, 2023)})
    with pytest.raises(ValueError, match="exactly one validation year"):
        ablation.run(
            inputs["features"],
            params=PARAMS.model_copy(update={"splits": splits}),
            allowlist=SMALL,
            config=CONFIG,
            ablation=ABLATION,
            metrics_path=tmp_path / "out.json",
        )


def test_two_runs_with_any_number_of_workers_write_the_same_bytes(
    inputs: dict[str, Path], stage: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    _, first = stage
    _, second = _run(inputs, tmp_path, workers=2)
    assert second.read_bytes() == first.read_bytes()


def test_the_command_runs_the_stage_on_the_given_table(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(features_path: Path, **kwargs: Any) -> dict[str, Any]:
        seen["features"], seen["workers"] = features_path, kwargs["workers"]
        seen["ablation"] = kwargs["ablation"]
        return {}

    monkeypatch.setattr(ablation, "run", fake)
    assert ablation.main(["--features", "table.parquet", "--workers", "2"]) == 0
    assert seen == {"features": Path("table.parquet"), "workers": 2, "ablation": ABLATION}


def _report(metrics_path: Path, directory: Path) -> tuple[Path, Path]:
    return ablation_report.run(
        config=figures.load_config(),
        metrics_path=metrics_path,
        figure_path=directory / "lightgbm_ablation.png",
        table_path=directory / "lightgbm_ablation.md",
    )


def test_the_figure_and_the_table_come_from_the_metrics_file_alone(
    stage: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    payload, path = stage
    figure, table = _report(path, tmp_path / "first")
    assert table.read_text(encoding="utf-8") == ablation_report.table_of(payload)
    again, _ = _report(path, tmp_path / "second")
    assert figure.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert again.read_bytes() == figure.read_bytes()
    text = table.read_text(encoding="utf-8")
    for label in ("Without temporal", "Without involvement", "Without 2020"):
        assert f"| {label} |" in text
    assert "| Primary | 2019 to 2022 | 1,600 | 8 |" in text
    assert "| Without 2020 | 2019, 2021 and 2022 | 1,200 | 8 |" in text


@pytest.mark.parametrize(
    ("verdict", "sentence"),
    [(True, "the two models differ materially"), (False, "do not differ materially")],
)
def test_the_table_states_the_verdict_on_the_run_without_2020(
    stage: tuple[dict[str, Any], Path], verdict: bool, sentence: str
) -> None:
    payload, _ = stage
    edited = json.loads(json.dumps(payload))
    edited["variants"]["without_2020"]["material"] = verdict
    assert sentence in ablation_report.table_of(edited)


def test_a_variant_that_drops_nothing_has_no_label() -> None:
    with pytest.raises(ValueError, match="drops a group or a year"):
        ablation_report.label("x", {"dropped_groups": [], "dropped_years": []})
    assert ablation_report.label("y", {"dropped_groups": ["road"], "dropped_years": []}) == (
        "Without road"
    )


def test_the_report_command_draws_from_the_default_file(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(**kwargs: Any) -> tuple[Path, Path]:
        seen.update(kwargs)
        return Path("figure.png"), Path("table.md")

    monkeypatch.setattr(ablation_report, "run", fake)
    assert ablation_report.main([]) == 0
    assert seen == {"config": figures.load_config()}


def test_the_figure_draws_an_estimate_outside_its_percentile_interval(
    stage: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    """A percentile interval need not contain its estimate; the figure must still be drawn."""
    payload, _ = stage
    edited = json.loads(json.dumps(payload))
    difference = edited["variants"]["without_area"]["minus_primary"]["pr_auc"]
    difference.update(estimate=-0.002, lower=-0.001, upper=0.003)
    path = tmp_path / "lightgbm_ablation.json"
    path.write_text(json.dumps(edited), encoding="utf-8")
    figure, _ = _report(path, tmp_path)
    assert figure.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_the_stage_is_set_up_for_the_committed_primary_model() -> None:
    """ADR-0023, E3: the configuration is the refit's, on its year, budgets and resamples."""
    params = load_params()
    primary = load_primary(
        params,
        load_boosting_config(),
        record_path=refit.DEFAULT_RECORD_PATH,
        tuning_path=refit.DEFAULT_TUNING_PATH,
    )
    record = json.loads(refit.DEFAULT_RECORD_PATH.read_text(encoding="utf-8"))
    configuration = {
        "trial": record["trial"],
        "rounds": record["rounds"],
        "weighting": record["chosen"],
        "seed": params.seeds[0],
    }
    assert primary.describe() == configuration == COMMITTED_PRIMARY
    committed = json.loads(PRIMARY_METRICS.read_text(encoding="utf-8"))
    (year,) = params.splits.validation_years
    ablation.check_committed(committed, primary, suite.Settings.from_params(params), year)
    ablation.check_config(ablation.load_config(), params, load_allowlist())


def test_the_committed_ablation_is_of_the_committed_primary_model() -> None:
    """The committed run refitted the committed primary model (E3) and compared every variant
    on its resamples; the committed table is generated from the committed file."""
    payload = json.loads(ablation.DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    saved = json.loads(PRIMARY_METRICS.read_text(encoding="utf-8"))
    record = json.loads(refit.DEFAULT_RECORD_PATH.read_text(encoding="utf-8"))
    assert payload["configuration"] == COMMITTED_PRIMARY
    assert (payload["year"], payload["bootstrap"]) == (saved["year"], saved["bootstrap"])
    reported = payload["primary"]["metrics"]
    assert reported == {name: saved["primary"]["metrics"][name] for name in reported}
    assert reported["pr_auc"]["estimate"] == record["pr_auc"][record["chosen"]]
    names = [variant.name for variant in ablation.variants_of(ablation.load_config())]
    assert list(payload["variants"]) == names
    table = ablation_report.DEFAULT_TABLE_PATH.read_text(encoding="utf-8")
    assert table == ablation_report.table_of(payload)
