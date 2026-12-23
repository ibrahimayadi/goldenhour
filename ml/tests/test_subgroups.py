"""Tests for the subgroup analysis (issue #18, protocol §8, ADR-0024). Synthetic data only."""

from __future__ import annotations

import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from goldenhour.data import reporting_systems as rs
from goldenhour.data.codebook import DEFAULT_GUIDE_PATH, read_codebook
from goldenhour.evaluation import figures, metrics, subgroup_report, subgroups, suite
from goldenhour.evaluation.bootstrap import resampled_rows
from goldenhour.evaluation.lightgbm_validation import StageError
from goldenhour.evaluation.subgroups import (
    ALERT_RATE,
    NONE,
    OTHER,
    ROAD_USERS,
    Split,
    SubgroupConfig,
    Year,
)
from goldenhour.features.allowlist import load_allowlist
from goldenhour.params import load_params

BASE = load_params()
RESAMPLES = 25
PARAMS = BASE.model_copy(
    update={"evaluation": BASE.evaluation.model_copy(update={"bootstrap_resamples": RESAMPLES})}
)
EVALUATION = PARAMS.evaluation
SETTINGS = suite.Settings.from_params(PARAMS)
BUDGET = EVALUATION.primary_alert_budget
BINS = EVALUATION.calibration_bins
CONFIG = subgroups.load_config()
(YEAR,) = PARAMS.splits.validation_years
SEALED = (*PARAMS.splits.test_years, *PARAMS.splits.drift_years)
SIZE = 5000
NAMES = list(subgroups.group_metrics(SETTINGS.epsilon))
EXCLUSIVE = list(CONFIG.dimensions)


def _codes(values: Any) -> pd.Series:
    return pd.Series(np.asarray(values), dtype="string")


def _table(year: int, size: int, seed: int) -> pd.DataFrame:
    """A year's synthetic collisions, in the feature table's types; Wales is too small."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "collision_index": [f"{year}{n:06d}" for n in range(size)],
            "collision_year": year,
            "ksi": rng.random(size) < 0.3,
            "police_force": _codes(
                rng.choice(["1", "20", "99", "60"], size, p=[0.5, 0.3, 0.17, 0.03])
            ),
            "reporting_regime": rng.random(size) < 0.7,
            "urban_or_rural_area": _codes(
                rng.choice(["1", "2", "3", "-1"], size, p=[0.6, 0.38, 0.01, 0.01])
            ),
            "light_conditions": _codes(
                rng.choice(["1", "4", "5", "6", "7"], size, p=[0.6, 0.1, 0.1, 0.1, 0.1])
            ),
            "pedestrian_casualty": rng.random(size) < 0.3,
            "cyclist_involved": rng.random(size) < 0.25,
            "motorcycle_involved": rng.random(size) < 0.25,
        }
    )


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return _table(YEAR, SIZE, seed=1)


@pytest.fixture(scope="module")
def year(frame: pd.DataFrame) -> Year:
    """Predictions related to the outcome, more so for rural collisions; coarse, so with ties."""
    rng = np.random.default_rng(2)
    y = frame["ksi"].to_numpy(dtype=np.float64)
    rural = (frame["urban_or_rural_area"] == "2").to_numpy(dtype=np.float64)
    eta = -1.0 + (0.5 + rural) * y + rng.normal(0.0, 0.8, SIZE)
    score = np.round(metrics.sigmoid(eta), 2)
    probability = metrics.sigmoid(0.9 * eta - 0.1)
    return Year.of(y, score, probability, budget=BUDGET, bins=BINS)


@pytest.fixture(scope="module")
def splits(frame: pd.DataFrame) -> list[Split]:
    return subgroups.splits_of(frame, CONFIG)


def _analyse(year: Year, splits: list[Split], **changes: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "budget": BUDGET,
        "min_collisions": EVALUATION.subgroup_min_collisions,
        "min_ksi": EVALUATION.subgroup_min_ksi,
    }
    return subgroups.analyse(year, splits, SETTINGS, **(arguments | changes))


@pytest.fixture(scope="module")
def groups(year: Year, splits: list[Split]) -> dict[str, Any]:
    return _analyse(year, splits)


# --- the groups ---


def test_the_groups_are_those_of_decision_k3() -> None:
    codes = {
        name: {key: list(group.codes) for key, group in dimension.groups.items()}
        for name, dimension in CONFIG.dimensions.items()
    }
    assert list(codes["country"]) == ["england", "scotland", "wales"]
    # Without the data guide, as on CI, this list is the only check of England's codes.
    england = [1, *range(3, 8), *range(10, 15), 16, 17, *range(20, 24), *range(30, 38)]
    england += [*range(40, 49), 50, *range(52, 56)]
    assert codes["country"]["england"] == [str(code) for code in england]
    assert codes["country"]["scotland"] == ["99"]
    assert codes["country"]["wales"] == ["60", "61", "62", "63"]
    assert codes["reporting_regime"] == {"injury_based": ["True"], "severity_based": ["False"]}
    assert codes["area"] == {"urban": ["1"], "rural": ["2"]}
    assert codes["light"] == {"day": ["1"], "night": ["4", "5", "6", "7"]}
    assert set(codes) == {"country", "reporting_regime", "area", "light"}
    assert {key: flag.column for key, flag in CONFIG.road_users.flags.items()} == {
        "pedestrian": "pedestrian_casualty",
        "cyclist": "cyclist_involved",
        "motorcycle": "motorcycle_involved",
    }


def test_every_group_is_read_from_a_feature_of_the_table() -> None:
    columns = {dimension.column for dimension in CONFIG.dimensions.values()}
    columns |= {flag.column for flag in CONFIG.road_users.flags.values()}
    assert columns <= set(load_allowlist().permitted())


@pytest.mark.skipif(not DEFAULT_GUIDE_PATH.is_file(), reason="needs the downloaded data guide")
def test_every_force_of_the_data_guide_has_its_country() -> None:
    codebook = read_codebook()
    forces = rs.harmonised_force_codes(codebook, rs.load_config(rs.DEFAULT_CONFIG_PATH))
    labels = codebook.field("collision", "police_force").codes
    country = CONFIG.dimensions["country"].groups
    listed = [code for group in country.values() for code in group.codes]
    assert sorted(listed) == sorted(set(forces.values()))
    assert {labels[code] for code in country["wales"].codes} == {
        "North Wales",
        "Gwent",
        "South Wales",
        "Dyfed-Powys",
    }
    assert [labels[code] for code in country["scotland"].codes] == ["Police Scotland"]
    lights = codebook.field("collision", "light_conditions").codes
    dark = {code for code, label in lights.items() if label.startswith("Darkness")}
    assert set(CONFIG.dimensions["light"].groups["night"].codes) == dark


def _changed(change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    content = CONFIG.model_dump(mode="json")
    change(content)
    return content


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda c: c["dimensions"]["area"]["groups"]["rural"].update(codes=["1", "2"]),
            "listed twice",
        ),
        (
            lambda c: c["dimensions"]["area"]["groups"].update(
                other={"label": "x", "codes": ["3"]}
            ),
            "no group lists",
        ),
        (
            lambda c: c["road_users"]["flags"].update(none={"label": "x", "column": "x"}),
            "none of the flags",
        ),
        (
            lambda c: c["dimensions"].update(road_users=c["dimensions"]["area"]),
            "overlapping groups",
        ),
        (lambda c: c.update(minimum=1), "Extra inputs"),
    ],
)
def test_an_ambiguous_configuration_is_refused(
    change: Callable[[dict[str, Any]], None], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        SubgroupConfig.model_validate(_changed(change))


def test_groups_hold_their_codes_and_add_up_to_the_year(
    frame: pd.DataFrame, splits: list[Split]
) -> None:
    by_name = {split.dimension: split for split in splits if split.dimension in EXCLUSIVE}
    assert list(by_name) == EXCLUSIVE
    for split in by_name.values():
        assert sum(int(split.mask(group).sum()) for group in split.labels) == SIZE
    area = by_name["area"]
    assert list(area.labels) == ["urban", "rural", OTHER]
    assert np.array_equal(area.mask("rural"), frame["urban_or_rural_area"] == "2")
    assert np.array_equal(area.mask(OTHER), frame["urban_or_rural_area"].isin(["3", "-1"]))
    assert OTHER not in by_name["light"].labels, "no collision has another light code here"
    england = by_name["country"].mask("england")
    assert np.array_equal(england, frame["police_force"].isin(["1", "20"]))
    injury = by_name["reporting_regime"].mask("injury_based")
    assert np.array_equal(injury, frame["reporting_regime"])


def test_road_user_groups_overlap_and_none_is_the_rest(
    frame: pd.DataFrame, splits: list[Split]
) -> None:
    masks = {
        group: split.mask(group)
        for split in splits
        if split.dimension == ROAD_USERS
        for group in split.labels
    }
    assert list(masks) == ["pedestrian", "cyclist", "motorcycle", NONE]
    flags = {
        "pedestrian": "pedestrian_casualty",
        "cyclist": "cyclist_involved",
        "motorcycle": "motorcycle_involved",
    }
    for group, column in flags.items():
        assert np.array_equal(masks[group], frame[column]), group
    assert (masks["pedestrian"] & masks["cyclist"]).any()
    assert np.array_equal(masks[NONE], ~frame[list(flags.values())].any(axis="columns"))


def test_a_missing_code_is_another_code_and_a_missing_flag_is_refused(frame: pd.DataFrame) -> None:
    gap = frame.copy()
    gap.loc[0, "light_conditions"] = pd.NA
    light = next(s for s in subgroups.splits_of(gap, CONFIG) if s.dimension == "light")
    assert np.flatnonzero(light.mask(OTHER)).tolist() == [0]
    gap["cyclist_involved"] = gap["cyclist_involved"].astype("boolean")
    gap.loc[0, "cyclist_involved"] = pd.NA
    with pytest.raises(StageError, match="cyclist_involved must be true or false"):
        subgroups.splits_of(gap, CONFIG)


# --- the metrics ---


def test_the_metrics_are_those_of_the_protocol(groups: dict[str, Any]) -> None:
    ranking = ["pr_auc", "roc_auc", ALERT_RATE]
    assert [*ranking, "calibration_intercept", "calibration_slope", "ece"] == NAMES
    for dimension in groups.values():
        for group in dimension.values():
            assert ("metrics" in group) == group["reported"]
            if group["reported"]:
                assert list(group["metrics"]) == NAMES


def test_each_estimate_is_the_metric_of_the_groups_own_collisions(
    year: Year, splits: list[Split], groups: dict[str, Any]
) -> None:
    """``MetricFrame``'s estimates against the metrics called on each group's rows."""
    cut = metrics.budget_cutoff(year.score, BUDGET)
    checked = 0
    for split in splits:
        for group in split.labels:
            entry = groups[split.dimension][group]
            if not entry["reported"]:
                continue
            rows = split.mask(group)
            y, score, p = year.y[rows], year.score[rows], year.probability[rows]
            expected = {
                "pr_auc": metrics.pr_auc(y, score),
                "roc_auc": metrics.roc_auc(y, score),
                ALERT_RATE: metrics.alert_weights(score, cut).mean(),
                "calibration_intercept": metrics.calibration_intercept(y, p, SETTINGS.epsilon),
                "calibration_slope": metrics.calibration_slope(y, p, SETTINGS.epsilon),
            }
            found = {name: entry["metrics"][name]["estimate"] for name in expected}
            assert found == expected, group
            assert entry["ksi_rate"] == entry["ksi"] / entry["collisions"] == y.mean()
            checked += 1
    assert checked == 12


def test_a_group_of_everyone_has_the_published_metrics_and_intervals(year: Year) -> None:
    """The same estimates, resamples and intervals as the suite's, which the project publishes."""
    everyone = Split("all", {"all": "All"}, np.full(SIZE, "all"))
    entry = _analyse(year, [everyone])["all"]["all"]
    results, _ = suite.evaluate(
        year.y, {"model": suite.Predictions(year.score, year.probability)}, SETTINGS
    )
    for name in NAMES:
        if name != ALERT_RATE:
            interval = results["model"][name]
            assert interval is not None
            assert entry["metrics"][name] == asdict(interval), name
    assert entry["metrics"][ALERT_RATE] == pytest.approx(
        {"estimate": BUDGET, "lower": BUDGET, "upper": BUDGET}
    )


def test_a_groups_interval_resamples_the_whole_year(
    frame: pd.DataFrame, year: Year, groups: dict[str, Any]
) -> None:
    """The group's size varies, and the cut-off and the bins are each resample's own."""
    rural = (frame["urban_or_rural_area"] == "2").to_numpy()
    rates, errors, areas = [], [], []
    for rows in resampled_rows(SIZE, RESAMPLES, SETTINGS.seed):
        inside = rural[rows]
        y, score, p = year.y[rows], year.score[rows], year.probability[rows]
        flagged = metrics.alert_weights(score, metrics.budget_cutoff(score, BUDGET))
        rates.append(flagged[inside].mean())
        areas.append(metrics.pr_auc(y[inside], score[inside]))
        table = pd.DataFrame({"y": y, "p": p, "bin": metrics.calibration_bins(p, BINS)})[inside]
        by_bin = table.groupby("bin").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
        errors.append(((by_bin["p"] - by_bin["y"]).abs() * by_bin["n"]).sum() / inside.sum())
    found = groups["area"]["rural"]["metrics"]
    for name, draws in ((ALERT_RATE, rates), ("ece", errors), ("pr_auc", areas)):
        lower, upper = np.quantile(draws, [0.025, 0.975])
        assert found[name]["lower"] == pytest.approx(lower, abs=1e-12), name
        assert found[name]["upper"] == pytest.approx(upper, abs=1e-12), name


def test_the_groups_of_a_dimension_share_the_years_alerts(year: Year, splits: list[Split]) -> None:
    """Tied scores at the cut-off included, the alerts add up to the budget exactly."""
    cut = metrics.budget_cutoff(year.score, BUDGET)
    assert 0.0 < cut.tied_fraction < 1.0
    metric = subgroups.group_metrics(SETTINGS.epsilon)[ALERT_RATE]
    for split in splits[: len(EXCLUSIVE)]:
        masks = [split.mask(group) for group in split.labels]
        alerts = sum(metric.of(year, mask) * mask.sum() for mask in masks)
        assert alerts == pytest.approx(BUDGET * SIZE), split.dimension


def test_ece_uses_the_years_bins_and_skips_those_without_the_group() -> None:
    y = np.array([1.0, 0.0, 1.0, 1.0])
    p = np.array([0.1, 0.3, 0.6, 0.8])
    # Bins 0 and 2 of the year; bin 1 has no collision of this group.
    value = subgroups.ece_in_year_bins(y, p, bin=np.array([0, 0, 2, 2]))
    assert value == pytest.approx(0.5 * abs(0.2 - 0.5) + 0.5 * abs(0.7 - 1.0))


def test_ece_over_the_whole_year_is_the_suites(year: Year) -> None:
    found = subgroups.ece_in_year_bins(year.y, year.probability, bin=year.bin)
    assert found == metrics.ece(year.y, year.probability, BINS)


def test_the_number_of_workers_does_not_change_the_result(year: Year, splits: list[Split]) -> None:
    masks = [splits[0].mask("england"), splits[2].mask("rural")]
    alone, shared = (
        subgroups.bootstrap_groups(year, masks, SETTINGS, budget=BUDGET, workers=workers)
        for workers in (1, 3)
    )
    assert alone.shape == (RESAMPLES, 2, len(NAMES))
    assert np.array_equal(alone, shared)
    with pytest.raises(ValueError, match="at least one worker"):
        subgroups.bootstrap_groups(year, masks, SETTINGS, budget=BUDGET, workers=0)


@pytest.mark.parametrize(
    ("collisions", "ksi", "reported"),
    [(500, 50, True), (499, 50, False), (500, 49, False)],
)
def test_a_group_is_reported_only_from_the_minimum_size(
    collisions: int, ksi: int, reported: bool
) -> None:
    rng = np.random.default_rng(3)
    y = np.zeros(2000)
    y[:ksi] = 1.0
    y[collisions : collisions + 300] = 1.0
    score = rng.random(2000)
    members = np.where(np.arange(2000) < collisions, "small", "large")
    split = Split("size", {"small": "Small", "large": "Large"}, members)
    found = _analyse(Year.of(y, score, score, budget=BUDGET, bins=BINS), [split])["size"]
    assert (found["small"]["collisions"], found["small"]["ksi"]) == (collisions, ksi)
    assert found["small"]["reported"] is reported
    assert ("metrics" in found["small"]) is reported
    assert found["large"]["reported"] is True


def test_groups_that_are_all_too_small_stop_the_stage(year: Year, splits: list[Split]) -> None:
    with pytest.raises(StageError, match="minimum size"):
        _analyse(year, splits, min_collisions=SIZE + 1)


# --- the stage ---


@pytest.fixture(scope="module")
def inputs(
    tmp_path_factory: pytest.TempPathFactory, frame: pd.DataFrame, year: Year
) -> dict[str, Path]:
    """The stage's inputs. The table also holds the sealed years, which it may not read."""
    directory = tmp_path_factory.mktemp("subgroups")
    paths = {
        "features": directory / "features.parquet",
        "predictions": directory / "predictions.parquet",
        "published": directory / "lightgbm_validation.json",
    }
    others = [_table(other, 50, seed=other) for other in (*PARAMS.splits.train_years, *SEALED)]
    table = pd.concat([frame, *others], ignore_index=True)
    table.sample(frac=1.0, random_state=0).to_parquet(paths["features"], index=False)
    saved = frame.loc[:, ["collision_index", "collision_year", "ksi"]].copy()
    seed = PARAMS.seeds[0]
    saved[f"seed_{seed}_score"] = year.score
    saved[f"seed_{seed}_calibrated"] = year.probability
    saved.to_parquet(paths["predictions"], index=False)
    results, _ = suite.evaluate(
        year.y, {"model": suite.Predictions(year.score, year.probability)}, SETTINGS
    )
    published = {
        "year": YEAR,
        "collisions": SIZE,
        "ksi": int(year.y.sum()),
        "bootstrap": {"resamples": RESAMPLES, "confidence": SETTINGS.confidence, "seed": seed},
        "primary_alert_budget": BUDGET,
        "primary": {
            "seed": seed,
            "metrics": {
                name: asdict(interval)
                for name, interval in results["model"].items()
                if interval is not None
            },
        },
    }
    paths["published"].write_text(json.dumps(published), encoding="utf-8")
    return paths


def _run(inputs: dict[str, Path], output: Path, **changes: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "params": PARAMS,
        "config": CONFIG,
        "predictions_path": inputs["predictions"],
        "primary_metrics_path": inputs["published"],
        "metrics_path": output,
    }
    return subgroups.run(inputs["features"], **(arguments | changes))


@pytest.fixture(scope="module")
def stage(
    inputs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict[str, Any], Path]:
    output = tmp_path_factory.mktemp("output") / "nested" / "lightgbm_subgroups.json"
    return _run(inputs, output), output


def test_the_stage_writes_the_validation_years_groups(
    stage: tuple[dict[str, Any], Path], inputs: dict[str, Path], groups: dict[str, Any], year: Year
) -> None:
    payload, path = stage
    assert json.loads(path.read_text(encoding="utf-8")) == payload
    assert b"\r" not in path.read_bytes()
    assert (payload["year"], payload["collisions"]) == (YEAR, SIZE)
    assert payload["ksi"] == int(year.y.sum())
    assert {name: item["groups"] for name, item in payload["dimensions"].items()} == groups
    published = json.loads(inputs["published"].read_text(encoding="utf-8"))["primary"]["metrics"]
    assert payload["metrics"] == {n: published[n] for n in NAMES if n != ALERT_RATE}
    assert payload["minimum"] == {"collisions": 500, "ksi": 50}
    assert payload["dimensions"][ROAD_USERS]["label"] == CONFIG.road_users.label


def test_the_stage_reads_the_validation_year_only(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = []
    read = subgroups.read_years

    def spy(path: Path, years: Any) -> pd.DataFrame:
        asked.append(list(years))
        found = read(path, years)
        assert set(found["collision_year"]) == {YEAR}
        return found

    monkeypatch.setattr(subgroups, "read_years", spy)
    _run(inputs, tmp_path / "out.json")
    assert asked == [[YEAR]]


def _two_years() -> Any:
    split = PARAMS.splits.model_copy(update={"validation_years": (YEAR - 1, YEAR)})
    return PARAMS.model_copy(update={"splits": split})


def test_the_stage_analyses_one_year(inputs: dict[str, Path], tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly one validation year"):
        _run(inputs, tmp_path / "out.json", params=_two_years())


@pytest.mark.parametrize(
    "change",
    [
        lambda saved: saved.iloc[1:],
        lambda saved: saved.iloc[::-1],
        lambda saved: saved.assign(ksi=~saved["ksi"]),
        lambda saved: saved.assign(collision_year=YEAR - 1),
    ],
    ids=["a row short", "another order", "other outcomes", "another year"],
)
def test_predictions_for_other_collisions_stop_the_stage(
    inputs: dict[str, Path],
    tmp_path: Path,
    change: Callable[[pd.DataFrame], pd.DataFrame],
) -> None:
    path = tmp_path / "predictions.parquet"
    change(pd.read_parquet(inputs["predictions"])).to_parquet(path, index=False)
    with pytest.raises(StageError, match="not the feature table's collisions"):
        _run(inputs, tmp_path / "out.json", predictions_path=path)
    assert not (tmp_path / "out.json").exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda p: p.update(year=YEAR - 1), "this year and these settings"),
        (lambda p: p.update(collisions=SIZE - 1), "this year and these settings"),
        (lambda p: p.update(ksi=1), "this year and these settings"),
        (lambda p: p["primary"].update(seed=99), "this year and these settings"),
        (lambda p: p["bootstrap"].update(resamples=1), "this year and these settings"),
        (lambda p: p.update(primary_alert_budget=0.3), "this year and these settings"),
        *(
            (
                lambda p, name=name: p["primary"]["metrics"][name].update(estimate=0.123),
                f"{name} of the whole year",
            )
            for name in NAMES
            if name != ALERT_RATE
        ),
    ],
)
def test_other_published_metrics_stop_the_stage(
    inputs: dict[str, Path],
    tmp_path: Path,
    change: Callable[[dict[str, Any]], None],
    message: str,
) -> None:
    content = json.loads(inputs["published"].read_text(encoding="utf-8"))
    change(content)
    path = tmp_path / "published.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(StageError, match=message):
        _run(inputs, tmp_path / "out.json", primary_metrics_path=path)


@pytest.mark.parametrize(("gap", "stops"), [(1e-12, False), (1e-6, True)])
def test_the_published_metrics_may_differ_by_rounding_only(
    inputs: dict[str, Path], gap: float, stops: bool
) -> None:
    """A calibration fit's last bits depend on the number of threads (ADR-0015's tolerance)."""
    content = json.loads(inputs["published"].read_text(encoding="utf-8"))
    content["primary"]["metrics"]["calibration_intercept"]["estimate"] += gap
    frame = subgroups.read_years(inputs["features"], [YEAR])
    year = subgroups.read_primary(inputs["predictions"], frame, PARAMS)
    if stops:
        with pytest.raises(StageError, match="calibration_intercept of the whole year"):
            subgroups.check_published(content, year, YEAR, PARAMS)
    else:
        whole = subgroups.check_published(content, year, YEAR, PARAMS)
        published = content["primary"]["metrics"]["calibration_intercept"]
        assert whole["calibration_intercept"] == published


def test_the_table_says_what_a_difference_between_forces_may_mean(
    stage: tuple[dict[str, Any], Path],
) -> None:
    """Protocol §3 and ADR-0006: recording practice, and country read with severity reporting."""
    table = " ".join(subgroup_report.table_of(stage[0]).split())
    assert "Recorded KSI reflects both how severe collisions are and how a police force" in table
    assert "may come from recording, not from severity" in table
    assert "Read the results by country and by severity reporting together" in table
    assert "indicative" in table


def test_the_command_passes_its_arguments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple[Path, dict[str, Any]]] = []
    monkeypatch.setattr(subgroups, "run", lambda path, **kwargs: calls.append((path, kwargs)))
    assert subgroups.main(["--features", str(tmp_path / "f.parquet"), "--workers", "3"]) == 0
    ((path, kwargs),) = calls
    assert path == tmp_path / "f.parquet"
    assert (kwargs["workers"], kwargs["config"], kwargs["params"]) == (3, CONFIG, BASE)


# --- the report ---


def test_the_table_quotes_the_metrics_file(stage: tuple[dict[str, Any], Path]) -> None:
    payload, _ = stage
    table = subgroup_report.table_of(payload)
    assert all(line == line.rstrip() for line in table.splitlines())
    scotland = payload["dimensions"]["country"]["groups"]["scotland"]
    roc = scotland["metrics"]["roc_auc"]
    rate = scotland["metrics"][ALERT_RATE]
    row = next(line for line in table.splitlines() if line.startswith("| Country: Scotland |"))
    assert f"| {scotland['collisions']:,} | {scotland['ksi'] / scotland['collisions']:.1%} |" in row
    assert f"| {roc['estimate']:.3f} ({roc['lower']:.3f} to {roc['upper']:.3f}) |" in row
    assert row.endswith(
        f"| {rate['estimate']:.1%} ({100 * rate['lower']:.1f} to {100 * rate['upper']:.1f}) |"
    )
    reported = sum(
        group["reported"]
        for item in payload["dimensions"].values()
        for group in item["groups"].values()
    )
    rows = [line for line in table.splitlines() if line.startswith("| ") and ": " in line[:60]]
    assert len(rows) == 2 * reported, "each reported group is in both tables"


def test_the_table_lists_the_groups_that_are_too_small(
    stage: tuple[dict[str, Any], Path],
) -> None:
    payload, _ = stage
    wales = payload["dimensions"]["country"]["groups"]["wales"]
    assert not wales["reported"]
    table = subgroup_report.table_of(payload)
    (line,) = [line for line in table.splitlines() if line.startswith("**Too small to report**")]
    assert "fewer than 500 collisions or 50 KSI" in line
    assert f"Country: Wales ({wales['collisions']:,} collisions, {wales['ksi']:,} KSI)" in line
    assert "Area: Other or unknown" in line
    assert "| Country: Wales |" not in table
    everything = json.loads(json.dumps(payload))
    for item in everything["dimensions"].values():
        item["groups"] = {k: g for k, g in item["groups"].items() if g["reported"]}
    assert "KSI): none.\n" in subgroup_report.table_of(everything)


def test_the_figure_shows_every_reported_group(stage: tuple[dict[str, Any], Path]) -> None:
    payload, _ = stage
    figure = subgroup_report.figure_of(payload)
    axes = figure.get_axes()
    reported = [
        group
        for item in payload["dimensions"].values()
        for group in item["groups"].values()
        if group["reported"]
    ]
    labels = [text.get_text() for text in axes[0].get_yticklabels()]
    assert labels == [f"{group['label']} ({group['collisions']:,})" for group in reported]
    shown = ["pr_auc", "roc_auc", "calibration_intercept", ALERT_RATE]
    assert len(axes) == len(shown)
    for axis, name in zip(axes, shown, strict=True):
        dots = next(line for line in axis.get_lines() if line.get_marker() == "o")
        estimates = [g["metrics"][name]["estimate"] for g in reported]
        assert list(dots.get_xdata()) == pytest.approx(estimates, abs=1e-9)
        (intervals,) = axis.collections
        ends = [segment[:, 0].tolist() for segment in intervals.get_segments()]
        bounds = [[g["metrics"][name][k] for k in ("lower", "upper")] for g in reported]
        assert np.array(ends) == pytest.approx(np.array(bounds), abs=1e-9)
    rates = next(line for line in axes[0].get_lines() if line.get_marker() == "|")
    ksi_rates = [group["ksi_rate"] for group in reported]
    assert list(rates.get_xdata()) == pytest.approx(ksi_rates, abs=1e-9)
    figure.clear()


def test_the_figure_ignores_the_float_noise_between_machines(
    stage: tuple[dict[str, Any], Path],
) -> None:
    """The likely cause of #150's first failed check: noise can move a title by part of a pixel."""

    def noisy(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: noisy(item) for key, item in value.items()}
        return value * (1 + 4e-16) if isinstance(value, float) else value

    def drawn(payload: dict[str, Any]) -> tuple[list[list[float]], bytes]:
        figure = subgroup_report.figure_of(payload)
        figure.canvas.draw()
        axes = figure.get_axes()
        lines = [np.asarray(line.get_xdata()).tolist() for a in axes for line in a.get_lines()]
        ends = [s[:, 0].tolist() for a in axes for s in a.collections[0].get_segments()]
        pixels = bytes(figure.canvas.buffer_rgba())
        figure.clear()
        return lines + ends, pixels

    payload, _ = stage
    assert noisy(payload) != payload
    assert drawn(noisy(payload)) == drawn(payload)


def test_the_figures_axis_labels_stand_apart(stage: tuple[dict[str, Any], Path]) -> None:
    """Labels with three decimals once ran into each other: 0.625, 0.650, ... on one panel."""
    payload = deepcopy(stage[0])
    payload["metrics"]["roc_auc"]["estimate"] = 0.69
    for item in payload["dimensions"].values():
        for group in item["groups"].values():
            if group["reported"]:
                group["metrics"]["roc_auc"] = {"estimate": 0.66, "lower": 0.609, "upper": 0.722}
    figure = subgroup_report.figure_of(payload)
    figure.canvas.draw()
    for axis in figure.get_axes():
        left, right = axis.get_xlim()
        labels = [t for t in axis.get_xticklabels() if left <= t.get_position()[0] <= right]
        boxes = [label.get_window_extent() for label in labels]
        assert len(boxes) > 1
        for one, following in pairwise(boxes):
            assert following.x0 - one.x1 >= one.height
    figure.clear()


def test_the_report_is_written_from_the_file_with_the_same_bytes(
    stage: tuple[dict[str, Any], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload, path = stage
    written = [
        subgroup_report.run(
            config=figures.load_config(),
            metrics_path=path,
            figure_path=tmp_path / name / "figure.png",
            table_path=tmp_path / name / "table.md",
        )
        for name in ("first", "second")
    ]
    (figure, table), (figure_again, table_again) = written
    assert figure.read_bytes() == figure_again.read_bytes()
    assert table.read_bytes() == table_again.read_bytes()
    assert table.read_text(encoding="utf-8") == subgroup_report.table_of(payload)
    assert b"\r" not in table.read_bytes()
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(subgroup_report, "run", lambda **kwargs: calls.append(kwargs))
    assert subgroup_report.main([]) == 0
    assert calls == [{"config": figures.load_config()}]
