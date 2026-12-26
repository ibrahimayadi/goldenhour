"""The test run's fourth step: the metrics, from the saved predictions alone (issue #21).

The run was made on an invented release (``run_world``), and no test uses the network.
"""

from __future__ import annotations

import json
import math
import re
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from goldenhour.evaluation import key_secondary, metrics, suite
from goldenhour.evaluation.variants import Task, intervals
from goldenhour.models.baselines import DECISION_RULE_MIN_SCORE
from goldenhour.test_run import fetch, measure, prepare, score, seal, shifts, store
from goldenhour.test_run.approval import MODEL_STAGES
from goldenhour.test_run.run_log import Event, RunLog, RunLogError
from goldenhour.test_run.store import StoreError
from run_repo import refuse_network
from run_world import (
    DATES,
    DRIFT_YEAR,
    FORCES,
    IDENTIFIER,
    QUICK,
    SWITCHERS,
    TEST_YEAR,
    World,
    population,
)

SETTINGS = suite.Settings.from_params(QUICK)
FIRST = f"seed_{QUICK.seeds[0]}"
OTHERS = {code for code, (system, _) in DATES.items() if system == "Other"}
FIVE = ["pr_auc", "roc_auc", "recall_at_10", "recall_at_20", "recall_at_30"]


@pytest.fixture(autouse=True)
def _settings(monkeypatch: pytest.MonkeyPatch) -> None:
    refuse_network(monkeypatch)
    monkeypatch.setattr(measure, "load_params", lambda: QUICK)


@pytest.fixture
def here(scored: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return scored.own(tmp_path, monkeypatch)


@pytest.fixture(scope="module")
def payload(metrics_file: bytes) -> dict[str, Any]:
    found: dict[str, Any] = json.loads(metrics_file)
    return found


@pytest.fixture(scope="module")
def saved(scored: World, tmp_path_factory: pytest.TempPathFactory) -> measure.Saved:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(measure, "load_params", lambda: QUICK)
        return measure.load(scored.own(tmp_path_factory.mktemp("saved"), patch).path)


# --- what is read ------------------------------------------------------------------------------


def test_both_years_are_read_with_their_own_outcomes(scored: World, saved: measure.Saved) -> None:
    assert [(year.number, year.role) for year in saved.years] == [
        (TEST_YEAR, "test"),
        (DRIFT_YEAR, "drift"),
    ]
    for year in saved.years:
        rows = population(scored.rows, year.number)
        assert year.predictions["collision_index"].tolist() == list(rows)
        assert year.features["collision_index"].tolist() == list(rows)
        assert year.y.tolist() == [float(r["collision_severity"] != "3") for r in rows.values()]
        forces = [int(row["police_force"]) for row in rows.values()]
        months = [f"{r['date'][6:]}-{r['date'][3:5]}" for r in rows.values()]
        expected = [
            force in OTHERS and month >= DATES[force][1]
            for force, month in zip(forces, months, strict=True)
        ]
        assert year.other_system.tolist() == expected
    test, drift = saved.years
    assert test.switching == tuple(sorted(FORCES[code] for code in SWITCHERS))
    assert test.shifted is not None
    assert (drift.shifted, drift.switching) == (None, ())
    assert [entry.event for entry in saved.steps] == [
        Event.STARTED,
        Event.FETCHED,
        Event.SCORING,
        Event.PREDICTED,
        Event.SCORED,
    ]


def test_no_model_raw_row_or_address_is_needed(here: World, monkeypatch: Any) -> None:
    """The measuring can be repeated, so it must not be able to score or fetch anything."""
    for name in MODEL_STAGES:
        (here.path / name).unlink()
    shutil.rmtree(here.path / fetch.RAW)
    for folder in ("collision", "vehicle", "casualty"):
        shutil.rmtree(here.path / "data" / "raw" / folder)
    for module, name in ((seal, "open_seal"), (seal, "require_pass"), (score, "load_models")):
        monkeypatch.setattr(module, name, lambda *a, **k: pytest.fail("it asks for more"))
    assert len(measure.load(here.path).years) == 2


@pytest.mark.parametrize(
    "name",
    [
        f"{score.PREDICTIONS}/{TEST_YEAR}.parquet",
        f"{score.PREDICTIONS}/{DRIFT_YEAR}.parquet",
        f"{score.PREDICTIONS}/{score.SHIFTED}.parquet",
        score.THRESHOLDS,
        prepare.OUTCOMES,
        prepare.FEATURES,
        score.DRIFT_FEATURES,
        prepare.GUIDE,
        prepare.SYSTEMS,
        "params.yaml",
    ],
)
def test_a_file_that_changed_since_the_scoring_is_refused(here: World, name: str) -> None:
    path = here.path / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(StoreError, match=path.name):
        measure.load(here.path)


@pytest.mark.parametrize("last", [Event.STARTED, Event.FETCHED, Event.SCORING, Event.PREDICTED])
def test_nothing_is_measured_before_the_scoring_is_complete(here: World, last: Event) -> None:
    log = RunLog.of(here.path)
    steps = [entry.event for entry in log.entries()]
    for step in sorted(log.private.iterdir())[steps.index(last) + 1 :]:
        step.unlink()
    log.public.unlink()
    with pytest.raises(measure.MeasureError, match=f"the last step is {last}"):
        measure.load(here.path)


def test_nothing_is_measured_without_a_run(world: World, tmp_path: Path, monkeypatch: Any) -> None:
    with pytest.raises(measure.MeasureError, match="the last step is nothing"):
        measure.load(world.own(tmp_path, monkeypatch).path)


def test_a_log_that_was_changed_stops_the_measuring(here: World) -> None:
    public = RunLog.of(here.path).public
    public.write_bytes(public.read_bytes().replace(b"scored", b"scorer"))
    with pytest.raises(RunLogError, match="differ"):
        measure.load(here.path)


def test_the_approval_is_the_run_s_own(here: World) -> None:
    """A later commit may correct a metric. It cannot give the run other files."""
    here.repo.write("docs/milestones/M3-stop1-approval.yaml", "run_id: another\n")
    here.repo.commit("docs: change the approval (#3)")
    assert measure.load(here.path).approval.run_id == "synthetic-run-1"
    here.repo.git("rm", "-q", "docs/milestones/M3-stop1-approval.yaml")
    here.repo.commit("docs: remove the approval (#4)")
    assert measure.load(here.path).approval.run_id == "synthetic-run-1"


def test_files_of_other_collisions_are_refused() -> None:
    first = pd.DataFrame({"collision_index": ["a", "b"], "collision_year": 1})
    measure._check_same_collisions(first, first.assign(other=1))
    with pytest.raises(measure.MeasureError, match="not of the same collisions"):
        measure._check_same_collisions(first, first, first.iloc[::-1].reset_index(drop=True))


FILES = ("features.parquet", "2024.parquet", "2025.parquet", "shifted_dates.parquet")


@pytest.mark.parametrize("name", FILES)
def test_the_four_files_must_have_their_outcomes_collisions_in_the_same_order(
    here: World, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """The hashes say which file each one is, and not that its rows match the others'."""
    real = measure.read_table

    def in_another_order(path: Path, *args: Any, **kwargs: Any) -> pd.DataFrame:
        table = real(path, *args, **kwargs)
        return table.iloc[::-1].reset_index(drop=True) if path.name == name else table

    monkeypatch.setattr(measure, "read_table", in_another_order)
    with pytest.raises(measure.MeasureError, match="not of the same collisions"):
        measure.load(here.path)


# --- what is computed --------------------------------------------------------------------------


def test_only_aggregates_are_published(
    scored: World, metrics_file: bytes, payload: dict[str, Any]
) -> None:
    text = metrics_file.decode()
    assert not re.search(IDENTIFIER, text)
    rows = population(scored.rows, TEST_YEAR) | population(scored.rows, DRIFT_YEAR)
    assert not [index for index in rows if index in text]
    collisions = min(payload["years"][str(y)]["collisions"] for y in (TEST_YEAR, DRIFT_YEAR))

    def longest(value: Any) -> int:
        children = value.values() if isinstance(value, dict) else value
        if not isinstance(value, dict | list):
            return 0
        return max([len(value), *(longest(child) for child in children)])

    # No list is as long as a year: nothing is given collision by collision.
    assert longest(payload) <= len(payload["decision_thresholds"]) < collisions


def test_the_headline_models_have_every_metric_with_its_interval(payload: dict[str, Any]) -> None:
    fixed = [
        f"{field}_at_fixed_{budget}"
        for budget in (10, 20, 30)
        for field in ("recall", "precision", "alert_rate")
    ]
    ranking = [*FIVE, *(f"precision_at_{budget}" for budget in (10, 20, 30))]
    probability = ["brier", "log_loss", "calibration_intercept", "calibration_slope", "ece"]
    for year in payload["years"].values():
        assert list(year["models"]) == [
            "prior_rate",
            "heuristic",
            "logistic_regression",
            "lightgbm",
        ]
        for name, model in year["models"].items():
            wanted = {*ranking, *fixed, *([] if name == "heuristic" else probability)}
            assert set(model["metrics"]) == wanted
            undefined = {key for key, value in model["metrics"].items() if value is None}
            # A constant risk has no slope, and its ECE is its calibration in the large (ADR-0013).
            assert undefined == ({"calibration_slope", "ece"} if name == "prior_rate" else set())
            for value in filter(None, model["metrics"].values()):
                assert set(value) == {"estimate", "lower", "upper"}
                assert value["lower"] <= value["upper"]
        assert set(year["comparisons"]) == {
            "lightgbm_minus_heuristic",
            "lightgbm_minus_logistic_regression",
        }
        for found in year["comparisons"].values():
            assert list(found) == ["recall_at_20", "pr_auc"]


def test_the_calibrated_risk_ranks_both_years(
    saved: measure.Saved, payload: dict[str, Any]
) -> None:
    """ADR-0014. The uncalibrated scores, which rank the validation year, are not even read."""
    year = saved.years[1]
    raw = [
        name for name in year.predictions if name.endswith("_score") and name != "heuristic_score"
    ]
    assert len(raw) == 2 + len(QUICK.seeds) + 2
    without = replace(year, predictions=year.predictions.drop(columns=raw))
    shown = payload["years"][str(DRIFT_YEAR)]
    found = measure._headline(without, saved.thresholds, QUICK, 1)
    assert found == {key: shown[key] for key in found}
    assert measure._seeds(without, saved.thresholds, QUICK)["by_seed"] == shown["by_seed"]


def test_every_estimate_and_interval_is_the_validation_year_s_function(
    saved: measure.Saved, payload: dict[str, Any]
) -> None:
    """The same functions, resamples and seed as on the validation year, on a few of them."""
    year, shown = saved.years[0], payload["years"][str(TEST_YEAR)]
    primary, seconds = year.risk(FIRST), year.risk(measure.FLAG_MONTHS)
    cut = saved.thresholds[FIRST]["20"]

    def recall(y: npt.NDArray[np.float64], s: npt.NDArray[np.float64]) -> float:
        return metrics.matched_budget(y, s, 0.2).recall

    def frozen(y: npt.NDArray[np.float64], s: npt.NDArray[np.float64]) -> float:
        return metrics.alerts(y, metrics.alert_weights(s, cut)).recall

    found = intervals(
        year.y,
        {
            "recall": Task(recall, primary),
            "frozen": Task(frozen, primary),
            "less": Task(recall, primary, year.heuristic),
            "variant": Task(recall, seconds, primary),
        },
        SETTINGS,
    )
    model = shown["models"]["lightgbm"]["metrics"]
    assert model["recall_at_20"] == asdict(found["recall"])
    assert model["recall_at_fixed_20"] == asdict(found["frozen"])
    assert shown["comparisons"]["lightgbm_minus_heuristic"]["recall_at_20"] == asdict(found["less"])
    variant = shown["variants"][measure.FLAG_MONTHS]
    assert variant["minus_primary"]["recall_at_20"] == asdict(found["variant"])


def test_the_five_seeds_and_their_spread_are_given(
    saved: measure.Saved, payload: dict[str, Any]
) -> None:
    for year in saved.years:
        shown = payload["years"][str(year.number)]
        assert [entry["seed"] for entry in shown["by_seed"]] == list(QUICK.seeds)
        values = [entry["estimates"]["pr_auc"] for entry in shown["by_seed"]]
        assert values == [metrics.pr_auc(year.y, year.risk(f"seed_{seed}")) for seed in QUICK.seeds]
        spread = shown["across_seeds"]["pr_auc"]
        assert spread["mean"] == pytest.approx(np.mean(values))
        assert spread["sd"] == pytest.approx(np.std(values, ddof=1))
        # The primary model is the first seed.
        first = shown["by_seed"][0]["estimates"]
        primary = shown["models"]["lightgbm"]["metrics"]
        assert first == {name: value["estimate"] for name, value in primary.items()}


def test_each_year_has_the_models_that_the_protocol_names(payload: dict[str, Any]) -> None:
    test, drift = (payload["years"][str(year)] for year in (TEST_YEAR, DRIFT_YEAR))
    assert list(test["variants"]) == ["borderline", "without_regime", "flag_switch_months"]
    assert list(drift["variants"]) == ["borderline", "without_regime"]
    assert (test["role"], drift["role"]) == ("test", "drift")
    # The decision and S4b are the test year's alone.
    assert set(test) - set(drift) == {"primary_comparison", "shifted_dates"}
    assert set(drift) <= set(test)
    for variant in [*test["variants"].values(), *drift["variants"].values()]:
        assert list(variant["metrics"]) == list(variant["minus_primary"]) == FIVE
        assert set(FIVE) < set(variant["estimates"])


def test_a_drift_year_with_s4a_is_refused(saved: measure.Saved) -> None:
    test, drift = saved.years
    for year in (replace(test, role="drift"), replace(drift, role="test")):
        with pytest.raises(measure.MeasureError, match="S4a"):
            measure._year(year, saved.thresholds, QUICK, 1)


@pytest.mark.parametrize(("better", "expected"), [(True, True), (False, False)])
def test_the_model_beats_the_heuristic_only_if_its_whole_interval_is_above_0(
    saved: measure.Saved, monkeypatch: pytest.MonkeyPatch, *, better: bool, expected: bool
) -> None:
    """Protocol §7's rule, on a year where the first seed is far better, or the heuristic itself."""
    test = saved.years[0]
    noise = np.random.default_rng(0).normal(size=test.y.size)
    risk = 1 / (1 + np.exp(-(3 * test.y - 1.5 + noise)))
    if not better:
        risk = (1 + test.heuristic) / (2 + test.heuristic.max())
    table = test.predictions.assign(**{f"{FIRST}_calibrated": risk})
    for name in ("_shifted_dates", "_subgroups", "_against", "_seeds", "_key_secondary"):
        monkeypatch.setattr(measure, name, lambda *a, **k: {})
    found = measure._year(replace(test, predictions=table), saved.thresholds, QUICK, 1)
    comparison = found["primary_comparison"]
    assert comparison["metric"] == "recall_at_20"
    assert (
        comparison["difference"]
        == (found["comparisons"]["lightgbm_minus_heuristic"]["recall_at_20"])
    )
    assert comparison["model_beats_heuristic"] is expected
    if not better:  # Equal models: the interval is 0 alone, and does not lie above 0.
        assert comparison["difference"] == {"estimate": 0.0, "lower": 0.0, "upper": 0.0}


@pytest.mark.parametrize(("lower", "expected"), [(-0.01, False), (0.0, False), (0.01, True)])
def test_a_better_estimate_is_not_enough(
    saved: measure.Saved, monkeypatch: pytest.MonkeyPatch, *, lower: float, expected: bool
) -> None:
    """The interval decides, by its lower bound."""
    interval = {"estimate": 0.02, "lower": lower, "upper": 0.03}
    headline = {"comparisons": {"lightgbm_minus_heuristic": {"recall_at_20": interval}}}
    monkeypatch.setattr(measure, "_headline", lambda *a, **k: headline)
    for name in ("_shifted_dates", "_subgroups", "_against", "_seeds", "_key_secondary"):
        monkeypatch.setattr(measure, name, lambda *a, **k: {})
    found = measure._year(saved.years[0], saved.thresholds, QUICK, 1)["primary_comparison"]
    assert (found["difference"], found["model_beats_heuristic"]) == (interval, expected)


def test_the_heuristic_s_rule_and_treating_everyone_are_in_the_decision_curve(
    saved: measure.Saved, payload: dict[str, Any]
) -> None:
    year = saved.years[1]
    shown = payload["years"][str(DRIFT_YEAR)]["rules"]
    grid = payload["decision_thresholds"]
    assert (grid[0], grid[-1], len(grid)) == (0.05, 0.5, 46)
    treated = year.heuristic >= DECISION_RULE_MIN_SCORE
    index = grid.index(0.25)
    for name, among in (("heuristic", treated), ("treat_all", np.ones_like(treated))):
        true, false = year.y[among].sum(), (1 - year.y[among]).sum()
        assert shown[name][index] == pytest.approx((true - false * 0.25 / 0.75) / year.y.size)


# --- groups ------------------------------------------------------------------------------------


def test_the_groups_are_the_protocol_s_with_the_other_systems(
    saved: measure.Saved, payload: dict[str, Any]
) -> None:
    for year in saved.years:
        shown = payload["years"][str(year.number)]["subgroups"]
        assert list(shown) == [
            "country",
            "reporting_regime",
            "area",
            "light",
            "road_users",
            "other_system",
        ]
        group = shown["other_system"]["groups"]["other_system"]
        assert group["collisions"] == year.other_system.sum() > 0
        assert group["metrics"]["pr_auc"]["estimate"] == metrics.pr_auc(
            year.y[year.other_system], year.risk(FIRST)[year.other_system]
        )
        # The two regimes are DfT's, whatever S4b tries.
        regime = shown["reporting_regime"]["groups"]
        injury = int(key_secondary.injury_based(year.features).sum())
        assert regime["injury_based"]["collisions"] == injury


def test_a_group_that_is_too_small_is_named_and_nothing_more(saved: measure.Saved) -> None:
    evaluation = QUICK.evaluation.model_copy(update={"subgroup_min_collisions": 100})
    params = QUICK.model_copy(update={"evaluation": evaluation})
    found = measure._subgroups(saved.years[0], params, 1)
    assert found["country"]["groups"]["scotland"] == {"label": "Scotland", "reported": False}
    assert found["other_system"]["groups"]["other_system"] == {
        "label": "Listed by DfT as Other",
        "reported": False,
    }
    assert found["country"]["groups"]["england"]["reported"] is True


@pytest.mark.parametrize(
    ("collisions", "ksi", "shown"),
    [([40, 41], [10, 11], True), ([39, 41], [10, 11], False), ([40, 41], [10, 9], False)],
)
def test_a_group_is_large_enough_at_the_minimum(
    collisions: list[int], ksi: list[int], *, shown: bool
) -> None:
    assert measure._large(collisions, ksi, QUICK) is shown


def test_a_calibration_curve_with_a_small_bin_is_left_out(saved: measure.Saved) -> None:
    year = saved.years[0]
    risk = year.risk(FIRST)
    full = measure.curves(year.y, risk, QUICK)["calibration_curve"]
    assert full is not None
    assert sum(full["count"]) == year.y.size
    # The lowest risk in ten of 171 collisions would have 17 of them.
    few = measure.curves(year.y[:171], risk[:171], QUICK)
    assert few["calibration_curve"] is None
    assert len(few["net_benefit"]) == 46


def test_the_key_secondary_analysis_has_its_own_budget(
    saved: measure.Saved, payload: dict[str, Any]
) -> None:
    for year in saved.years:
        among = key_secondary.injury_based(year.features)
        shown = payload["years"][str(year.number)]["key_secondary"]
        assert (shown["collisions"], shown["ksi"]) == (among.sum(), year.y[among].sum())
        own = metrics.matched_budget(year.y[among], year.risk(FIRST)[among], 0.2).recall
        assert shown["lightgbm"]["estimate"] == own


# --- S4b ---------------------------------------------------------------------------------------


def test_s4b_is_shown_for_the_year_and_for_the_switchers_alone(
    scored: World, saved: measure.Saved, payload: dict[str, Any]
) -> None:
    year, shown = saved.years[0], payload["years"][str(TEST_YEAR)]["shifted_dates"]
    offsets = [str(offset) for offset in shifts.offsets(QUICK)]
    assert shown["forces"] == sorted(FORCES[code] for code in SWITCHERS)
    assert list(shown["collisions_changed"]) == offsets
    rows = population(scored.rows, TEST_YEAR).values()
    among = np.array([int(row["police_force"]) in SWITCHERS for row in rows])
    # A month earlier changes the one month before each date.
    before = {code: int(DATES[code][1][-2:]) - 1 for code in SWITCHERS}
    months = [before.get(int(row["police_force"])) == int(row["date"][3:5]) for row in rows]
    assert shown["collisions_changed"]["-1"] == sum(months)
    assert list(shown["groups"]) == ["whole_year", "switchers"]
    for name, mask in (("whole_year", np.ones(among.size, dtype=bool)), ("switchers", among)):
        group = shown["groups"][name]
        y, risk = year.y[mask], year.risk(FIRST)[mask]
        assert group["reported"] is True
        assert (group["collisions"], group["ksi"]) == (mask.sum(), y.sum())
        assert list(group["offsets"]) == offsets
        assert year.shifted is not None
        changed = year.shifted.loc[mask, "dates_plus_3_calibrated"].to_numpy()
        found = group["offsets"]["3"]
        # The budget is a share of these collisions alone (the owner, 2026-12-25).
        budget = metrics.matched_budget(y, changed, 0.2).recall
        assert found["metrics"]["recall_at_20"]["estimate"] == budget
        assert found["estimates"]["recall_at_20"] == budget
        own = metrics.matched_budget(y, risk, 0.2).recall
        assert group["dft_dates"]["estimates"]["recall_at_20"] == own
        assert group["dft_dates"]["metrics"]["recall_at_20"]["estimate"] == own
        before, after = group["dft_dates"]["estimates"], found["estimates"]
        assert found["change"] == {metric: after[metric] - before[metric] for metric in before}
        assert any(found["change"].values())
        assert found["minus_primary"]["recall_at_20"]["estimate"] == budget - own
        # The fixed threshold is the validation year's, so it shows the national number of alerts.
        cut = saved.thresholds[FIRST]["20"]
        rate = metrics.alerts(y, metrics.alert_weights(changed, cut)).alert_rate
        assert found["estimates"]["alert_rate_at_fixed_20"] == rate


def test_dft_s_own_dates_give_the_primary_model_again(payload: dict[str, Any]) -> None:
    year = payload["years"][str(TEST_YEAR)]
    primary = year["models"]["lightgbm"]["metrics"]
    dft = year["shifted_dates"]["groups"]["whole_year"]["dft_dates"]
    assert dft["metrics"] == {name: primary[name] for name in FIVE}
    assert dft["estimates"] == {name: value["estimate"] for name, value in primary.items()}


def test_too_few_switchers_are_not_shown(saved: measure.Saved) -> None:
    evaluation = QUICK.evaluation.model_copy(update={"subgroup_min_collisions": 200})
    params = QUICK.model_copy(update={"evaluation": evaluation})
    year = saved.years[0]
    assert year.shifted is not None
    few = year.shifted.iloc[:, :6]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(shifts, "offsets", lambda params: (-1,))
        found = measure._shifted_dates(replace(year, shifted=few), saved.thresholds, params, 1)
    assert found["groups"]["switchers"] == {"reported": False}
    assert found["groups"]["whole_year"]["reported"] is True


# --- as it is written --------------------------------------------------------------------------


def test_an_undefined_metric_is_null_and_not_a_number(saved: measure.Saved) -> None:
    """No collision reaches the threshold, so there is no precision."""
    year = saved.years[0]
    risk = year.risk(FIRST)
    cutoffs = {"10": metrics.Cutoff(score=2.0, tied_fraction=1.0)}
    found = measure.estimates(year.y, risk, cutoffs, SETTINGS)
    assert found["precision_at_fixed_10"] is None
    assert (found["alert_rate_at_fixed_10"], found["recall_at_fixed_10"]) == (0.0, 0.0)
    measure.as_bytes(found)
    with pytest.raises(ValueError, match="JSON"):
        measure.as_bytes({"value": math.nan})


def test_the_run_and_its_settings_are_in_the_file(
    scored: World, saved: measure.Saved, payload: dict[str, Any]
) -> None:
    """Protocol §10: the commit, the model's and the data's hashes, and the date."""
    run = payload["run"]
    assert run["id"] == "synthetic-run-1"
    assert run["commit"] == run["measured_at"] == scored.repo.head()
    assert run["approved_files"] == dict(saved.approval.files)
    steps = {step["event"]: step for step in run["steps"]}
    assert list(steps) == ["started", "fetched", "scoring", "predicted", "scored"]
    for name, digest in (
        (f"{TEST_YEAR}.parquet", steps["predicted"]["details"]["test_predictions"]),
        (f"{score.SHIFTED}.parquet", steps["scored"]["details"]["shifted_predictions"]),
    ):
        store.read(scored.path / score.PREDICTIONS / name, digest)
    assert steps["scored"]["at"].endswith("Z")
    assert payload["bootstrap"]["resamples"] == QUICK.evaluation.bootstrap_resamples
    assert payload["minimum"] == {"collisions": 40, "ksi": 10}


def test_the_commit_that_measured_is_shown_beside_the_run_s(
    saved: measure.Saved, monkeypatch: pytest.MonkeyPatch
) -> None:
    """They differ once a metric is corrected."""
    monkeypatch.setattr(measure, "_year", lambda *a: {})
    run = measure.compute(saved, QUICK, commit="c" * 40, workers=1)["run"]
    assert (run["measured_at"], run["commit"]) == ("c" * 40, saved.steps[-1].commit)


@pytest.mark.parametrize("workers", [1, 2])
def test_the_processes_do_not_change_a_result(saved: measure.Saved, workers: int) -> None:
    year = saved.years[1]
    risk = year.risk(FIRST)
    assert measure._five(year.y, risk, SETTINGS, workers) == measure._five(
        year.y, risk, SETTINGS, 1
    )
