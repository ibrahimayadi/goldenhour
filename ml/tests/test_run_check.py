"""The second opinion on the run's numbers finds any that is wrong (issue #21).

On an invented run (``run_world``). The functions are also tried on cases worked out by hand.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from goldenhour.evaluation import metrics, suite
from goldenhour.test_run import check, measure
from run_repo import refuse_network
from run_world import DRIFT_YEAR, QUICK, TEST_YEAR, World

EPSILON = QUICK.evaluation.calibration.probability_epsilon
SOURCE = Path(check.__file__).read_text(encoding="utf-8")

Path_ = tuple[str | int, ...]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    refuse_network(monkeypatch)


@pytest.fixture(scope="module")
def payload(metrics_file: bytes) -> dict[str, Any]:
    found: dict[str, Any] = json.loads(metrics_file)
    return found


@pytest.fixture(scope="module")
def saved(scored: World, tmp_path_factory: pytest.TempPathFactory) -> measure.Saved:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(measure, "load_params", lambda: QUICK)
        return measure.load(scored.own(tmp_path_factory.mktemp("saved"), patch).path)


def leaves(value: Any, path: Path_ = ()) -> Iterator[tuple[Path_, Any]]:
    """Every value of a JSON document, with where it is."""
    if isinstance(value, dict | list):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, child in items:
            yield from leaves(child, (*path, key))
    else:
        yield path, value


def is_checked(path: Path_) -> bool:
    """Whether the second computation covers a value: every one but the other intervals' ends."""
    if path[0] != "years" or path[-1] in {"role", "label", "reported", "seed", "metric"}:
        return False
    if path[-1] in {"lower", "upper"}:
        return path[2] == "primary_comparison"
    return "forces" not in path


def test_it_agrees_with_the_first_computation(
    payload: dict[str, Any], saved: measure.Saved
) -> None:
    compared = check.check(payload, saved, epsilon=EPSILON)
    assert compared > 3000


def test_it_shares_no_metric_with_the_first_computation() -> None:
    """The project's functions for metrics, bins, budgets and resamples are not imported."""
    imported = [line for line in SOURCE.splitlines() if line.startswith(("import", "from"))]
    own = [line for line in imported if "goldenhour" in line]
    assert own == [
        "from goldenhour.models.baselines import DECISION_RULE_MIN_SCORE",
        "from goldenhour.test_run.measure import (",
        "from goldenhour.test_run.score import SWITCHER",
        "from goldenhour.test_run.shifts import column",
    ]
    names = SOURCE.split("from goldenhour.test_run.measure import (")[1].split(")")[0]
    assert {name.strip() for name in names.split(",") if name.strip()} == {
        "HEURISTIC",
        "PRIMARY",
        "SWITCHERS",
        "TEST",
        "WHOLE_YEAR",
        "Cutoffs",
        "Saved",
        "Year",
    }


def changed(payload: dict[str, Any], path: Path_, value: object) -> dict[str, Any]:
    """The payload with one value replaced."""
    other = copy.deepcopy(payload)
    at: Any = other
    for key in path[:-1]:
        at = at[key]
    at[path[-1]] = value
    return other


def kinds(payload: dict[str, Any]) -> list[Path_]:
    """One place for each kind of value that is checked: another one at random in each kind."""
    generator = np.random.default_rng(0)
    groups: dict[Path_, list[Path_]] = {}
    for path, value in leaves(payload):
        if is_checked(path) and value is not None:
            # Offsets, seeds, groups and positions in a list are the same kind.
            kind = (path[2], *(key for key in path[3:] if not str(key).lstrip("-").isdigit()))
            groups.setdefault(kind, []).append(path)
    return [found[generator.integers(len(found))] for found in groups.values()]


def test_it_finds_every_kind_of_wrong_number(payload: dict[str, Any], saved: measure.Saved) -> None:
    """All at once: each planted mistake must be named, so none is hidden by another."""
    places = kinds(payload)
    assert len(places) > 200
    assert {path[2] for path in places} == {
        "collisions",
        "ksi",
        "ksi_rate",
        "models",
        "by_seed",
        "variants",
        "subgroups",
        "key_secondary",
        "shifted_dates",
        "primary_comparison",
        "comparisons",
        "across_seeds",
        "rules",
    }
    other = copy.deepcopy(payload)
    for path in places:
        at: Any = other
        for key in path[:-1]:
            at = at[key]
        if isinstance(at[path[-1]], bool):
            continue  # The conclusion is tried on its own.
        # Ten times the tolerance that ADR-0028 gives.
        at[path[-1]] += 2 if isinstance(at[path[-1]], int) else 1e-5
    with pytest.raises(check.CheckError) as raised:
        check.check(other, saved, epsilon=EPSILON)
    planted = sum(not isinstance(value_at(payload, path), bool) for path in places)
    # Each published value is compared once, with a value that is computed without the file. So
    # one that is missed cannot be made up for by another that shows twice.
    assert int(str(raised.value).split(" of ", 1)[0]) == planted


def value_at(payload: Any, path: Path_) -> object:
    for key in path:
        payload = payload[key]
    return payload


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("models", "lightgbm", "metrics", "pr_auc"), None, "lightgbm, pr_auc: published None"),
        (("models", "prior_rate", "metrics", "ece"), {"estimate": 0.1}, "prior_rate, ece"),
        (("primary_comparison", "difference", "estimate"), -1.0, "primary comparison, estimate"),
        (("primary_comparison", "difference", "lower"), -1.0, "primary comparison, lower"),
        (("primary_comparison", "difference", "upper"), -1.0, "primary comparison, upper"),
        (("primary_comparison", "model_beats_heuristic"), None, "does not follow"),
        (("variants", "without_regime"), None, None),
    ],
)
def test_a_result_that_is_missing_or_does_not_follow_is_found(
    payload: dict[str, Any], saved: measure.Saved, path: Path_, value: object, match: str | None
) -> None:
    where = ("years", str(TEST_YEAR), *path)
    if path[-1] == "model_beats_heuristic":
        value = not value_at(payload, where)
    other = changed(payload, where, value)
    if match is None:
        del other["years"][str(TEST_YEAR)]["variants"]["without_regime"]
        match = "without_regime|published models"
        drift = other["years"][str(DRIFT_YEAR)]["variants"]
        drift["another"] = drift.pop("without_regime")
        with pytest.raises((check.CheckError, KeyError), match=r"published models|another"):
            check.check(other, saved, epsilon=EPSILON)
        return
    with pytest.raises(check.CheckError, match=match):
        check.check(other, saved, epsilon=EPSILON)


def test_a_metric_left_out_or_added_is_found(payload: dict[str, Any], saved: measure.Saved) -> None:
    other = copy.deepcopy(payload)
    del other["years"][str(TEST_YEAR)]["models"]["lightgbm"]["metrics"]["brier"]
    with pytest.raises(check.CheckError, match="the published metrics are"):
        check.check(other, saved, epsilon=EPSILON)


def two_bins_swapped(year: dict[str, Any]) -> None:
    curve = year["models"]["lightgbm"]["calibration_curve"]
    for name in ("count", "predicted", "observed"):
        curve[name][0], curve[name][1] = curve[name][1], curve[name][0]


def a_bin_left_out(year: dict[str, Any]) -> None:
    for values in year["models"]["lightgbm"]["calibration_curve"].values():
        del values[-1]


def a_curve_withheld(year: dict[str, Any]) -> None:
    year["models"]["lightgbm"]["calibration_curve"] = None


def a_group_withheld(year: dict[str, Any]) -> None:
    year["subgroups"]["country"]["groups"]["wales"] = {"label": "Wales", "reported": False}


def switchers_withheld(year: dict[str, Any]) -> None:
    year["shifted_dates"]["groups"]["switchers"] = {"reported": False}


def a_group_forgotten(year: dict[str, Any]) -> None:
    del year["subgroups"]["country"]["groups"]["wales"]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (two_bins_swapped, "predicted in calibration bin 1"),
        (a_bin_left_out, "the calibration curve has 9 bins"),
        (a_curve_withheld, "the calibration curve must be shown"),
        (a_group_withheld, "country, wales: with its size, 'reported' must be True"),
        (switchers_withheld, "S4b, switchers: with its size, 'reported' must be True"),
        (a_group_forgotten, "no line for the groups"),
    ],
)
def test_what_is_shown_must_be_what_the_sizes_ask_for(
    payload: dict[str, Any],
    saved: measure.Saved,
    change: Callable[[dict[str, Any]], None],
    match: str,
) -> None:
    other = copy.deepcopy(payload)
    change(other["years"][str(TEST_YEAR)])
    with pytest.raises(check.CheckError, match=match):
        check.check(other, saved, epsilon=EPSILON)


def test_a_group_below_the_minimum_must_have_no_number(payload: dict[str, Any]) -> None:
    """Protocol §8's minimum, which the file gives: 40 collisions and 10 KSI here."""
    settings = check._Settings(payload, EPSILON)
    few, enough = np.r_[np.ones(9), np.zeros(91)], np.r_[np.ones(10), np.zeros(30)]
    withheld = {"label": "A group", "reported": False}
    assert check._shown("a group", withheld, few, settings) is False
    assert check._shown("a group", {**withheld, "reported": True}, enough, settings) is True
    with pytest.raises(check.CheckError, match="has numbers"):
        check._shown("a group", {**withheld, "collisions": 100}, few, settings)
    with pytest.raises(check.CheckError, match="must be False"):
        check._shown("a group", {**withheld, "reported": True}, few, settings)
    settings.grid = []
    curve = {"net_benefit": [], "calibration_curve": {}}
    compared = check._curves("a curve", curve, enough, np.linspace(0.1, 0.9, 40), settings)
    with pytest.raises(check.CheckError, match="must be withheld"):
        next(compared)


@pytest.mark.parametrize("size", [5001, 5003, 5006, 5010])
def test_no_size_makes_the_two_computations_differ(payload: dict[str, Any], size: int) -> None:
    """A quantile can fall on a collision, if one more than a multiple of 5 are there. The bins of
    the two computations must then be cut at the same digits."""
    settings, generator = check._Settings(payload, EPSILON), np.random.default_rng(size)
    everyone = np.ones(size, dtype=np.bool_)
    cutoffs = {"20": metrics.Cutoff(score=0.35, tied_fraction=1.0)}
    for draw in range(25):
        odds = generator.normal(-1.2, 0.8, size)
        risk = 1 / (1 + np.exp(-odds))
        y = (generator.random(size) < 1 / (1 + np.exp(-0.9 * odds))).astype(np.float64)
        ece = metrics.ece(y, risk, settings.bins)
        assert check.calibration_gap(y, risk, settings.bins, everyone) == pytest.approx(
            ece, abs=1e-12
        )
        if draw == 0:
            first = measure.estimates(y, risk, cutoffs, suite.Settings.from_params(QUICK))
            again = check._values(y, risk, cutoffs, settings, probability=True)
            assert again == pytest.approx(first, abs=check.TOLERANCE)


# --- the functions, on cases worked out by hand -----------------------------------------------


def test_average_precision_by_hand() -> None:
    y = np.array([1.0, 0.0, 1.0, 0.0])
    # KSI at places 1 and 3: precisions 1 and 2/3.
    assert check.average_precision(y, np.array([4.0, 3.0, 2.0, 1.0])) == pytest.approx(5 / 6)
    # All tied: the mean over the six orders of two KSI among four.
    orders = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
    expected = np.mean([(1 / a + 2 / b) / 2 for a, b in orders])
    assert check.average_precision(y, np.zeros(4)) == pytest.approx(expected)


def test_the_other_functions_by_hand() -> None:
    y = np.array([1.0, 0.0, 1.0, 0.0, 0.0])
    score = np.array([0.9, 0.8, 0.5, 0.5, 0.1])
    assert check.area_under_roc(y, score) == pytest.approx((3 + 1.5) / 6)
    # Three of five are flagged: the two highest, and half of the two that are tied.
    assert check.flagged(y, score, 0.6) == (pytest.approx(0.75), pytest.approx(0.5))
    assert check.at_threshold(y, score, 0.5, 0.5) == {
        "recall": pytest.approx(0.75),
        "precision": pytest.approx(0.5),
        "alert_rate": pytest.approx(0.6),
    }
    assert check.at_threshold(y, score, 0.95, 1.0)["precision"] is None
    # Two true alerts and two false ones at odds of 1 to 1.
    assert check.benefit(y, score >= 0.5, 0.5) == pytest.approx(0.0)
    assert check.benefit(y, score >= 0.5, 0.2) == pytest.approx((2 - 2 * 0.25) / 5)
    everyone = np.ones(5, dtype=np.bool_)
    gap = check.calibration_gap(y, score, 1, everyone)
    assert gap == pytest.approx(abs(score.sum() - y.sum()) / 5)


@settings(deadline=None, max_examples=60)
@given(
    st.lists(st.tuples(st.booleans(), st.integers(1, 9)), min_size=12, max_size=60),
    st.sampled_from([0.1, 0.2, 0.3]),
)
def test_both_ways_of_ranking_agree_on_any_ties(
    rows: list[tuple[bool, int]], budget: float
) -> None:
    y = np.array([float(ksi) for ksi, _ in [(True, 0), (False, 0), *rows]])
    score = np.array([place / 10 for _, place in [(True, 5), (False, 5), *rows]])
    assert check.average_precision(y, score) == pytest.approx(metrics.pr_auc(y, score))
    assert check.area_under_roc(y, score) == pytest.approx(metrics.roc_auc(y, score))
    found = metrics.matched_budget(y, score, budget)
    assert check.flagged(y, score, budget) == pytest.approx((found.recall, found.precision))
