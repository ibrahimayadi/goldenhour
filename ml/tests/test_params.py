from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from goldenhour.params import DEFAULT_PARAMS_PATH, MAIN_SPLITS, Params, Splits, load_params

VALID_SPLITS: dict[str, list[int]] = {
    "train_years": [2019, 2020, 2021, 2022],
    "validation_years": [2023],
    "test_years": [2024],
    "drift_years": [2025],
    "inner_train_years": [2019, 2020, 2021],
    "inner_validation_years": [2022],
}

VALID_EVALUATION: dict[str, Any] = {
    "bootstrap_resamples": 10,
    "confidence_level": 0.9,
    "alert_budgets": [0.5],
    "primary_alert_budget": 0.5,
    "calibration_bins": 10,
    "decision_curve": {"min_threshold": 0.05, "max_threshold": 0.5, "step": 0.01},
    "subgroup_min_collisions": 500,
    "subgroup_min_ksi": 50,
    "calibration": {"cv_folds": 5, "probability_epsilon": 1e-6},
}
VALID_PARAMS: dict[str, Any] = {
    "seeds": [0],
    "splits": VALID_SPLITS,
    "tuning": {"optuna_trials": 50, "early_stopping_rounds": 10},
    "evaluation": VALID_EVALUATION,
    "baselines": {
        "heuristic_min_speed_limit_mph": 60,
        "logistic_regression_c": 1.0,
        "logistic_regression_max_iter": 1000,
    },
    "sensitivity": {
        "adoption_dates": {
            "evidence_switch_months": {"Force A": "2020-03"},
            "min_shift_months": -1,
            "max_shift_months": 2,
        }
    },
    "data": {"adjusted_total_tolerance": 0.01},
}


def _splits(**overrides: list[int]) -> dict[str, list[int]]:
    return {**VALID_SPLITS, **overrides}


def _params(section: str, **overrides: Any) -> dict[str, Any]:
    """Valid parameters with some fields of one section replaced."""
    return {**VALID_PARAMS, section: {**VALID_PARAMS[section], **overrides}}


def test_repository_params_file_is_valid() -> None:
    params = load_params()
    assert params.splits.test_years == (2024,)
    assert len(params.seeds) == 5


def test_load_params_from_custom_path(tmp_path: Path) -> None:
    content = {**VALID_PARAMS, "seeds": [1]}
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    assert load_params(path).evaluation.bootstrap_resamples == 10


def test_load_params_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_params(tmp_path / "missing.yaml")


def test_drift_years_are_optional() -> None:
    splits = Splits.model_validate({k: v for k, v in VALID_SPLITS.items() if k != "drift_years"})
    assert splits.drift_years == ()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"test_years": [2022]}, "share years"),
        ({"validation_years": [2024]}, "share years"),
        ({"drift_years": [2024]}, "share years"),
        ({"validation_years": [2018]}, "validation_years must come strictly after train_years"),
        (
            {"test_years": [2023], "validation_years": [2025], "drift_years": [2026]},
            "test_years must come strictly after validation_years",
        ),
        ({"drift_years": [2018]}, "drift_years must come strictly after test_years"),
        ({"test_years": [2024, 2024]}, "duplicate years"),
        ({"inner_validation_years": [2023]}, "training years only"),
        ({"inner_train_years": [2021, 2022]}, "overlap"),
        ({"inner_train_years": [2022], "inner_validation_years": [2021]}, "after inner"),
    ],
)
def test_invalid_splits_are_rejected(overrides: dict[str, list[int]], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Splits.model_validate(_splits(**overrides))


def test_unknown_keys_are_rejected() -> None:
    with pytest.raises(ValidationError):
        Splits.model_validate({**VALID_SPLITS, "extra_years": [2030]})


def test_years_given_as_strings_are_rejected() -> None:
    with pytest.raises(ValidationError):
        Splits.model_validate(_splits(test_years=["2024"]))  # type: ignore[list-item]


def test_validated_splits_cannot_be_mutated() -> None:
    splits = Splits.model_validate(VALID_SPLITS)
    with pytest.raises(ValidationError):
        splits.test_years = (2022,)  # type: ignore[misc]
    assert not hasattr(splits.test_years, "append")


@pytest.mark.parametrize("budget", [0.0, 1.0, -0.1, 1.5])
def test_invalid_alert_budgets_are_rejected(budget: float) -> None:
    with pytest.raises(ValidationError, match="alert budgets"):
        Params.model_validate(_params("evaluation", alert_budgets=[budget]))


SPLIT_PAIRS = [(a, b) for i, a in enumerate(MAIN_SPLITS) for b in MAIN_SPLITS[i + 1 :]]


@given(pair=st.sampled_from(SPLIT_PAIRS), data=st.data())
def test_any_shared_year_between_main_splits_is_rejected(
    pair: tuple[str, str], data: st.DataObject
) -> None:
    """Copying any year of one main split into any other must fail the overlap check.

    Only the overlap rule is violated by construction (the base configuration is valid), and
    the overlap check's message is asserted, so the test fails if that check is removed.
    """
    source, target = pair
    year = data.draw(st.sampled_from(VALID_SPLITS[source]))
    corrupted = _splits(**{target: [*VALID_SPLITS[target], year]})
    with pytest.raises(ValidationError, match="share years"):
        Splits.model_validate(corrupted)


def test_valid_params_pass() -> None:
    assert Params.model_validate(VALID_PARAMS).tuning.optuna_trials == 50


def test_primary_budget_must_be_a_listed_budget() -> None:
    with pytest.raises(ValidationError, match="primary alert budget"):
        Params.model_validate(_params("evaluation", primary_alert_budget=0.2))


@pytest.mark.parametrize(
    ("curve", "message"),
    [
        ({"min_threshold": 0.5, "max_threshold": 0.05, "step": 0.01}, "below max_threshold"),
        ({"min_threshold": 0.05, "max_threshold": 0.5, "step": 0.04}, "divide the threshold range"),
    ],
)
def test_decision_curve_must_be_an_exact_ordered_grid(
    curve: dict[str, float], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        Params.model_validate(_params("evaluation", decision_curve=curve))


def test_decision_curve_includes_both_ends() -> None:
    thresholds = load_params().evaluation.decision_curve.thresholds()
    assert (thresholds[0], thresholds[-1], len(thresholds)) == (0.05, 0.5, 46)


@pytest.mark.parametrize(
    ("section", "overrides"),
    [
        ("evaluation", {"calibration_bins": 1}),
        ("evaluation", {"subgroup_min_collisions": 0}),
        ("evaluation", {"subgroup_min_ksi": 0}),
        ("evaluation", {"calibration": {"cv_folds": 1, "probability_epsilon": 1e-6}}),
        ("evaluation", {"calibration": {"cv_folds": 5, "probability_epsilon": 0.0}}),
        ("evaluation", {"calibration": {"cv_folds": 5, "probability_epsilon": 0.1}}),
        ("tuning", {"optuna_trials": 49}),
        ("tuning", {"early_stopping_rounds": 0}),
        ("baselines", {"heuristic_min_speed_limit_mph": 0}),
        ("baselines", {"logistic_regression_c": 0.0}),
        ("baselines", {"logistic_regression_max_iter": 0}),
        ("baselines", {"extra": 1}),
        ("tuning", {"extra": 1}),
    ],
)
def test_protocol_constraints_are_enforced(section: str, overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Params.model_validate(_params(section, **overrides))


@pytest.mark.parametrize("tolerance", [-0.1, 1.0, 2.5])
def test_adjusted_total_tolerance_is_below_one_collision(tolerance: float) -> None:
    with pytest.raises(ValidationError):
        Params.model_validate(_params("data", adjusted_total_tolerance=tolerance))


def test_repository_protocol_values() -> None:
    """docs/EVALUATION_PROTOCOL.md quotes every one of these, except the logistic regression's
    iteration limit, which ADR-0012 sets; changing one is a deviation."""
    params = load_params()
    splits = params.splits
    assert (splits.train_years, splits.validation_years) == ((2019, 2020, 2021, 2022), (2023,))
    assert (splits.test_years, splits.drift_years) == ((2024,), (2025,))
    assert (splits.inner_train_years, splits.inner_validation_years) == (
        (2019, 2020, 2021),
        (2022,),
    )
    assert params.seeds == (0, 1, 2, 3, 4)
    assert (params.tuning.optuna_trials, params.tuning.early_stopping_rounds) == (100, 100)
    evaluation = params.evaluation
    assert evaluation.alert_budgets == (0.10, 0.20, 0.30)
    assert evaluation.primary_alert_budget == 0.20
    assert evaluation.bootstrap_resamples == 2000
    assert evaluation.confidence_level == 0.95
    assert evaluation.calibration_bins == 10
    curve = evaluation.decision_curve
    assert (curve.min_threshold, curve.max_threshold, curve.step) == (0.05, 0.50, 0.01)
    assert (evaluation.subgroup_min_collisions, evaluation.subgroup_min_ksi) == (500, 50)
    assert (evaluation.calibration.cv_folds, evaluation.calibration.probability_epsilon) == (
        5,
        1e-6,
    )
    assert params.baselines.heuristic_min_speed_limit_mph == 60
    assert params.baselines.logistic_regression_c == 1.0
    assert params.baselines.logistic_regression_max_iter == 1000
    dates = params.sensitivity.adoption_dates
    assert dates.evidence_months() == {
        "Sussex": "2019-06",
        "Police Scotland": "2019-07",
        "Nottinghamshire": "2022-01",
        "Dyfed-Powys": "2023-05",
    }
    assert (dates.min_shift_months, dates.max_shift_months) == (-1, 11)


# --- S4, the uncertain adoption dates (protocol section 3, version 1.2) --------------------------


def _adoption_dates(**overrides: Any) -> dict[str, Any]:
    dates = {**VALID_PARAMS["sensitivity"]["adoption_dates"], **overrides}
    return {**VALID_PARAMS, "sensitivity": {"adoption_dates": dates}}


def test_s4b_shifts_skip_dfts_own_date() -> None:
    dates = Params.model_validate(VALID_PARAMS).sensitivity.adoption_dates
    assert dates.shifts() == (-1, 1, 2)
    assert load_params().sensitivity.adoption_dates.shifts() == (-1, *range(1, 12))


@pytest.mark.parametrize(
    "overrides",
    [
        {"min_shift_months": 1},
        {"max_shift_months": -1},
        {"min_shift_months": 0, "max_shift_months": 0},
        {"evidence_switch_months": {}},
        {"evidence_switch_months": {"Force A": "2020-13"}},
        {"evidence_switch_months": {"Force A": "2020-3"}},
        {"evidence_switch_months": {"": "2020-03"}},
        {"evidence_switch_months": [{"force": "A", "month": "2020-03"}] * 2},
        {"evidence_switch_months": {"Force A": "2024-03"}},  # the sealed test year
        {"evidence_switch_months": {"Force A": "2025-03"}},  # the drift year
        {"evidence_switch_months": {"Force A": "2018-12"}},  # before the data
        {"extra": 1},
    ],
)
def test_s4_parameters_are_validated(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Params.model_validate(_adoption_dates(**overrides))


def test_s4_parameters_cannot_be_changed_after_loading() -> None:
    params = load_params()
    months = params.sensitivity.adoption_dates.evidence_months()
    months["Sussex"] = "2030-01"
    assert params.sensitivity.adoption_dates.evidence_months()["Sussex"] == "2019-06"
    switch = params.sensitivity.adoption_dates.evidence_switch_months[0]
    with pytest.raises(ValidationError):
        switch.month = "2030-01"  # type: ignore[misc]
    hash(params)


def _month(month: str, offset: int) -> str:
    year, number = divmod(int(month[:4]) * 12 + int(month[5:]) - 1 + offset, 12)
    return f"{year:04d}-{number + 1:02d}"


def test_s4_parameters_follow_the_eda_evidence() -> None:
    """S4's values come from 2019-2023 evidence only: the EDA's month-by-month check.

    For each switcher whose DfT date disagrees with the record flag, the evidence month is where
    the flag switches; the flag must show one clean switch there within the EDA's window, with
    both sides of it observed. The S4b range is the range of those months' offsets from DfT's
    dates.
    """
    eda = json.loads(
        (DEFAULT_PARAMS_PATH.parent / "reports" / "metrics" / "eda.json").read_text(
            encoding="utf-8"
        )
    )
    rows_by_force: dict[str, list[dict[str, Any]]] = {}
    for row in eda["switch_months"]:
        rows_by_force.setdefault(row["force"], []).append(row)
    evidence: dict[str, str] = {}
    offsets = []
    for force, rows in rows_by_force.items():
        wrong = [r["months_from_adoption"] for r in rows if r["regime"] != r["flag_regime"]]
        if not wrong:
            continue
        assert all(o >= 0 for o in wrong) or all(o < 0 for o in wrong), force
        offset = max(wrong) + 1 if min(wrong) >= 0 else min(wrong)
        flag_at = {r["months_from_adoption"]: r["flag_regime"] for r in rows}
        # The switch itself was observed: severity-based the month before, injury-based at it.
        assert flag_at.get(offset - 1) == "severity-based", force
        assert flag_at.get(offset) == "injury-based", force
        for row in rows:  # one clean switch of the flag, at the evidence month
            expected = "injury-based" if row["months_from_adoption"] >= offset else "severity-based"
            assert row["flag_regime"] == expected, (force, row["month"])
            assert int(row["month"][:4]) in eda["development_years"], (force, row["month"])
        dft_month = _month(rows[0]["month"], -rows[0]["months_from_adoption"])
        evidence[force] = _month(dft_month, offset)
        offsets.append(offset)
    dates = load_params().sensitivity.adoption_dates
    assert dates.evidence_months() == evidence
    assert (dates.min_shift_months, dates.max_shift_months) == (min(offsets), max(offsets))
