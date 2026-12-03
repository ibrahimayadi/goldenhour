from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from goldenhour.params import MAIN_SPLITS, Params, Splits, load_params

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
}
VALID_BASELINES: dict[str, Any] = {"heuristic_min_speed_limit_mph": 60}


def _splits(**overrides: list[int]) -> dict[str, list[int]]:
    return {**VALID_SPLITS, **overrides}


def test_repository_params_file_is_valid() -> None:
    params = load_params()
    assert params.splits.test_years == (2024,)
    assert len(params.seeds) == 5


def test_load_params_from_custom_path(tmp_path: Path) -> None:
    content = {
        "seeds": [1],
        "splits": VALID_SPLITS,
        "evaluation": VALID_EVALUATION,
        "baselines": VALID_BASELINES,
    }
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
    evaluation = {**VALID_EVALUATION, "alert_budgets": [budget]}
    with pytest.raises(ValidationError, match="alert budgets"):
        Params.model_validate(
            {
                "seeds": [0],
                "splits": VALID_SPLITS,
                "evaluation": evaluation,
                "baselines": VALID_BASELINES,
            }
        )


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


def test_primary_budget_must_be_a_listed_budget() -> None:
    evaluation = {**VALID_EVALUATION, "primary_alert_budget": 0.2}
    with pytest.raises(ValidationError, match="primary alert budget"):
        Params.model_validate(
            {
                "seeds": [0],
                "splits": VALID_SPLITS,
                "evaluation": evaluation,
                "baselines": VALID_BASELINES,
            }
        )


def test_decision_curve_range_must_be_ordered() -> None:
    curve = {"min_threshold": 0.5, "max_threshold": 0.05, "step": 0.01}
    evaluation = {**VALID_EVALUATION, "decision_curve": curve}
    with pytest.raises(ValidationError, match="below max_threshold"):
        Params.model_validate(
            {
                "seeds": [0],
                "splits": VALID_SPLITS,
                "evaluation": evaluation,
                "baselines": VALID_BASELINES,
            }
        )


def test_repository_protocol_values() -> None:
    """The protocol document quotes these values; changing them is a protocol deviation."""
    params = load_params()
    assert params.evaluation.alert_budgets == (0.10, 0.20, 0.30)
    assert params.evaluation.primary_alert_budget == 0.20
    assert params.evaluation.bootstrap_resamples == 2000
    assert params.evaluation.calibration_bins == 10
    assert params.evaluation.confidence_level == 0.95
    curve = params.evaluation.decision_curve
    assert (curve.min_threshold, curve.max_threshold, curve.step) == (0.05, 0.50, 0.01)
    assert (params.evaluation.subgroup_min_collisions, params.evaluation.subgroup_min_ksi) == (
        500,
        50,
    )
    assert params.baselines.heuristic_min_speed_limit_mph == 60
    assert params.seeds == (0, 1, 2, 3, 4)
