from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from goldenhour.params import Params, Splits, load_params

VALID_SPLITS: dict[str, list[int]] = {
    "train_years": [2019, 2020, 2021, 2022],
    "validation_years": [2023],
    "test_years": [2024],
    "drift_years": [2025],
    "inner_train_years": [2019, 2020, 2021],
    "inner_validation_years": [2022],
}


def _splits(**overrides: list[int]) -> dict[str, list[int]]:
    return {**VALID_SPLITS, **overrides}


def test_repository_params_file_is_valid() -> None:
    params = load_params()
    assert params.splits.test_years == [2024]
    assert len(params.seeds) == 5


def test_load_params_from_custom_path(tmp_path: Path) -> None:
    content: dict[str, Any] = {
        "seeds": [1],
        "splits": VALID_SPLITS,
        "evaluation": {
            "bootstrap_resamples": 10,
            "confidence_level": 0.9,
            "alert_budgets": [0.5],
        },
    }
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    assert load_params(path).evaluation.bootstrap_resamples == 10


def test_load_params_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_params(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"test_years": [2022]}, "share years"),
        ({"validation_years": [2024]}, "share years"),
        ({"drift_years": [2024]}, "share years"),
        ({"validation_years": [2018]}, "strictly after training"),
        (
            {"test_years": [2023], "validation_years": [2025], "drift_years": [2026]},
            "strictly after validation",
        ),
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


@pytest.mark.parametrize("budget", [0.0, 1.0, -0.1, 1.5])
def test_invalid_alert_budgets_are_rejected(budget: float) -> None:
    with pytest.raises(ValidationError, match="alert budgets"):
        Params.model_validate(
            {
                "seeds": [0],
                "splits": VALID_SPLITS,
                "evaluation": {
                    "bootstrap_resamples": 1,
                    "confidence_level": 0.95,
                    "alert_budgets": [budget],
                },
            }
        )


@given(st.integers(min_value=2000, max_value=2100))
def test_test_year_inside_training_is_always_rejected(year: int) -> None:
    """Whatever year is chosen, a test year that is also a training year must fail."""
    with pytest.raises(ValidationError):
        Splits.model_validate(_splits(train_years=[year], test_years=[year]))
