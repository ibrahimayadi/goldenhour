"""Typed loading and validation of ``params.yaml``.

The split checks here are a first line of leakage defence: they make it impossible to
run the pipeline with a configuration in which the sealed test year overlaps the years
used for training, tuning, calibration or threshold selection.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

logger = logging.getLogger(__name__)

DEFAULT_PARAMS_PATH = Path(__file__).resolve().parents[3] / "params.yaml"


def _overlap(a: list[int], b: list[int]) -> set[int]:
    return set(a) & set(b)


class Splits(BaseModel):
    """Time-based split definition (calendar years of the collision date)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    train_years: list[int] = Field(min_length=1)
    validation_years: list[int] = Field(min_length=1)
    test_years: list[int] = Field(min_length=1)
    drift_years: list[int] = Field(default_factory=list)
    inner_train_years: list[int] = Field(min_length=1)
    inner_validation_years: list[int] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_disjoint_and_ordered(self) -> Self:
        main = {
            "train_years": self.train_years,
            "validation_years": self.validation_years,
            "test_years": self.test_years,
            "drift_years": self.drift_years,
        }
        names = list(main)
        for i, first in enumerate(names):
            for second in names[i + 1 :]:
                shared = _overlap(main[first], main[second])
                if shared:
                    msg = f"{first} and {second} share years {sorted(shared)}"
                    raise ValueError(msg)

        if max(self.train_years) >= min(self.validation_years):
            raise ValueError("validation years must come strictly after training years")
        if max(self.validation_years) >= min(self.test_years):
            raise ValueError("test years must come strictly after validation years")

        inner = set(self.inner_train_years) | set(self.inner_validation_years)
        if not inner <= set(self.train_years):
            raise ValueError("the inner tuning split must use training years only")
        if _overlap(self.inner_train_years, self.inner_validation_years):
            raise ValueError("inner_train_years and inner_validation_years overlap")
        if max(self.inner_train_years) >= min(self.inner_validation_years):
            raise ValueError("inner validation years must come after inner training years")
        return self


class Evaluation(BaseModel):
    """Evaluation settings from the evaluation protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bootstrap_resamples: int = Field(gt=0)
    confidence_level: float = Field(gt=0.0, lt=1.0)
    alert_budgets: list[float] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_budgets(self) -> Self:
        if any(not 0.0 < b < 1.0 for b in self.alert_budgets):
            raise ValueError("alert budgets must be fractions strictly between 0 and 1")
        return self


class Params(BaseModel):
    """Root of ``params.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seeds: list[int] = Field(min_length=1)
    splits: Splits
    evaluation: Evaluation


def load_params(path: Path = DEFAULT_PARAMS_PATH) -> Params:
    """Load and validate pipeline parameters.

    Args:
        path: Location of the YAML parameters file.

    Returns:
        The validated parameters.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        pydantic.ValidationError: If the file content is invalid.
    """
    logger.debug("Loading parameters from %s", path)
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return Params.model_validate(raw)
