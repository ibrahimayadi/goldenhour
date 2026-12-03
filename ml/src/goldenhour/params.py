"""Typed loading and validation of ``params.yaml``.

The split checks here are a first line of leakage defence: a configuration in which the
sealed test year overlaps the years used for training, tuning, calibration, threshold
selection or the drift check is rejected at load time. Year sets are immutable tuples on a
frozen model, so a validated configuration cannot be changed afterwards.
"""

from __future__ import annotations

import itertools
import logging
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, model_validator

logger = logging.getLogger(__name__)

DEFAULT_PARAMS_PATH = Path(__file__).resolve().parents[3] / "params.yaml"

Years = tuple[StrictInt, ...]

MAIN_SPLITS = ("train_years", "validation_years", "test_years", "drift_years")
"""Main splits, in chronological order. Each must come strictly after the previous one."""


class Splits(BaseModel):
    """Time-based split definition (calendar years of the collision date)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    train_years: Years = Field(min_length=1)
    validation_years: Years = Field(min_length=1)
    test_years: Years = Field(min_length=1)
    drift_years: Years = ()
    inner_train_years: Years = Field(min_length=1)
    inner_validation_years: Years = Field(min_length=1)

    @model_validator(mode="after")
    def _check_disjoint_and_ordered(self) -> Self:
        for name in (*MAIN_SPLITS, "inner_train_years", "inner_validation_years"):
            years: Years = getattr(self, name)
            if len(set(years)) != len(years):
                raise ValueError(f"{name} contains duplicate years")

        main = {name: set(getattr(self, name)) for name in MAIN_SPLITS}
        for i, first in enumerate(MAIN_SPLITS):
            for second in MAIN_SPLITS[i + 1 :]:
                shared = main[first] & main[second]
                if shared:
                    msg = f"{first} and {second} share years {sorted(shared)}"
                    raise ValueError(msg)

        present = [name for name in MAIN_SPLITS if main[name]]
        for earlier, later in itertools.pairwise(present):
            if max(main[earlier]) >= min(main[later]):
                raise ValueError(f"{later} must come strictly after {earlier}")

        inner_train = set(self.inner_train_years)
        inner_validation = set(self.inner_validation_years)
        if not (inner_train | inner_validation) <= main["train_years"]:
            raise ValueError("the inner tuning split must use training years only")
        if inner_train & inner_validation:
            raise ValueError("inner_train_years and inner_validation_years overlap")
        if max(inner_train) >= min(inner_validation):
            raise ValueError("inner_validation_years must come after inner_train_years")
        return self


class Evaluation(BaseModel):
    """Evaluation settings from the evaluation protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bootstrap_resamples: StrictInt = Field(gt=0)
    confidence_level: StrictFloat = Field(gt=0.0, lt=1.0)
    alert_budgets: tuple[StrictFloat, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_budgets(self) -> Self:
        if any(not 0.0 < b < 1.0 for b in self.alert_budgets):
            raise ValueError("alert budgets must be fractions strictly between 0 and 1")
        return self


class DataParams(BaseModel):
    """Data contract settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    adjusted_total_tolerance: StrictFloat = Field(ge=0.0, lt=1.0)
    """Absolute difference allowed between our adjusted KSI total and DfT's published one (less
    than one collision). Counts must match exactly."""


class Params(BaseModel):
    """Root of ``params.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seeds: tuple[StrictInt, ...] = Field(min_length=1)
    splits: Splits
    evaluation: Evaluation
    data: DataParams


def load_params(path: Path = DEFAULT_PARAMS_PATH) -> Params:
    """Load and validate pipeline parameters.

    Args:
        path: Location of the YAML parameters file.

    Returns:
        The validated, immutable parameters.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        pydantic.ValidationError: If the file content is invalid.
    """
    logger.debug("Loading parameters from %s", path)
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return Params.model_validate(raw)
