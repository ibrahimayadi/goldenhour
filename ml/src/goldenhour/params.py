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
from typing import Annotated, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    StringConstraints,
    field_validator,
    model_validator,
)

logger = logging.getLogger(__name__)

DECISION_CURVE_GRID_TOLERANCE = 1e-9
"""Floating-point slack when checking that the decision-curve step divides its range."""

DEFAULT_PARAMS_PATH = Path(__file__).resolve().parents[3] / "params.yaml"

Years = tuple[StrictInt, ...]

YearMonth = Annotated[str, StringConstraints(strict=True, pattern=r"^\d{4}-(0[1-9]|1[0-2])$")]
"""A calendar month, ``YYYY-MM``."""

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


class DecisionCurve(BaseModel):
    """Threshold probabilities of the decision curve analysis, both ends included."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_threshold: StrictFloat = Field(gt=0.0, lt=1.0)
    max_threshold: StrictFloat = Field(gt=0.0, lt=1.0)
    step: StrictFloat = Field(gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.min_threshold >= self.max_threshold:
            raise ValueError("min_threshold must be below max_threshold")
        steps = (self.max_threshold - self.min_threshold) / self.step
        if abs(steps - round(steps)) > DECISION_CURVE_GRID_TOLERANCE:
            raise ValueError("the step must divide the threshold range exactly")
        return self

    def thresholds(self) -> tuple[float, ...]:
        """Every threshold of the curve, from min to max inclusive."""
        count = round((self.max_threshold - self.min_threshold) / self.step)
        return tuple(round(self.min_threshold + i * self.step, 10) for i in range(count + 1))


class Calibration(BaseModel):
    """Calibrator choice and numerical safety (``docs/EVALUATION_PROTOCOL.md`` section 5)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cv_folds: StrictInt = Field(ge=2)
    """Stratified folds within the validation year for choosing isotonic vs Platt."""
    probability_epsilon: StrictFloat = Field(gt=0.0, lt=0.01)
    """Probabilities are clipped to [epsilon, 1 - epsilon] before any log or logit."""


class Evaluation(BaseModel):
    """Evaluation settings fixed by ``docs/EVALUATION_PROTOCOL.md``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bootstrap_resamples: StrictInt = Field(gt=0)
    confidence_level: StrictFloat = Field(gt=0.0, lt=1.0)
    alert_budgets: tuple[StrictFloat, ...] = Field(min_length=1)
    primary_alert_budget: StrictFloat
    calibration_bins: StrictInt = Field(ge=2)
    decision_curve: DecisionCurve
    subgroup_min_collisions: StrictInt = Field(gt=0)
    subgroup_min_ksi: StrictInt = Field(gt=0)
    calibration: Calibration

    @model_validator(mode="after")
    def _check_budgets(self) -> Self:
        if any(not 0.0 < b < 1.0 for b in self.alert_budgets):
            raise ValueError("alert budgets must be fractions strictly between 0 and 1")
        if self.primary_alert_budget not in self.alert_budgets:
            raise ValueError("the primary alert budget must be one of the alert budgets")
        return self


class Baselines(BaseModel):
    """Pre-specified baselines (``docs/EVALUATION_PROTOCOL.md`` section 5)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    heuristic_min_speed_limit_mph: StrictInt = Field(gt=0)
    """The rule heuristic flags collisions on roads with at least this speed limit."""
    logistic_regression_c: StrictFloat = Field(gt=0.0)
    """Inverse L2 regularisation strength of the logistic-regression baseline (not tuned)."""
    logistic_regression_max_iter: StrictInt = Field(gt=0)
    """Iteration limit of its solver; an unconverged fit is an error (ADR-0012)."""


class Tuning(BaseModel):
    """Hyperparameter search on the inner split (``docs/EVALUATION_PROTOCOL.md`` section 5)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    optuna_trials: StrictInt = Field(ge=50)
    """Number of Optuna trials; the spec requires at least 50."""
    early_stopping_rounds: StrictInt = Field(gt=0)
    """Rounds without improvement of the inner-validation PR-AUC before boosting stops."""


class EvidenceSwitchMonth(BaseModel):
    """S4a: one force's switch month as the record flag shows it, where DfT's date disagrees."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    force: str = Field(min_length=1)
    month: YearMonth


class AdoptionDateSensitivity(BaseModel):
    """S4: the uncertain adoption dates (``docs/EVALUATION_PROTOCOL.md`` section 3)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evidence_switch_months: tuple[EvidenceSwitchMonth, ...] = Field(min_length=1)
    """S4a: the evidence-based switch months, written in ``params.yaml`` as force: month."""
    min_shift_months: StrictInt = Field(le=0)
    """S4b: the earliest offset from the test-year switchers' DfT dates (negative: earlier)."""
    max_shift_months: StrictInt = Field(ge=0)
    """S4b: the latest offset from the test-year switchers' DfT dates."""

    @field_validator("evidence_switch_months", mode="before")
    @classmethod
    def _from_mapping(cls, value: object) -> object:
        if isinstance(value, dict):  # params.yaml writes them as a force -> month mapping
            return tuple({"force": force, "month": month} for force, month in value.items())
        return value

    @model_validator(mode="after")
    def _some_shift_and_one_month_per_force(self) -> Self:
        if self.min_shift_months == self.max_shift_months:
            raise ValueError("S4b needs at least one non-zero shift")
        forces = [switch.force for switch in self.evidence_switch_months]
        if len(set(forces)) != len(forces):
            raise ValueError("S4a gives a force more than one evidence-based month")
        return self

    def evidence_months(self) -> dict[str, str]:
        """S4a's months, as a new force -> ``YYYY-MM`` mapping (a copy)."""
        return {switch.force: switch.month for switch in self.evidence_switch_months}

    def shifts(self) -> tuple[int, ...]:
        """Every S4b offset, in months; 0, DfT's own date, is the primary run and not repeated."""
        return tuple(
            offset
            for offset in range(self.min_shift_months, self.max_shift_months + 1)
            if offset != 0
        )


class Sensitivity(BaseModel):
    """Pre-specified sensitivity analyses (``docs/EVALUATION_PROTOCOL.md`` section 3)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    adoption_dates: AdoptionDateSensitivity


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
    tuning: Tuning
    baselines: Baselines
    sensitivity: Sensitivity
    data: DataParams

    @model_validator(mode="after")
    def _s4a_uses_development_years_only(self) -> Self:
        development = {*self.splits.train_years, *self.splits.validation_years}
        for switch in self.sensitivity.adoption_dates.evidence_switch_months:
            if int(switch.month[:4]) not in development:
                raise ValueError(
                    f"S4a's month for {switch.force} ({switch.month}) is outside the training and "
                    "validation years: its evidence may come only from them"
                )
        return self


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
