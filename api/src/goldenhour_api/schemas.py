"""What the API answers. The OpenAPI document is generated from these models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Answer(BaseModel):
    """The settings of every answer: nothing beyond the listed fields, and no later change."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Health(Answer):
    """The service is running. It starts only with the approved model files."""

    status: Literal["ok"] = "ok"


class Score(Answer):
    """One year's PR-AUC: the area under the precision-recall curve.

    A model without any skill scores about the share of fatal or serious collisions in that year.
    """

    year: int = Field(description="The year of the collisions the model was scored on.")
    estimate: float
    lower: float = Field(description="Lower end of the 95% interval.")
    upper: float = Field(description="Upper end of the 95% interval.")
    calibrated: bool = Field(description="Whether the scored risks were the calibrated ones.")
    chosen_on_this_year: bool = Field(
        description="Whether this year also served to choose the model, which flatters the score."
    )


class Scores(Answer):
    """The published scores. None is computed here."""

    validation: Score
    test: Score = Field(
        description="The final evaluation, on a year not used to build or choose the model."
    )


class DataSource(Answer):
    """The data behind the model, and the attribution that its licence asks for."""

    name: str
    publisher: str
    licence: str
    attribution: str


class ModelCard(Answer):
    """The model that the API serves."""

    name: str = Field(description="Its name in the project's model registry.")
    version: str = Field(description="The first 12 characters of its file's SHA-256.")
    description: str
    training_years: list[int]
    calibration_years: list[int] = Field(
        description="The years that set the calibration and the cut-offs of the priority levels."
    )
    pr_auc: Scores
    data: DataSource


class Factor(Answer):
    """One input of the model, and what it did to this answer.

    It explains the model. It does not say what causes severe collisions.
    """

    feature: str = Field(description="The input's name in the model.")
    label: str = Field(description="The input's name in words.")
    contribution: float = Field(
        description="Its SHAP value, in log-odds before calibration. Above 0 it raised the risk, "
        "below 0 it lowered it."
    )


class Triage(Answer):
    """The model's answer for one call. A research prototype, not for operational use."""

    risk: float = Field(
        ge=0, le=1, description="The calibrated probability that the collision is fatal or serious."
    )
    priority: Literal["P1", "P2", "P3"] = Field(
        description="P1 is the most urgent. A risk exactly at a cut-off gets the more urgent level."
    )
    factors: list[Factor] = Field(
        description="The five inputs that weighed most, in either direction, the largest first."
    )
    model_version: str = Field(description="The same as in /v1/model.")
