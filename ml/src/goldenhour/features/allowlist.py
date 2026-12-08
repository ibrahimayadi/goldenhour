"""The feature allowlist: the only gate between the feature table and a model (leakage control).

``ml/configs/features_allowlist.yaml`` lists every feature a model may see, each with a
justification of why it is known when the first emergency call is taken, and every raw column that
is *not* used, with the reason (ADR-0007). From M2, :func:`enforce` must be called on the exact
columns passed to any model: it raises :class:`LeakageError` if a single column is not allowlisted
for that run. Tests fail if this gate is weakened (CLAUDE.md rule 3). It checks names: the feature
builder (M2) must derive each feature only from the raw columns the allowlist lists as its sources.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from pathlib import Path
from typing import Annotated, Literal, Self, get_args

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from goldenhour.params import DEFAULT_PARAMS_PATH

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_ALLOWLIST_PATH = REPO_ROOT / "ml" / "configs" / "features_allowlist.yaml"
JUSTIFICATION_PREFIX = "Known at first report"
"""Every justification starts here, so it answers the one question that matters."""

Group = Literal["temporal", "location", "area", "road", "environment", "involvement", "reporting"]
Status = Literal["allowed", "borderline"]


class LeakageError(ValueError):
    """A column that is not allowlisted for this run was about to reach a model."""


class Feature(BaseModel):
    """One model feature and why it is known at first report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    group: Group
    status: Status
    sources: tuple[
        Annotated[str, StringConstraints(pattern=r"^(collision|vehicle|casualty)\.[a-z0-9_]+$")],
        ...,
    ] = Field(min_length=1)
    justification: str

    @field_validator("justification")
    @classmethod
    def _answers_the_question(cls, value: str) -> str:
        if not value.startswith(JUSTIFICATION_PREFIX):
            raise ValueError(f"justification must start with {JUSTIFICATION_PREFIX!r}")
        return value


class Exclusion(BaseModel):
    """A raw column that never reaches a model, and why."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str = Field(pattern=r"^(collision|vehicle|casualty)\.[a-z0-9_]+$")
    reason: str = Field(min_length=1)


class Allowlist(BaseModel):
    """The validated allowlist."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int
    features: tuple[Feature, ...] = Field(min_length=1)
    excluded: tuple[Exclusion, ...]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        names = [feature.name for feature in self.features]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate feature names: {duplicates}")
        excluded = [exclusion.source for exclusion in self.excluded]
        repeated = sorted({source for source in excluded if excluded.count(source) > 1})
        if repeated:
            raise ValueError(f"columns excluded twice: {repeated}")
        both = sorted(self.sources() & set(excluded))
        if both:
            raise ValueError(f"columns both used by a feature and excluded: {both}")
        # A feature named like an excluded raw column would let that column through the gate.
        shadowing = sorted(set(names) & {source.split(".", 1)[1] for source in excluded})
        if shadowing:
            raise ValueError(f"feature names equal to excluded raw columns: {shadowing}")
        return self

    def sources(self) -> set[str]:
        """Every raw column that feeds at least one feature."""
        return {source for feature in self.features for source in feature.sources}

    def permitted(
        self, *, include_borderline: bool = False, drop_groups: Collection[Group] = ()
    ) -> tuple[str, ...]:
        """Feature names a model may receive in one run.

        Args:
            include_borderline: Also permit borderline features (the sensitivity run only).
            drop_groups: Groups removed for this run (ablations; ``location`` for RQ4).

        Returns:
            Permitted feature names, in allowlist order.
        """
        _check_run_settings(include_borderline, drop_groups)
        statuses = {"allowed", "borderline"} if include_borderline else {"allowed"}
        return tuple(
            feature.name
            for feature in self.features
            if feature.status in statuses and feature.group not in set(drop_groups)
        )


def _check_run_settings(include_borderline: object, drop_groups: object) -> None:
    """Refuse run settings that would silently widen the gate (e.g. strings read from YAML)."""
    if not isinstance(include_borderline, bool):
        raise TypeError(f"include_borderline must be a bool, got {include_borderline!r}")
    if isinstance(drop_groups, str | bytes):
        raise TypeError(f"drop_groups must be a collection of group names, not {drop_groups!r}")
    unknown = sorted(set(drop_groups) - set(get_args(Group)))  # type: ignore[call-overload]
    if unknown:
        raise ValueError(f"unknown feature groups: {unknown}; groups are {get_args(Group)}")


def load_allowlist(path: Path = DEFAULT_ALLOWLIST_PATH) -> Allowlist:
    """Load and validate the allowlist.

    Args:
        path: Location of ``features_allowlist.yaml``.

    Returns:
        The validated allowlist.
    """
    with path.open(encoding="utf-8") as handle:
        return Allowlist.model_validate(yaml.safe_load(handle))


def enforce(
    columns: Iterable[str],
    allowlist: Allowlist,
    *,
    include_borderline: bool = False,
    drop_groups: Collection[Group] = (),
) -> tuple[str, ...]:
    """Check the exact columns about to be passed to a model.

    Call this on the model's input, not on the wider feature table: it is the input that must be
    clean. A subset of the permitted features is fine (ablations); anything else is an error.

    Args:
        columns: Column names of the model input.
        allowlist: The loaded allowlist.
        include_borderline: Whether this run may use borderline features.
        drop_groups: Groups excluded from this run.

    Returns:
        The columns, unchanged, as a tuple.

    Raises:
        LeakageError: If any column is not permitted, or a column is repeated.
    """
    names = tuple(columns)
    permitted = set(
        allowlist.permitted(include_borderline=include_borderline, drop_groups=drop_groups)
    )
    rejected = [name for name in names if name not in permitted]
    if rejected:
        raise LeakageError(f"not allowlisted for this run: {rejected}")
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise LeakageError(f"repeated columns in model input: {repeated}")
    return names
