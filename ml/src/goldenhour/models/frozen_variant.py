"""A variant of the primary LightGBM, frozen from the validation year for the test run.

The single test run scores LightGBM with the borderline tier, and S3 (without the regime), each
with the first seed, with every model, calibrator and threshold frozen from 2023 (protocol §10).
The stage ``borderline_lightgbm`` pickles a :class:`FrozenVariant` to
``models/lightgbm_borderline_frozen.pkl`` (ADR-0023, decision E7).

The class is defined here, not in the stage that pickles it, for the reason given in
:mod:`goldenhour.models.frozen`. It records the variant's run settings with its model, so the
test run scores it with the features it was fitted on, through the gate.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from goldenhour.features.allowlist import Group
    from goldenhour.models.frozen import FrozenSeed


@dataclass(frozen=True)
class FrozenVariant:
    """One variant's model, its calibrator refit on the validation year, and its thresholds."""

    name: str
    """The variant's name in the outputs, for example ``"borderline"``."""
    include_borderline: bool
    """The gate's run setting, as in the fit: whether the borderline tier is used."""
    drop_groups: tuple[Group, ...]
    """The gate's run setting, as in the fit: the feature groups left out."""
    frozen: FrozenSeed
    """The first seed's model, calibrator and thresholds, as for the primary model."""
    priority_levels: Mapping[str, str]
    """P1 and P2 by the budget whose cut-off bounds them from below; P3 is the rest (ADR-0021)."""
    lightgbm_version: str
    sklearn_version: str
