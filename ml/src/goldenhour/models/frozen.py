"""LightGBM's five seeds frozen from the validation year for the test run (protocol §10, ADR-0021).

The stage ``validate_lightgbm`` pickles a :class:`FrozenLightGBM` to ``models/lightgbm_frozen.pkl``.
The classes are defined here, not in the stage that pickles them: that stage runs as
``__main__``, and a class defined there would be pickled under a name no other process can
import (as for :class:`goldenhour.models.baselines.FrozenBaselines`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from goldenhour.evaluation.calibration import Calibrator
    from goldenhour.evaluation.metrics import Cutoff
    from goldenhour.models.boosting import Boosting


@dataclass(frozen=True)
class FrozenSeed:
    """One seed's model, its calibrator refit on the validation year, and its thresholds."""

    seed: int
    model: Boosting
    calibrator: Calibrator
    thresholds: Mapping[str, Cutoff]
    """Per alert budget, by its percentage (``"10"``): the cut-off on the calibrated risk and the
    fraction of the collisions tied at it that the budget flags (protocol §6)."""


@dataclass(frozen=True)
class FrozenLightGBM:
    """The five seeds' frozen models, applied unchanged to later years."""

    seeds: tuple[FrozenSeed, ...]
    """In ``params.yaml``'s order: the first is the primary model (protocol §7)."""
    priority_levels: Mapping[str, str]
    """P1 and P2 by the budget whose cut-off bounds them from below; P3 is the rest (ADR-0021)."""
    lightgbm_version: str
    sklearn_version: str

    @property
    def primary(self) -> FrozenSeed:
        """The first seed's frozen model."""
        return self.seeds[0]
