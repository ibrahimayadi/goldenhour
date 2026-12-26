"""S4b: the test year's reporting regimes if DfT's dates for its switchers were wrong (protocol §3).

DfT calls its adoption dates indicative, and those of the forces that switch in the test year cannot
be checked against any earlier record. S4b shifts these forces' dates together, by each offset of
``params.yaml``, and the frozen primary model scores the year again with each shifted regime. Only
the model's input changes: the subgroups keep DfT's dates.

This module only says what the regime would be. It asks no model. It is the only one that uses the
offsets, and only the run's own scoring calls it. Before that run, tests exercise it on invented
data only (protocol §3).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import date

import numpy as np
import numpy.typing as npt
import pandas as pd

from goldenhour.params import Params

Mask = npt.NDArray[np.bool_]
Adoption = Mapping[str, tuple[str, date | None]]
"""``police_force`` code -> (force, first day of its adoption month or None): DfT's Table 2."""

REGIME = "reporting_regime"
MONTHS = 12


class ShiftError(RuntimeError):
    """The shifted dates would not be the only thing that S4b changes."""


@dataclass(frozen=True, eq=False)
class Shifts:
    """What S4b changes in one year."""

    switchers: Mask
    """The collisions of the forces whose date falls in the year."""
    regimes: Mapping[int, Mask]
    """By offset in months: each collision's regime, by the shifted dates."""


def column(offset: int) -> str:
    """The name of an offset's columns: ``dates_minus_1`` or ``dates_plus_11``."""
    return f"dates_{'minus' if offset < 0 else 'plus'}_{abs(offset)}"


def offsets(params: Params) -> tuple[int, ...]:
    """S4b's offsets in months, in order and without 0, which is the primary model's own run."""
    return params.sensitivity.adoption_dates.shifts()


def switching_forces(adoption: Adoption, year: int) -> dict[str, str]:
    """The forces whose date falls in ``year``: ``police_force`` code -> name."""
    return {
        code: force
        for code, (force, start) in adoption.items()
        if start is not None and start.year == year
    }


def shifted(frame: pd.DataFrame, adoption: Adoption, *, year: int, by: Collection[int]) -> Shifts:
    """The regimes of the year's collisions under each offset.

    Every date is the first of a month, so months are counted, and a collision's day does not
    matter.

    Args:
        frame: The year's features, for each collision's force, month and regime.
        adoption: DfT's dates.
        year: The year.
        by: The offsets, in months.

    Returns:
        The switchers' collisions, and each offset's regimes.

    Raises:
        ShiftError: If no force switches in the year, a force has no entry, or DfT's own dates do
            not give the regime that ``frame`` holds, or it holds another type than the shifted
            regimes: the offset would then not be the only change.
    """
    switching = switching_forces(adoption, year)
    if not switching:
        raise ShiftError(f"no force's date falls in {year}")
    codes = frame["police_force"].astype("string")
    unknown = sorted(set(codes.fillna("missing")) - set(adoption))
    if unknown:
        raise ShiftError(f"police_force codes without a date or a reason for none: {unknown}")
    switchers = codes.isin(list(switching)).to_numpy(dtype=np.bool_)
    month = year * MONTHS + frame["month"].astype("int64").to_numpy()
    never = month.max(initial=0) + 1
    starts = {
        code: never if start is None else start.year * MONTHS + start.month
        for code, (_, start) in adoption.items()
    }
    start = codes.map(starts).to_numpy(dtype=np.int64)
    if not np.array_equal(month >= start, frame[REGIME].to_numpy(dtype=np.bool_)):
        raise ShiftError("DfT's dates do not give the regime that the features hold")
    if frame[REGIME].dtype != np.bool_:
        raise ShiftError(f"the regime has type {frame[REGIME].dtype}, and the shifted ones bool")
    return Shifts(
        switchers=switchers,
        regimes={offset: month >= np.where(switchers, start + offset, start) for offset in by},
    )
