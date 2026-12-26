"""S4b's shifted dates, on invented collisions (protocol §3, issue #21)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from goldenhour.params import load_params
from goldenhour.test_run import shifts

YEAR = 2030
ADOPTION: shifts.Adoption = {
    "1": ("Early", date(2015, 11, 1)),
    "2": ("Never", None),
    "3": ("January", date(YEAR, 1, 1)),
    "4": ("May", date(YEAR, 5, 1)),
    "5": ("December", date(YEAR, 12, 1)),
    "6": ("Later", date(YEAR + 1, 1, 1)),
}
OFFSETS = shifts.offsets(load_params())


def frame(adoption: shifts.Adoption = ADOPTION) -> pd.DataFrame:
    """One collision for each force and month, with the regime that the dates give."""
    rows = [(code, month) for code in adoption for month in range(1, 13)]
    table = pd.DataFrame(rows, columns=["police_force", "month"]).astype("string")
    table[shifts.REGIME] = [
        (start := adoption[code][1]) is not None and date(YEAR, month, 1) >= start
        for code, month in rows
    ]
    return table


def moved(start: date, months: int) -> date:
    """``start``, a number of months later, by the calendar."""
    year, month = divmod(start.year * 12 + start.month - 1 + months, 12)
    return date(year, month + 1, 1)


def test_the_offsets_are_the_protocol_s() -> None:
    """Decided before the test year was seen: a month earlier, and up to eleven later."""
    assert (-1, *range(1, 12)) == OFFSETS
    assert [shifts.column(offset) for offset in (-1, 1, 11)] == [
        "dates_minus_1",
        "dates_plus_1",
        "dates_plus_11",
    ]


def test_only_the_switchers_dates_move() -> None:
    table = frame()
    found = shifts.shifted(table, ADOPTION, year=YEAR, by=OFFSETS)
    assert shifts.switching_forces(ADOPTION, YEAR) == {"3": "January", "4": "May", "5": "December"}
    np.testing.assert_array_equal(found.switchers, table["police_force"].isin(["3", "4", "5"]))
    assert list(found.regimes) == list(OFFSETS)
    for offset, regime in found.regimes.items():
        for code, month, here, before in zip(
            table["police_force"], table["month"], regime, table[shifts.REGIME], strict=True
        ):
            start = ADOPTION[code][1]
            if code not in {"3", "4", "5"} or start is None:
                assert here == before
            else:
                assert here == (date(YEAR, int(month), 1) >= moved(start, offset))


def test_a_month_earlier_or_later_changes_one_month_of_each_switcher() -> None:
    table = frame()
    found = shifts.shifted(table, ADOPTION, year=YEAR, by=(-1, 1, 11))
    changed = {
        offset: table.loc[regime != table[shifts.REGIME], ["police_force", "month"]]
        for offset, regime in found.regimes.items()
    }
    # January's month before is in the year before, and December's month after in the next.
    assert changed[-1].to_numpy().tolist() == [["4", "4"], ["5", "11"]]
    assert changed[1].to_numpy().tolist() == [["3", "1"], ["4", "5"], ["5", "12"]]
    assert not found.regimes[11][table["police_force"].isin(["4", "5"])].any()


@given(st.integers(1, 12), st.integers(-12, 24))
def test_a_shift_is_a_whole_number_of_calendar_months(month: int, offset: int) -> None:
    adoption = {"1": ("Only", date(YEAR, month, 1))}
    (regime,) = shifts.shifted(frame(adoption), adoption, year=YEAR, by=[offset]).regimes.values()
    start = moved(date(YEAR, month, 1), offset)
    assert regime.tolist() == [date(YEAR, m, 1) >= start for m in range(1, 13)]


def test_a_year_without_switchers_is_refused() -> None:
    with pytest.raises(shifts.ShiftError, match="no force's date falls"):
        shifts.shifted(frame(), ADOPTION, year=YEAR - 1, by=OFFSETS)


@pytest.mark.parametrize("code", ["7", pd.NA])
def test_a_force_without_an_entry_is_refused(code: object) -> None:
    table = frame()
    table.loc[0, "police_force"] = code
    with pytest.raises(shifts.ShiftError, match="without a date"):
        shifts.shifted(table, ADOPTION, year=YEAR, by=OFFSETS)


def test_dates_that_do_not_give_the_features_regime_are_refused() -> None:
    """The offset would not be the only change."""
    table = frame()
    table.loc[0, shifts.REGIME] = not table.loc[0, shifts.REGIME]
    with pytest.raises(shifts.ShiftError, match="do not give the regime"):
        shifts.shifted(table, ADOPTION, year=YEAR, by=OFFSETS)


def test_a_regime_of_another_type_is_refused() -> None:
    """The shifted regimes are plain booleans, so the models would be given another type."""
    table = frame()
    table[shifts.REGIME] = table[shifts.REGIME].astype("boolean")
    with pytest.raises(shifts.ShiftError, match="has type boolean"):
        shifts.shifted(table, ADOPTION, year=YEAR, by=OFFSETS)
