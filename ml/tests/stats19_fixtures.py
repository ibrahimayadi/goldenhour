"""Synthetic STATS19 tables, data guide and reference table for tests.

Rows follow the verified raw headers (``ml/configs/raw_columns.yaml``) with values that satisfy the
contracts, so each test can break exactly one thing.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from openpyxl import Workbook

from goldenhour.data.codebook import CODE_LIST_HEADER, CONVERSION_HEADER
from goldenhour.data.contracts import load_raw_columns

COLUMNS = load_raw_columns()

# The categorical fields a test needs, with their codes. Every other column is a value field.
CATEGORICAL: Mapping[tuple[str, str], Sequence[int]] = {
    ("collision", "collision_severity"): (1, 2, 3),
    ("collision", "collision_injury_based"): (0, 1),
    ("collision", "day_of_week"): (1, 2, 3, 4, 5, 6, 7),
    ("collision", "light_conditions"): (1, 4, 5, 6, 7, 9, -1),
    ("vehicle", "vehicle_type"): (1, 2, 3, 4, 5, 9, 11, 19, 20, 21, 23, 97),
    ("vehicle", "vehicle_manoeuvre"): (1, 2, 3, 4, 18, 99, -1),
    ("vehicle", "skidding_and_overturning"): (0, 1, 2, 3, 4, 5, 9, -1),
    ("vehicle", "vehicle_leaving_carriageway"): (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1),
    ("vehicle", "hit_object_off_carriageway"): (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 99, -1),
    ("casualty", "casualty_class"): (1, 2, 3),
    ("casualty", "age_band_of_casualty"): (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, -1),
    ("casualty", "casualty_type"): (0, 1, 9, 23),
}
# DfT's guide lists casualty_type 23 with two labels; the repository config accepts that conflict.
CONFLICTS: Mapping[tuple[str, str], Mapping[int, str]] = {
    ("casualty", "casualty_type"): {23: "Personal Powered Transporter"}
}
LABELS: Mapping[tuple[str, str, int], str] = {
    ("casualty", "casualty_type", 23): "Electric motorcycle rider or passenger",
    ("collision", "light_conditions", 9): "unknown (self reported)",
    ("vehicle", "vehicle_manoeuvre", 99): "unknown (self reported)",
}
# Codes the repository config expects to be unlabelled.
UNLABELLED: Mapping[tuple[str, str], Sequence[int]] = {
    ("vehicle", "driver_distance_banding"): (-1,)
}
# What the borderline features read, with every code of the real guide.
BORDERLINE_LABELS: Mapping[tuple[str, str], Mapping[int, str]] = {
    ("vehicle", "vehicle_manoeuvre"): {
        **{code: f"label {code}" for code in [*range(1, 16), 19, 20]},
        99: "unknown (self reported)",
        -1: "Data missing or out of range",
    },
    ("vehicle", "vehicle_manoeuvre_historic"): {
        **{code: f"label {code}" for code in range(1, 19)},
        99: "unknown (self reported)",
        -1: "Data missing or out of range",
    },
    ("vehicle", "hit_object_in_carriageway"): {
        **{code: f"label {code}" for code in [0, 1, 2, *range(4, 13)]},
        -1: "Data missing or out of range",
    },
}
ALIASES = {
    "collision": {
        "enhanced_severity_collision": "enhanced_collision_severity",
        "collision_adjusted_severity_serious": "collision_adjusted_serious",
        "collision_adjusted_severity_slight": "collision_adjusted_slight",
    },
    "casualty": {
        "casualty_adjusted_severity_serious": "casualty_adjusted_serious",
        "casualty_adjusted_severity_slight": "casualty_adjusted_slight",
    },
}


def write_guide(
    path: Path, labelled: Mapping[tuple[str, str], Mapping[int, str]] | None = None
) -> Path:
    """A data guide covering every raw column (guide names, so aliases resolve).

    Args:
        path: Where to save the workbook.
        labelled: Extra categorical fields with their codes and labels.
    """
    labelled = labelled or {}
    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = "2024_code_list"
    sheet.append(CODE_LIST_HEADER)
    for table, columns in COLUMNS.items():
        for column in columns:
            name = ALIASES.get(table, {}).get(column, column)
            codes = CATEGORICAL.get((table, column))
            if (table, column) in labelled:
                for code, label in labelled[(table, column)].items():
                    sheet.append((table, name, code, label, None))
            elif (table, column) in UNLABELLED:
                sheet.append((table, name, None, None, None))
                for code in UNLABELLED[(table, column)]:
                    sheet.append((table, name, code, None, None))
            elif codes is None:
                sheet.append((table, name, None, None, None))
            else:
                for code in codes:
                    label = LABELS.get((table, column, code), f"label {code}")
                    sheet.append((table, name, code, label, None))
                for code, label in CONFLICTS.get((table, column), {}).items():
                    sheet.append((table, name, code, label, None))
    conversion = workbook.create_sheet("2011_to_2024_conversion")
    conversion.append(CONVERSION_HEADER)
    workbook.save(path)
    return path


def _day_of_week(day: date) -> str:
    return str((day.weekday() + 1) % 7 + 1)  # STATS19: Sunday = 1


def collision_row(
    year: int, number: int, *, severity: int = 3, vehicles: int = 1, casualties: int = 1
) -> dict[str, str]:
    """A valid collision row."""
    day = date(year, 1, 1) + timedelta(days=number % 365)
    ref = f"{number:09d}"
    row = dict.fromkeys(COLUMNS["collision"], "0")
    row.update(
        collision_index=f"{year}{ref}",
        collision_year=str(year),
        collision_ref_no=ref,
        location_easting_osgr="529190",
        location_northing_osgr="183565",
        longitude="-0.138686",
        latitude="51.536216",
        collision_severity=str(severity),
        number_of_vehicles=str(vehicles),
        number_of_casualties=str(casualties),
        date=day.strftime("%d/%m/%Y"),
        day_of_week=_day_of_week(day),
        time="14:05",
        speed_limit="30",
        light_conditions="1",
        lsoa_of_accident_location="E01000959",
        local_authority_ons_district="E09000007",
        local_authority_highway="E09000007",
        local_authority_highway_current="E09000007",
        collision_injury_based="1",
        # As in DfT's data: fatal collisions are not adjusted and carry 0 and 0.
        collision_adjusted_severity_serious="1" if severity == 2 else "0",
        collision_adjusted_severity_slight="1" if severity == 3 else "0",
    )
    return row


def vehicle_row(
    collision: Mapping[str, str], reference: int, *, vehicle_type: int = 9
) -> dict[str, str]:
    """A valid vehicle row of ``collision``."""
    row = dict.fromkeys(COLUMNS["vehicle"], "0")
    row.update(
        collision_index=collision["collision_index"],
        collision_year=collision["collision_year"],
        collision_ref_no=collision["collision_ref_no"],
        vehicle_reference=str(reference),
        vehicle_type=str(vehicle_type),
        vehicle_manoeuvre="18",
        age_of_driver="-1",
        engine_capacity_cc="-1",
        age_of_vehicle="-1",
    )
    return row


def casualty_row(
    collision: Mapping[str, str],
    reference: int,
    *,
    vehicle: int = 1,
    casualty_class: int = 1,
    age_band: int = 6,
    severity: int | None = None,
) -> dict[str, str]:
    """A valid casualty row of ``collision``, with the collision's severity unless given."""
    row = dict.fromkeys(COLUMNS["casualty"], "0")
    row.update(
        collision_index=collision["collision_index"],
        collision_year=collision["collision_year"],
        collision_ref_no=collision["collision_ref_no"],
        vehicle_reference=str(vehicle),
        casualty_reference=str(reference),
        casualty_class=str(casualty_class),
        age_of_casualty="30",
        age_band_of_casualty=str(age_band),
        casualty_severity=collision["collision_severity"] if severity is None else str(severity),
        casualty_adjusted_severity_serious="0",
        casualty_adjusted_severity_slight="1",
    )
    return row


def frame(table: str, rows: Sequence[Mapping[str, str]]) -> pd.DataFrame:
    """Rows as a text DataFrame with the verified header order."""
    return pd.DataFrame(list(rows), columns=COLUMNS[table], dtype=str)


def csv_bytes(table: str, rows: Sequence[Mapping[str, str]]) -> bytes:
    """Rows as upstream CSV bytes."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS[table], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def reference_bytes(totals: Mapping[int, Mapping[str, float]]) -> bytes:
    """An RAS0101-like ODS, in memory, with a title row above the header."""
    rows: list[list[object]] = [["Reported road collisions, by severity", None, None, None, None]]
    rows.append(["Year", "Fatal", "FSC (unadjusted)", "FSC (adjusted)\n[note 2]", "All collisions"])
    for year, values in sorted(totals.items()):
        rows.append(
            [
                year,
                values["fatal"],
                values["fsc_unadjusted"],
                values["fsc_adjusted"],
                values["collisions"],
            ]
        )
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="odf") as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="Collisions", header=False, index=False)
    return buffer.getvalue()
