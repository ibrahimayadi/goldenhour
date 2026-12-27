"""Record the two checks of the processed table that ADR-0011 quotes (issue #94).

* **Coordinates.** The feature table keeps latitude and longitude and leaves out the OSGR easting
  and northing, because the four are missing in the same collisions. This counts, for every
  unsealed year, the collisions where all four are missing and those where only some are.
* **The recording change of late 2023.** In the validation year, ``pedestrian_crossing`` is missing
  more often, and more collisions are excluded for a self-reported code (ADR-0008). This counts
  both, with the part from the year's last months and the number of police forces.

Neither check reads an outcome, and no model or feature uses the result. Of the drift year, only
the four coordinate columns are read. The stage is separate for two reasons: the stages that train
models depend on the feature table's module, and the EDA never reads the drift year.

Run with ``python -m goldenhour.features.checks``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from goldenhour.data.build import DEFAULT_OUTPUT_PATH as DEFAULT_PROCESSED_PATH
from goldenhour.features.table import (
    DATE,
    MISSING_CODE,
    NUMERIC_MISSING,
    POPULATION,
    REPO_ROOT,
    FeatureBuildError,
)
from goldenhour.params import Splits, load_params

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "feature_checks.yaml"
DEFAULT_CHECKS_PATH = REPO_ROOT / "reports" / "data_quality" / "feature_checks.json"

YEAR = "collision_year"
COORDINATES = ("latitude", "longitude", "location_easting_osgr", "location_northing_osgr")
CROSSING = "pedestrian_crossing"
HAZARDS = "carriageway_hazards"
FORCE = "police_force"
CODED = "self_report_coded"
SELF_COMPLETION = "self_completion_report"
RECORDING = ("date", FORCE, CROSSING, HAZARDS, CODED, SELF_COMPLETION, POPULATION)


class ChecksConfig(BaseModel):
    """``ml/configs/feature_checks.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    late_months: tuple[Annotated[int, Field(ge=1, le=12)], ...] = Field(min_length=1)
    """Calendar months whose part of the validation year's missing codes is counted."""


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> ChecksConfig:
    """Load ``feature_checks.yaml``."""
    return ChecksConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def read_years(path: Path, years: Collection[int], columns: Sequence[str]) -> pd.DataFrame:
    """Read only the given years and columns of the processed table.

    Raises:
        FeatureBuildError: If a year has no row.
    """
    frame = pd.read_parquet(
        path, columns=[YEAR, *columns], filters=[(YEAR, "in", sorted(set(years)))]
    )
    absent = set(years) - set(frame[YEAR])
    if absent:
        raise FeatureBuildError(f"no rows in {sorted(absent)}")
    return frame


def coordinate_gaps(frame: pd.DataFrame) -> dict[str, Any]:
    """Per year: all collisions, those without any coordinate, and those with only some."""
    missing = frame[list(COORDINATES)].isin(list(NUMERIC_MISSING))
    counts = pd.DataFrame(
        {
            YEAR: frame[YEAR],
            "all_missing": missing.all(axis=1),
            "only_some_missing": missing.any(axis=1) & ~missing.all(axis=1),
        }
    )
    return {
        str(year): {
            "collisions": len(rows),
            "all_missing": int(rows["all_missing"].sum()),
            "only_some_missing": int(rows["only_some_missing"].sum()),
        }
        for year, rows in counts.groupby(YEAR)
    }


def _late_part(rows: pd.DataFrame, late: pd.Series) -> dict[str, Any]:
    """How many of the rows are from the late months, and from how many forces."""
    late_rows = rows[late.loc[rows.index]]
    return {
        "collisions": len(rows),
        "in_late_months": len(late_rows),
        "late_share": round(len(late_rows) / len(rows), 6),
        "forces": int(rows[FORCE].nunique()),
        "forces_in_late_months": int(late_rows[FORCE].nunique()),
    }


def recording_change(frame: pd.DataFrame, late_months: Collection[int]) -> dict[str, Any]:
    """Per year: the missing crossing codes, and the exclusions for a self-reported code.

    Args:
        frame: Every collision of the validation years, with the columns of ``RECORDING``.
        late_months: The calendar months counted as late.

    Returns:
        ``{year: {"population", "pedestrian_crossing_missing", "self_report_coded"}}``. The first
        group is in the population. The second is left out of it, and does not count the
        self-completion reports, which are excluded on their own (ADR-0008).

    Raises:
        FeatureBuildError: If a date has no month, or a group has no collision.
    """
    months = pd.to_numeric(frame["date"].str.extract(DATE, expand=True)["month"])
    if months.isna().any():
        raise FeatureBuildError(f"date: {int(months.isna().sum())} values have no month")
    late = months.isin(list(late_months))
    report = {}
    for year, rows in frame.groupby(YEAR):
        population = rows[rows[POPULATION]]
        crossing = population[population[CROSSING] == MISSING_CODE]
        coded = rows[rows[CODED] & ~rows[SELF_COMPLETION]]
        if crossing.empty or coded.empty:
            raise FeatureBuildError(f"{year}: no missing {CROSSING}, or no self-reported code")
        without_hazards = int((crossing[HAZARDS] == MISSING_CODE).sum())
        report[str(year)] = {
            "population": len(population),
            f"{CROSSING}_missing": {
                "share_of_population": round(len(crossing) / len(population), 6),
                **_late_part(crossing, late),
                f"{HAZARDS}_missing_too": without_hazards,
                f"{HAZARDS}_missing_too_share": round(without_hazards / len(crossing), 6),
            },
            CODED: _late_part(coded, late),
        }
    return report


def run(processed_path: Path, output: Path, splits: Splits, config: ChecksConfig) -> dict[str, Any]:
    """Compute both checks and write them.

    Args:
        processed_path: The processed collision table.
        output: Where the JSON goes.
        splits: The year splits. The coordinates are read for the training, validation and drift
            years, and the other columns for the validation years only.
        config: The checks' settings.

    Returns:
        The content of ``output``.
    """
    unsealed = (*splits.train_years, *splits.validation_years, *splits.drift_years)
    payload = {
        "coordinates": coordinate_gaps(read_years(processed_path, unsealed, COORDINATES)),
        "recording_change": {
            "late_months": list(config.late_months),
            "years": recording_change(
                read_years(processed_path, splits.validation_years, RECORDING), config.late_months
            ),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    logger.info("Wrote %s", output)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``feature_checks`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKS_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run(args.processed, args.output, load_params().splits, load_config())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
