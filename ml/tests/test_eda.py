"""Tests for goldenhour.eda on a synthetic processed table."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from goldenhour import eda
from goldenhour.params import Splits

SPLITS = Splits(
    train_years=(2019, 2020),
    validation_years=(2021,),
    test_years=(2022,),
    drift_years=(2023,),
    inner_train_years=(2019,),
    inner_validation_years=(2020,),
)
CONFIG = eda.EdaConfig(
    injury_based_majority=0.5,
    min_group_collisions=1,
    new_format_columns=("junction_detail", "not_in_table"),
    condition_columns=("speed_limit", "urban_or_rural_area"),
    figure_dpi=40,
)


def _row(
    year: int, force: str, *, ksi: bool, injury: bool, self_report: bool = False, **extra: str
) -> dict[str, object]:
    row: dict[str, object] = {
        "collision_index": f"{year}{force}{id(extra)}",
        "collision_year": year,
        "police_force": force,
        "ksi": ksi,
        "fatal": False,
        "ksi_adjusted": 1.0 if ksi else (0.0 if injury else 0.25),
        "injury_based": injury,
        "self_completion_report": self_report,
        "speed_limit": "30",
        "urban_or_rural_area": "1",
        "junction_detail": "-1",
    }
    row.update(extra)
    return row


def _frame() -> pd.DataFrame:
    rows = []
    for year in (2019, 2020, 2021, 2023):
        # Force 1 always injury-based; force 2 switches in 2021.
        rows += [_row(year, "1", ksi=True, injury=True), _row(year, "1", ksi=False, injury=True)]
        switched = year >= 2021
        rows += [
            _row(year, "2", ksi=False, injury=switched),
            _row(
                year,
                "2",
                ksi=False,
                injury=switched,
                speed_limit="60",
                urban_or_rural_area="2",
                junction_detail="16",
            ),
        ]
        rows.append(_row(year, "2", ksi=False, injury=False, self_report=True))
    frame = pd.DataFrame(rows)
    frame["ksi_adjusted"] = frame["ksi_adjusted"].astype("Float64")
    frame["collision_index"] = [f"c{i}" for i in range(len(frame))]
    return frame


def test_development_years_are_train_and_validation_only() -> None:
    assert eda.development_years(SPLITS) == (2019, 2020, 2021)


def test_rows_per_year_separates_self_completion() -> None:
    rows = eda.rows_per_year(_frame())
    assert rows.loc[2019].to_dict() == {
        "all": 5,
        "self_completion": 1,
        "population": 4,
        "self_completion_share": 0.2,
    }


def test_force_years_regimes_and_adoption() -> None:
    frame = _frame()
    population = frame[
        ~frame["self_completion_report"] & frame["collision_year"].isin([2019, 2020, 2021])
    ]
    forces = eda.force_years(population, CONFIG)
    assert forces.loc[("1", 2019), "regime"] == "injury-based"
    assert forces.loc[("2", 2019), "regime"] == "severity-based"
    assert forces.loc[("2", 2021), "regime"] == "injury-based"
    adoption = eda.force_adoption(forces)
    assert adoption.to_dict() == {"1": "always injury-based", "2": "switched"}
    regimes = eda.regime_rates(population, forces)
    assert regimes.loc[(2019, "injury-based"), "ksi_rate"] == 0.5
    assert regimes.loc[(2019, "severity-based"), "ksi_adjusted_rate"] == 0.25


def test_new_format_coverage_ignores_absent_columns() -> None:
    coverage = eda.new_format_coverage(_frame(), ["junction_detail", "absent"])
    assert list(coverage.columns) == ["junction_detail"]
    assert coverage.loc[2019, "junction_detail"] == pytest.approx(0.8)


def test_run_reads_only_development_years_and_writes_outputs(tmp_path: Path) -> None:
    processed = tmp_path / "collisions.parquet"
    _frame().to_parquet(processed, index=False)
    metrics = eda.run(
        processed_path=processed,
        metrics_path=tmp_path / "eda.json",
        figures_dir=tmp_path / "figures",
        config=CONFIG,
        splits=SPLITS,
        codebook=None,
    )
    assert metrics["development_years"] == [2019, 2020, 2021]
    years = {row["collision_year"] for row in metrics["rows_per_year"]}
    assert years == {2019, 2020, 2021}, "the drift year 2023 must not be read"
    assert json.loads((tmp_path / "eda.json").read_text(encoding="utf-8")) == metrics
    assert sorted(p.name for p in (tmp_path / "figures").glob("*.png")) == [
        "eda_1_rows_per_year.png",
        "eda_2_ksi_rate_per_year.png",
        "eda_3_force_years.png",
        "eda_4_reporting_regime.png",
        "eda_5_speed_and_area.png",
    ]
    assert metrics["force_adoption_counts"] == {"always injury-based": 1, "switched": 1}


def test_repository_config_is_valid() -> None:
    config = eda.load_config()
    assert 0 < config.injury_based_majority < 1
