"""Tests for goldenhour.eda on a synthetic processed table."""

from __future__ import annotations

import json
from datetime import date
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
    switch_window_months=6,
)
# Force "1" adopted before the data; "2" switches in March 2021; "3" never; "8" merged into "1".
ADOPTION: eda.Adoption = {
    "1": ("Alpha", date(2015, 11, 1)),
    "8": ("Alpha", date(2015, 11, 1)),
    "2": ("Beta", date(2021, 3, 1)),
    "3": ("Gamma", None),
}


def _row(
    year: int,
    force: str,
    *,
    ksi: bool,
    flag: bool,
    month: int = 6,
    self_completion: bool = False,
    coded: bool = False,
    **extra: str,
) -> dict[str, object]:
    row: dict[str, object] = {
        "collision_year": year,
        "police_force": force,
        "date": f"01/{month:02d}/{year}",
        "ksi": ksi,
        "fatal": False,
        "ksi_adjusted": 1.0 if ksi else 0.25,
        "injury_based": flag,
        "self_completion_report": self_completion,
        "self_report_coded": coded,
        "in_population": not (self_completion or coded),
        "speed_limit": "30",
        "urban_or_rural_area": "1",
        "junction_detail": "-1" if self_completion else "1",
    }
    row.update(extra)
    return row


def _frame() -> pd.DataFrame:
    rows = []
    for year in (2019, 2020, 2021, 2022, 2023):  # 2022 is the test year, 2023 the drift year
        # Alpha is injury-based by DfT's date, but its records are not flagged (as for the Met).
        rows += [_row(year, "1", ksi=True, flag=False), _row(year, "8", ksi=False, flag=False)]
        rows += [
            _row(year, "2", ksi=False, flag=year >= 2021, month=1),
            _row(
                year, "2", ksi=False, flag=year >= 2021, speed_limit="60", urban_or_rural_area="2"
            ),
        ]
        rows.append(_row(year, "3", ksi=False, flag=False))
        rows.append(_row(year, "3", ksi=False, flag=False, self_completion=True, coded=True))
        rows.append(_row(year, "3", ksi=True, flag=False, coded=True))
    frame = pd.DataFrame(rows)
    frame["collision_index"] = [f"c{i}" for i in range(len(frame))]
    return frame


def test_development_years_are_train_and_validation_only() -> None:
    assert eda.development_years(SPLITS) == (2019, 2020, 2021)


def test_rows_per_year_counts_each_exclusion_once() -> None:
    rows = eda.rows_per_year(_frame())
    assert rows.loc[2019].to_dict() == {
        "all": 7,
        "self_completion": 1,
        "self_report_coded": 1,
        "population": 5,
        "self_completion_share": pytest.approx(1 / 7),
    }


def test_regime_follows_dfts_dates_not_the_record_flag() -> None:
    frame = eda.with_regime(_frame(), ADOPTION)
    assert set(frame.loc[frame["police_force"] == "8", "force"]) == {"Alpha"}
    alpha = frame[frame["force"] == "Alpha"]
    assert (alpha["regime"] == eda.INJURY_BASED).all()
    assert not alpha["injury_based"].any()
    beta_2021 = frame[(frame["force"] == "Beta") & (frame["collision_year"] == 2021)]
    assert beta_2021.sort_values("date")["regime"].tolist() == [
        eda.SEVERITY_BASED,  # January, before the March adoption
        eda.INJURY_BASED,  # June
    ]
    assert (frame.loc[frame["force"] == "Gamma", "regime"] == eda.SEVERITY_BASED).all()


def test_year_regime() -> None:
    assert eda.year_regime(date(2021, 1, 1), 2021) == eda.INJURY_BASED
    assert eda.year_regime(date(2021, 3, 1), 2021) == eda.SWITCH_YEAR
    assert eda.year_regime(date(2021, 3, 1), 2020) == eda.SEVERITY_BASED
    assert eda.year_regime(None, 2021) == eda.SEVERITY_BASED


def test_force_years_flag_disagreements_and_adoption() -> None:
    frame = eda.with_regime(_frame(), ADOPTION)
    population = frame[frame["in_population"] & frame["collision_year"].isin([2019, 2020, 2021])]
    forces = eda.force_years(population, ADOPTION, CONFIG)
    assert forces.loc[("Alpha", 2019), "collisions"] == 2, "merged codes count as one force"
    assert forces.loc[("Alpha", 2019), "regime"] == eda.INJURY_BASED
    assert forces.loc[("Beta", 2021), "regime"] == eda.SWITCH_YEAR
    assert forces.loc[("Gamma", 2021), "regime"] == eda.SEVERITY_BASED
    disagreements = eda.regime_disagreements(forces)
    assert sorted(disagreements.index.get_level_values("force").unique()) == ["Alpha"]
    adoption = eda.force_adoption(ADOPTION, (2019, 2020, 2021))
    assert adoption.to_dict() == {
        "Alpha": "injury-based throughout",
        "Beta": "switched",
        "Gamma": "severity-based throughout",
    }


def test_dft_adjusted_share_marks_adjusted_records() -> None:
    rates = eda.label_rates(_frame(), "collision_year")
    # Every non-KSI row has an adjusted label of 0.25, i.e. adjusted by DfT.
    assert rates.loc[2019, "dft_adjusted_share"] == pytest.approx(5 / 7)


def test_only_labels_strictly_between_0_and_1_count_as_adjusted() -> None:
    """0 and 1 are unadjusted (injury-based slight and serious); only probabilities count."""
    frame = pd.DataFrame(
        {
            "group": ["g"] * 4,
            "ksi": [False, False, True, True],
            "fatal": [False, False, False, True],
            "injury_based": [True] * 4,
            "ksi_adjusted": [0.0, 0.25, 1.0, 1.0],
        }
    )
    assert eda.label_rates(frame, "group").loc["g", "dft_adjusted_share"] == 0.25


def test_switch_months_list_month_level_mismatches() -> None:
    frame = eda.with_regime(_frame(), ADOPTION)
    population = frame[frame["in_population"]]
    months = eda.switch_months(population, ADOPTION, (2019, 2020, 2021), CONFIG)
    # Only Beta switches within the years; Alpha's date is outside them, Gamma has none.
    assert set(months.index.get_level_values("force")) == {"Beta"}
    beta = months.loc["Beta"]
    assert beta["months_from_adoption"].to_dict() == {"2021-01": -2, "2021-06": 3}
    assert beta.loc["2021-06", "regime"] == eda.INJURY_BASED
    # In January 2021 the records are flagged although DfT's date is March.
    assert beta.loc["2021-01", ["regime", "flag_regime"]].tolist() == [
        eda.SEVERITY_BASED,
        eda.INJURY_BASED,
    ]
    mismatches = eda.month_mismatches(months)
    assert mismatches.loc["Beta"].to_dict() == {
        "months": 1,
        "collisions": 1,
        "first_month": "2021-01",
        "last_month": "2021-01",
    }


def test_rates_by_adoption_group_leave_out_switchers() -> None:
    frame = eda.with_regime(_frame(), ADOPTION)
    rates = eda.rates_by_adoption_group(frame[frame["in_population"]], ADOPTION, (2019, 2020))
    assert set(rates.index.get_level_values("group")) == {
        "injury-based throughout",
        "severity-based throughout",
    }
    assert rates.loc[("injury-based throughout", 2019), "collisions"] == 2


def test_new_format_coverage_splits_population_and_exclusions() -> None:
    coverage = eda.new_format_coverage(_frame(), ["junction_detail", "absent"])
    assert list(coverage.columns) == ["junction_detail"]
    assert coverage.loc[(2019, True), "junction_detail"] == 0.0
    assert coverage.loc[(2019, False), "junction_detail"] == pytest.approx(0.5)
    counts = eda.new_format_coverage(_frame(), ["junction_detail"], count=True)
    assert counts.loc[(2019, False), "junction_detail"] == 1


def test_run_reads_only_development_years_and_writes_outputs(tmp_path: Path) -> None:
    processed = tmp_path / "collisions.parquet"
    _frame().to_parquet(processed, index=False)
    metrics = eda.run(
        processed_path=processed,
        metrics_path=tmp_path / "eda.json",
        figures_dir=tmp_path / "figures",
        config=CONFIG,
        splits=SPLITS,
        adoption=ADOPTION,
    )
    assert metrics["development_years"] == [2019, 2020, 2021]
    years = {row["collision_year"] for row in metrics["rows_per_year"]}
    assert years == {2019, 2020, 2021}, "the test year 2022 and drift year 2023 must not be read"
    assert json.loads((tmp_path / "eda.json").read_text(encoding="utf-8")) == metrics
    assert sorted(p.name for p in (tmp_path / "figures").glob("*.png")) == [
        "eda_1_rows_per_year.png",
        "eda_2_ksi_rate_per_year.png",
        "eda_3_force_years.png",
        "eda_4_reporting_regime.png",
        "eda_5_speed_and_area.png",
    ]
    assert metrics["force_adoption_counts"] == {
        "injury-based throughout": 1,
        "switched": 1,
        "severity-based throughout": 1,
    }
    assert metrics["severity_based_population_share"]["2019"] == pytest.approx(3 / 5)


def test_run_refuses_a_non_development_year(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defence in depth: even if the year filter failed, a sealed or drift year stops the EDA."""
    monkeypatch.setattr(eda.pd, "read_parquet", lambda *args, **kwargs: _frame())
    with pytest.raises(RuntimeError, match="non-development year"):
        eda.run(
            processed_path=tmp_path / "unused.parquet",
            metrics_path=tmp_path / "eda.json",
            figures_dir=tmp_path / "figures",
            config=CONFIG,
            splits=SPLITS,
            adoption=ADOPTION,
        )
    assert not (tmp_path / "eda.json").exists()


def test_repository_config_is_valid() -> None:
    config = eda.load_config()
    assert 0 < config.injury_based_majority < 1
