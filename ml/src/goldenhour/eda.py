"""Exploratory data analysis of the development years (issue #6).

Anything that involves the label is computed on the **development years** only: the training and
validation years of ``params.yaml`` (2019-2023). Those are the only outcomes allowed to inform
decisions such as the label ADR and the evaluation protocol. The drift year (2025) is not used
here. No collision, vehicle or casualty record of the sealed test year (2024) was ever stored: the
download stage drops those rows while streaming DfT's complete files (ADR-0005).

The population is the processed table's ``in_population`` flag (ADR-0008). Each collision's
reporting regime comes from DfT's published adoption dates
(:mod:`goldenhour.data.reporting_systems`), not from the record-level ``collision_injury_based``
flag, which the EDA shows to be unreliable for some forces.

The logic lives here; ``notebooks/01_eda.ipynb`` only calls it. Every number goes to
``reports/metrics/eda.json`` and every figure to ``reports/figures/``.

Run with ``python -m goldenhour.eda`` (the DVC ``eda`` stage).
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict, Field

from goldenhour.data import reporting_systems
from goldenhour.data.codebook import read_codebook
from goldenhour.data.download import DATA_GUIDE_FILENAME, DEFAULT_RAW_DIR
from goldenhour.params import DEFAULT_PARAMS_PATH, Splits, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "eda.yaml"
DEFAULT_PROCESSED_PATH = REPO_ROOT / "data" / "processed" / "collisions.parquet"
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "eda.json"
DEFAULT_FIGURES_DIR = REPO_ROOT / "reports" / "figures"
MISSING_CODE = "-1"
INJURY_BASED = "injury-based"
SEVERITY_BASED = "severity-based"
SWITCH_YEAR = "switch year"
Adoption = Mapping[str, tuple[str, date | None]]
"""police_force code -> (force name, first day of the adoption month, or None)."""


class EdaConfig(BaseModel):
    """``ml/configs/eda.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    injury_based_majority: float = Field(gt=0.0, lt=1.0)
    """A force-year's records count as flagged injury-based when at least this share is."""
    min_group_collisions: int = Field(gt=0)
    """Groups smaller than this are not plotted."""
    new_format_columns: tuple[str, ...]
    """2024-format columns whose coverage of earlier years is measured."""
    condition_columns: tuple[str, ...]
    """Columns whose KSI rate by code is tabulated."""
    figure_dpi: int = Field(gt=0)
    switch_window_months: int = Field(gt=0)
    """Months before and after each adoption date shown in the month-level check."""


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> EdaConfig:
    """Load ``eda.yaml``.

    Args:
        path: Location of the configuration.

    Returns:
        The validated configuration.
    """
    with path.open(encoding="utf-8") as handle:
        return EdaConfig.model_validate(yaml.safe_load(handle))


def development_years(splits: Splits) -> tuple[int, ...]:
    """Training and validation years: the only years whose outcomes may inform decisions."""
    return tuple(sorted(set(splits.train_years) | set(splits.validation_years)))


def rows_per_year(frame: pd.DataFrame) -> pd.DataFrame:
    """Collisions per year: all, each exclusion of ADR-0008, and the modelling population."""
    grouped = frame.groupby("collision_year")
    coded_only = frame["self_report_coded"] & ~frame["self_completion_report"]
    out = pd.DataFrame(
        {
            "all": grouped.size(),
            "self_completion": grouped["self_completion_report"].sum().astype("int64"),
            "self_report_coded": coded_only.groupby(frame["collision_year"]).sum().astype("int64"),
            "population": grouped["in_population"].sum().astype("int64"),
        }
    )
    out["self_completion_share"] = out["self_completion"] / out["all"]
    return out


def label_rates(frame: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Per group: counts; observed KSI, DfT-adjusted KSI and fatal rates; two regime markers.

    ``injury_based_flag_share`` is the share of records with ``collision_injury_based`` = 1.
    ``dft_adjusted_share`` is the share whose adjusted label is strictly between 0 and 1, i.e.
    that DfT treats as recorded by officer judgement and adjusts.
    """
    adjusted = frame["ksi_adjusted"]
    work = frame.assign(_dft_adjusted=(adjusted > 0) & (adjusted < 1))
    grouped = work.groupby(by)
    return pd.DataFrame(
        {
            "collisions": grouped.size(),
            "ksi_rate": grouped["ksi"].mean(),
            "ksi_adjusted_rate": grouped["ksi_adjusted"].mean().astype("float64"),
            "fatal_rate": grouped["fatal"].mean(),
            "injury_based_flag_share": grouped["injury_based"].mean(),
            "dft_adjusted_share": grouped["_dft_adjusted"].mean(),
        }
    )


def self_completion_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """KSI rates of self-completion reports against everything else, per year (ADR-0008)."""
    return label_rates(frame, ["collision_year", "self_completion_report"])


def with_regime(frame: pd.DataFrame, adoption: Adoption) -> pd.DataFrame:
    """Add the harmonised ``force`` name and each collision's ``regime`` by DfT's dates."""
    out = frame.copy()
    out["force"] = out["police_force"].map({code: force for code, (force, _) in adoption.items()})
    period = reporting_systems.injury_based_period(out, adoption)
    out["regime"] = period.map({True: INJURY_BASED, False: SEVERITY_BASED})
    return out


def year_regime(start: date | None, year: int) -> str:
    """A force-year's regime by DfT's date: injury-based all year, severity-based, or switch."""
    if start is not None and start <= date(year, 1, 1):
        return INJURY_BASED
    if start is not None and start.year == year:
        return SWITCH_YEAR
    return SEVERITY_BASED


def force_years(population: pd.DataFrame, adoption: Adoption, config: EdaConfig) -> pd.DataFrame:
    """Per force and year: rates, DfT's regime, and the regime the record flag suggests."""
    table = label_rates(population, ["force", "collision_year"])
    starts = {force: start for force, start in adoption.values()}
    table["regime"] = [
        year_regime(starts[force], int(year)) for force, year in table.index.to_list()
    ]
    table["flag_regime"] = (table["injury_based_flag_share"] >= config.injury_based_majority).map(
        {True: INJURY_BASED, False: SEVERITY_BASED}
    )
    return table


def force_adoption(adoption: Adoption, years: Sequence[int]) -> pd.Series:
    """Classify each force over the given years by DfT's dates."""
    regimes = {}
    for force, start in {force: start for force, start in adoption.values()}.items():
        seen = {year_regime(start, year) for year in years}
        if seen == {INJURY_BASED}:
            regimes[force] = "injury-based throughout"
        elif seen == {SEVERITY_BASED}:
            regimes[force] = "severity-based throughout"
        else:
            regimes[force] = "switched"
    return pd.Series(regimes, name="adoption").sort_index()


def regime_disagreements(forces: pd.DataFrame) -> pd.DataFrame:
    """Force-years outside a switch year whose record flag contradicts DfT's dates."""
    settled = forces[forces["regime"] != SWITCH_YEAR]
    return settled[settled["regime"] != settled["flag_regime"]]


def switch_months(
    population: pd.DataFrame, adoption: Adoption, years: Sequence[int], config: EdaConfig
) -> pd.DataFrame:
    """Month by month around each adoption date that falls in ``years``.

    Year-level checks cannot see whether a date is right to the month. For every force that
    switched during ``years``, this lists each month within ``config.switch_window_months`` of
    its adoption month: collisions, the regime by DfT's date (the whole adoption month counts as
    injury-based), the flagged and DfT-adjusted shares, and the regime the record flag suggests.
    """
    starts = {
        force: start
        for force, start in adoption.values()
        if start is not None and start.year in set(years)
    }
    window = config.switch_window_months
    switching = population[population["force"].isin(starts)]
    months = pd.to_datetime(switching["date"], format="%d/%m/%Y").dt.to_period("M")
    table = label_rates(switching.assign(month=months.astype("string")), ["force", "month"])
    table = table.reset_index()
    offsets = [
        (pd.Period(month, freq="M") - pd.Period(starts[force], freq="M")).n
        for force, month in zip(table["force"], table["month"], strict=True)
    ]
    table["months_from_adoption"] = offsets
    table = table[table["months_from_adoption"].abs() <= window]
    table["regime"] = (table["months_from_adoption"] >= 0).map(
        {True: INJURY_BASED, False: SEVERITY_BASED}
    )
    table["flag_regime"] = (table["injury_based_flag_share"] >= config.injury_based_majority).map(
        {True: INJURY_BASED, False: SEVERITY_BASED}
    )
    return table.set_index(["force", "month"]).sort_index()


def month_mismatches(months: pd.DataFrame) -> pd.DataFrame:
    """Per force: the months, and collisions, where DfT's date and the record flag disagree."""
    wrong = months[months["regime"] != months["flag_regime"]]
    grouped = wrong.groupby(level="force")
    return pd.DataFrame(
        {
            "months": grouped.size(),
            "collisions": grouped["collisions"].sum(),
            "first_month": grouped.apply(lambda g: g.index.get_level_values("month").min()),
            "last_month": grouped.apply(lambda g: g.index.get_level_values("month").max()),
        }
    )


def rates_by_adoption_group(
    population: pd.DataFrame, adoption: Adoption, years: Sequence[int]
) -> pd.DataFrame:
    """Rates per year for forces of a fixed regime: injury- or severity-based throughout.

    The injury-based regime gains forces over the years, so its rate mixes drift with changing
    composition; these two fixed groups show drift alone.
    """
    groups = force_adoption(adoption, years)
    fixed = population.assign(group=population["force"].map(groups))
    fixed = fixed[fixed["group"] != "switched"]
    return label_rates(fixed, ["group", "collision_year"])


def new_format_coverage(
    frame: pd.DataFrame, columns: Sequence[str], *, count: bool = False
) -> pd.DataFrame:
    """Rows per year and population membership whose column holds the missing code -1.

    Returns the share of rows, or with ``count`` the number of rows.
    """
    present = [c for c in columns if c in frame.columns]
    missing = frame[present] == MISSING_CODE
    grouped = missing.groupby([frame["collision_year"], frame["in_population"]])
    return grouped.sum().astype("int64") if count else grouped.mean()


def condition_rates(population: pd.DataFrame, column: str) -> pd.DataFrame:
    """KSI rates by the codes of one condition column."""
    return label_rates(population, column)


def _records(table: pd.DataFrame) -> list[dict[str, Any]]:
    flat = table.reset_index()
    return [
        {str(k): (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
        for row in flat.to_dict(orient="records")
    ]


def _save(figure: Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=dpi)
    plt.close(figure)
    logger.info("Wrote %s", path)


def plot_rows_per_year(rows: pd.DataFrame, path: Path, dpi: int) -> None:
    """Figure 1: collisions per year: population and the two exclusions of ADR-0008."""
    figure, axis = plt.subplots(figsize=(7, 4))
    years = [str(y) for y in rows.index]
    axis.bar(years, rows["population"], label="Population")
    axis.bar(
        years,
        rows["self_report_coded"],
        bottom=rows["population"],
        label="Excluded: self-reported codes",
    )
    axis.bar(
        years,
        rows["self_completion"],
        bottom=rows["population"] + rows["self_report_coded"],
        label="Excluded: self-completion reports",
    )
    axis.set_ylabel("Reported collisions")
    axis.set_title("Collisions per year, development years")
    axis.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize="small", frameon=False
    )
    _save(figure, path, dpi)


def plot_ksi_rate_per_year(rates: pd.DataFrame, path: Path, dpi: int) -> None:
    """Figure 2: observed and adjusted KSI rate per year (population)."""
    figure, axis = plt.subplots(figsize=(7, 4))
    years = [str(y) for y in rates.index]
    axis.plot(years, rates["ksi_rate"], marker="o", label="Observed (as recorded)")
    axis.plot(years, rates["ksi_adjusted_rate"], marker="s", label="DfT severity-adjusted")
    axis.set_ylabel("KSI share of collisions")
    axis.set_title("KSI rate per year, population")
    axis.legend()
    _save(figure, path, dpi)


def plot_force_rates(table: pd.DataFrame, path: Path, dpi: int, min_collisions: int) -> None:
    """Figure 3: the two regime markers per force-year, by DfT's dates.

    x is the share of records flagged injury-based, y the share DfT adjusts. A force-year whose
    marker contradicts its DfT regime stands apart (the Metropolitan Police: injury-based, never
    adjusted, yet unflagged).
    """
    shown = table[table["collisions"] >= min_collisions]
    figure, axis = plt.subplots(figsize=(7, 5))
    for regime, marker in ((INJURY_BASED, "o"), (SWITCH_YEAR, "^"), (SEVERITY_BASED, "s")):
        group = shown[shown["regime"] == regime]
        axis.scatter(
            group["injury_based_flag_share"],
            group["dft_adjusted_share"],
            s=16,
            alpha=0.7,
            marker=marker,
            label=f"{regime} (DfT dates)",
        )
    axis.set_xlabel("Share of the force-year's records flagged injury-based")
    axis.set_ylabel("Share of the force-year's records that DfT adjusts")
    axis.set_title(f"Police force-years with at least {min_collisions} collisions")
    axis.legend()
    _save(figure, path, dpi)


def plot_regime_rates(rates: pd.DataFrame, path: Path, dpi: int) -> None:
    """Figure 4: KSI rate per year by reporting regime, observed and adjusted."""
    figure, axis = plt.subplots(figsize=(7, 4))
    for regime, group in rates.groupby(level="regime"):
        years = [str(y) for y in group.index.get_level_values("collision_year")]
        axis.plot(years, group["ksi_rate"], marker="o", label=f"{regime}, observed")
        axis.plot(
            years,
            group["ksi_adjusted_rate"],
            marker="s",
            linestyle="--",
            label=f"{regime}, adjusted",
        )
    axis.set_ylabel("KSI share of collisions")
    axis.set_title("KSI rate by the collision's reporting regime (DfT adoption dates)")
    axis.legend(fontsize="small")
    _save(figure, path, dpi)


def plot_speed_and_area(
    population: pd.DataFrame, path: Path, dpi: int, min_collisions: int
) -> None:
    """Figure 5: observed KSI rate by speed limit, urban and rural."""
    rates = label_rates(population, ["urban_or_rural_area", "speed_limit"])
    rates = rates[rates["collisions"] >= min_collisions]
    figure, axis = plt.subplots(figsize=(7, 4))
    for area, name in (("1", "Urban"), ("2", "Rural")):
        if area not in rates.index.get_level_values(0):
            continue
        group = rates.xs(area, level=0)
        limits = sorted(group.index, key=lambda v: int(v))
        axis.plot(limits, group.loc[limits, "ksi_rate"], marker="o", label=name)
    axis.set_xlabel("Speed limit (mph)")
    axis.set_ylabel("KSI share of collisions")
    axis.set_title("KSI rate by speed limit and area")
    axis.legend()
    _save(figure, path, dpi)


def run(
    *,
    processed_path: Path,
    metrics_path: Path,
    figures_dir: Path,
    config: EdaConfig,
    splits: Splits,
    adoption: Adoption,
) -> dict[str, Any]:
    """Compute the EDA tables, write the metrics JSON and the five figures.

    Args:
        processed_path: The processed collision table.
        metrics_path: Where the numbers go.
        figures_dir: Where the figures go.
        config: EDA settings.
        splits: Split definition; only development years are read.
        adoption: Each ``police_force`` code's force and adoption month (DfT Table 2).

    Returns:
        The metrics written to ``metrics_path``.
    """
    years = development_years(splits)
    frame = pd.read_parquet(processed_path, filters=[("collision_year", "in", list(years))])
    if set(frame["collision_year"]) - set(years):
        raise RuntimeError("a non-development year reached the EDA")
    frame = with_regime(frame, adoption)
    population = frame[frame["in_population"]]
    rows = rows_per_year(frame)
    per_year = label_rates(population, "collision_year")
    forces = force_years(population, adoption, config)
    regimes = label_rates(population, ["collision_year", "regime"])
    conditions = {
        column: _records(condition_rates(population, column)) for column in config.condition_columns
    }
    severity_share = (
        (population["regime"] == SEVERITY_BASED).groupby(population["collision_year"]).mean()
    )
    months = switch_months(population, adoption, years, config)
    metrics: dict[str, Any] = {
        "development_years": list(years),
        "rows_per_year": _records(rows),
        "population_rates_per_year": _records(per_year),
        "population_rates_pooled": _records(label_rates(population.assign(all="all"), "all")),
        "self_completion_vs_other": _records(self_completion_comparison(frame)),
        "rates_by_record_injury_based_flag": _records(
            label_rates(population, ["collision_year", "injury_based"])
        ),
        "rates_by_regime": _records(regimes),
        "severity_based_population_share": {
            str(year): float(share) for year, share in severity_share.items()
        },
        "force_adoption_counts": {
            str(k): int(v) for k, v in force_adoption(adoption, years).value_counts().items()
        },
        "force_years": _records(forces),
        "regime_disagreements": _records(regime_disagreements(forces)),
        "switch_months": _records(months),
        "switch_month_mismatches": _records(month_mismatches(months)),
        "rates_by_adoption_group": _records(rates_by_adoption_group(population, adoption, years)),
        "new_format_missing_share": _records(new_format_coverage(frame, config.new_format_columns)),
        "new_format_missing_rows": _records(
            new_format_coverage(frame, config.new_format_columns, count=True)
        ),
        "rates_by_condition": conditions,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n")
    logger.info("Wrote %s", metrics_path)

    dpi = config.figure_dpi
    plot_rows_per_year(rows, figures_dir / "eda_1_rows_per_year.png", dpi)
    plot_ksi_rate_per_year(per_year, figures_dir / "eda_2_ksi_rate_per_year.png", dpi)
    plot_force_rates(
        forces, figures_dir / "eda_3_force_years.png", dpi, config.min_group_collisions
    )
    plot_regime_rates(regimes, figures_dir / "eda_4_reporting_regime.png", dpi)
    plot_speed_and_area(
        population, figures_dir / "eda_5_speed_and_area.png", dpi, config.min_group_collisions
    )
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_PATH)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--figures", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument(
        "--reporting-systems", type=Path, default=reporting_systems.DEFAULT_TABLE_PATH
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    systems = reporting_systems.load_config()
    adoption = reporting_systems.adoption_by_force_code(
        reporting_systems.read_table(systems, args.reporting_systems),
        read_codebook(DEFAULT_RAW_DIR / DATA_GUIDE_FILENAME),
        systems,
    )
    run(
        processed_path=args.processed,
        metrics_path=args.metrics,
        figures_dir=args.figures,
        config=load_config(),
        splits=load_params().splits,
        adoption=adoption,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
