"""Exploratory data analysis of the development years (issue #6).

Anything that involves the label is computed on the **development years** only: the training and
validation years of ``params.yaml`` (2019-2023). Those are the only outcomes allowed to inform
decisions such as the label ADR and the evaluation protocol. The drift year (2025) is not used
here, and the sealed test year (2024) was never downloaded (ADR-0005).

The logic lives here; ``notebooks/01_eda.ipynb`` only calls it. Every number goes to
``reports/metrics/eda.json`` and every figure to ``reports/figures/``.

Run with ``python -m goldenhour.eda`` (the DVC ``eda`` stage).
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict, Field

from goldenhour.data.codebook import Codebook, read_codebook
from goldenhour.data.download import DATA_GUIDE_FILENAME, DEFAULT_RAW_DIR
from goldenhour.params import DEFAULT_PARAMS_PATH, Splits, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "eda.yaml"
DEFAULT_PROCESSED_PATH = REPO_ROOT / "data" / "processed" / "collisions.parquet"
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "eda.json"
DEFAULT_FIGURES_DIR = REPO_ROOT / "reports" / "figures"
MISSING_CODE = "-1"


class EdaConfig(BaseModel):
    """``ml/configs/eda.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    injury_based_majority: float = Field(gt=0.0, lt=1.0)
    """A force-year counts as injury-based when at least this share of its records is."""
    min_group_collisions: int = Field(gt=0)
    """Groups smaller than this are not plotted."""
    new_format_columns: tuple[str, ...]
    """2024-format columns whose coverage of earlier years is measured."""
    condition_columns: tuple[str, ...]
    """Columns whose KSI rate by code is tabulated."""
    figure_dpi: int = Field(gt=0)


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
    """Collisions per year: all, self-completion reports, and the modelling population."""
    grouped = frame.groupby("collision_year")["self_completion_report"]
    out = pd.DataFrame({"all": grouped.size(), "self_completion": grouped.sum().astype("int64")})
    out["population"] = out["all"] - out["self_completion"]
    out["self_completion_share"] = out["self_completion"] / out["all"]
    return out


def label_rates(frame: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Observed KSI, adjusted KSI and fatal rates, and counts, per group."""
    grouped = frame.groupby(by)
    return pd.DataFrame(
        {
            "collisions": grouped.size(),
            "ksi_rate": grouped["ksi"].mean(),
            "ksi_adjusted_rate": grouped["ksi_adjusted"].mean().astype("float64"),
            "fatal_rate": grouped["fatal"].mean(),
            "injury_based_share": grouped["injury_based"].mean(),
        }
    )


def self_completion_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """KSI rates of self-completion reports against the population, per year (ADR-0008)."""
    return label_rates(frame, ["collision_year", "self_completion_report"])


def force_years(population: pd.DataFrame, config: EdaConfig) -> pd.DataFrame:
    """Per police force and year: rates, injury-based share and the force-year's regime."""
    table = label_rates(population, ["police_force", "collision_year"])
    table["regime"] = (table["injury_based_share"] >= config.injury_based_majority).map(
        {True: "injury-based", False: "severity-based"}
    )
    return table


def force_adoption(table: pd.DataFrame) -> pd.Series:
    """Classify each force over the development years: always, never or switched injury-based."""
    regimes = table["regime"].unstack("collision_year")

    def classify(row: pd.Series) -> str:
        values = set(row.dropna())
        if values == {"injury-based"}:
            return "always injury-based"
        if values == {"severity-based"}:
            return "never injury-based"
        return "switched"

    return regimes.apply(classify, axis=1).rename("adoption")


def regime_rates(population: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Rates per year by the force-year regime (the reporting-system finding)."""
    regime = table["regime"].rename("regime")
    joined = population.join(regime, on=["police_force", "collision_year"])
    return label_rates(joined, ["collision_year", "regime"])


def _missing_share(series: pd.Series) -> float:
    return float((series == MISSING_CODE).mean())


def new_format_coverage(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Share of rows per year whose 2024-format column holds the missing code -1."""
    present = [c for c in columns if c in frame.columns]
    return frame.groupby("collision_year")[present].agg(_missing_share)


def condition_rates(population: pd.DataFrame, column: str) -> pd.DataFrame:
    """KSI rates by the codes of one condition column."""
    return label_rates(population, column)


def _records(table: pd.DataFrame) -> list[dict[str, Any]]:
    flat = table.reset_index()
    return [
        {str(k): (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
        for row in flat.to_dict(orient="records")
    ]


def _label(codebook: Codebook | None, table: str, column: str, code: object) -> str:
    if codebook is None:
        return str(code)
    return codebook.field(table, column).codes.get(str(code), str(code))


def _save(figure: Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=dpi)
    plt.close(figure)
    logger.info("Wrote %s", path)


def plot_rows_per_year(rows: pd.DataFrame, path: Path, dpi: int) -> None:
    """Figure 1: collisions per year, population and self-completion reports."""
    figure, axis = plt.subplots(figsize=(7, 4))
    years = [str(y) for y in rows.index]
    axis.bar(years, rows["population"], label="Population (police told at the time)")
    axis.bar(
        years, rows["self_completion"], bottom=rows["population"], label="Self-completion reports"
    )
    axis.set_ylabel("Reported collisions")
    axis.set_title("Collisions per year, development years")
    axis.legend()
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
    """Figure 3: observed KSI rate against the injury-based share, one point per force-year."""
    shown = table[table["collisions"] >= min_collisions]
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(shown["injury_based_share"], shown["ksi_rate"], s=14, alpha=0.6, label="Observed")
    axis.scatter(
        shown["injury_based_share"],
        shown["ksi_adjusted_rate"],
        s=14,
        alpha=0.6,
        marker="x",
        label="DfT severity-adjusted",
    )
    axis.set_xlabel("Share of the force-year's records with injury-based severity")
    axis.set_ylabel("KSI share of collisions")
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
    axis.set_title("KSI rate by the force-year's reporting regime")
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
    codebook: Codebook | None,
) -> dict[str, Any]:
    """Compute the EDA tables, write the metrics JSON and the five figures.

    Args:
        processed_path: The processed collision table.
        metrics_path: Where the numbers go.
        figures_dir: Where the figures go.
        config: EDA settings.
        splits: Split definition; only development years are read.
        codebook: For readable police-force names (optional).

    Returns:
        The metrics written to ``metrics_path``.
    """
    years = development_years(splits)
    frame = pd.read_parquet(processed_path, filters=[("collision_year", "in", list(years))])
    if set(frame["collision_year"]) - set(years):
        raise RuntimeError("a non-development year reached the EDA")
    population = frame[~frame["self_completion_report"]]
    rows = rows_per_year(frame)
    per_year = label_rates(population, "collision_year")
    forces = force_years(population, config)
    adoption = force_adoption(forces)
    regimes = regime_rates(population, forces)
    record_level = label_rates(population, ["collision_year", "injury_based"])
    conditions = {
        column: _records(condition_rates(population, column)) for column in config.condition_columns
    }

    force_table = forces.reset_index()
    force_table["police_force_name"] = [
        _label(codebook, "collision", "police_force", code) for code in force_table["police_force"]
    ]
    metrics: dict[str, Any] = {
        "development_years": list(years),
        "rows_per_year": _records(rows),
        "population_rates_per_year": _records(per_year),
        "population_rates_pooled": _records(label_rates(population.assign(all="all"), "all")),
        "self_completion_vs_population": _records(self_completion_comparison(frame)),
        "rates_by_record_injury_based": _records(record_level),
        "rates_by_force_year_regime": _records(regimes),
        "force_adoption_counts": {str(k): int(v) for k, v in adoption.value_counts().items()},
        "force_years": _records(force_table.set_index(["police_force", "collision_year"])),
        "new_format_missing_share": _records(new_format_coverage(frame, config.new_format_columns)),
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
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        processed_path=args.processed,
        metrics_path=args.metrics,
        figures_dir=args.figures,
        config=load_config(),
        splits=load_params().splits,
        codebook=read_codebook(DEFAULT_RAW_DIR / DATA_GUIDE_FILENAME),
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
