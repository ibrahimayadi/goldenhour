"""The table of the key secondary analysis: the ``report_key_secondary`` stage.

Issue #61, ADR-0025. The table ``reports/tables/lightgbm_key_secondary.md`` is written from two
files alone, so a change here computes no result again:

* ``reports/metrics/lightgbm_key_secondary.json``: the primary comparison among injury-based
  collisions, and on the whole year;
* ``reports/metrics/lightgbm_subgroups.json``: S1, the primary model in each reporting regime,
  computed in issue #18 and shown beside it.

One comparison needs no figure.

Run with ``python -m goldenhour.evaluation.key_secondary_report``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from goldenhour.evaluation import suite
from goldenhour.evaluation.key_secondary import (
    BASELINE,
    DEFAULT_METRICS_PATH,
    DIFFERENCE,
    INJURY_BASED,
    MODEL,
    REGIME,
    REPO_ROOT,
    WHOLE_YEAR,
)
from goldenhour.evaluation.lightgbm_validation import StageError
from goldenhour.evaluation.stability_report import DIFFERENCE_DECIMALS, _interval
from goldenhour.evaluation.subgroups import ALERT_RATE
from goldenhour.evaluation.subgroups import DEFAULT_METRICS_PATH as SUBGROUPS_METRICS_PATH
from goldenhour.evaluation.validation import DECIMALS

logger = logging.getLogger(__name__)

DEFAULT_TABLE_PATH = REPO_ROOT / "reports" / "tables" / "lightgbm_key_secondary.md"


def regimes(payload: Mapping[str, Any], subgroups: Mapping[str, Any]) -> dict[str, Any]:
    """S1: the primary model in each reporting regime, checked to be of the same collisions.

    Args:
        payload: The ``key_secondary_lightgbm`` stage's output.
        subgroups: The ``subgroups_lightgbm`` stage's output.

    Returns:
        S1's groups, by name.

    Raises:
        StageError: If S1 is of another year, or its injury-based group is not the one compared.
    """
    groups: dict[str, Any] = subgroups["dimensions"][REGIME]["groups"]
    sizes = ("collisions", "ksi")
    found = [subgroups["year"], *(groups[INJURY_BASED][size] for size in sizes)]
    if found != [payload["year"], *(payload[INJURY_BASED][size] for size in sizes)]:
        raise StageError("S1's injury-based group is not the one compared: rerun")
    return groups


def _comparison(payload: Mapping[str, Any]) -> list[str]:
    """The primary comparison among injury-based collisions, and on the whole year."""
    budget = suite.budget_name(payload["primary_alert_budget"])
    rows = {
        INJURY_BASED: "Injury-based periods only",
        WHOLE_YEAR: f"All of {payload['year']} (the primary comparison)",
    }
    return [
        f"| Collisions | Number | KSI rate | LightGBM, recall at {budget}% | "
        f"Rule heuristic, recall at {budget}% | Difference |",
        "|---|---|---|---|---|---|",
        *(
            f"| {label} | {payload[key]['collisions']:,} | {payload[key]['ksi_rate']:.1%} | "
            f"{_interval(payload[key][MODEL], DECIMALS)} | "
            f"{_interval(payload[key][BASELINE], DECIMALS)} | "
            f"{_interval(payload[key][DIFFERENCE], DIFFERENCE_DECIMALS)} |"
            for key, label in rows.items()
        ),
    ]


def _regimes(groups: Mapping[str, Any], budget: str) -> list[str]:
    """S1's metrics, one column per regime."""
    metrics = {
        "pr_auc": "PR-AUC",
        "roc_auc": "ROC-AUC",
        ALERT_RATE: f"Alert rate at the year's {budget}% cut-off",
        "calibration_intercept": "Calibration intercept",
        "calibration_slope": "Calibration slope",
        "ece": "ECE",
    }
    columns = list(groups.values())
    return [
        "| Metric | " + " | ".join(group["label"] for group in columns) + " |",
        "|---|" + "---|" * len(columns),
        "| Collisions | " + " | ".join(f"{group['collisions']:,}" for group in columns) + " |",
        "| KSI rate | " + " | ".join(f"{group['ksi_rate']:.1%}" for group in columns) + " |",
        *(
            f"| {label} | "
            + " | ".join(_interval(group["metrics"][name], DECIMALS) for group in columns)
            + " |"
            for name, label in metrics.items()
        ),
    ]


def table_of(payload: Mapping[str, Any], subgroups: Mapping[str, Any]) -> str:
    """The table in Markdown, generated from the two metrics files alone.

    Args:
        payload: The ``key_secondary_lightgbm`` stage's output.
        subgroups: The ``subgroups_lightgbm`` stage's output, for S1.

    Returns:
        The table.

    Raises:
        StageError: If the two files are not of the same collisions.
    """
    groups = regimes(payload, subgroups)
    year, bootstrap, share = payload["year"], payload["bootstrap"], payload["primary_alert_budget"]
    level, budget = round(bootstrap["confidence"] * 100), suite.budget_name(share)
    group, whole = payload[INJURY_BASED], payload[WHOLE_YEAR]
    lines = [
        f"# LightGBM against the rule heuristic among injury-based collisions, {year}",
        "",
        "Generated by `python -m goldenhour.evaluation.key_secondary_report` from "
        "`reports/metrics/lightgbm_key_secondary.json` and "
        "`reports/metrics/lightgbm_subgroups.json`; do not edit by hand.",
        "",
        "Recorded KSI reflects both how severe a collision was and how its police force records "
        "severity (protocol §3), so a model could gain by predicting which forces record more "
        "KSI. This is the protocol's **key secondary analysis** (issue #61, ADR-0025): the primary "
        f"comparison, LightGBM minus the rule heuristic in KSI recall at the {budget}% alert "
        "budget, among the collisions in injury-based periods only. There the recorded label is "
        "almost exactly DfT's adjusted one, so an advantage cannot come from telling the two "
        "kinds of recording system apart.",
        "",
        "## The comparison",
        "",
        f"Each model flags the top {budget}% of the collisions in the row by its own uncalibrated "
        f"score. Intervals are {level}% percentile bootstrap intervals "
        f"({bootstrap['resamples']:,} resamples of the row's collisions, seed "
        f"{bootstrap['seed']}); the differences are paired.",
        "",
        *_comparison(payload),
        "",
        "## Beside it: the primary model in each reporting regime (S1)",
        "",
        "Copied from the subgroup analysis of issue #18 "
        "(`reports/tables/lightgbm_subgroups.md`), whose resamples, alert cut-off and ECE "
        "bins are the whole year's.",
        "",
        *_regimes(groups, budget),
        "",
        "How to read these results:",
        "",
        "* The comparison is descriptive, without a significance claim (protocol §7). The one that "
        "decides whether the model beats the heuristic is on the 2024 test year, once.",
        "* A gain against recorded KSI is not automatically a better identification of severe "
        "injuries. This analysis removes the difference between the two kinds of recording "
        "system. Forces with the same kind of system may still record differently, and the police "
        "force stays among the model's features.",
        f"* The two rows' recalls are not on the same scale. Flagging {budget}% can reach at most "
        f"{share / group['ksi_rate']:.1%} of the KSI collisions in the injury-based periods, and "
        f"{share / whole['ksi_rate']:.1%} in the whole year, because their KSI rates differ.",
        "* The rows overlap: the injury-based collisions are part of the whole year. The "
        "difference between the rows has no interval here.",
        "* The periods follow DfT's adoption dates, which DfT calls indicative (ADR-0010).",
        f"* The {year} results are slightly optimistic for LightGBM: its class weighting was "
        "chosen on this year (ADR-0019).",
        "* The intervals resample collisions only, hold the fitted model fixed, and ignore "
        "clustering by police force and over time, so they are likely too narrow.",
        "* Nothing here changes the primary model or any development decision.",
    ]
    return "\n".join(lines) + "\n"


def run(
    *,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    subgroups_path: Path = SUBGROUPS_METRICS_PATH,
    table_path: Path = DEFAULT_TABLE_PATH,
) -> Path:
    """Write the table from the two stages' metrics files.

    Args:
        metrics_path: The ``key_secondary_lightgbm`` stage's output.
        subgroups_path: The ``subgroups_lightgbm`` stage's output.
        table_path: Where to write the table.

    Returns:
        The table's path.
    """
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    subgroups = json.loads(subgroups_path.read_text(encoding="utf-8"))
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(table_of(payload, subgroups), encoding="utf-8", newline="\n")
    logger.info("Wrote %s", table_path)
    return table_path


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``report_key_secondary`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
