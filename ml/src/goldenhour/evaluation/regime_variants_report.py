"""The table of S3 and S4a: the ``report_regime_variants`` stage.

Issue #61, ADR-0025. The table ``reports/tables/lightgbm_regime_variants.md`` is written from
``reports/metrics/lightgbm_regime_variants.json`` alone, so a change here refits nothing. It gives
both variants' comparison with the primary model on the validation year, the other metrics of
protocol §6, the collisions whose regime S4a changes, the frozen calibrators and thresholds, and
the limitations the protocol requires with these results. Two variants need no figure.

Run with ``python -m goldenhour.evaluation.regime_variants_report``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from goldenhour.evaluation import suite
from goldenhour.evaluation.ablation import PRIMARY
from goldenhour.evaluation.borderline_report import CALIBRATED, METHODS
from goldenhour.evaluation.decision_curve_report import TABLE_STEP
from goldenhour.evaluation.lightgbm_validation import LOG_LOSS_DECIMALS
from goldenhour.evaluation.regime_variants import (
    DEFAULT_METRICS_PATH,
    DIFFERENCE,
    FLAG_MONTHS,
    REPO_ROOT,
    WITHOUT_REGIME,
)
from goldenhour.evaluation.stability_report import (
    DIFFERENCE_DECIMALS,
    _columns,
    _interval,
    _number,
    _years,
)
from goldenhour.evaluation.validation import DECIMALS

logger = logging.getLogger(__name__)

DEFAULT_TABLE_PATH = REPO_ROOT / "reports" / "tables" / "lightgbm_regime_variants.md"
LABELS = {
    WITHOUT_REGIME: "S3, without the regime",
    FLAG_MONTHS: "S4a, flag-derived switch months",
}
"""Each variant's name in the table."""


def _value(value: float | None) -> str:
    """A point estimate, or ``undefined`` for a metric of constant probabilities (ADR-0013).

    It has a difference's decimals, so that three close models can be compared.
    """
    return "undefined" if value is None else _number(value, DIFFERENCE_DECIMALS)


def _models(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The primary model's entry, then each variant's, in the table's order."""
    return [payload[PRIMARY], *(payload["variants"][name] for name in LABELS)]


def _header(first: str) -> list[str]:
    """The head of a table with one column per model."""
    names = ["The primary model", *LABELS.values()]
    return [f"| {first} | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]


def _comparison(payload: Mapping[str, Any]) -> list[str]:
    """The five ranking metrics of each model, and each variant's difference from the primary."""
    columns = _columns(payload)
    variants = payload["variants"]
    rows = [("The primary model", payload[PRIMARY]["metrics"], DECIMALS)]
    rows += [(label, variants[name]["metrics"], DECIMALS) for name, label in LABELS.items()]
    rows += [
        (
            f"{label.split(',')[0]} minus the primary",
            variants[name][DIFFERENCE],
            DIFFERENCE_DECIMALS,
        )
        for name, label in LABELS.items()
    ]
    return [
        "| Model | " + " | ".join(columns.values()) + " |",
        "|---|" + "---|" * len(columns),
        *(
            f"| {label} | " + " | ".join(_interval(values[key], decimals) for key in columns) + " |"
            for label, values, decimals in rows
        ),
    ]


def _estimates(payload: Mapping[str, Any]) -> list[str]:
    """The other §6 metrics, one row each: precision, then calibrated, then before calibration."""
    models = _models(payload)
    budgets = [suite.budget_name(budget) for budget in payload["budgets"]]
    rows = [
        (f"Precision at {budget}%", "point_estimates", f"precision_at_{budget}")
        for budget in budgets
    ]
    rows += [(label, "point_estimates", key) for key, label in CALIBRATED.items()]
    rows += [
        (f"{label}, before calibration", "before_calibration", key)
        for key, label in CALIBRATED.items()
    ]
    return [
        *_header("Metric"),
        *(
            f"| {label} | " + " | ".join(_value(model[part][key]) for model in models) + " |"
            for label, part, key in rows
        ),
    ]


def _calibration_curves(payload: Mapping[str, Any]) -> list[str]:
    """Each model's mean prediction and observed KSI rate in each bin of its own predictions."""
    curves = [model["calibration_curve"] for model in _models(payload)]
    return [
        *_header("Bin"),
        *(
            f"| {index + 1} | "
            + " | ".join(
                f"{_number(curve['predicted'][index])} / {_number(curve['observed'][index])}"
                if index < len(curve["count"])
                else "none"
                for curve in curves
            )
            + " |"
            for index in range(max(len(curve["count"]) for curve in curves))
        ),
    ]


def _decision_curves(payload: Mapping[str, Any]) -> list[str]:
    """Each model's net benefit at every fifth threshold of the protocol's grid."""
    grid, models = payload["decision_thresholds"], _models(payload)
    return [
        *_header("Threshold"),
        *(
            f"| {grid[index]:.0%} | "
            + " | ".join(
                _number(model["net_benefit"][index], DIFFERENCE_DECIMALS) for model in models
            )
            + " |"
            for index in range(0, len(grid), TABLE_STEP)
        ),
    ]


def _changes(payload: Mapping[str, Any]) -> list[str]:
    """The four forces' months, and the collisions whose regime they change."""
    changes = payload["flag_switch_months"]
    parts = ("train_collisions", "validation_collisions")
    totals = [sum(entry[part] for entry in changes.values()) for part in parts]
    return [
        "| Force | DfT's date | Flag-derived switch month | "
        f"{_years(payload['train_years'])} | {payload['year']} |",
        "|---|---|---|---|---|",
        *(
            f"| {force} | {entry['dft_month']} | {entry['flag_switch_month']} | "
            + " | ".join(f"{entry[part]:,}" for part in parts)
            + " |"
            for force, entry in changes.items()
        ),
        "| All | | | " + " | ".join(f"{total:,}" for total in totals) + " |",
    ]


def _calibrators(payload: Mapping[str, Any]) -> list[str]:
    """Each variant's calibrator, in a sentence, then the thresholds."""
    lines = []
    for name, label in LABELS.items():
        calibration = payload["variants"][name]["calibration"]
        chosen = calibration["method"]
        (other,) = (method for method in METHODS if method != chosen)
        lines.append(
            f"* {label}: {METHODS[chosen]}, whose pooled cross-fitted log loss was "
            f"{_number(calibration[f'{chosen}_log_loss'], LOG_LOSS_DECIMALS)}, against "
            f"{_number(calibration[f'{other}_log_loss'], LOG_LOSS_DECIMALS)} for {METHODS[other]}."
        )
    lines += [
        "",
        "| Model | Alert budget | Cut-off | Collisions at it | Tied fraction |",
        "|---|---|---|---|---|",
        *(
            f"| {label} | {budget}% | {_number(cut['score'])} | {cut['collisions_at_cutoff']:,} | "
            f"{_number(cut['tied_fraction'])} |"
            for name, label in LABELS.items()
            for budget, cut in payload["variants"][name]["thresholds"].items()
        ),
    ]
    return lines


def table_of(payload: Mapping[str, Any]) -> str:
    """The table in Markdown, generated from the metrics file alone.

    Args:
        payload: The ``regime_variants_lightgbm`` stage's output.

    Returns:
        The table.
    """
    configuration, bootstrap = payload["configuration"], payload["bootstrap"]
    level = round(bootstrap["confidence"] * 100)
    year, train = payload["year"], _years(payload["train_years"])
    levels = payload["priority_levels"]
    rescored = {
        force: entry["validation_collisions"]
        for force, entry in payload["flag_switch_months"].items()
        if entry["validation_collisions"]
    }
    lines = [
        f"# S3 and S4a: how much the reporting-regime feature matters, on {year}",
        "",
        "Generated by `python -m goldenhour.evaluation.regime_variants_report` from "
        "`reports/metrics/lightgbm_regime_variants.json`; do not edit by hand.",
        "",
        "Recorded KSI reflects both how severe a collision was and how its police force records "
        "severity (protocol §3). The primary model is told which reporting system was in force, "
        "by DfT's published dates: the `reporting_regime` feature. These two pre-specified "
        "sensitivity analyses change that feature alone (issue #61, ADR-0025):",
        "",
        "* **S3** leaves the feature out.",
        "* **S4a** builds it from the flag-derived switch month of four forces whose DfT date "
        "disagrees with the records, and from DfT's date for every other force.",
        "",
        "Both have the primary LightGBM's frozen configuration (trial "
        f"{configuration['trial']}, {configuration['rounds']} rounds, "
        f"{configuration['weighting']}, seed {configuration['seed']}): nothing was tuned again. "
        f"They are fitted on {train}'s {payload['train_collisions']:,} collisions and scored on "
        f"{year}'s {payload['collisions']:,}, of which {payload['ksi']:,} KSI "
        f"({payload['ksi'] / payload['collisions']:.1%}). They ran after the primary model, its "
        "calibrator and its thresholds were frozen, and changed none of them.",
        "",
        f"## Against the primary model on {year} (uncalibrated scores)",
        "",
        f"Intervals are {level}% percentile bootstrap intervals ({bootstrap['resamples']:,} "
        f"resamples of {year}'s collisions, seed {bootstrap['seed']}); the differences are paired, "
        "on the primary model's resamples.",
        "",
        *_comparison(payload),
        "",
        "## The protocol's other metrics (point estimates)",
        "",
        "Precision uses the uncalibrated scores, like recall. The rows from the Brier score to ECE "
        "use the cross-fitted calibrated predictions, and the last five the scores before "
        "calibration.",
        "",
        *_estimates(payload),
        "",
        "Platt scaling fits an intercept and a slope on logit(p), so where it was chosen, the "
        "calibrated intercept and slope are close to 0 and 1 by construction. ECE is a mean of "
        "absolute gaps, so sampling noise only adds to it.",
        "",
        "### Calibration curve",
        "",
        "Mean predicted risk / observed KSI rate, in equal-frequency bins of each model's "
        "cross-fitted calibrated predictions, lowest risk first. Equal predictions share a bin, so "
        "a model can have fewer bins (`none`).",
        "",
        *_calibration_curves(payload),
        "",
        "### Decision curve",
        "",
        "Net benefit of prioritising a collision when its cross-fitted calibrated risk is at least "
        "the threshold, at every fifth threshold; the metrics file has them all. The rule "
        "heuristic, treat-all and treat-none do not depend on these models: they are in "
        "`reports/tables/lightgbm_decision_curve.md`.",
        "",
        *_decision_curves(payload),
        "",
        "## The collisions whose regime S4a changes",
        "",
        *_changes(payload),
        "",
        "The months are flag-derived switch months, never verified adoption dates. Their limits "
        "(protocol §3):",
        "",
        "* Such a month is the one from which most of the force's records carry the injury-based "
        "flag. The force need not have adopted its system that month: a roll-out can be gradual, "
        "and records can be entered late.",
        "* The majority threshold, 0.5, is a convention, fixed before any model.",
        "* The resolution is one month.",
        "* Only these four forces are corrected. Every other force keeps DfT's date, which DfT "
        "calls indicative.",
        "* All four months precede 2024. In the test year S4a and the primary model will receive "
        "the same inputs, so S4a will show only what training with these months changes.",
        "",
        "## Calibrators and thresholds, frozen for the test run",
        "",
        f"Each model's calibrator was chosen on {year} by ADR-0013's rule, then refit on all of "
        "it:",
        "",
        *_calibrators(payload),
        "",
        "Each cut-off is on the refit calibrator's risk and flags its budget's share of the year "
        "by construction (ADR-0021). Priority levels: P1 above the "
        f"{levels['P1']}% cut-off, P2 above the {levels['P2']}% cut-off and not P1, P3 the rest.",
        "",
        "How to read these results:",
        "",
        "* S3 does not remove recording practice from the model. The police force stays among its "
        "features, and it tells the model most of the regime. S3 shows what the feature adds "
        "beside the force.",
        "* A gain against recorded KSI is not automatically a better identification of severe "
        "injuries: predicting how a force records severity raises these metrics too.",
        "* The configuration was tuned with the regime feature by DfT's dates and is not tuned "
        "again (protocol §3 for S4a, ADR-0025 for S3), so each difference is the change at the "
        "primary's configuration.",
        f"* The primary's class weighting was chosen on {year} (ADR-0019), with the feature by "
        "DfT's dates, and both variants inherit it. This can tilt every comparison slightly "
        "towards the primary model.",
        f"* The calibrators and thresholds were chosen on {year}, as the primary model's were, so "
        f"the calibrated results on {year} are slightly optimistic.",
        f"* S4a also changes the inputs of {sum(rescored.values()):,} collisions of {year} "
        f"({', '.join(rescored)}), and the month that changes them comes from {year}'s own "
        "records. Its comparison therefore mixes what training with the months changes with what "
        "these inputs change.",
        "* The comparisons are descriptive, without a significance claim (protocol §7). The "
        "intervals resample collisions only, hold the fitted models fixed, and ignore clustering "
        "by police force and over time, so they are likely too narrow.",
        "* Neither analysis changes the primary model or any development decision. Both frozen "
        "models are scored on 2024 only in the single test run, and S3 on 2025 too (protocol "
        "§10).",
    ]
    return "\n".join(lines) + "\n"


def run(
    *, metrics_path: Path = DEFAULT_METRICS_PATH, table_path: Path = DEFAULT_TABLE_PATH
) -> Path:
    """Write the table from the stage's metrics file.

    Args:
        metrics_path: The ``regime_variants_lightgbm`` stage's output.
        table_path: Where to write the table.

    Returns:
        The table's path.
    """
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(table_of(payload), encoding="utf-8", newline="\n")
    logger.info("Wrote %s", table_path)
    return table_path


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``report_regime_variants`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
