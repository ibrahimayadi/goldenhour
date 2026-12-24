"""The table of S2: the ``report_adjusted_labels`` stage.

Issue #61, ADR-0025. The table ``reports/tables/lightgbm_adjusted_labels.md`` is written from
``reports/metrics/lightgbm_adjusted_labels.json`` alone, so a change here refits nothing. It opens
with the caveat protocol §3 requires with every S2 result, then compares S2 with the primary model
against both labels.

Run with ``python -m goldenhour.evaluation.adjusted_labels_report``.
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
from goldenhour.evaluation.adjusted_labels import (
    ADJUSTED,
    DEFAULT_METRICS_PATH,
    DIFFERENCE,
    RECORDED,
    REPO_ROOT,
    S2,
)
from goldenhour.evaluation.borderline_report import CALIBRATED, METHODS
from goldenhour.evaluation.decision_curve_report import TABLE_STEP
from goldenhour.evaluation.lightgbm_validation import LOG_LOSS_DECIMALS
from goldenhour.evaluation.stability_report import (
    DIFFERENCE_DECIMALS,
    _columns,
    _interval,
    _number,
    _years,
)
from goldenhour.evaluation.validation import DECIMALS

logger = logging.getLogger(__name__)

DEFAULT_TABLE_PATH = REPO_ROOT / "reports" / "tables" / "lightgbm_adjusted_labels.md"
MODELS = {PRIMARY: "The primary model", S2: "S2"}
"""Each model's name in the table."""
LABELS = {RECORDED: "recorded label", ADJUSTED: "adjusted label"}
REFERENCES = {"heuristic": 'Rule heuristic ("score >= 1")', "treat_all": "Treat all"}
"""The decision curve's reference strategies; treating none is 0 everywhere."""


def _entries(payload: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Both models against each label, by column heading, in the tables' order."""
    return {
        f"{model}, {label}": payload["labels"][label_key][model_key]
        for label_key, label in LABELS.items()
        for model_key, model in MODELS.items()
    }


def _header(first: str, columns: Sequence[str]) -> list[str]:
    return [f"| {first} | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]


def _comparison(payload: Mapping[str, Any], label: str) -> list[str]:
    """The five ranking metrics of both models against one label, and S2's difference."""
    columns = _columns(payload)
    entry = payload["labels"][label]
    rows = [
        *((name, entry[model]["metrics"], DECIMALS) for model, name in MODELS.items()),
        ("S2 minus the primary", entry[S2][DIFFERENCE], DIFFERENCE_DECIMALS),
    ]
    return [
        *_header("Model", list(columns.values())),
        *(
            f"| {name} | " + " | ".join(_interval(values[key], decimals) for key in columns) + " |"
            for name, values, decimals in rows
        ),
    ]


def _estimates(payload: Mapping[str, Any]) -> list[str]:
    """The other §6 metrics: precision, then calibrated, then before calibration."""
    entries = _entries(payload)
    rows = [
        (f"Precision at {budget}%", "point_estimates", f"precision_at_{budget}")
        for budget in (suite.budget_name(value) for value in payload["budgets"])
    ]
    rows += [(label, "point_estimates", key) for key, label in CALIBRATED.items()]
    rows += [
        (f"{label}, before calibration", "before_calibration", key)
        for key, label in CALIBRATED.items()
    ]
    return [
        *_header("Metric", list(entries)),
        *(
            f"| {label} | "
            + " | ".join(
                _number(entry[part][key], DIFFERENCE_DECIMALS) for entry in entries.values()
            )
            + " |"
            for label, part, key in rows
        ),
    ]


def _calibration_curves(payload: Mapping[str, Any]) -> list[str]:
    """Each bin's mean prediction and observed rate, for both models against each label."""
    entries = _entries(payload)
    curves = [entry["calibration_curve"] for entry in entries.values()]
    return [
        *_header("Bin", list(entries)),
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


def _decision_curves(payload: Mapping[str, Any], label: str) -> list[str]:
    """Net benefit against one label, at every fifth threshold: both models, then the references."""
    grid, entry = payload["decision_thresholds"], payload["labels"][label]
    reference = payload["reference_net_benefit"][label]
    curves = {
        **{name: entry[model]["net_benefit"] for model, name in MODELS.items()},
        **{name: reference[strategy] for strategy, name in REFERENCES.items()},
    }
    return [
        *_header("Threshold", list(curves)),
        *(
            f"| {grid[index]:.0%} | "
            + " | ".join(_number(curve[index], DIFFERENCE_DECIMALS) for curve in curves.values())
            + " |"
            for index in range(0, len(grid), TABLE_STEP)
        ),
    ]


def _calibrators(payload: Mapping[str, Any]) -> list[str]:
    """Each model's calibrator and the label it was fitted to, in a sentence."""
    lines = []
    for model, name in MODELS.items():
        calibration = payload["calibration"][model]
        chosen = calibration["method"]
        (other,) = (method for method in METHODS if method != chosen)
        lines.append(
            f"* {name}, fitted to the {LABELS[calibration['fitted_to']]}: {METHODS[chosen]}, whose "
            "pooled cross-fitted log loss was "
            f"{_number(calibration[f'{chosen}_log_loss'], LOG_LOSS_DECIMALS)}, against "
            f"{_number(calibration[f'{other}_log_loss'], LOG_LOSS_DECIMALS)} for {METHODS[other]}."
        )
    return lines


def _labels(payload: Mapping[str, Any]) -> list[str]:
    """How much KSI each label counts, and how many adjusted labels are not 0 or 1."""
    ksi, fractional = payload["ksi"], payload["fractional_labels"]
    sizes = {"train": payload["train_collisions"], "validation": payload["collisions"]}
    names = {"train": _years(payload["train_years"]), "validation": str(payload["year"])}
    return [
        "| Years | Collisions | Recorded KSI | Adjusted KSI | Adjusted label between 0 and 1 |",
        "|---|---|---|---|---|",
        *(
            f"| {names[part]} | {size:,} | {ksi[RECORDED][part]:,.0f} "
            f"({ksi[RECORDED][part] / size:.1%}) | {ksi[ADJUSTED][part]:,.0f} "
            f"({ksi[ADJUSTED][part] / size:.1%}) | {fractional[part]:,} "
            f"({fractional[part] / size:.1%}) |"
            for part, size in sizes.items()
        ),
    ]


def table_of(payload: Mapping[str, Any]) -> str:
    """The table in Markdown, generated from the metrics file alone.

    Args:
        payload: The ``adjusted_labels_lightgbm`` stage's output.

    Returns:
        The table.
    """
    configuration, bootstrap = payload["configuration"], payload["bootstrap"]
    level = round(bootstrap["confidence"] * 100)
    year, train = payload["year"], _years(payload["train_years"])
    lines = [
        f"# S2: the primary model trained on DfT-adjusted severity, on {year}",
        "",
        "Generated by `python -m goldenhour.evaluation.adjusted_labels_report` from "
        "`reports/metrics/lightgbm_adjusted_labels.json`; do not edit by hand.",
        "",
        f"**Caveat, for every number below that involves S2 or the adjusted label.** "
        f"{payload['caveat']}",
        "",
        "Recorded KSI reflects both how severe a collision was and how its police force records "
        "severity (protocol §3). DfT publishes, for each non-fatal collision, an adjusted "
        "probability that it would be serious if every force used injury-based reporting. With "
        "fatal collisions at 1, this is the adjusted label. S2 asks how the primary "
        "model would change if it learned from these probabilities instead of the recorded label "
        "(issue #61, ADR-0025). A collision with probability p enters training as two rows, KSI "
        "with weight p and not KSI with weight 1 - p.",
        "",
        f"S2 has the primary LightGBM's frozen configuration (trial {configuration['trial']}, "
        f"{configuration['rounds']} rounds, {configuration['weighting']}, seed "
        f"{configuration['seed']}) and its {payload['features']} features: nothing was tuned "
        f"again. It is fitted on {train}'s {payload['train_collisions']:,} collisions, which "
        f"become {payload['train_rows']:,} weighted rows, and both models are scored on {year}'s "
        f"{payload['collisions']:,}. It ran after the primary model, its calibrator and its "
        "thresholds were frozen, and changed none of them.",
        "",
        "## The two labels",
        "",
        *_labels(payload),
        "",
        f"## Against the primary model on {year} (uncalibrated scores)",
        "",
        f"Intervals are {level}% percentile bootstrap intervals ({bootstrap['resamples']:,} "
        f"resamples of {year}'s collisions, seed {bootstrap['seed']}); the differences are paired, "
        "on the primary model's resamples.",
        "",
        "### Against the recorded label",
        "",
        *_comparison(payload, RECORDED),
        "",
        "### Against the adjusted label",
        "",
        "Each collision counts as p of a KSI and 1 - p of a non-KSI.",
        "",
        *_comparison(payload, ADJUSTED),
        "",
        "A metric's level differs between the two labels for reasons that are not the models': a "
        "probability strictly between 0 and 1 can never be ranked perfectly, and the two labels "
        "count different amounts of KSI. Compare the models within one label, not across them.",
        "",
        "## The protocol's other metrics (point estimates)",
        "",
        "Precision uses the uncalibrated scores, like recall. The rows from the Brier score to ECE "
        "use each model's cross-fitted calibrated predictions, and the last five its scores before "
        "calibration.",
        "",
        *_estimates(payload),
        "",
        f"Each model's calibrator was chosen on {year} by ADR-0013's rule, on the same folds:",
        "",
        *_calibrators(payload),
        "",
        "So the calibrated rows favour each model on the label its calibrator was fitted to, by "
        "construction. Platt scaling fits an intercept and a slope on logit(p), so where it was "
        "chosen, the calibrated intercept and slope against that label are close to 0 and 1 by "
        "construction too. ECE is a mean of absolute gaps, so sampling noise only adds to it.",
        "",
        "### Calibration curve",
        "",
        "Mean predicted risk / observed rate (the mean label), in equal-frequency bins of each "
        "model's cross-fitted calibrated predictions, lowest risk first. Equal predictions share a "
        "bin, so a model can have fewer bins (`none`).",
        "",
        *_calibration_curves(payload),
        "",
        "### Decision curve",
        "",
        "Net benefit of prioritising a collision when its cross-fitted calibrated risk is at least "
        "the threshold, at every fifth threshold; the metrics file has them all. The rule "
        "heuristic prioritises the same collisions at every threshold, and treating none is 0 "
        "everywhere. Treating all depends on how much KSI a label counts, so compare the lines "
        "within one table only.",
        "",
        "Against the recorded label:",
        "",
        *_decision_curves(payload, RECORDED),
        "",
        "Against the adjusted label:",
        "",
        *_decision_curves(payload, ADJUSTED),
        "",
        "How to read these results:",
        "",
        "* DfT's adjusted probability is itself an estimate, made by DfT's own model. It is not "
        "the true severity, and doing better against it is not proof of a better identification "
        "of severe injuries. Nor is a gain against recorded KSI: predicting how a force records "
        "severity raises these metrics too.",
        "* Each model is favoured on the label it was trained on, before any calibration. Where "
        "DfT adjusts a label, S2 learns from an output of DfT's model and is compared with an "
        "output of the same model. It can gain on the adjusted label by imitating DfT's "
        "adjustment, including its patterns by police force, which S2 sees too. Against the "
        "recorded label it can lose because it was not trained to reproduce recording practice. "
        "Neither says which model is closer to the true severity.",
        "* S2 keeps the police force and the reporting regime among its features. With adjusted "
        "labels they should carry less of the recording practice, but what the adjustment misses "
        "can remain.",
        "* LightGBM counts rows, not only weights: towards its minimum leaf size, and in how it "
        "splits the categorical features, the police force and the local authority among them. "
        "Its bagging can also put a collision's two rows on different sides. So part of S2's "
        "difference can come from having more rows; how much is not known. With labels of only 0 "
        "and 1 the fit would be the primary model's exactly.",
        "* The configuration was tuned, and the class weighting chosen, for the recorded label "
        "(protocol §3, ADR-0019). This can favour the primary model on both labels.",
        f"* The calibrators were chosen on {year}, and the primary's class weighting too, so the "
        f"calibrated results on {year} are slightly optimistic.",
        "* The comparisons are descriptive, without a significance claim (protocol §7). The "
        "intervals resample collisions only, hold the fitted models and the adjusted labels fixed, "
        "and ignore clustering by police force and over time, so they are likely too narrow.",
        "* S2 is a validation-only analysis. Its model is not kept, it changes no development "
        "decision, and the primary model still predicts recorded KSI.",
    ]
    return "\n".join(lines) + "\n"


def run(
    *, metrics_path: Path = DEFAULT_METRICS_PATH, table_path: Path = DEFAULT_TABLE_PATH
) -> Path:
    """Write the table from the stage's metrics file.

    Args:
        metrics_path: The ``adjusted_labels_lightgbm`` stage's output.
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
    """Command-line entry point (the DVC ``report_adjusted_labels`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
