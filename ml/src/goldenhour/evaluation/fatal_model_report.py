"""The fatal-only model's table and figure: the DVC ``report_fatal_lightgbm`` stage (issue #19).

ADR-0026. Both are made from ``reports/metrics/lightgbm_fatal.json`` alone; nothing is scored here.

* ``reports/tables/lightgbm_fatal.md``: the results. Its conclusion is written by
  :func:`conclusion`, which applies the rule and the wording that ADR-0026 fixed before any
  fatal-only result existed;
* ``reports/figures/lightgbm_fatal.png``: recall of fatal collisions at each budget, the
  calibration curve and the decision curve.

As the project's other figures, it is drawn with matplotlib's default style and from rounded values,
so that a rerun on another machine gives the same pixels (ADR-0015).

Run with ``python -m goldenhour.evaluation.fatal_model_report``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from goldenhour.evaluation import figures, suite
from goldenhour.evaluation.decision_curve_report import highest
from goldenhour.evaluation.fatal_model import (
    COMPARED,
    DEFAULT_METRICS_PATH,
    DIFFERENCE,
    KSI_MODEL,
    MODEL,
)
from goldenhour.evaluation.lightgbm_validation import MODEL as LIGHTGBM
from goldenhour.evaluation.stability_report import DIFFERENCE_DECIMALS, _number
from goldenhour.evaluation.stability_report import _interval as _plain
from goldenhour.evaluation.subgroup_report import DRAWN_DECIMALS
from goldenhour.evaluation.subgroups import ALERT_RATE
from goldenhour.evaluation.validation import DECIMALS, METHODS
from goldenhour.models import refit
from goldenhour.params import DEFAULT_PARAMS_PATH

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_FIGURE_PATH = REPO_ROOT / "reports" / "figures" / "lightgbm_fatal.png"
DEFAULT_TABLE_PATH = REPO_ROOT / "reports" / "tables" / "lightgbm_fatal.md"
FIGURE_SIZE = (13.0, 5.0)
"""Width and height in inches."""
SMALL_DECIMALS = 5
"""Decimals of the probability metrics and net benefits, which are small for a rare event."""
CURVE_STEP = 5
"""The table gives every fifth threshold of the decision curve; the metrics file has them all."""
FIRST_SHOWN = 2
"""The first threshold in the table: 0.5%, so that the others are round too."""
OFFSET = 0.15
"""The horizontal gap between two models at one budget, in the figure's first panel."""

LABELS = {
    MODEL: "Fatal-only LightGBM",
    KSI_MODEL: "KSI model (the primary LightGBM)",
    "logistic_regression": "Logistic regression, fatal label",
    "heuristic": "Rule heuristic",
    "prior_rate": "Prior rate, fatal label",
}
"""Every model's name, in the order of the tables."""
NAMES = {
    "heuristic": "rule heuristic",
    "logistic_regression": "logistic regression",
    KSI_MODEL: "KSI model",
}
"""The compared models' names inside a sentence."""
STYLES: Mapping[str, Mapping[str, Any]] = {
    MODEL: {"color": "#257de0", "marker": "o"},
    KSI_MODEL: {"color": "#f47230", "marker": "s"},
    "logistic_regression": {"color": "#00b894", "marker": "^"},
    "heuristic": {"color": "#f2a600", "marker": "D"},
}
"""A colour and a marker per model, so that no model is told apart by its colour alone."""
RANKING = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC"}
PROBABILITY = {
    "brier": "Brier score",
    "log_loss": "Log loss",
    "calibration_intercept": "Calibration intercept",
    "calibration_slope": "Calibration slope",
    "ece": "ECE",
}
SMALL = ("brier", "log_loss", "ece")


def _interval(value: Mapping[str, float], decimals: int = DECIMALS) -> str:
    """An estimate and its interval, with more decimals if one would hide the sign of a bound.

    The conclusion depends on which side of 0 a bound is, so a bound that is not 0 is never shown
    as 0. A bound that is 0 to ``DRAWN_DECIMALS`` is floating-point noise, and is shown as 0.
    """
    bounds = [bound for bound in (value["lower"], value["upper"]) if round(bound, DRAWN_DECIMALS)]
    while decimals < DRAWN_DECIMALS and any(round(bound, decimals) == 0 for bound in bounds):
        decimals += 1
    return _plain(value, decimals)


def _budgets(payload: Mapping[str, Any]) -> list[str]:
    return [suite.budget_name(budget) for budget in payload["budgets"]]


def _main_recall(payload: Mapping[str, Any]) -> tuple[str, str]:
    """The primary budget's name, and the name of recall at it."""
    budget = suite.budget_name(payload["primary_alert_budget"])
    return budget, f"recall_at_{budget}"


def _against(name: str, difference: Mapping[str, float]) -> str:
    """ADR-0026's sentence on fatal recall against a baseline."""
    shown = _interval(difference, DIFFERENCE_DECIMALS)
    if difference["lower"] > 0:
        finds = "It finds more fatal collisions"
    else:
        finds = "It is not shown to find more fatal collisions"
    return f"{finds} than the {NAMES[name]}: the difference is {shown}."


def conclusion(payload: Mapping[str, Any]) -> str:
    """The conclusion, by the rule and the wording that ADR-0026 fixed in advance.

    The rule reads one interval: the fatal-only model's recall of fatal collisions minus the KSI
    model's, at the primary budget. Entirely above 0, the model "finds more fatal collisions";
    otherwise it is "not shown to be useful", and if entirely below 0 it also finds fewer. The KSI
    recall and the two baselines are given whichever it is.

    Args:
        payload: The ``validate_fatal_lightgbm`` stage's output.

    Returns:
        One paragraph.
    """
    year, (budget, recall) = payload["year"], _main_recall(payload)
    difference = payload["comparisons"][DIFFERENCE][recall]
    ours, theirs = (payload["models"][name][recall] for name in (MODEL, KSI_MODEL))
    if difference["lower"] > 0:
        verdict = (
            f"**The fatal-only model finds more fatal collisions on {year} than the KSI model**: "
            f"at the {budget}% budget"
        )
    else:
        verdict = "**The fatal-only model is not shown to be useful.** "
        if difference["upper"] < 0:
            verdict += f"It finds fewer fatal collisions on {year} than the KSI model. "
        verdict += f"At the {budget}% budget"
    ksi = payload["ksi_recall"]
    change = ksi[DIFFERENCE][recall]
    count = round(abs(change["estimate"]) * payload["ksi"])
    direction = "fewer" if change["estimate"] < 0 else "more"
    lost = f"about {count:,} {direction}" if count else "about the same number"
    sentences = [
        f"{verdict}, its recall of fatal collisions is {_interval(ours)} against "
        f"{_interval(theirs)}, a difference of {_interval(difference, DIFFERENCE_DECIMALS)}, and "
        f"its KSI recall is {_interval(ksi[MODEL][recall])} against "
        f"{_interval(ksi[KSI_MODEL][recall])}, a difference of "
        f"{_interval(change, DIFFERENCE_DECIMALS)}, or {lost} "
        f"of the year's {payload['ksi']:,} KSI collisions.",
        *(
            _against(name, payload["comparisons"][f"{MODEL}_minus_{name}"][recall])
            for name in COMPARED
            if name != KSI_MODEL
        ),
        "This is not a significance claim, and the model is untested on 2024.",
    ]
    return " ".join(sentences)


def _row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return [_row(header), "|---|" + "---|" * (len(header) - 1), *(_row(row) for row in rows)]


def _spread(value: Mapping[str, float], decimals: int) -> str:
    return f"{_number(value['mean'], decimals)} ± {_number(value['sd'], decimals + 1)}"


def _models(payload: Mapping[str, Any], metrics: Mapping[str, str]) -> list[str]:
    """The models that have ``metrics``, one row each, with the seeds' spread under the first."""
    shown = {name: SMALL_DECIMALS if name in SMALL else 3 for name in metrics}
    rows = []
    for name, label in LABELS.items():
        values = payload["models"][name]
        if not all(metric in values for metric in metrics):
            continue
        rows.append(
            [
                label,
                *(
                    "undefined" if values[m] is None else _interval(values[m], shown[m])
                    for m in metrics
                ),
            ]
        )
        if name == MODEL:
            spreads = payload["across_seeds"]["metrics"]
            rows.append(
                [
                    f"… its {len(payload['seeds'])} seeds, mean ± sd",
                    *(_spread(spreads[m], shown[m]) for m in metrics),
                ]
            )
    return _table(["Model", *metrics.values()], rows)


def _differences(payload: Mapping[str, Any]) -> list[str]:
    columns = RANKING | {f"recall_at_{b}": f"Fatal recall at {b}%" for b in _budgets(payload)}
    return _table(
        ["Fatal-only LightGBM minus", *columns.values()],
        [
            [
                f"the {NAMES[name]}",
                *(
                    _interval(
                        payload["comparisons"][f"{MODEL}_minus_{name}"][m], DIFFERENCE_DECIMALS
                    )
                    for m in columns
                ),
            ]
            for name in (KSI_MODEL, "logistic_regression", "heuristic")
        ],
    )


def _ksi_recalls(payload: Mapping[str, Any]) -> list[str]:
    recalls, budgets = payload["ksi_recall"], _budgets(payload)
    rows = [
        [LABELS[name], *(_interval(recalls[name][f"recall_at_{b}"]) for b in budgets)]
        for name in (MODEL, KSI_MODEL)
    ]
    rows.append(
        [
            "Difference",
            *(
                _interval(recalls[DIFFERENCE][f"recall_at_{b}"], DIFFERENCE_DECIMALS)
                for b in budgets
            ),
        ]
    )
    return _table(["Model", *(f"KSI recall at {b}%" for b in budgets)], rows)


def _precisions(payload: Mapping[str, Any]) -> list[str]:
    """Precision at each budget, under the highest that any ranking could reach."""
    budgets = payload["budgets"]
    names = {f"precision_at_{suite.budget_name(b)}": f"Precision at {b:.0%}" for b in budgets}
    lines = _models(payload, names)
    ceiling = ["Highest possible", *(f"{min(1.0, payload['fatal_rate'] / b):.3f}" for b in budgets)]
    return [*lines, _row(ceiling)]


def _decisions(payload: Mapping[str, Any]) -> list[str]:
    curve = payload["decision_curve"]
    columns = {
        MODEL: LABELS[MODEL],
        "heuristic": 'Rule heuristic ("score >= 1")',
        "treat_all": "Treat all",
        "treat_none": "Treat none",
    }
    return _table(
        ["Threshold", *columns.values()],
        [
            [
                f"{curve['thresholds'][index]:.1%}",
                *(_number(curve[name][index], SMALL_DECIMALS) for name in columns),
            ]
            for index in range(FIRST_SHOWN, len(curve["thresholds"]), CURVE_STEP)
        ],
    )


def _subgroups(payload: Mapping[str, Any]) -> list[str]:
    budget, _ = _main_recall(payload)
    columns = RANKING | {
        ALERT_RATE: f"Alert rate at {budget}%",
        "calibration_intercept": "Calibration intercept",
        "calibration_slope": "Calibration slope",
        "ece": "ECE",
    }
    whole = payload["models"][MODEL]
    rows = [
        [
            f"All of {payload['year']}",
            f"{payload['collisions']:,}",
            f"{payload['fatal']:,} ({payload['fatal_rate']:.1%})",
            *(
                f"{payload['primary_alert_budget']:.3f} (the budget)"
                if name == ALERT_RATE
                else _interval(whole[name], SMALL_DECIMALS if name in SMALL else 3)
                for name in columns
            ),
        ]
    ]
    for dimension in payload["dimensions"].values():
        rows += [
            [
                f"{dimension['label']}: {group['label']}",
                f"{group['collisions']:,}",
                f"{group['fatal']:,} ({group['fatal_rate']:.1%})",
                *(
                    _interval(group["metrics"][name], SMALL_DECIMALS if name in SMALL else 3)
                    for name in columns
                ),
            ]
            for group in dimension["groups"].values()
            if group["reported"]
        ]
    return _table(["Group", "Collisions", "Fatal", *columns.values()], rows)


def _too_small(payload: Mapping[str, Any]) -> str:
    """The groups below the minimum size, with their sizes."""
    small = [
        f"{dimension['label']}: {group['label']} ({group['collisions']:,} collisions, "
        f"{group['fatal']:,} fatal)"
        for dimension in payload["dimensions"].values()
        for group in dimension["groups"].values()
        if not group["reported"]
    ]
    return "; ".join(small) if small else "none"


def _weighting(payload: Mapping[str, Any]) -> str:
    """Which refit was kept, and by how much."""
    chosen = payload["refit"]
    scores = chosen["pr_auc"]
    kept = "kept" if chosen["chosen"] == refit.WEIGHTED else "not kept"
    weighted, unweighted = scores[refit.WEIGHTED], scores[refit.UNWEIGHTED]
    decimals = DIFFERENCE_DECIMALS
    # The two scores decide the choice, so they are not shown as equal unless they are.
    while (
        weighted != unweighted
        and decimals < DRAWN_DECIMALS
        and round(weighted, decimals) == round(unweighted, decimals)
    ):
        decimals += 1
    return (
        f"Class weighting ({chosen['positive_weight']:.1f} to 1) was {kept}: its PR-AUC on "
        f"{payload['year']} is {_number(weighted, decimals)}, against "
        f"{_number(unweighted, decimals)} without it"
    )


def _reading(payload: Mapping[str, Any]) -> list[str]:
    """The caveats that ADR-0026 attaches to every result."""
    year, (budget, _) = payload["year"], _main_recall(payload)
    share, search = payload["primary_alert_budget"], payload["search"]
    first, last = (payload["decision_curve"]["thresholds"][index] for index in (0, -1))
    (scored_on,) = search["years"]["validation"]
    return [
        "* **Precision is low by construction.** Fatal collisions are "
        f"{payload['fatal_rate']:.1%} of the year, so at a {budget}% budget at most "
        f"{min(1.0, payload['fatal_rate'] / share):.1%} of the alerts can be fatal collisions.",
        "* **Brier score, log loss and ECE are small for any model of a rare event.** Read the "
        "Brier score and the log loss against the prior rate's. ECE has no such reference: it is "
        "undefined for a constant model (ADR-0013). It is a mean of absolute gaps, so sampling "
        "noise only adds to it: the estimate and its interval are biased upward, and the interval "
        "can lie above the estimate.",
        f"* **The calibration curve is noisy.** A tenth of the year holds about "
        f"{payload['fatal'] / payload['calibration_bins']:.0f} fatal collisions on average, and "
        "the lowest-risk tenths far fewer. Platt scaling fits an intercept and a slope, so with it "
        "they are close to 0 and 1 by construction.",
        f"* **The search may have fitted one year by chance.** Its trials were scored on the "
        f"{search['fatal']['validation']:,} fatal collisions of {scored_on}, few enough for "
        "settings to suit them by chance.",
        f"* **Selection on {year}.** The class weighting and the calibration methods were chosen "
        "on the year evaluated, so the results are slightly optimistic, and no test year corrects "
        "them. The weighting comparison also leans towards no weighting, because the search tuned "
        "without it (ADR-0019).",
        "* **The decision curve is a deviation from protocol §6** (ADR-0026), for this target "
        f"only: it covers risks from {first:.1%} to {last:.1%}, because §6's 5% to 50% follows the "
        "KSI rate. Net benefit is the share of collisions that are fatal and prioritised, minus "
        "the share that are not fatal and prioritised, weighted by the threshold's odds.",
        "* **The label.** DfT counts a death less than 30 days after the collision, so the outcome "
        "is often settled only after the call. DfT does not adjust fatal collisions for the "
        "recording system, but the forces with and without an injury-based system still have "
        "different fatal rates, and the causes are not separated here. Recorded KSI, in the KSI "
        "recalls, reflects both severity and recording practice (protocol §3).",
        "* **The subgroups are descriptive.** A group's PR-AUC depends on its fatal rate, so "
        "compare it with that rate and not with another group's PR-AUC. The road user groups "
        "overlap. ECE uses the year's bins, and noise raises it more in a small group.",
        "* **Intervals** resample collisions only, hold the fitted models and calibrators fixed, "
        "and ignore clustering by police force and over time, so they are likely too narrow. The "
        "calibration and decision curves have none (ADR-0014), so a small gap between two lines of "
        "the decision curve may be noise.",
        "* **Not a proposal.** A dispatcher would need both risks weighed against each other, "
        "which this analysis does not do. The model is not saved, registered, or scored on 2024 or "
        "2025, and nothing here changes the primary model.",
    ]


def table_of(payload: Mapping[str, Any]) -> str:
    """The results table in Markdown, generated from the metrics file alone.

    Args:
        payload: The ``validate_fatal_lightgbm`` stage's output.

    Returns:
        The table.
    """
    year, bootstrap, minimum = payload["year"], payload["bootstrap"], payload["minimum"]
    budget, _ = _main_recall(payload)
    level = round(bootstrap["confidence"] * 100)
    recalls = {f"recall_at_{b}": f"Fatal recall at {b}%" for b in _budgets(payload)}
    first = payload["by_seed"][0]["calibration"]["method"]
    others = payload["calibration"]["logistic_regression"]["method"]
    methods = [entry["calibration"]["method"] for entry in payload["by_seed"]]
    curve = payload["decision_curve"]
    lines = [
        f"# A model trained to predict fatal collisions only, evaluated on {year}",
        "",
        "Generated by `python -m goldenhour.evaluation.fatal_model_report` from "
        "`reports/metrics/lightgbm_fatal.json`; do not edit by hand.",
        "",
        "Does a model trained on the label fatal or not find more fatal collisions than the "
        "primary KSI model (issue #19, protocol §3, ADR-0026)? The year has "
        f"{payload['collisions']:,} collisions, of which {payload['fatal']:,} fatal "
        f"({payload['fatal_rate']:.1%}) and {payload['ksi']:,} KSI ({payload['ksi_rate']:.1%}). "
        f"The fatal-only models are trained on {payload['train']['collisions']:,} collisions of "
        f"{payload['train']['years'][0]} to {payload['train']['years'][-1]}, "
        f"{payload['train']['fatal']:,} of them fatal. The KSI model is the frozen primary model, "
        "whose risk of KSI ranks the collisions here.",
        "",
        "## Conclusion",
        "",
        conclusion(payload),
        "",
        "ADR-0026 fixed the rule, its verdicts and the sentences on the baselines before any "
        "fatal-only model existed, and the rest of the text was fixed before any fatal-only result "
        f"on {year}. The model counts as useful only if the {level}% interval of one difference is "
        f"entirely above 0: its recall of fatal collisions at the {budget}% budget minus the KSI "
        "model's.",
        "",
        "## Finding fatal collisions",
        "",
        "Each model flags its top share of the year by its uncalibrated score. Intervals are "
        f"{level}% percentile bootstrap intervals ({bootstrap['resamples']:,} resamples of the "
        f"year, seed {bootstrap['seed']}); the differences are paired.",
        "",
        *_models(payload, RANKING | recalls),
        "",
        *_differences(payload),
        "",
        *_precisions(payload),
        "",
        "## KSI collisions found at the same budgets",
        "",
        *_ksi_recalls(payload),
        "",
        "## Probability and calibration (cross-fitted calibrated predictions)",
        "",
        f"The fatal-only LightGBM is calibrated by {METHODS[first]} "
        f"({methods.count(first)} of {len(methods)} seeds), and the logistic regression by "
        f"{METHODS[others]}. The rule heuristic gives no probability, and the KSI model's is of "
        "KSI.",
        "",
        *_models(payload, PROBABILITY),
        "",
        "## The fatal-only model's settings",
        "",
        f"The best trial of its own search (trial {payload['refit']['trial']}, "
        f"{payload['refit']['rounds']} rounds). {_weighting(payload)}.",
        "",
        "## Net benefit",
        "",
        *_decisions(payload),
        "",
        "**Highest net benefit**, over the "
        f"{len(curve['thresholds'])} thresholds (LightGBM is the fatal-only model). The curve has "
        "no interval, so a small gap may be noise:",
        "",
        *(
            f"* {f'{low:.1%} to {high:.1%}' if high > low else f'{low:.1%}'}: "
            f"{' and '.join(names)}{' (tied)' if len(names) > 1 else ''}"
            for names, low, high in highest({"decision_curve": {**curve, LIGHTGBM: curve[MODEL]}})
        ),
        "",
        "## Subgroups (protocol §8)",
        "",
        *_subgroups(payload),
        "",
        f"**Too small to report** (fewer than {minimum['collisions']:,} collisions or "
        f"{minimum['fatal']:,} fatal): {_too_small(payload)}.",
        "",
        "How to read these results:",
        "",
        *_reading(payload),
    ]
    return "\n".join(lines) + "\n"


def _drawn(values: Sequence[float]) -> list[float]:
    """Values without the float noise between machines, and never a negative zero."""
    return [round(value, DRAWN_DECIMALS) + 0.0 for value in values]


def _draw_recalls(axis: Axes, payload: Mapping[str, Any]) -> None:
    budgets = _budgets(payload)
    level = round(payload["bootstrap"]["confidence"] * 100)
    middle = (len(STYLES) - 1) / 2
    for place, (name, style) in enumerate(STYLES.items()):
        values = [payload["models"][name][f"recall_at_{budget}"] for budget in budgets]
        positions = [index + (place - middle) * OFFSET for index in range(len(budgets))]
        # The interval and the estimate are drawn apart: a percentile interval need not contain it.
        lower, upper = (_drawn([value[end] for value in values]) for end in ("lower", "upper"))
        axis.vlines(positions, lower, upper, color=style["color"])
        estimates = _drawn([value["estimate"] for value in values])
        axis.plot(positions, estimates, linestyle="none", label=LABELS[name], **style)
    axis.set_xticks(range(len(budgets)), [f"{budget}%" for budget in budgets])
    axis.set(
        xlabel="Share of the year's collisions flagged",
        ylabel="Recall of fatal collisions",
        title=f"Fatal collisions found ({level}% intervals)",
        ylim=(0.0, 1.0),
    )


def _draw_calibration(axis: Axes, payload: Mapping[str, Any]) -> None:
    curve = payload["calibration_curve"]
    predicted, observed = (_drawn(curve[name]) for name in ("predicted", "observed"))
    top = max(*predicted, *observed)
    axis.plot([0.0, top], [0.0, top], color="grey", linestyle="--", label="Perfect calibration")
    axis.plot(predicted, observed, label=LABELS[MODEL], **STYLES[MODEL])
    axis.set(
        xlabel="Mean predicted risk",
        ylabel="Observed fatal rate",
        title="Calibration, by groups of predicted risk",
    )


def _draw_decisions(axis: Axes, payload: Mapping[str, Any]) -> None:
    curve = payload["decision_curve"]
    lines: Mapping[str, tuple[str, Mapping[str, Any]]] = {
        MODEL: (LABELS[MODEL], {"color": STYLES[MODEL]["color"]}),
        "heuristic": ('Rule heuristic ("score >= 1")', {"color": STYLES["heuristic"]["color"]}),
        "treat_all": ("Treat all", {"color": "grey", "linestyle": "--"}),
        "treat_none": ("Treat none", {"color": "grey", "linestyle": ":"}),
    }
    percent = [round(threshold * 100, 1) for threshold in curve["thresholds"]]
    for name, (label, style) in lines.items():
        axis.plot(percent, _drawn(curve[name]), label=label, **style)
    axis.set(
        xlabel="Threshold probability (%)",
        ylabel="Net benefit",
        title="Decision curve (deviates from §6)",
    )


def figure_of(payload: Mapping[str, Any]) -> Figure:
    """Fatal recall at each budget, the calibration curve and the decision curve."""
    figure, axes = plt.subplots(1, 3, figsize=FIGURE_SIZE)
    for axis, draw in zip(axes, (_draw_recalls, _draw_calibration, _draw_decisions), strict=True):
        draw(axis, payload)
        axis.grid(alpha=0.3)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize="small")
    figure.suptitle(
        f"A model trained to predict fatal collisions only, evaluated on {payload['year']}"
    )
    figure.tight_layout()
    return figure


def run(
    *,
    config: figures.FigureConfig,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    figure_path: Path = DEFAULT_FIGURE_PATH,
    table_path: Path = DEFAULT_TABLE_PATH,
) -> tuple[Path, Path]:
    """Draw the figure and write the table from the stage's metrics file.

    Args:
        config: The figures' presentation settings: the resolution.
        metrics_path: The ``validate_fatal_lightgbm`` stage's output.
        figure_path: Where to save the figure.
        table_path: Where to write the table.

    Returns:
        The figure's and the table's paths.
    """
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    with plt.style.context("default"):
        figure = figure_of(payload)
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        # No software version in the file: the same inputs give the same bytes.
        figure.savefig(figure_path, dpi=config.figure_dpi, metadata={"Software": None})
        plt.close(figure)
    logger.info("Wrote %s", figure_path)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(table_of(payload), encoding="utf-8", newline="\n")
    logger.info("Wrote %s", table_path)
    return figure_path, table_path


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``report_fatal_lightgbm`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(config=figures.load_config())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
