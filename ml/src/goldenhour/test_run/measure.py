"""Step 4 of the run: every metric of the protocol, from the saved predictions (§6 to §8, §10).

This step can be repeated, so it may only read what the scoring left: the predictions, the
thresholds, the outcomes and the columns that define the groups. Each file is read by the hash that
the log or the owner's approval gives. Nothing here opens a model, a raw row or the network.

On both years the calibrated risk ranks the collisions, because the calibrators were frozen before
these years were seen (ADR-0014). The numbers come from the functions that computed the validation
year's.

The output holds aggregates only. A group below the protocol's minimum size is named and nothing
more, and a calibration curve is left out if one of its bins is below it.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from goldenhour.data import reporting_systems
from goldenhour.data.codebook import read_codebook
from goldenhour.evaluation import key_secondary, lightgbm_validation, metrics, subgroups, suite
from goldenhour.evaluation.bootstrap import Interval, Metric
from goldenhour.evaluation.calibration import is_constant
from goldenhour.evaluation.validation import LABEL
from goldenhour.evaluation.variants import Task, intervals, reported_metrics
from goldenhour.features.table import KEYS, load_forces
from goldenhour.models.baselines import DECISION_RULE_MIN_SCORE
from goldenhour.params import Params, load_params
from goldenhour.test_run import shifts
from goldenhour.test_run.approval import Approval, read_approval
from goldenhour.test_run.prepare import FEATURES, GUIDE, OUTCOMES, SYSTEMS
from goldenhour.test_run.run_log import Entry, Event, RunLog
from goldenhour.test_run.score import (
    BORDERLINE,
    DRIFT_FEATURES,
    FLAG_MONTHS,
    PREDICTIONS,
    SHIFTED,
    SWITCHER,
    THRESHOLDS,
    WITHOUT_REGIME,
)
from goldenhour.test_run.store import read, read_table

LOGGER = logging.getLogger(__name__)

PRIMARY = lightgbm_validation.MODEL
"""LightGBM with the first seed (protocol §7)."""
HEURISTIC = "heuristic"
CALIBRATED_BASELINES = ("prior_rate", "logistic_regression")
VARIANTS = (BORDERLINE, WITHOUT_REGIME, FLAG_MONTHS)
"""The sensitivity models, in reporting order. S4a is not scored on the drift year."""
FIXED = ("recall", "precision", "alert_rate")
"""What a threshold frozen on the validation year gives on a later one (protocol §6)."""
OTHER_SYSTEM = "other_system"
"""The group of protocol §8 that exists from the test year on."""
OTHER = "Other"
"""What DfT's Table 2 says of a system that is neither CRASH nor COPA."""
WHOLE_YEAR = "whole_year"
SWITCHERS = "switchers"
TEST = "test"
DRIFT = "drift"

Array = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]
Cutoffs = Mapping[str, metrics.Cutoff]
"""One model's frozen thresholds, by alert budget."""


class MeasureError(RuntimeError):
    """The saved files do not belong together, or there is nothing to measure."""


@dataclass(frozen=True, eq=False)
class Year:
    """What the scoring left of one year. Every table has the same collisions, in one order."""

    number: int
    role: str
    y: Array
    features: pd.DataFrame
    """The columns that define the groups."""
    predictions: pd.DataFrame
    other_system: Mask
    """The collisions recorded under a system that DfT's Table 2 lists as "Other"."""
    groups: subgroups.SubgroupConfig
    """Protocol §8's groups."""
    shifted: pd.DataFrame | None = None
    """S4b's predictions, on the test year only."""
    switching: tuple[str, ...] = ()
    """The forces whose dates S4b shifts."""

    def risk(self, name: str) -> Array:
        """A model's calibrated risk."""
        return self.predictions[f"{name}_calibrated"].to_numpy(dtype=np.float64)

    @property
    def heuristic(self) -> Array:
        """The heuristic's score, which is not a probability."""
        return self.predictions[f"{HEURISTIC}_score"].to_numpy(dtype=np.float64)


@dataclass(frozen=True, eq=False)
class Saved:
    """Everything that is measured, and the run it comes from."""

    approval: Approval
    steps: tuple[Entry, ...]
    """The run's steps, up to the end of its scoring."""
    thresholds: Mapping[str, Cutoffs]
    years: tuple[Year, ...]


def scored_run(log: RunLog) -> tuple[Entry, ...]:
    """The steps of the run whose scoring is complete, without any earlier measuring.

    Raises:
        MeasureError: If the last run has not finished scoring.
        RunLogError: If the log cannot be trusted.
    """
    found = log.entries()
    if not found or found[-1].event not in {Event.SCORED, Event.MEASURED}:
        last = found[-1].event if found else "nothing"
        raise MeasureError(f"there are no complete predictions to measure: the last step is {last}")
    return tuple(
        entry
        for entry in found
        if entry.run_id == found[-1].run_id and entry.event is not Event.MEASURED
    )


def load(repo: Path) -> Saved:
    """Read what the scoring left, each file only if it has its hash.

    Raises:
        MeasureError: If no scoring is complete, or the files are not of the same collisions.
        NotApprovedError: If the approval cannot be read.
        StoreError: If a file is missing or is another one.
    """
    steps = scored_run(RunLog.of(repo))
    approval = read_approval(repo, at=steps[-1].commit)
    details = {name: value for entry in steps for name, value in entry.details.items()}
    # The settings of the metrics are the approved ones, however late they are computed.
    read(repo / "params.yaml", approval.files["params.yaml"])
    splits = load_params().splits
    (test,), (drift,) = splits.test_years, splits.drift_years

    read(repo / GUIDE, approval.files[GUIDE])
    read(repo / SYSTEMS, approval.files[SYSTEMS])
    config = reporting_systems.load_config(reporting_systems.DEFAULT_CONFIG_PATH)
    adoption = load_forces(
        read_codebook(repo / GUIDE), reporting_systems.DEFAULT_CONFIG_PATH, repo / SYSTEMS
    ).adoption
    systems = reporting_systems.read_table(config, repo / SYSTEMS)
    named = systems.loc[systems["system"] == OTHER, "force"]
    others = {config.force_aliases.get(str(force), str(force)) for force in named}

    groups = subgroups.load_config()
    columns = _group_columns(groups)
    predictions = repo / PREDICTIONS
    outcomes = read_table(repo / OUTCOMES, str(details["outcomes"]), columns=[*KEYS, LABEL])
    features = read_table(repo / FEATURES, str(details["features"]), columns=[*KEYS, *columns])
    tables = {
        test: read_table(predictions / f"{test}.parquet", str(details["test_predictions"])),
        drift: read_table(predictions / f"{drift}.parquet", str(details["drift_predictions"])),
    }
    shifted = read_table(predictions / f"{SHIFTED}.parquet", str(details["shifted_predictions"]))
    later = read_table(
        repo / DRIFT_FEATURES,
        approval.files[DRIFT_FEATURES],
        columns=[*KEYS, LABEL, *columns],
        years=[drift],
    )
    _check_same_collisions(outcomes, features, tables[test], shifted)
    _check_same_collisions(later, tables[drift])
    cutoffs = json.loads(read(repo / THRESHOLDS, str(details["thresholds"])))
    return Saved(
        approval=approval,
        steps=steps,
        thresholds={
            name: {budget: metrics.Cutoff(**cut) for budget, cut in found.items()}
            for name, found in cutoffs.items()
        },
        years=(
            Year(
                number=test,
                role=TEST,
                y=outcomes[LABEL].to_numpy(dtype=np.float64),
                features=features,
                predictions=tables[test],
                other_system=under_other_system(features, adoption, others),
                groups=groups,
                shifted=shifted,
                switching=tuple(sorted(set(shifts.switching_forces(adoption, test).values()))),
            ),
            Year(
                number=drift,
                role=DRIFT,
                y=later[LABEL].to_numpy(dtype=np.float64),
                features=later.drop(columns=LABEL),
                predictions=tables[drift],
                other_system=under_other_system(later, adoption, others),
                groups=groups,
            ),
        ),
    )


def _group_columns(config: subgroups.SubgroupConfig) -> list[str]:
    found = [dimension.column for dimension in config.dimensions.values()]
    found += [flag.column for flag in config.road_users.flags.values()]
    return list(dict.fromkeys([*found, "police_force", key_secondary.REGIME]))


def _check_same_collisions(first: pd.DataFrame, *others: pd.DataFrame) -> None:
    keys = list(KEYS)
    if any(not first[keys].equals(other[keys]) for other in others):
        raise MeasureError("the saved files are not of the same collisions")


def under_other_system(
    frame: pd.DataFrame, adoption: shifts.Adoption, others: Collection[str]
) -> Mask:
    """The collisions recorded under a system that DfT lists as "Other", from its date on (§8).

    Args:
        frame: The features, for each collision's force and regime.
        adoption: DfT's dates.
        others: The forces whose system is "Other".
    """
    codes = [code for code, (force, _) in adoption.items() if force in others]
    found = frame["police_force"].isin(codes) & key_secondary.injury_based(frame)
    return found.to_numpy(dtype=np.bool_)


# --- one model on one set of collisions ----------------------------------------------------------


def _fixed(y: Array, score: Array, *, field: str, cutoff: metrics.Cutoff) -> float:
    return float(getattr(metrics.alerts(y, metrics.alert_weights(score, cutoff)), field))


def fixed_metrics(cutoffs: Cutoffs) -> dict[str, Metric]:
    """What a model's frozen thresholds give (protocol §6, secondary form), in reporting order."""
    return {
        f"{field}_at_fixed_{budget}": partial(_fixed, field=field, cutoff=cutoff)
        for budget, cutoff in cutoffs.items()
        for field in FIXED
    }


def estimates(
    y: Array, risk: Array, cutoffs: Cutoffs, settings: suite.Settings
) -> dict[str, float | None]:
    """Every number of protocol §6 for a calibrated model, without intervals.

    ``None`` marks what is undefined: a constant model's slope and ECE (ADR-0013), or the precision
    of a threshold that no collision reaches.
    """
    constant = is_constant(risk, settings.epsilon)
    named: dict[str, Metric | None] = {
        **suite.ranking_metrics(settings.budgets),
        **suite.probability_metrics(settings, constant=constant),
        **fixed_metrics(cutoffs),
    }
    values = {name: None if m is None else float(m(y, risk)) for name, m in named.items()}
    return {
        name: None if value is None or math.isnan(value) else value
        for name, value in values.items()
    }


def _large(collisions: npt.ArrayLike, ksi: npt.ArrayLike, params: Params) -> bool:
    """Whether every group is one that protocol §8 lets a report show."""
    evaluation = params.evaluation
    enough = np.asarray(collisions) >= evaluation.subgroup_min_collisions
    return bool((enough & (np.asarray(ksi) >= evaluation.subgroup_min_ksi)).all())


def curves(y: Array, risk: Array, params: Params) -> dict[str, Any]:
    """The calibration curve, or ``None`` if a bin is below §8's minimum, and the net benefits."""
    evaluation = params.evaluation
    curve = metrics.calibration_curve(y, risk, evaluation.calibration_bins)
    shown = _large(curve.count, np.rint(curve.count * curve.observed), params)
    return {
        "calibration_curve": {
            "count": curve.count.tolist(),
            "predicted": curve.predicted.tolist(),
            "observed": curve.observed.tolist(),
        }
        if shown
        else None,
        "net_benefit": metrics.decision_curve(
            y, risk, evaluation.decision_curve.thresholds()
        ).tolist(),
    }


def rules(y: Array, heuristic: Array, params: Params) -> dict[str, list[float]]:
    """The net benefit of the heuristic's rule and of treating everyone. Treat-none's is 0."""
    grid = params.evaluation.decision_curve.thresholds()
    rule = (heuristic >= DECISION_RULE_MIN_SCORE).astype(np.float64)
    return {
        HEURISTIC: [metrics.net_benefit(y, rule, t) for t in grid],
        "treat_all": [metrics.net_benefit(y, np.ones_like(y), t) for t in grid],
    }


def _shown(interval: Interval | None) -> dict[str, float] | None:
    """An interval as it is written, or ``None`` if the metric is undefined in a resample."""
    if interval is None or any(math.isnan(value) for value in asdict(interval).values()):
        return None
    return asdict(interval)


def _five(
    y: Array, risk: Array, settings: suite.Settings, workers: int
) -> dict[str, dict[str, float] | None]:
    """PR-AUC, ROC-AUC and the recalls of one model, with intervals."""
    tasks = {name: Task(m, risk) for name, m in reported_metrics(settings.budgets).items()}
    found = intervals(y, tasks, settings, workers=workers)
    return {name: _shown(value) for name, value in found.items()}


def _against(
    y: Array,
    risks: Mapping[str, Array],
    reference: Array,
    cutoffs: Mapping[str, Cutoffs],
    params: Params,
    workers: int,
) -> dict[str, dict[str, Any]]:
    """Each sensitivity model beside the primary one, on the same collisions.

    PR-AUC, ROC-AUC and the recalls have intervals, and so have their paired differences from
    ``reference``. The other metrics are estimates (ADR-0025, choice 5; ADR-0028, choice 6).
    """
    settings = suite.Settings.from_params(params)
    five = reported_metrics(settings.budgets)
    tasks: dict[tuple[str, str, bool], Task] = {}
    for name, risk in risks.items():
        for metric_name, metric in five.items():
            tasks[name, metric_name, False] = Task(metric, risk)
            tasks[name, metric_name, True] = Task(metric, risk, reference)
    found = intervals(y, tasks, settings, workers=workers)
    return {
        name: {
            "metrics": {metric: _shown(found[name, metric, False]) for metric in five},
            "minus_primary": {metric: _shown(found[name, metric, True]) for metric in five},
            "estimates": estimates(y, risk, cutoffs[name], settings),
            **curves(y, risk, params),
        }
        for name, risk in risks.items()
    }


# --- one year ------------------------------------------------------------------------------------


def _headline(
    year: Year, thresholds: Mapping[str, Cutoffs], params: Params, workers: int
) -> dict[str, Any]:
    """The baselines and the primary model with every interval, and their comparisons (§7)."""
    settings = suite.Settings.from_params(params)
    first = f"seed_{params.seeds[0]}"
    columns = {name: name for name in CALIBRATED_BASELINES} | {PRIMARY: first}
    risks = {name: year.risk(column) for name, column in columns.items()}
    models = {name: suite.Predictions(score=risk, calibrated=risk) for name, risk in risks.items()}
    models[HEURISTIC] = suite.Predictions(score=year.heuristic, calibrated=None)
    budget = suite.budget_name(params.evaluation.primary_alert_budget)
    comparisons = tuple(
        suite.Comparison(PRIMARY, name, (f"recall_at_{budget}", "pr_auc"))
        for name in lightgbm_validation.COMPARED
    )
    results, paired = suite.evaluate(
        year.y, models, settings, comparisons=comparisons, workers=workers
    )
    tasks = {
        (name, metric_name): Task(metric, model.score)
        for name, model in models.items()
        for metric_name, metric in fixed_metrics(thresholds[columns.get(name, name)]).items()
    }
    fixed = intervals(year.y, tasks, settings, workers=workers)
    shown = {
        name: {
            "metrics": {metric: _shown(value) for metric, value in results[name].items()}
            | {metric: _shown(value) for (model, metric), value in fixed.items() if model == name}
        }
        for name in ("prior_rate", HEURISTIC, "logistic_regression", PRIMARY)
    }
    for name, risk in risks.items():
        shown[name] |= curves(year.y, risk, params)
    return {
        "models": shown,
        "comparisons": {
            name: {metric: asdict(value) for metric, value in found.items()}
            for name, found in paired.items()
        },
        "rules": rules(year.y, year.heuristic, params),
    }


def _seeds(year: Year, thresholds: Mapping[str, Cutoffs], params: Params) -> dict[str, Any]:
    """Every seed's estimates, and their mean and standard deviation (§7)."""
    settings = suite.Settings.from_params(params)
    found = [
        estimates(year.y, year.risk(f"seed_{seed}"), thresholds[f"seed_{seed}"], settings)
        for seed in params.seeds
    ]
    return {
        "by_seed": [
            {"seed": seed, "estimates": values}
            for seed, values in zip(params.seeds, found, strict=True)
        ],
        "across_seeds": lightgbm_validation.across(found),
    }


def _subgroups(year: Year, params: Params, workers: int) -> dict[str, Any]:
    """Protocol §8's groups, on the primary model. A group that is too small has no numbers."""
    evaluation = params.evaluation
    risk = year.risk(f"seed_{params.seeds[0]}")
    found = subgroups.analyse(
        subgroups.Year.of(
            year.y,
            risk,
            risk,
            budget=evaluation.primary_alert_budget,
            bins=evaluation.calibration_bins,
        ),
        [
            *subgroups.splits_of(year.features, year.groups),
            subgroups.Split(
                OTHER_SYSTEM,
                {OTHER_SYSTEM: "Listed by DfT as Other"},
                np.where(year.other_system, OTHER_SYSTEM, ""),
            ),
        ],
        suite.Settings.from_params(params),
        budget=evaluation.primary_alert_budget,
        min_collisions=evaluation.subgroup_min_collisions,
        min_ksi=evaluation.subgroup_min_ksi,
        workers=workers,
    )
    labels = {name: dimension.label for name, dimension in year.groups.dimensions.items()}
    labels |= {subgroups.ROAD_USERS: year.groups.road_users.label, OTHER_SYSTEM: "Recording system"}
    return {
        name: {
            "label": labels[name],
            "groups": {
                key: group
                if group["reported"]
                else {"label": group["label"], "reported": group["reported"]}
                for key, group in groups.items()
            },
        }
        for name, groups in found.items()
    }


def _key_secondary(year: Year, params: Params, workers: int) -> dict[str, Any]:
    """The primary comparison among injury-based collisions, by their own budget (ADR-0025)."""
    scores = key_secondary.Scores(
        year.y, year.risk(f"seed_{params.seeds[0]}"), year.heuristic
    ).among(key_secondary.injury_based(year.features))
    return _size(scores.y) | key_secondary.compare(
        scores,
        suite.Settings.from_params(params),
        budget=params.evaluation.primary_alert_budget,
        workers=workers,
    )


def _size(y: Array) -> dict[str, float | int]:
    return {"collisions": int(y.size), "ksi": int(y.sum()), "ksi_rate": float(y.mean())}


def _shifted_dates(
    year: Year, thresholds: Mapping[str, Cutoffs], params: Params, workers: int
) -> dict[str, Any]:
    """S4b: each offset beside DfT's dates, on the whole year and on the switchers' collisions.

    On the switchers' collisions, the budgets, the bins and the resamples are theirs alone (the
    owner, 2026-12-25). The thresholds are the primary model's, frozen on the validation year.
    """
    if year.shifted is None:  # pragma: no cover - the caller asks for the test year only
        raise MeasureError("S4b exists on the test year only")
    settings = suite.Settings.from_params(params)
    first = f"seed_{params.seeds[0]}"
    names = {str(offset): shifts.column(offset) for offset in shifts.offsets(params)}
    risks = {
        offset: year.shifted[f"{name}_calibrated"].to_numpy(dtype=np.float64)
        for offset, name in names.items()
    }
    regime = year.features[key_secondary.REGIME].to_numpy(dtype=np.bool_)
    changed = {
        offset: int((year.shifted[f"{name}_regime"].to_numpy(dtype=np.bool_) != regime).sum())
        for offset, name in names.items()
    }
    rows = {
        WHOLE_YEAR: np.ones(year.y.size, dtype=np.bool_),
        SWITCHERS: year.shifted[SWITCHER].to_numpy(dtype=np.bool_),
    }
    groups: dict[str, Any] = {}
    for group, mask in rows.items():
        y = year.y[mask]
        if not _large(y.size, y.sum(), params):
            groups[group] = {"reported": False}
            continue
        reference = year.risk(first)[mask]
        by_dft = estimates(y, reference, thresholds[first], settings)
        found = _against(
            y,
            {offset: risk[mask] for offset, risk in risks.items()},
            reference,
            {offset: thresholds[first] for offset in risks},
            params,
            workers,
        )
        for entry in found.values():
            entry["change"] = {
                name: None if value is None or before is None else value - before
                for (name, value), before in zip(
                    entry["estimates"].items(), by_dft.values(), strict=True
                )
            }
        groups[group] = {
            "reported": True,
            **_size(y),
            "dft_dates": {
                "metrics": _five(y, reference, settings, workers),
                "estimates": by_dft,
                **curves(y, reference, params),
                "rules": rules(y, year.heuristic[mask], params),
            },
            "offsets": found,
        }
    return {"forces": list(year.switching), "collisions_changed": changed, "groups": groups}


def _year(
    year: Year, thresholds: Mapping[str, Cutoffs], params: Params, workers: int
) -> dict[str, Any]:
    variants = [name for name in VARIANTS if f"{name}_calibrated" in year.predictions]
    if (FLAG_MONTHS in variants) != (year.role == TEST):
        raise MeasureError("S4a is scored on the test year, and only there (protocol §3)")
    LOGGER.info("Measuring %d", year.number)
    found = {
        "role": year.role,
        **_size(year.y),
        **_headline(year, thresholds, params, workers),
        **_seeds(year, thresholds, params),
        "variants": _against(
            year.y,
            {name: year.risk(name) for name in variants},
            year.risk(f"seed_{params.seeds[0]}"),
            thresholds,
            params,
            workers,
        ),
        "subgroups": _subgroups(year, params, workers),
        "key_secondary": _key_secondary(year, params, workers),
    }
    if year.role == TEST:
        budget = suite.budget_name(params.evaluation.primary_alert_budget)
        comparison = suite.Comparison(PRIMARY, HEURISTIC, ()).name
        difference = found["comparisons"][comparison][f"recall_at_{budget}"]
        found["primary_comparison"] = {
            "metric": f"recall_at_{budget}",
            "difference": difference,
            # Protocol §7's decision rule, the only one there is.
            "model_beats_heuristic": difference["lower"] > 0,
        }
        LOGGER.info("Measuring %d with the shifted dates", year.number)
        found["shifted_dates"] = _shifted_dates(year, thresholds, params, workers)
    return found


def compute(saved: Saved, params: Params, *, commit: str, workers: int) -> dict[str, Any]:
    """Everything the run publishes but its log.

    Args:
        saved: What the scoring left.
        params: The pipeline's parameters.
        commit: The commit whose code computes this.
        workers: Processes for the bootstrap; the results do not depend on it.

    Returns:
        The metrics of both years, with the run's steps and the approved files' hashes.
    """
    evaluation, settings = params.evaluation, suite.Settings.from_params(params)
    return {
        "description": (
            "The single evaluation on the test year, with the drift year as a robustness check "
            "(protocol section 10, issue 21, ADR-0028). Every model, calibrator and threshold was "
            "frozen on the validation year. The calibrated risk ranks the collisions (ADR-0014). "
            "Recorded KSI reflects both injury severity and reporting practice."
        ),
        "run": {
            "id": saved.approval.run_id,
            "commit": saved.steps[-1].commit,
            "measured_at": commit,
            "steps": [
                entry.model_dump(mode="json", include={"event", "at", "details"})
                for entry in saved.steps
            ],
            "approved_files": dict(saved.approval.files),
            "python": saved.approval.python,
            "versions": {
                name: version(name) for name in ("fairlearn", "lightgbm", "numpy", "scikit-learn")
            },
        },
        "bootstrap": subgroups.bootstrap_settings(settings),
        "budgets": list(settings.budgets),
        "primary_alert_budget": evaluation.primary_alert_budget,
        "calibration_bins": settings.calibration_bins,
        "decision_thresholds": list(evaluation.decision_curve.thresholds()),
        "minimum": {
            "collisions": evaluation.subgroup_min_collisions,
            "ksi": evaluation.subgroup_min_ksi,
        },
        "seeds": list(params.seeds),
        "years": {
            str(year.number): _year(year, saved.thresholds, params, workers) for year in saved.years
        },
    }


def as_bytes(payload: Mapping[str, Any]) -> bytes:
    """The metrics as they are written. A NaN is refused: it would not be valid JSON."""
    return (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()


def years_of(payload: Mapping[str, Any]) -> Sequence[tuple[int, Mapping[str, Any]]]:
    """The payload's years, the test year first."""
    return [(int(number), found) for number, found in payload["years"].items()]
