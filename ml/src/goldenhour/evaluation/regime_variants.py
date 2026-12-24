"""S3 and S4a, on the validation year: the DVC ``regime_variants_lightgbm`` stage.

Issue #61, ADR-0025. Two of the protocol's sensitivity analyses on the label (§3). Each is the
primary LightGBM's frozen configuration (:mod:`goldenhour.evaluation.variants`) fitted again on
the training years (2019-2022) with one change to the ``reporting_regime`` feature:

* **S3** leaves the feature out;
* **S4a** builds it from the **flag-derived switch month** of the four forces whose DfT date
  disagrees with the record flag (``params.yaml``), and from DfT's date for every other force. The
  months are never called adoption dates (protocol §3).

They run only after the primary model, its calibrator and its thresholds are frozen on the
validation year (2023): the stage reads their record, refits the primary model, and stops unless
it is the published one. Nothing here changes the primary model or any development decision.

On the validation year each variant:

* is compared with the primary model on the ranking metrics, from uncalibrated scores (ADR-0014),
  by a paired bootstrap on the primary's resamples (protocol §7);
* is reported with every other metric of protocol §6 as a point estimate, its calibration curve
  and its decision curve among them;
* gets its own calibrator, chosen and refit by ADR-0013's rule, and its own thresholds at the alert
  budgets (ADR-0021), as the model with the borderline tier did (ADR-0023, E7). They are frozen
  for the single test run, which scores both variants with the first seed (protocol §10).

S4a's regime is rebuilt from the feature table's own force, year and month. Built with DfT's dates
it must be the table's feature on every row, or the stage stops: so the four months are the only
change. Only the training and validation years are read.

Outputs:

* ``reports/metrics/lightgbm_regime_variants.json`` (DVC metrics). The ``report_regime_variants``
  stage writes its table (:mod:`goldenhour.evaluation.regime_variants_report`);
* ``models/lightgbm_no_regime_frozen.pkl`` and ``models/lightgbm_flag_months_frozen.pkl``: the
  frozen models, each a :class:`goldenhour.models.frozen_variant.FrozenVariant`.

Run with ``python -m goldenhour.evaluation.regime_variants``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import sklearn

from goldenhour.data import reporting_systems
from goldenhour.data.codebook import read_codebook
from goldenhour.evaluation import metrics, suite
from goldenhour.evaluation.ablation import (
    PRIMARY,
    S3_GROUP,
    Variant,
    check_committed,
    check_primary_fit,
    check_primary_intervals,
    fit_and_score,
)
from goldenhour.evaluation.bootstrap import Interval
from goldenhour.evaluation.calibration import CalibrationChoice, choose_calibrator
from goldenhour.evaluation.lightgbm_validation import DEFAULT_CURVES_PATH as PRIMARY_CURVES_PATH
from goldenhour.evaluation.lightgbm_validation import DEFAULT_METRICS_PATH as PRIMARY_METRICS_PATH
from goldenhour.evaluation.lightgbm_validation import (
    MODEL,
    StageError,
    collisions_at,
    point_estimates,
    priority_levels,
    thresholds,
)
from goldenhour.evaluation.validation import check_order_preserving, outcomes, read_years
from goldenhour.evaluation.variants import (
    Primary,
    Task,
    fit_variant,
    intervals,
    load_primary,
    reported_metrics,
    variant_risk,
)
from goldenhour.features.allowlist import Allowlist, Group, load_allowlist
from goldenhour.features.table import DEFAULT_FEATURES_PATH, load_forces
from goldenhour.models import refit
from goldenhour.models.boosting import Boosting, BoostingConfig
from goldenhour.models.boosting import load_config as load_boosting_config
from goldenhour.models.frozen import FrozenSeed
from goldenhour.models.frozen_variant import FrozenVariant
from goldenhour.models.gate import Risk
from goldenhour.params import DEFAULT_PARAMS_PATH, Params, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_regime_variants.json"

WITHOUT_REGIME = "without_regime"
"""S3's name in the outputs and in its frozen model."""
FLAG_MONTHS = "flag_switch_months"
"""S4a's name in the outputs and in its frozen model."""
DEFAULT_MODEL_PATHS: Mapping[str, Path] = {
    WITHOUT_REGIME: REPO_ROOT / "models" / "lightgbm_no_regime_frozen.pkl",
    FLAG_MONTHS: REPO_ROOT / "models" / "lightgbm_flag_months_frozen.pkl",
}
DIFFERENCE = "minus_primary"
REGIME = "reporting_regime"

Adoption = Mapping[str, tuple[str, date | None]]
"""``police_force`` code -> (force, first day of its switch month, or None if it never switched)."""


def with_flag_months(
    adoption: Adoption, months: Mapping[str, str]
) -> dict[str, tuple[str, date | None]]:
    """DfT's adoption dates with the flag-derived switch month in place of some forces' dates.

    Args:
        adoption: DfT's dates, by ``police_force`` code.
        months: Force -> its flag-derived switch month, ``YYYY-MM``.

    Returns:
        ``adoption`` with the named forces' dates replaced under every code they have.

    Raises:
        StageError: If a named force has no DfT date, or its DfT date is already that month.
    """
    published = dict(adoption.values())
    starts = {force: date.fromisoformat(f"{month}-01") for force, month in months.items()}
    for force, start in starts.items():
        if published.get(force) is None:
            raise StageError(f"{force} has no DfT date for a flag-derived switch month to replace")
        if published[force] == start:
            raise StageError(f"{force}'s flag-derived switch month is DfT's own date")
    return {code: (force, starts.get(force, start)) for code, (force, start) in adoption.items()}


def regime_of(frame: pd.DataFrame, adoption: Adoption) -> pd.Series:
    """Whether each collision's force had switched by the month of the collision.

    Every switch is on the first of a month, so the collision's month decides, not its day.

    Args:
        frame: The feature table's rows, with ``police_force``, ``collision_year`` and ``month``.
        adoption: The switch dates to use.

    Returns:
        The regime feature these dates give, aligned with ``frame``.
    """
    first = "01/" + frame["month"].astype("string") + "/" + frame["collision_year"].astype("string")
    return reporting_systems.injury_based_period(
        pd.DataFrame({"police_force": frame["police_force"], "date": first}), adoption
    )


def with_flag_regime(
    frame: pd.DataFrame, adoption: Adoption, months: Mapping[str, str]
) -> tuple[pd.DataFrame, npt.NDArray[np.bool_]]:
    """``frame`` with S4a's regime feature, and which collisions it changes.

    Args:
        frame: The feature table's rows.
        adoption: DfT's dates, by ``police_force`` code.
        months: Force -> its flag-derived switch month.

    Returns:
        A copy with the new feature, and True for each collision whose regime differs.

    Raises:
        StageError: If DfT's dates do not give ``frame``'s own feature on every row, so that the
            months would not be the only change.
    """
    current = frame[REGIME].to_numpy(dtype=bool)
    if not np.array_equal(regime_of(frame, adoption).to_numpy(dtype=bool), current):
        raise StageError("the regime rebuilt with DfT's dates is not the feature table's")
    new = regime_of(frame, with_flag_months(adoption, months)).to_numpy(dtype=bool)
    return frame.assign(**{REGIME: new}), new != current


def changes_by_force(
    frame: pd.DataFrame,
    changed: npt.NDArray[np.bool_],
    adoption: Adoption,
    months: Mapping[str, str],
    year: int,
) -> dict[str, dict[str, str | int]]:
    """For each replaced force: both months, and how many collisions change in each part.

    Args:
        frame: The rows the regime was rebuilt for.
        changed: Which of them change.
        adoption: DfT's dates, by ``police_force`` code.
        months: Force -> its flag-derived switch month.
        year: The validation year; the other rows are the training years'.

    Returns:
        The forces, in ``months``' order.

    Raises:
        StageError: If a force's month changes no collision.
    """
    published = dict(adoption.values())
    names = frame["police_force"].map({code: force for code, (force, _) in adoption.items()})
    in_validation = (frame["collision_year"] == year).to_numpy()
    entries: dict[str, dict[str, str | int]] = {}
    for force, month in months.items():
        own = changed & (names == force).to_numpy()
        if not own.any():
            raise StageError(f"{force}'s flag-derived switch month changes no collision")
        start = published[force]
        if start is None:  # pragma: no cover - with_flag_months refused it
            raise StageError(f"{force} has no DfT date")
        entries[force] = {
            "dft_month": f"{start:%Y-%m}",
            "flag_switch_month": month,
            "train_collisions": int((own & ~in_validation).sum()),
            "validation_collisions": int((own & in_validation).sum()),
        }
    return entries


def published_estimates(committed: Mapping[str, Any], seed: int) -> dict[str, Any]:
    """The primary model's published record: its point estimates, calibrator and thresholds.

    Args:
        committed: ``lightgbm_validation.json``, as ``validate_lightgbm`` wrote it when it froze
            the primary model.
        seed: The primary model's seed.

    Returns:
        Every metric's estimate (``point_estimates``), and the diagnostics before calibration.

    Raises:
        StageError: If the record has no calibrator or thresholds for the primary model: the
            sensitivity analyses run only once it is frozen (protocol §3).
    """
    found = [entry for entry in committed["by_seed"] if entry["seed"] == seed]
    if len(found) != 1 or not (found[0].get("calibration") and found[0].get("thresholds")):
        raise StageError("the primary model is not frozen: S3 and S4a run only after it is")
    return {
        "point_estimates": found[0]["metrics"],
        "before_calibration": found[0]["before_calibration"],
    }


def curves_of(
    y: npt.NDArray[np.float64], calibrated: npt.NDArray[np.float64], params: Params
) -> dict[str, Any]:
    """A model's calibration curve and decision curve (protocol §6), as the primary model's are.

    Args:
        y: The validation year's outcomes.
        calibrated: The model's cross-fitted calibrated predictions.
        params: The pipeline's parameters: the bins and the decision curve's grid.

    Returns:
        Each bin's size, mean prediction and observed rate, and the net benefit at each threshold.
    """
    curve = metrics.calibration_curve(y, calibrated, params.evaluation.calibration_bins)
    grid = params.evaluation.decision_curve.thresholds()
    return {
        "calibration_curve": {
            "count": curve.count.tolist(),
            "predicted": curve.predicted.tolist(),
            "observed": curve.observed.tolist(),
        },
        "net_benefit": metrics.decision_curve(y, calibrated, grid).tolist(),
    }


def published_curves(
    curves: Mapping[str, Any], *, year: int, seed: int, params: Params
) -> dict[str, Any]:
    """The primary model's published calibration curve and decision curve.

    Args:
        curves: ``lightgbm_curves.json``, as ``validate_lightgbm`` wrote it.
        year: The validation year.
        seed: The primary model's seed.
        params: The pipeline's parameters: the decision curve's grid.

    Returns:
        The same two curves as :func:`curves_of`.

    Raises:
        StageError: If they are of another year, seed or grid than the variants'.
    """
    decision = curves["decision_curve"]
    grid = list(params.evaluation.decision_curve.thresholds())
    if (curves["year"], curves["seed"], decision["thresholds"]) != (year, seed, grid):
        raise StageError("lightgbm_curves.json is of another year, seed or grid: rerun it")
    return {
        "calibration_curve": curves["calibration_curve"][MODEL],
        "net_benefit": decision[MODEL],
    }


@dataclass(frozen=True, eq=False)
class Fitted:
    """One variant: its model, its scores and what was fitted on the validation year."""

    name: str
    drop_groups: tuple[Group, ...]
    features: list[str]
    model: Boosting
    risk: Risk
    choice: CalibrationChoice
    cutoffs: dict[str, metrics.Cutoff]


def fit_and_freeze(
    name: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    allowlist: Allowlist,
    primary: Primary,
    params: Params,
    *,
    drop_groups: tuple[Group, ...] = (),
) -> Fitted:
    """Fit one variant, then choose its calibrator and set its thresholds on the validation year.

    The rules are the primary model's: ADR-0013's choice of calibrator, on the same folds, because
    they depend only on the outcomes and the first seed, and ADR-0021's thresholds.

    Args:
        name: The variant's name.
        train: The training years' rows.
        validation: The validation year's rows.
        allowlist: The feature allowlist the gate checks.
        primary: The configuration to reuse.
        params: The pipeline's parameters.
        drop_groups: The feature groups the variant leaves out.

    Returns:
        The variant, ready to report and to freeze.

    Raises:
        StageError: If the model is constant, so that its calibration is only the KSI rate.
        RuntimeError: If the refit calibrator reverses the ranking.
    """
    model = fit_variant(train, allowlist, primary, drop_groups=drop_groups)
    risk = variant_risk(model, validation, allowlist, drop_groups=drop_groups)
    calibration = params.evaluation.calibration
    choice = choose_calibrator(
        outcomes(validation),
        risk,
        folds=calibration.cv_folds,
        seed=params.seeds[0],
        epsilon=calibration.probability_epsilon,
    )
    if choice.method == "constant":
        raise StageError(f"the model {name} is constant")
    check_order_preserving(name, choice.calibrator)
    return Fitted(
        name=name,
        drop_groups=drop_groups,
        features=list(allowlist.permitted(drop_groups=drop_groups)),
        model=model,
        risk=risk,
        choice=choice,
        cutoffs=thresholds(choice.calibrator, risk, params.evaluation.alert_budgets),
    )


def entry_of(
    fitted: Fitted,
    y: npt.NDArray[np.float64],
    results: Mapping[tuple[str, str, str], Interval],
    settings: suite.Settings,
    params: Params,
) -> dict[str, Any]:
    """One variant's part of the output.

    Args:
        fitted: The variant.
        y: The validation year's outcomes.
        results: Every interval, by (variant, part, metric).
        settings: The protocol's settings.
        params: The pipeline's parameters.

    Returns:
        Its features, its intervals, its paired differences from the primary model, the other
        metrics' point estimates (ADR-0014), its two curves, its calibrator and its thresholds.
    """
    choice, risk = fitted.choice, fitted.risk
    at_cutoff = collisions_at(choice.calibrator, risk, fitted.cutoffs)
    prediction = suite.Predictions(score=risk.values, calibrated=choice.cross_fitted)
    reported = reported_metrics(settings.budgets)
    return {
        "dropped_groups": list(fitted.drop_groups),
        "features": len(fitted.features),
        "metrics": {name: asdict(results[fitted.name, "metrics", name]) for name in reported},
        DIFFERENCE: {name: asdict(results[fitted.name, DIFFERENCE, name]) for name in reported},
        "point_estimates": point_estimates(y, prediction, settings),
        "before_calibration": suite.point_estimates(y, risk.values, settings),
        **curves_of(y, choice.cross_fitted, params),
        "calibration": {
            "method": choice.method,
            "platt_log_loss": choice.platt_log_loss,
            "isotonic_log_loss": choice.isotonic_log_loss,
        },
        "thresholds": {
            name: {
                "score": cut.score,
                "tied_fraction": cut.tied_fraction,
                "collisions_at_cutoff": at_cutoff[name],
            }
            for name, cut in fitted.cutoffs.items()
        },
    }


def frozen_of(fitted: Fitted, params: Params) -> FrozenVariant:
    """The variant as the single test run will load it."""
    return FrozenVariant(
        name=fitted.name,
        include_borderline=False,
        drop_groups=fitted.drop_groups,
        frozen=FrozenSeed(
            seed=params.seeds[0],
            model=fitted.model,
            calibrator=fitted.choice.calibrator,
            thresholds=fitted.cutoffs,
        ),
        priority_levels=priority_levels(params),
        lightgbm_version=version("lightgbm"),
        sklearn_version=sklearn.__version__,
    )


def run(
    features_path: Path = DEFAULT_FEATURES_PATH,
    *,
    params: Params,
    allowlist: Allowlist,
    config: BoostingConfig,
    adoption: Adoption,
    record_path: Path = refit.DEFAULT_RECORD_PATH,
    tuning_path: Path = refit.DEFAULT_TUNING_PATH,
    primary_metrics_path: Path = PRIMARY_METRICS_PATH,
    primary_curves_path: Path = PRIMARY_CURVES_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    model_paths: Mapping[str, Path] = DEFAULT_MODEL_PATHS,
    workers: int = 1,
) -> dict[str, Any]:
    """Refit the primary model, fit S3 and S4a, compare them, freeze both, and write.

    The records are checked before any data is read.

    Args:
        features_path: The feature table.
        params: The pipeline's parameters, S4a's months among them.
        allowlist: The feature allowlist the gate checks.
        config: LightGBM's fixed settings, which must be the search's.
        adoption: DfT's adoption dates, by ``police_force`` code.
        record_path: The refit's record.
        tuning_path: The search's record.
        primary_metrics_path: The primary model's metrics, ``lightgbm_validation.json``.
        primary_curves_path: The primary model's curves, ``lightgbm_curves.json``.
        metrics_path: Where to write the output.
        model_paths: Where to pickle each frozen variant, by its name.
        workers: Processes for the bootstrap; the results do not depend on it.

    Returns:
        The output written to ``metrics_path``.

    Raises:
        ValueError: If there is not exactly one validation year.
        StageError: If the records disagree, the primary model is not frozen or its refit is not
            the published one, S4a's months are not the only change, or a variant is constant.
    """
    splits = params.splits
    if len(splits.validation_years) != 1:
        raise ValueError("the stage scores exactly one validation year")
    (year,) = splits.validation_years
    settings = suite.Settings.from_params(params)
    primary = load_primary(params, config, record_path=record_path, tuning_path=tuning_path)
    committed = json.loads(primary_metrics_path.read_text(encoding="utf-8"))
    check_committed(committed, primary, settings, year)
    published = published_estimates(committed, primary.seed) | published_curves(
        json.loads(primary_curves_path.read_text(encoding="utf-8")),
        year=year,
        seed=primary.seed,
        params=params,
    )
    months = params.sensitivity.adoption_dates.evidence_months()

    frame = read_years(features_path, [*splits.train_years, year])
    in_validation = (frame["collision_year"] == year).to_numpy()

    def parts(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        return (
            table.loc[~in_validation].reset_index(drop=True),
            table.loc[in_validation].reset_index(drop=True),
        )

    train, validation = parts(frame)
    y = outcomes(validation)
    reported = reported_metrics(settings.budgets)
    first = fit_and_score(train, validation, allowlist, primary, Variant(PRIMARY))
    check_primary_fit(first, y, primary)
    own = intervals(
        y,
        {name: Task(metric, first.score) for name, metric in reported.items()},
        settings,
        workers=workers,
    )
    check_primary_intervals(own, committed)
    logger.info("primary: refitted, and its intervals are the committed ones")

    flagged, changed = with_flag_regime(frame, adoption, months)
    changes = changes_by_force(frame, changed, adoption, months, year)
    variants = [
        fit_and_freeze(
            WITHOUT_REGIME, train, validation, allowlist, primary, params, drop_groups=(S3_GROUP,)
        ),
        fit_and_freeze(FLAG_MONTHS, *parts(flagged), allowlist, primary, params),
    ]
    tasks = {
        (item.name, part, name): Task(metric, item.risk.values, reference)
        for item in variants
        for part, reference in (("metrics", None), (DIFFERENCE, first.score))
        for name, metric in reported.items()
    }
    results = intervals(y, tasks, settings, workers=workers)
    payload: dict[str, Any] = {
        "description": (
            "The primary LightGBM without the reporting-regime feature (S3), and with it built from"
            " the flag-derived switch months of four forces (S4a), on the validation year (issue"
            " #61, ADR-0025, protocol section 3). Both are in the primary's frozen configuration,"
            " compared with it by paired bootstrap, then calibrated and thresholded on the"
            " validation year and frozen for the test run. The primary's point estimates and"
            " curves are copied from lightgbm_validation.json and lightgbm_curves.json."
            " Recorded KSI reflects both injury severity and reporting practice."
        ),
        "year": year,
        "collisions": int(y.size),
        "ksi": int(y.sum()),
        "bootstrap": {
            "resamples": settings.resamples,
            "confidence": settings.confidence,
            "seed": settings.seed,
        },
        "budgets": list(settings.budgets),
        "primary_alert_budget": params.evaluation.primary_alert_budget,
        "decision_thresholds": list(params.evaluation.decision_curve.thresholds()),
        "configuration": primary.describe(),
        "train_years": first.train_years,
        "train_collisions": first.train_collisions,
        PRIMARY: {
            "features": len(first.features),
            "metrics": {name: asdict(own[name]) for name in reported},
            **published,
        },
        "variants": {item.name: entry_of(item, y, results, settings, params) for item in variants},
        "flag_switch_months": changes,
        "priority_levels": priority_levels(params),
        "versions": {"lightgbm": version("lightgbm"), "scikit-learn": sklearn.__version__},
    }
    for item in variants:
        difference = results[item.name, DIFFERENCE, "pr_auc"]
        logger.info(
            "%s: PR-AUC minus the primary %.4f (%.4f to %.4f), calibrated by %s",
            item.name,
            difference.estimate,
            difference.lower,
            difference.upper,
            item.choice.method,
        )
    # Serialised before any file is written, so a payload that is not valid JSON leaves no frozen
    # model without its metrics.
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    for item in variants:
        path = model_paths[item.name]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(frozen_of(item, params), handle, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Wrote %s", path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Wrote %s", metrics_path)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``regime_variants_lightgbm`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="processes for the bootstrap; the results do not depend on it",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    forces = load_forces(
        read_codebook(),
        reporting_systems.DEFAULT_CONFIG_PATH,
        reporting_systems.DEFAULT_TABLE_PATH,
    )
    run(
        args.features,
        params=load_params(),
        allowlist=load_allowlist(),
        config=load_boosting_config(),
        adoption=forces.adoption,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
