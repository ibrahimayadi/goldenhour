"""The rehearsal on the validation year, before STOP 1 (ADR-0028, choice 4).

The run's own code builds the validation year's features and scores it again. Everything must come
out as the pipeline saved or published it, so the rehearsal produces no new number and writes
nothing. A difference would mean that the run does not do to the test year what the pipeline did to
the validation year.

* The features must equal the pipeline's two tables.
* The baselines' and the five seeds' scores must equal the saved ones, collision by collision.
* The pipeline did not save the scores of the borderline model and of S3. Their published metrics
  are compared instead.
* The later years are ranked and measured by the calibrated risks. The pipeline saved this year's
  from the cross-fitting only, which the frozen calibrators do not give. So the cut-offs are
  computed again from the run's own risks, and must be the frozen ones.
* S4a is left out: on this year its inputs are not the ones built here. So is S4b, which exists only
  inside the run (protocol §3).

It runs only when the owner says so.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from goldenhour.data import reference
from goldenhour.data.download import read_manifest, unsealed_years, verify_raw
from goldenhour.evaluation.metrics import budget_cutoff
from goldenhour.evaluation.suite import budget_name
from goldenhour.evaluation.validation import outcomes
from goldenhour.evaluation.variants import reported_metrics
from goldenhour.features.allowlist import load_allowlist
from goldenhour.features.borderline import with_borderline
from goldenhour.features.table import LABELS
from goldenhour.params import Params, load_params
from goldenhour.test_run.approval import (
    check_main,
    check_packages,
    check_working_copy,
)
from goldenhour.test_run.fetch import TRAINING_MANIFEST, Stored
from goldenhour.test_run.files import pipeline_file
from goldenhour.test_run.prepare import build_inputs
from goldenhour.test_run.score import (
    BASELINE_THRESHOLDS,
    BORDERLINE,
    DRIFT_BORDERLINE,
    DRIFT_FEATURES,
    FLAG_MONTHS,
    WITHOUT_REGIME,
    Models,
    frozen_cutoffs,
    load_models,
    score_year,
)

LOGGER = logging.getLogger(__name__)

RAW = "data/raw"
TOTALS = "data/reference/ras0101_unsealed.csv"
SAVED = (
    "data/predictions/baselines_validation.parquet",
    "data/predictions/lightgbm_validation.parquet",
)
"""The scores that the pipeline saved for the validation year."""
PUBLISHED = {
    BORDERLINE: ("reports/metrics/lightgbm_borderline.json", (BORDERLINE,)),
    WITHOUT_REGIME: (
        "reports/metrics/lightgbm_regime_variants.json",
        ("variants", WITHOUT_REGIME),
    ),
}
"""Where the metrics of the two models without saved scores are, and under which keys."""
HEURISTIC = "heuristic"
"""The model without a calibrated risk: its cut-offs are on its score."""
AGREEMENT = 1e-9
"""How far a recomputed metric may be from the published one: ADR-0015's tolerance."""


class RehearsalError(RuntimeError):
    """The run's code does not give what the pipeline saved or published.

    Its message names columns and metrics, never a value or a collision.
    """


def rehearse(repo: Path) -> int:
    """Build and score the validation year again, and compare.

    Args:
        repo: The repository, on ``main``'s last commit.

    Returns:
        The number of collisions compared.

    Raises:
        NotApprovedError: If the checkout is not ``main``'s last commit, or a file is not the
            pipeline's.
        RehearsalError: If anything differs.
    """
    check_main(repo)
    check_working_copy(repo)
    check_packages(repo)
    params, allowlist = load_params(), load_allowlist()
    (year,) = params.splits.validation_years
    built = _built(repo, year, params)
    _same("features", built, _pipeline_table(repo, year))
    LOGGER.info("The features of %d are the pipeline's: %d columns", year, built.shape[1])

    models = load_models(repo, params.seeds)
    scored = score_year(built.drop(columns=list(LABELS)), models, allowlist, year=year)
    for name in SAVED:
        saved = pd.read_parquet(pipeline_file(repo, name)).sort_values("collision_index")
        columns = [str(name) for name in saved.columns if str(name).endswith("_score")]
        if not columns or not set(columns) <= set(scored.columns):
            raise RehearsalError(f"{name} holds other scores: {columns}")
        kept = ["collision_index", *columns]
        _same("scores", scored[kept], saved[kept].reset_index(drop=True))
        LOGGER.info("The scores are the saved ones: %s", ", ".join(columns))
    _check_published(repo, scored, outcomes(built), params)
    _check_cutoffs(repo, scored, models, params)
    return len(scored)


def _built(repo: Path, year: int, params: Params) -> pd.DataFrame:
    """The year's inputs, by the run's own preparation."""
    manifest, published = read_manifest(repo / TRAINING_MANIFEST), reference.load_config()
    problems = verify_raw(manifest, repo / RAW)
    if problems:
        raise RehearsalError(f"{RAW} is not what data/manifest.json records: {problems}")
    totals = reference.read_unsealed(
        pipeline_file(repo, TOTALS), published, unsealed_years(params.splits)
    )
    stored = Stored(
        year=year,
        manifest=manifest,
        published=totals[year],
        published_sha256=published.sha256,
    )
    built = build_inputs(stored, repo / RAW, repo=repo, given=None)
    return built.sort_values("collision_index").reset_index(drop=True)


def _pipeline_table(repo: Path, year: int) -> pd.DataFrame:
    """The year's rows of the pipeline's two feature tables."""
    tables = [
        pd.read_parquet(pipeline_file(repo, name), filters=[("collision_year", "==", year)])
        for name in (DRIFT_FEATURES, DRIFT_BORDERLINE)
    ]
    ordered = [t.sort_values("collision_index").reset_index(drop=True) for t in tables]
    return with_borderline(*ordered)


def _same(what: str, found: pd.DataFrame, expected: pd.DataFrame) -> None:
    """Check that two tables are equal, value by value and type by type."""
    if list(found.columns) != list(expected.columns) or len(found) != len(expected):
        raise RehearsalError(f"the {what} have other columns or other collisions")
    differ = [str(name) for name in expected if not found[name].equals(expected[name])]
    if differ:
        raise RehearsalError(f"the {what} differ in {', '.join(differ)}")


def _check_published(
    repo: Path, scored: pd.DataFrame, y: npt.NDArray[np.float64], params: Params
) -> None:
    """Compare the two other models by their published metrics (ADR-0025, ADR-0023).

    On the validation year, the uncalibrated score ranks (ADR-0014).
    """
    five = reported_metrics(params.evaluation.alert_budgets)
    for name, (path, keys) in PUBLISHED.items():
        found: Any = json.loads((repo / path).read_text(encoding="utf-8"))
        for key in (*keys, "metrics"):
            found = found[key]
        score = scored[f"{name}_score"].to_numpy(dtype=np.float64)
        differ = [
            metric
            for metric, function in five.items()
            if not math.isclose(function(y, score), found[metric]["estimate"], rel_tol=AGREEMENT)
        ]
        if differ:
            raise RehearsalError(f"{name}: not the published {', '.join(differ)}")
        LOGGER.info("The metrics of %s are the published ones: %s", name, ", ".join(five))


def _check_cutoffs(repo: Path, scored: pd.DataFrame, models: Models, params: Params) -> None:
    """Fix every cut-off again on the run's own calibrated risks, and compare (ADR-0028).

    A cut-off is one collision's risk to the last digit, with the share of the collisions tied at it
    that the budget leaves. Equal cut-offs therefore flag exactly the budget they were frozen for,
    and the wrong calibrator would move them. No outcome is used.

    Any difference is an error. The message names every model that differs, not only the first, and
    says if rounding could explain it, because the rehearsal is not repeated to find out.
    """
    baselines = json.loads((repo / BASELINE_THRESHOLDS).read_text(encoding="utf-8"))
    frozen = frozen_cutoffs(baselines, models)
    del frozen[FLAG_MONTHS]
    columns = {
        name: f"{name}_score" if name == HEURISTIC else f"{name}_calibrated" for name in frozen
    }
    risks = {str(name) for name in scored if str(name).endswith("_calibrated")}
    if set(columns.values()) != {f"{HEURISTIC}_score", *risks}:
        raise RehearsalError("the frozen cut-offs are not those of the models that were scored")
    differ: dict[str, list[str]] = {}
    rounding = True
    for name, column in columns.items():
        risk = scored[column].to_numpy(dtype=np.float64)
        again = {
            budget_name(budget): asdict(budget_cutoff(risk, budget))
            for budget in params.evaluation.alert_budgets
        }
        for budget in sorted({*again, *frozen[name]}):
            found, expected = again.get(budget), frozen[name].get(budget)
            if found != expected:
                differ.setdefault(name, []).append(budget)
                rounding = rounding and _nearly(found, expected)
    if differ:
        named = "; ".join(f"{name} at {', '.join(b)}%" for name, b in differ.items())
        size = "no difference is" if rounding else "some differences are"
        raise RehearsalError(
            f"not the frozen cut-offs: {named} ({size} above {AGREEMENT:g} of the value)"
        )
    LOGGER.info("The cut-offs on the calibrated risks are the frozen ones: %s", ", ".join(columns))


def _nearly(found: dict[str, float] | None, expected: dict[str, float] | None) -> bool:
    """Whether both cut-offs exist and differ by rounding only, within :data:`AGREEMENT`."""
    if found is None or expected is None:
        return False
    return all(math.isclose(found[part], expected[part], rel_tol=AGREEMENT) for part in expected)
