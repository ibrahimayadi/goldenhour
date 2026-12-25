"""Each collision's expected KSI risk, given its conditions: the ``expected_risk_lightgbm`` stage.

Issue #20, protocol §9, ADR-0027. The expected-risk model is the primary LightGBM's frozen
configuration without the ``location`` feature group. It keeps ``reporting_regime``, so that an
excess does not come from the recording system (ADR-0006). It also leaves out ``trunk_road_flag``,
which is missing for every Scottish and Welsh collision and would tell the model the country
(ADR-0007): :func:`without_country` takes it off the allowlist, so the gate refuses it.

* **Cross-fitting:** :func:`assign_folds` divides the local authorities into folds. Each fold's
  collisions, of every year, are scored by a model trained on the other folds' collisions of the
  training years. So no authority is scored by a model that saw its outcomes, and no model is
  trained on the validation year.
* **Matching:** :func:`matched` adds one constant per year to the logit of the risks, so that each
  year's expected KSI equals its recorded KSI.

Every fit and every score goes through the leakage gate, with the primary's own functions. Nothing
is tuned, and no model is saved.

Outputs:

* ``data/predictions/expected_risk.parquet``: each collision's risk before and after matching (not
  committed);
* ``reports/metrics/lightgbm_expected_risk.json``: the folds, the matching and checks per year.

Only the training and validation years are read: :func:`read_years` filters the file as it decodes
it and fails on any other year.

Run with ``python -m goldenhour.spatial.expected_risk``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from goldenhour.evaluation import metrics
from goldenhour.evaluation.validation import LABEL, outcomes, read_years
from goldenhour.evaluation.variants import Primary, fit_variant, load_primary, variant_risk
from goldenhour.features.allowlist import Allowlist, Group, load_allowlist
from goldenhour.features.table import DEFAULT_FEATURES_PATH
from goldenhour.models.boosting import BoostingConfig, load_config
from goldenhour.models.refit import DEFAULT_RECORD_PATH, DEFAULT_TUNING_PATH
from goldenhour.params import DEFAULT_PARAMS_PATH, Params, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "spatial.yaml"
DEFAULT_PREDICTIONS_PATH = REPO_ROOT / "data" / "predictions" / "expected_risk.parquet"
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_expected_risk.json"

DROPPED: tuple[Group, ...] = ("location",)
"""What the expected-risk model leaves out: coordinates, police force and local authority."""
LEFT_OUT = ("trunk_road_flag",)
"""Also left out: missing for every Scottish and Welsh collision, it gives the country away."""
AUTHORITY = "local_authority"
REGIME = "reporting_regime"
KEPT = ("collision_index", "collision_year", LABEL, AUTHORITY, REGIME)
"""What the predictions file repeats from the feature table."""

type Array = npt.NDArray[np.float64]
type Folds = npt.NDArray[np.int64]
type Mask = npt.NDArray[np.bool_]


class SpatialConfig(BaseModel):
    """``ml/configs/spatial.yaml``: what ADR-0027 sets for this layer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    folds: int = Field(ge=2)
    min_collisions: int = Field(ge=1)
    funnel_levels: tuple[float, ...] = Field(min_length=1)

    @field_validator("funnel_levels")
    @classmethod
    def _increasing_probabilities(cls, levels: tuple[float, ...]) -> tuple[float, ...]:
        inside = all(0.0 < level < 1.0 for level in levels)
        if not inside or any(low >= high for low, high in pairwise(levels)):
            raise ValueError("the funnel's levels must increase, strictly between 0 and 1")
        return levels


def load_spatial_config(path: Path = DEFAULT_CONFIG_PATH) -> SpatialConfig:
    """Load and validate ``spatial.yaml``."""
    with path.open(encoding="utf-8") as handle:
        return SpatialConfig.model_validate(yaml.safe_load(handle))


def without_country(allowlist: Allowlist) -> Allowlist:
    """The allowlist without :data:`LEFT_OUT`, so that the gate refuses those features.

    Args:
        allowlist: The loaded allowlist.

    Returns:
        A copy that permits every other feature.

    Raises:
        ValueError: If a feature to leave out is not on the allowlist, so that a renamed feature
            cannot pass unnoticed.
    """
    missing = sorted(set(LEFT_OUT) - {feature.name for feature in allowlist.features})
    if missing:
        raise ValueError(f"not on the allowlist, so it cannot be left out: {missing}")
    kept = tuple(feature for feature in allowlist.features if feature.name not in LEFT_OUT)
    return allowlist.model_copy(update={"features": kept})


def assign_folds(authorities: pd.Series, folds: int) -> Folds:
    """Each collision's fold, the same for every collision of one authority.

    Authorities are taken from the largest number of collisions to the smallest, ties in the order
    of their codes. Each goes to the fold that holds the fewest collisions so far, the first such
    fold if several do. Nothing is random, and the order of the rows does not matter.

    Args:
        authorities: Each collision's authority code. Collisions without one share a code of their
            own, and form a group like the others.
        folds: The number of folds.

    Returns:
        A fold number from 0, one per collision.

    Raises:
        ValueError: If a code is missing, or there are fewer authorities than folds.
    """
    if authorities.isna().any():
        raise ValueError("a collision has no authority code")
    counts = authorities.astype(str).value_counts()
    if len(counts) < folds:
        raise ValueError("there are fewer authorities than folds")
    held = [0] * folds
    fold_of: dict[str, int] = {}
    for code, count in sorted(counts.items(), key=lambda item: (-int(item[1]), str(item[0]))):
        smallest = held.index(min(held))
        fold_of[str(code)] = smallest
        held[smallest] += int(count)
    return np.asarray(authorities.astype(str).map(fold_of), dtype=np.int64)


def cross_fitted(
    frame: pd.DataFrame, allowlist: Allowlist, primary: Primary, *, fold: Folds, trained: Mask
) -> Array:
    """Each collision's risk, from a model that saw no collision of its authority.

    Args:
        frame: Every mapped year's rows.
        allowlist: The feature allowlist the gate checks.
        primary: The primary model's configuration.
        fold: Each row's fold, from :func:`assign_folds`.
        trained: Which rows a model may be trained on: the training years'.

    Returns:
        The uncalibrated risks, in ``frame``'s order.
    """
    risks = np.full(len(frame), np.nan)
    for held_out in sorted(set(fold.tolist())):
        scored = fold == held_out
        train = frame.loc[trained & ~scored].reset_index(drop=True)
        model = fit_variant(train, allowlist, primary, drop_groups=DROPPED)
        rows = frame.loc[scored].reset_index(drop=True)
        risks[scored] = variant_risk(model, rows, allowlist, drop_groups=DROPPED).values
        logger.info("Fold %d: %d collisions scored", held_out, len(rows))
    return risks


def matched(y: npt.ArrayLike, risk: npt.ArrayLike, epsilon: float) -> tuple[Array, float]:
    """The risks shifted by one constant on the logit scale, so that they sum to the KSI count.

    The constant is the maximum-likelihood intercept of protocol §6's calibration in the large,
    whose score equation is that equality.

    Args:
        y: One year's outcomes.
        risk: The same collisions' uncalibrated risks.
        epsilon: The clipping bound of every logit.

    Returns:
        The matched risks, and the constant.
    """
    shift = metrics.calibration_intercept(y, risk, epsilon)
    values = metrics.clipped(np.asarray(risk, dtype=np.float64), epsilon)
    return metrics.sigmoid(shift + metrics.logit(values)), shift


def _year(y: Array, risk: Array, shift: float, epsilon: float) -> dict[str, float | int]:
    return {
        "collisions": int(y.size),
        "ksi": int(y.sum()),
        "ksi_rate": float(y.mean()),
        "mean_risk_before_matching": float(risk.mean()),
        "shift": shift,
        "calibration_slope": metrics.calibration_slope(y, risk, epsilon),
        "roc_auc": metrics.roc_auc(y, risk),
    }


def run(
    features_path: Path,
    *,
    params: Params,
    allowlist: Allowlist,
    config: BoostingConfig,
    spatial: SpatialConfig,
    record_path: Path = DEFAULT_RECORD_PATH,
    tuning_path: Path = DEFAULT_TUNING_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> dict[str, Any]:
    """Fit the expected-risk models, score every mapped collision, and write both outputs.

    Args:
        features_path: The feature table.
        params: The pipeline's parameters.
        allowlist: The feature allowlist the gate checks.
        config: LightGBM's fixed settings, which must be the search's.
        spatial: The number of folds.
        record_path: The primary's refit record.
        tuning_path: The primary's search record.
        predictions_path: Where to write each collision's risks.
        metrics_path: Where to write the folds, the matching and the checks.

    Returns:
        The metrics written.

    Raises:
        ValueError: If an authority code is missing.
    """
    splits = params.splits
    years = [*splits.train_years, *splits.validation_years]
    epsilon = params.evaluation.calibration.probability_epsilon
    primary = load_primary(params, config, record_path=record_path, tuning_path=tuning_path)
    permitted = without_country(allowlist)

    frame = read_years(features_path, years)
    fold = assign_folds(frame[AUTHORITY], spatial.folds)
    trained = frame["collision_year"].isin(splits.train_years).to_numpy(dtype=np.bool_)
    risk = cross_fitted(frame, permitted, primary, fold=fold, trained=trained)

    y = outcomes(frame)
    expected = np.empty(len(frame))
    per_year = {}
    for year in years:
        rows = (frame["collision_year"] == year).to_numpy()
        expected[rows], shift = matched(y[rows], risk[rows], epsilon)
        per_year[str(year)] = _year(y[rows], risk[rows], shift, epsilon)
    payload = {
        "description": (
            "The spatial layer's expected risks (issue #20, ADR-0027, protocol section 9): the "
            "primary LightGBM's configuration without the location feature group and the trunk "
            "road flag. Every collision is scored by a model that saw no collision of its local "
            "authority, trained on the training years only. One constant per year, on the logit "
            "scale, matches the expected KSI to the recorded KSI. The checks per year are of the "
            "risks before matching; those per fold are after it. Not scored on 2024 or 2025, and "
            "no model is saved."
        ),
        "configuration": primary.describe(),
        "dropped_groups": list(DROPPED),
        "left_out": list(LEFT_OUT),
        "features": list(permitted.permitted(drop_groups=DROPPED)),
        "train_years": list(splits.train_years),
        "folds": [
            {
                "authorities": int(frame.loc[fold == number, AUTHORITY].nunique()),
                "collisions": int((fold == number).sum()),
                "train_collisions": int((trained & (fold != number)).sum()),
                "ksi": int(y[fold == number].sum()),
                "expected_ksi": float(expected[fold == number].sum()),
            }
            for number in range(spatial.folds)
        ],
        "years": per_year,
        "versions": {"lightgbm": version("lightgbm")},
    }
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    frame[list(KEPT)].assign(risk=risk, expected=expected).to_parquet(predictions_path, index=False)
    logger.info("Wrote %s", predictions_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    # A NaN would be written as invalid JSON; refuse it instead.
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    metrics_path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Wrote %s", metrics_path)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``expected_risk_lightgbm`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        args.features,
        params=load_params(),
        allowlist=load_allowlist(),
        config=load_config(),
        spatial=load_spatial_config(),
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
