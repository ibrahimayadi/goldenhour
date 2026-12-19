"""The baselines' thresholds frozen from 2023: the DVC ``freeze_baseline_thresholds`` stage.

Protocol §10 freezes every threshold from the validation year, the baselines' included (ADR-0021,
D3). This stage fixes them now, so the owner can review them before the test run.

* It checks ``models/baselines.pkl``'s MD5 against the one ``dvc.lock`` records for the
  ``validate_baselines`` stage, and only then loads the file. It never loads a pickle the
  pipeline did not write.
* It reads the validation year's features. No outcome reaches the thresholds.
* The prior rate and the logistic regression: each frozen model and its refit calibrator are
  applied through the gate. The heuristic: its score, with the frozen speed limit.
* Each recomputed score must equal the one the baselines' stage saved for the same collision.
* Each budget's cut-off is then fixed, with the fraction of the collisions tied at it that the
  budget flags, and their number (protocol §6).

Output: ``reports/metrics/baselines_thresholds.json``. ``models/baselines.pkl`` is not changed.

Only the validation year is read. The parquet reader applies a year filter, so no other year's
rows reach the stage. No 2024 collision, vehicle or casualty record was ever stored (ADR-0005).

Run with ``python -m goldenhour.evaluation.baseline_thresholds``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import sklearn
import yaml

from goldenhour.evaluation import metrics, suite, validation
from goldenhour.evaluation.calibration import Calibrator, Constant, Isotonic, Platt
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.features.table import DEFAULT_FEATURES_PATH, select
from goldenhour.models import baselines
from goldenhour.models.gate import calibrate, predict_risk
from goldenhour.params import Params, load_params

logger = logging.getLogger(__name__)

DEFAULT_LOCK_PATH = validation.REPO_ROOT / "dvc.lock"
DEFAULT_THRESHOLDS_PATH = validation.REPO_ROOT / "reports" / "metrics" / "baselines_thresholds.json"
STAGE = "validate_baselines"
"""The stage that writes the frozen baselines, whose ``dvc.lock`` entry vouches for them."""
SCALES = {
    "prior_rate": "calibrated risk",
    "heuristic": f"score, the number of criteria met (0 to {baselines.HEURISTIC_MAX_SCORE})",
    "logistic_regression": "calibrated risk",
}
"""What each baseline's cut-offs are on, in the order of every table."""
METHODS: dict[type, str] = {Constant: "constant", Platt: "platt", Isotonic: "isotonic"}
"""Each calibrator class's method name, as the baselines' metrics file gives it."""


class StageError(RuntimeError):
    """The frozen baselines cannot be trusted or do not reproduce their saved scores."""


def _md5(data: bytes) -> str:
    # DVC's content hash, compared as a checksum, not used for security.
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def md5(path: Path) -> str:
    """The file's MD5, as DVC records it for an output."""
    return _md5(path.read_bytes())


def recorded_md5(lock_path: Path, output: str) -> str:
    """The MD5 that ``dvc.lock`` records for ``output`` of the ``validate_baselines`` stage.

    Args:
        lock_path: The pipeline's ``dvc.lock``.
        output: The output's path as the lock gives it, relative to the lock's directory.

    Raises:
        StageError: If the lock has no such stage, or not exactly one such output with an MD5.
    """
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    try:
        outs = lock["stages"][STAGE]["outs"]
    except (KeyError, TypeError) as error:
        raise StageError(f"{lock_path} records no outputs for the stage {STAGE}") from error
    if not isinstance(outs, list) or not all(isinstance(entry, dict) for entry in outs):
        raise StageError(f"{lock_path} records no list of outputs for the stage {STAGE}")
    found = [entry.get("md5") for entry in outs if entry.get("path") == output]
    if len(found) != 1 or not isinstance(found[0], str):
        raise StageError(f"{lock_path} does not record one MD5 for {output} in {STAGE}")
    return found[0]


def load_frozen(models_path: Path, lock_path: Path) -> baselines.FrozenBaselines:
    """The frozen baselines, loaded only if the file is the one ``dvc.lock`` records.

    The file is read once: the bytes that are hashed are the bytes that are loaded.

    Raises:
        StageError: If the file is not under the lock's directory, its MD5 is not the recorded
            one (checked before the file is loaded), it holds anything but the frozen baselines,
            or they were fitted with another scikit-learn version than this environment's.
    """
    # Only the directory is resolved: a link to DVC's cache would not be the lock's path.
    located = models_path.parent.resolve() / models_path.name
    try:
        output = located.relative_to(lock_path.parent.resolve()).as_posix()
    except ValueError as error:
        raise StageError(f"{models_path} is not a pipeline output of {lock_path}") from error
    expected = recorded_md5(lock_path, output)
    data = models_path.read_bytes()
    actual = _md5(data)
    if actual != expected:
        raise StageError(
            f"{models_path} has MD5 {actual}, not the {expected} that {lock_path} records: "
            "it is not the file the pipeline wrote, so it is not loaded"
        )
    frozen = pickle.loads(data)  # noqa: S301 - these bytes have the MD5 dvc.lock records
    if not isinstance(frozen, baselines.FrozenBaselines):
        raise StageError(f"{models_path} does not hold the frozen baselines")
    if frozen.sklearn_version != sklearn.__version__:
        raise StageError(
            f"the baselines were fitted with scikit-learn {frozen.sklearn_version}, not this "
            f"environment's {sklearn.__version__}. Refitting them on the validation year "
            f"({STAGE}) needs the owner's decision (ADR-0021)"
        )
    return frozen


@dataclass(frozen=True)
class Scores:
    """One baseline's validation-year scores."""

    raw: npt.NDArray[np.float64]
    """The uncalibrated risk, or the heuristic's score: what the baselines' stage saved."""
    thresholded: npt.NDArray[np.float64]
    """What the cut-offs are on: the refit calibrator's risk, or the heuristic's score."""


def score(
    frozen: baselines.FrozenBaselines, features: pd.DataFrame, allowlist: Allowlist
) -> dict[str, Scores]:
    """Each baseline's scores, from the frozen models through the gate, and no outcome.

    Args:
        frozen: The frozen baselines.
        features: The validation year's model input.
        allowlist: The loaded allowlist.
    """
    scored: dict[str, Scores] = {}
    pairs: dict[str, tuple[Any, Calibrator]] = {
        "prior_rate": (frozen.prior_rate, frozen.prior_rate_calibrator),
        "logistic_regression": (frozen.logistic_regression, frozen.logistic_regression_calibrator),
    }
    for name, (model, calibrator) in pairs.items():
        risk = predict_risk(model, features, allowlist)
        scored[name] = Scores(raw=risk.values, thresholded=calibrate(calibrator, risk).values)
    heuristic = baselines.heuristic_score(features, allowlist, frozen.min_speed_limit)
    values = heuristic.astype(np.float64)
    scored["heuristic"] = Scores(raw=values, thresholded=values)
    return {name: scored[name] for name in SCALES}


def check_saved(keys: pd.Series, scored: Mapping[str, Scores], predictions_path: Path) -> None:
    """Each recomputed score must equal, exactly, the one the baselines' stage saved.

    Only the collisions' keys and the uncalibrated scores are read from the saved predictions,
    never a label.

    Raises:
        StageError: If the collisions or any score differ.
    """
    columns = ["collision_index", *(f"{name}_score" for name in scored)]
    saved = pd.read_parquet(predictions_path, columns=columns)
    if not np.array_equal(saved["collision_index"].to_numpy(), keys.to_numpy()):
        raise StageError(f"{predictions_path} does not hold the same collisions in the same order")
    for name, values in scored.items():
        if not np.array_equal(saved[f"{name}_score"].to_numpy(dtype=np.float64), values.raw):
            raise StageError(f"the frozen {name} does not reproduce its saved scores")


def cutoffs(values: npt.NDArray[np.float64], budgets: Sequence[float]) -> dict[str, Any]:
    """Each budget's cut-off, with the share of the collisions tied at it that it flags.

    The number of those collisions is given too. No outcome is used: the cut-offs are quantiles
    of ``values``.
    """
    frozen: dict[str, Any] = {}
    for budget in budgets:
        cut = metrics.budget_cutoff(values, budget)
        frozen[suite.budget_name(budget)] = {
            "score": cut.score,
            "tied_fraction": cut.tied_fraction,
            "collisions_at_cutoff": int(np.count_nonzero(values == cut.score)),
        }
    return frozen


def thresholds_payload(
    year: int,
    frozen: baselines.FrozenBaselines,
    scored: Mapping[str, Scores],
    params: Params,
) -> dict[str, Any]:
    """The thresholds file: every baseline's frozen cut-offs on the validation year."""
    budgets = params.evaluation.alert_budgets
    models: dict[str, Any] = {
        name: {"scale": scale, "thresholds": cutoffs(scored[name].thresholded, budgets)}
        for name, scale in SCALES.items()
    }
    models["prior_rate"]["calibrator"] = METHODS[type(frozen.prior_rate_calibrator)]
    models["logistic_regression"]["calibrator"] = METHODS[
        type(frozen.logistic_regression_calibrator)
    ]
    models["heuristic"]["min_speed_limit_mph"] = frozen.min_speed_limit
    return {
        "description": (
            "The baselines' cut-offs at the alert budgets, fixed on the validation year without "
            "outcomes and frozen for the test run (protocol sections 6 and 10, ADR-0021). They "
            "come from models/baselines.pkl, loaded only after its MD5 matched dvc.lock's."
        ),
        "year": year,
        "collisions": int(next(iter(scored.values())).raw.size),
        "budgets": list(budgets),
        "primary_alert_budget": params.evaluation.primary_alert_budget,
        "models": models,
        "versions": {"scikit-learn": frozen.sklearn_version},
    }


def run(
    features_path: Path,
    *,
    params: Params,
    allowlist: Allowlist,
    models_path: Path = validation.DEFAULT_MODELS_PATH,
    lock_path: Path = DEFAULT_LOCK_PATH,
    predictions_path: Path = validation.DEFAULT_PREDICTIONS_PATH,
    thresholds_path: Path = DEFAULT_THRESHOLDS_PATH,
) -> dict[str, Any]:
    """Load the frozen baselines, fix their thresholds on the validation year, and write them.

    Returns:
        The thresholds written to ``thresholds_path``.

    Raises:
        ValueError: If there is not exactly one validation year.
    """
    splits = params.splits
    if len(splits.validation_years) != 1:
        raise ValueError("the thresholds are fixed on exactly one validation year")
    (year,) = splits.validation_years
    frozen = load_frozen(models_path, lock_path)
    frame = validation.read_years(features_path, [year])
    scored = score(frozen, select(frame, allowlist), allowlist)
    check_saved(frame["collision_index"], scored, predictions_path)
    payload = thresholds_payload(year, frozen, scored, params)
    thresholds_path.parent.mkdir(parents=True, exist_ok=True)
    # A NaN would be written as invalid JSON; refuse it instead.
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    thresholds_path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Wrote %s", thresholds_path)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``freeze_baseline_thresholds`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.features, params=load_params(), allowlist=load_allowlist())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
