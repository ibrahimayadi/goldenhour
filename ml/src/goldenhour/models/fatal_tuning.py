"""The fatal-only model's hyperparameter search on the inner split: ``tune_fatal_lightgbm``.

Issue #19, protocol §3 ("Secondary target") and §5, ADR-0026. The search is the primary model's
own (:func:`goldenhour.models.tuning.tune`, ADR-0018), with the same features, search space,
number of trials, seed and early stopping. Only the label changes: 1 for a collision recorded as
fatal, 0 for every other one, serious ones included. Each trial is fitted on the inner training
years (2019-2021), stopped early on the inner validation year (2022) and scored by PR-AUC on it.

:func:`fatal_rows` makes that change. The project's fitting code reads the label from one column,
:data:`goldenhour.evaluation.validation.LABEL`, so the rows carry ``fatal`` in that column and no
other label. The same functions then fit both targets, through the same leakage gate.

The stage reads only the inner split's years, as the primary's search does. Nothing in the
primary model's development reads what it writes.

Output: ``reports/metrics/lightgbm_fatal_tuning.json``.

Run as ``python -m goldenhour.models.fatal_tuning``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pandas as pd

from goldenhour.evaluation.validation import LABEL, read_years
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.features.table import DEFAULT_FEATURES_PATH, LABELS
from goldenhour.models import tuning
from goldenhour.models.boosting import BoostingConfig, load_config
from goldenhour.params import DEFAULT_PARAMS_PATH, Params, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_TUNING_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_fatal_tuning.json"

FATAL = "fatal"
"""The secondary target: a collision recorded as fatal (protocol §3)."""


def fatal_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """The same rows with ``fatal`` as the label the fitting code reads, and no other label.

    For fitting and scoring only. The label column keeps its name, ``ksi``, and no longer holds KSI:
    anything about KSI itself must come from the original rows, and an output that counts this
    label must call it fatal.

    Args:
        frame: Rows of the feature table, with its labels.

    Returns:
        A copy whose :data:`~goldenhour.evaluation.validation.LABEL` column holds ``fatal``.

    Raises:
        ValueError: If either label is not true or false on every row, or a fatal collision is
            not a KSI one.
    """
    for label in (LABEL, FATAL):
        if frame[label].dtype != bool:
            raise ValueError(f"{label} must be true or false on every row")
    if (frame[FATAL] & ~frame[LABEL]).any():
        raise ValueError("a fatal collision is not a KSI collision: rebuild the feature table")
    labels = [label for label in LABELS if label in frame.columns]
    return frame.drop(columns=labels).assign(**{LABEL: frame[FATAL]})


def run(
    features_path: Path = DEFAULT_FEATURES_PATH,
    *,
    params: Params,
    allowlist: Allowlist,
    config: BoostingConfig,
    tuning_path: Path = DEFAULT_TUNING_PATH,
) -> dict[str, Any]:
    """Read the inner split's years, run the search on the fatal label and write its record.

    Args:
        features_path: The feature table.
        params: The pipeline's parameters: splits, seeds and tuning settings.
        allowlist: The feature allowlist the gate checks.
        config: LightGBM's fixed settings, search space and most rounds.
        tuning_path: Where to write the record.

    Returns:
        The record.

    Raises:
        ValueError: Unless the inner split has exactly one validation year.
    """
    splits = params.splits
    if len(splits.inner_validation_years) != 1:
        raise ValueError("the inner split needs exactly one validation year")
    rows = fatal_rows(
        read_years(features_path, [*splits.inner_train_years, *splits.inner_validation_years])
    )
    in_validation = rows["collision_year"].isin(splits.inner_validation_years).to_numpy()
    train = rows.loc[~in_validation].reset_index(drop=True)
    validation = rows.loc[in_validation].reset_index(drop=True)
    result = tuning.tune(
        train,
        validation,
        allowlist,
        config=config,
        seed=params.seeds[0],
        trials=params.tuning.optuna_trials,
        early_stopping_rounds=params.tuning.early_stopping_rounds,
    )
    payload = {
        "description": (
            "The fatal-only model's hyperparameter search on the inner split (issue #19, "
            "ADR-0026, protocol sections 3 and 5): the primary model's search with the label "
            "fatal or not. Each trial is fitted on the inner training years, stopped early and "
            "scored by PR-AUC on the inner validation year."
        ),
        "target": FATAL,
        "years": {
            "train": list(splits.inner_train_years),
            "validation": list(splits.inner_validation_years),
        },
        "collisions": {"train": len(train), "validation": len(validation)},
        "fatal": {"train": int(train[LABEL].sum()), "validation": int(validation[LABEL].sum())},
        "seed": params.seeds[0],
        "early_stopping_rounds": params.tuning.early_stopping_rounds,
        "sampler": (
            "Optuna's TPESampler with its defaults, seeded with the seed; one trial at a time"
        ),
        "config": config.model_dump(mode="json"),
        "versions": {"lightgbm": version("lightgbm"), "optuna": version("optuna")},
        **result,
    }
    tuning_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    tuning_path.write_bytes(text.encode("utf-8"))
    logger.info(
        "best trial %d: PR-AUC %.4f after %d rounds",
        result["best"]["number"],
        result["best"]["pr_auc"],
        result["best"]["rounds"],
    )
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Run the fatal-only search's stage.

    Args:
        argv: The command-line arguments; ``None`` reads the process's.

    Returns:
        The exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--tuning", type=Path, default=DEFAULT_TUNING_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run(
        args.features,
        params=load_params(),
        allowlist=load_allowlist(),
        config=load_config(),
        tuning_path=args.tuning,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
