"""LightGBM's refit on the training years, and its class-weighting choice (protocol §5, ADR-0019).

The search's best trial (``reports/metrics/lightgbm_tuning.json``, ADR-0018) gives the
hyperparameters and the number of rounds. They are refit through the gate on the training years
(2019-2022), with the first seed and no early stopping, twice (one search, two refits: the
owner's option B, ADR-0019):

* without class weighting;
* with the positive class weighted by the training years' negative-to-positive ratio, LightGBM's
  ``scale_pos_weight``.

Each model scores the validation year (2023), uncalibrated, by the protocol's PR-AUC (§6,
ADR-0014). Weighting is kept only if its PR-AUC is strictly higher: an exact tie keeps no
weighting. The chosen model is the primary model's first-seed fit; #16 fits the other seeds with
the chosen weighting and calibrates them (ADR-0021), with :func:`settings`.

The stage reads the training and validation years only, never the test or drift years:
:func:`goldenhour.evaluation.validation.read_years` filters the file as it decodes it and fails
on any other year.

Run as ``python -m goldenhour.models.refit`` (the DVC stage ``refit_lightgbm``).
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from collections.abc import Mapping, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from goldenhour.evaluation import metrics
from goldenhour.evaluation.validation import LABEL, outcomes, read_years
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.features.table import DEFAULT_FEATURES_PATH, select
from goldenhour.models.boosting import Boosting, BoostingConfig, Setting, load_config
from goldenhour.models.gate import fit, predict_risk
from goldenhour.params import DEFAULT_PARAMS_PATH, Params, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_TUNING_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_tuning.json"
DEFAULT_RECORD_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm.json"
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "lightgbm.pkl"

UNWEIGHTED = "unweighted"
WEIGHTED = "weighted"


def positive_weight(target: npt.NDArray[np.float64]) -> float:
    """The positive class's weight: the training years' negative-to-positive ratio.

    Args:
        target: The training years' 0/1 outcomes.

    Returns:
        The number of negatives divided by the number of positives.

    Raises:
        ValueError: Unless the outcomes hold both classes.
    """
    positives = int(np.count_nonzero(target))
    negatives = int(target.size) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("the training years need both outcomes")
    return negatives / positives


def weighting_wins(unweighted: float, weighted: float) -> bool:
    """Whether weighting is kept: only with a strictly higher PR-AUC; a tie keeps none.

    Args:
        unweighted: The unweighted model's PR-AUC on the validation year.
        weighted: The weighted model's.

    Returns:
        ``True`` if weighting is kept.
    """
    return weighted > unweighted


def settings(
    config: BoostingConfig, best: Mapping[str, Any], *, seed: int, weight: float | None = None
) -> dict[str, Setting]:
    """LightGBM's settings for one refit of the search's best trial.

    The refit here and the five seeds' fits (ADR-0021) both use this function, so their settings
    differ only in the seed.

    Args:
        config: LightGBM's fixed settings.
        best: The search's best trial: its ``params``.
        seed: The fit's seed.
        weight: The positive class's weight, LightGBM's ``scale_pos_weight``; ``None`` for no
            weighting.

    Returns:
        The fixed settings, the best trial's hyperparameters and the seed, then the weight if any.
    """
    shared: dict[str, Setting] = {**config.fixed, **best["params"], "seed": seed}
    return shared if weight is None else {**shared, "scale_pos_weight": weight}


def compare(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    allowlist: Allowlist,
    *,
    config: BoostingConfig,
    best: Mapping[str, Any],
    seed: int,
) -> tuple[dict[str, Any], Boosting]:
    """Refit the best trial with and without weighting, and choose by PR-AUC on ``validation``.

    Every fit and prediction goes through the gate, on the primary feature set.

    Args:
        train: The training years' rows.
        validation: The validation year's rows.
        allowlist: The feature allowlist the gate checks.
        config: LightGBM's fixed settings.
        best: The search's best trial: its ``params`` and ``rounds``.
        seed: Both fits' seed.

    Returns:
        The ratio, both PR-AUCs and the choice; and the chosen model.
    """
    features, target = select(train, allowlist), train[LABEL].astype(bool)
    held_out, y = select(validation, allowlist), outcomes(validation)
    weight = positive_weight(outcomes(train))
    candidates: dict[str, dict[str, Setting]] = {
        UNWEIGHTED: settings(config, best, seed=seed),
        WEIGHTED: settings(config, best, seed=seed, weight=weight),
    }
    models: dict[str, Boosting] = {}
    scores: dict[str, float] = {}
    for name, params in candidates.items():
        model = fit(Boosting(params, int(best["rounds"])), features, target, allowlist)
        models[name] = model
        scores[name] = metrics.pr_auc(y, predict_risk(model, held_out, allowlist).values)
        logger.info("%s: PR-AUC %.4f on the validation year", name, scores[name])
    chosen = WEIGHTED if weighting_wins(scores[UNWEIGHTED], scores[WEIGHTED]) else UNWEIGHTED
    result = {"positive_weight": weight, "pr_auc": scores, "chosen": chosen}
    return result, models[chosen]


def run(
    features_path: Path = DEFAULT_FEATURES_PATH,
    *,
    params: Params,
    allowlist: Allowlist,
    config: BoostingConfig,
    tuning_path: Path = DEFAULT_TUNING_PATH,
    record_path: Path = DEFAULT_RECORD_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Read the training and validation years, refit, choose, and write the record and model.

    Args:
        features_path: The feature table.
        params: The pipeline's parameters: splits and seeds.
        allowlist: The feature allowlist the gate checks.
        config: LightGBM's fixed settings, which must be the search's.
        tuning_path: The search's record.
        record_path: Where to write the record.
        model_path: Where to write the chosen model.

    Returns:
        The record.

    Raises:
        ValueError: If the config or the first seed differs from the search's.
    """
    search = json.loads(tuning_path.read_text(encoding="utf-8"))
    if search["config"] != config.model_dump(mode="json"):
        raise ValueError("LightGBM's config differs from the search's: rerun the search")
    seed = params.seeds[0]
    if search["seed"] != seed:
        raise ValueError("the first seed differs from the search's: rerun the search")
    splits = params.splits
    frame = read_years(features_path, [*splits.train_years, *splits.validation_years])
    in_validation = frame["collision_year"].isin(splits.validation_years).to_numpy()
    best = search["best"]
    result, model = compare(
        frame.loc[~in_validation].reset_index(drop=True),
        frame.loc[in_validation].reset_index(drop=True),
        allowlist,
        config=config,
        best=best,
        seed=seed,
    )
    payload = {
        "description": (
            "LightGBM refit on the training years with the search's best trial (protocol "
            "section 5, ADR-0019), with and without class weighting. Each model is scored "
            "uncalibrated by PR-AUC on the validation year; weighting is kept only if higher."
        ),
        "years": {"train": list(splits.train_years), "validation": list(splits.validation_years)},
        "collisions": {
            "train": int((~in_validation).sum()),
            "validation": int(in_validation.sum()),
        },
        "seed": seed,
        "trial": best["number"],
        "rounds": best["rounds"],
        "params": best["params"],
        **result,
        "versions": {"lightgbm": version("lightgbm")},
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as handle:
        pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    record_path.write_bytes(text.encode("utf-8"))
    logger.info("chosen: %s", result["chosen"])
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Run the refit stage.

    Args:
        argv: The command-line arguments; ``None`` reads the process's.

    Returns:
        The exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run(args.features, params=load_params(), allowlist=load_allowlist(), config=load_config())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
