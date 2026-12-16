"""LightGBM's hyperparameter search on the inner split (``docs/EVALUATION_PROTOCOL.md`` §5).

``tuning.optuna_trials`` Optuna trials, sampled by Optuna's TPE sampler with its defaults
(ADR-0018) and seeded with the first seed. Every fit uses the first seed too.
Each trial fits one LightGBM model through the gate on the inner training years (2019-2021),
stops it early on the inner validation year (2022) after ``tuning.early_stopping_rounds``
rounds without improvement, and scores it by the protocol's PR-AUC on 2022 (§6, ADR-0014). The
trials run one after another, so the sampler sees the same history on every run.

The best trial has the highest PR-AUC; an exact tie keeps the earliest trial. Its parameters and
its number of rounds are the ones the main model is refit with on 2019-2022 (§5, ADR-0018). The
record holds every trial, the best, and the settings and search space it ran with.

The stage reads only the inner split's years. The validation year (2023), the test year and the
drift year are never read: :func:`goldenhour.evaluation.validation.read_years` filters the file
as it decodes it and fails on any other year.

Run as ``python -m goldenhour.models.tuning`` (the DVC stage ``tune_lightgbm``).
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

import optuna
import pandas as pd

from goldenhour.evaluation import metrics
from goldenhour.evaluation.validation import LABEL, outcomes, read_years
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.features.table import DEFAULT_FEATURES_PATH, select
from goldenhour.models.boosting import (
    Boosting,
    BoostingConfig,
    EarlyStopping,
    Range,
    Setting,
    load_config,
)
from goldenhour.models.gate import fit, predict_risk
from goldenhour.params import DEFAULT_PARAMS_PATH, Params, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_TUNING_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_tuning.json"


def suggest(trial: optuna.Trial, space: Mapping[str, Range]) -> dict[str, Setting]:
    """One trial's hyperparameters, drawn from the search space in its order.

    Args:
        trial: The Optuna trial that draws them.
        space: Each hyperparameter's range.

    Returns:
        The drawn value of each hyperparameter.
    """
    drawn: dict[str, Setting] = {}
    for name, bounds in space.items():
        if bounds.integer:
            drawn[name] = trial.suggest_int(name, int(bounds.low), int(bounds.high), log=bounds.log)
        else:
            drawn[name] = trial.suggest_float(
                name, float(bounds.low), float(bounds.high), log=bounds.log
            )
    return drawn


def tune(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    allowlist: Allowlist,
    *,
    config: BoostingConfig,
    seed: int,
    trials: int,
    early_stopping_rounds: int,
) -> dict[str, Any]:
    """Run the search: fit on ``train``, stop early and score on ``validation``.

    Every fit and prediction goes through the gate, on the primary feature set.

    Args:
        train: The inner training years' rows.
        validation: The inner validation year's rows.
        allowlist: The feature allowlist the gate checks.
        config: LightGBM's fixed settings, search space and most rounds.
        seed: The sampler's seed and every fit's.
        trials: How many trials to run.
        early_stopping_rounds: Rounds without improvement that end a fit.

    Returns:
        Every trial's parameters, rounds and PR-AUC, in the order they ran, and the best trial.
    """
    features, target = select(train, allowlist), train[LABEL].astype(bool)
    held_out, y = select(validation, allowlist), outcomes(validation)
    stopping = EarlyStopping(held_out, y, early_stopping_rounds, config.early_stopping_metric)
    records: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        drawn = suggest(trial, config.search_space)
        model = fit(
            Boosting(
                {**config.fixed, **drawn, "seed": seed},
                config.max_rounds,
                early_stopping=stopping,
            ),
            features,
            target,
            allowlist,
        )
        score = metrics.pr_auc(y, predict_risk(model, held_out, allowlist).values)
        records.append(
            {
                "number": trial.number,
                "params": drawn,
                "rounds": model.best_iteration_,
                "pr_auc": score,
            }
        )
        logger.info(
            "trial %d: PR-AUC %.4f after %d rounds", trial.number, score, model.best_iteration_
        )
        return score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials, n_jobs=1)
    return {"trials": records, "best": best_trial(records)}


def best_trial(records: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """The trial with the highest PR-AUC; an exact tie keeps the earliest (lowest number).

    Args:
        records: The trials' records, each with its ``number`` and ``pr_auc``.

    Returns:
        The best trial's record.
    """
    return max(records, key=lambda record: (record["pr_auc"], -record["number"]))


def run(
    features_path: Path = DEFAULT_FEATURES_PATH,
    *,
    params: Params,
    allowlist: Allowlist,
    config: BoostingConfig,
    tuning_path: Path = DEFAULT_TUNING_PATH,
) -> dict[str, Any]:
    """Read the inner split's years, run the search and write its record.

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
    frame = read_years(features_path, [*splits.inner_train_years, *splits.inner_validation_years])
    in_validation = frame["collision_year"].isin(splits.inner_validation_years).to_numpy()
    result = tune(
        frame.loc[~in_validation].reset_index(drop=True),
        frame.loc[in_validation].reset_index(drop=True),
        allowlist,
        config=config,
        seed=params.seeds[0],
        trials=params.tuning.optuna_trials,
        early_stopping_rounds=params.tuning.early_stopping_rounds,
    )
    payload = {
        "description": (
            "LightGBM's hyperparameter search on the inner split (protocol section 5, "
            "ADR-0018): each trial fitted on the inner training years, stopped early and scored "
            "by PR-AUC on the inner validation year."
        ),
        "years": {
            "train": list(splits.inner_train_years),
            "validation": list(splits.inner_validation_years),
        },
        "collisions": {
            "train": int((~in_validation).sum()),
            "validation": int(in_validation.sum()),
        },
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
    """Run the tuning stage.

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
