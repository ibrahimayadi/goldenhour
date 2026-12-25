"""Synthetic inputs for the tests of #17's analyses (ADR-0023): no real data is read.

:func:`prepare` writes a feature table, then makes what the analyses read, as the pipeline
does: the search's record, the refit (``refit_lightgbm``), the baselines (``validate_baselines``)
and the five seeds (``validate_lightgbm``), all on the synthetic table.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from goldenhour.evaluation import lightgbm_validation, validation
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.models import refit
from goldenhour.models.boosting import load_config
from goldenhour.params import load_params

BASE = load_params()
PARAMS = BASE.model_copy(
    update={"evaluation": BASE.evaluation.model_copy(update={"bootstrap_resamples": 30})}
)
SPLITS = PARAMS.splits
CONFIG = load_config()
ALLOWLIST = load_allowlist()
FEATURES = (
    "hour_of_day",
    "latitude",
    "urban_or_rural_area",
    "speed_limit",
    "light_conditions",
    "pedestrian_casualty",
    "motorcycle_involved",
    "reporting_regime",
)
"""At least one feature of each group, with the feature table's types; the heuristic's four."""
SMALL = ALLOWLIST.model_copy(
    update={"features": tuple(f for f in ALLOWLIST.features if f.name in FEATURES)}
)
READ = [*SPLITS.train_years, *SPLITS.validation_years]
# The test and drift years are in the synthetic table too: no stage may read them.
ALL_YEARS = sorted({*READ, *SPLITS.test_years, *SPLITS.drift_years})
ROWS_PER_YEAR = 400
BEST: dict[str, Any] = {
    "number": 7,
    "params": {
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "lambda_l1": 0.01,
        "lambda_l2": 0.01,
        "cat_smooth": 10.0,
    },
    "rounds": 25,
    "pr_auc": 0.5,
}
NAMES = {
    "features": "features.parquet",
    "tuning": "lightgbm_tuning.json",
    "record": "lightgbm.json",
    "refit_model": "lightgbm.pkl",
    "baseline_predictions": "baselines_validation.parquet",
    "baseline_metrics": "baselines.json",
    "baseline_curves": "baselines_curves.json",
    "baseline_table": "baselines_validation.md",
    "baseline_models": "baselines.pkl",
    "primary_metrics": "lightgbm_validation.json",
    "primary_curves": "lightgbm_curves.json",
    "primary_table": "lightgbm_validation.md",
    "primary_predictions": "lightgbm_validation.parquet",
    "primary_models": "lightgbm_frozen.pkl",
}
INPUTS = ("features", "tuning", "record", "refit_model", "primary_metrics")
"""What the analyses read."""


def _text(values: np.ndarray[Any, Any]) -> pd.Series:
    return pd.Series(values.astype(str), dtype="string")


def write_table(path: Path, extend: Callable[[pd.DataFrame], pd.DataFrame] | None = None) -> None:
    """Every year's synthetic collisions, shuffled, with a KSI risk that the features raise.

    ``extend`` can add or change columns before the table is written.
    """
    generator = np.random.default_rng(0)
    frames = []
    for year in ALL_YEARS:
        size = ROWS_PER_YEAR
        pedestrian = generator.random(size) < 0.2
        speed = generator.choice([20.0, 30.0, 60.0, 70.0, np.nan], size)
        hour = generator.integers(0, 24, size)
        rural = generator.random(size) < 0.4
        eta = -1.5 + 1.5 * pedestrian + 0.03 * np.nan_to_num(speed, nan=30.0) + 0.5 * rural
        frames.append(
            pd.DataFrame(
                {
                    "collision_index": [f"{year}{n:09d}" for n in range(size)],
                    "collision_year": year,
                    "ksi": generator.random(size) < 1.0 / (1.0 + np.exp(-eta - 0.3 * (hour < 6))),
                    "hour_of_day": _text(hour),
                    "latitude": generator.normal(52.5, 1.0, size),
                    "urban_or_rural_area": _text(np.where(rural, "2", "1")),
                    "speed_limit": speed,
                    "light_conditions": _text(generator.choice(["1", "4", "6", "-1"], size)),
                    "pedestrian_casualty": pedestrian,
                    "motorcycle_involved": generator.random(size) < 0.1,
                    "reporting_regime": generator.random(size) < 0.5,
                }
            )
        )
    table = pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=0)
    (table if extend is None else extend(table)).to_parquet(path, index=False)


def prepare(
    directory: Path,
    *,
    allowlist: Allowlist = SMALL,
    extend: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> dict[str, Path]:
    """The synthetic table and every record the analyses read, made by the pipeline's code."""
    write_table(directory / NAMES["features"], extend)
    return freeze(directory, directory / NAMES["features"], allowlist=allowlist)


def freeze(directory: Path, features: Path, *, allowlist: Allowlist) -> dict[str, Path]:
    """Every record the analyses read, made by the pipeline's code from the table ``features``."""
    paths = {key: directory / name for key, name in NAMES.items()} | {"features": features}
    search = {
        "config": CONFIG.model_dump(mode="json"),
        "seed": PARAMS.seeds[0],
        "years": {
            "train": list(SPLITS.inner_train_years),
            "validation": list(SPLITS.inner_validation_years),
        },
        "best": BEST,
    }
    paths["tuning"].write_text(json.dumps(search), encoding="utf-8")
    refit.run(
        paths["features"],
        params=PARAMS,
        allowlist=allowlist,
        config=CONFIG,
        tuning_path=paths["tuning"],
        record_path=paths["record"],
        model_path=paths["refit_model"],
    )
    validation.run(
        paths["features"],
        params=PARAMS,
        allowlist=allowlist,
        metrics_path=paths["baseline_metrics"],
        curves_path=paths["baseline_curves"],
        table_path=paths["baseline_table"],
        predictions_path=paths["baseline_predictions"],
        models_path=paths["baseline_models"],
    )
    lightgbm_validation.run(
        paths["features"],
        params=PARAMS,
        allowlist=allowlist,
        config=CONFIG,
        record_path=paths["record"],
        tuning_path=paths["tuning"],
        baselines_predictions_path=paths["baseline_predictions"],
        baselines_metrics_path=paths["baseline_metrics"],
        metrics_path=paths["primary_metrics"],
        curves_path=paths["primary_curves"],
        table_path=paths["primary_table"],
        predictions_path=paths["primary_predictions"],
        models_path=paths["primary_models"],
    )
    return paths
