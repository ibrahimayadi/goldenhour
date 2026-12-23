"""LightGBM, the main model (``docs/EVALUATION_PROTOCOL.md`` §5, ADR-0018).

:class:`Boosting` wraps LightGBM in the scikit-learn interface that
:mod:`goldenhour.models.gate` expects, so every fit and prediction goes through the gate's
allowlist check like the baselines'. It uses the feature table's types (ADR-0011):

* a categorical feature, stored as pandas text, becomes a LightGBM categorical feature. Its
  categories are the values seen in the frame the model is fitted on, so they come from the
  training years only (protocol §5); a value not seen there is treated as missing;
* a numeric feature stays a float, a missing value as NaN, which LightGBM handles natively;
* a flag becomes 0.0 or 1.0.

Early stopping needs a second frame, the inner validation year, which the gate does not see: it is
given in :class:`EarlyStopping` and must have exactly the columns the gate checked for the fit. The
fit releases it, so a fitted model holds none of its rows.

The config may set only the LightGBM settings in :data:`SETTINGS`, by their main names: an alias
or a misspelt name is refused rather than passed to LightGBM, whose warning about an unknown
setting the config's ``verbosity: -1`` would hide. The settings in :data:`SET_BY_THE_CODE` are
refused in both of the config's sections.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import lightgbm
import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    model_validator,
)

from goldenhour.params import DEFAULT_PARAMS_PATH

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "lightgbm.yaml"

type Setting = StrictBool | StrictInt | StrictFloat | str

SETTINGS = frozenset(
    {
        "objective",
        "deterministic",
        "force_row_wise",
        "num_threads",
        "verbosity",
        "bagging_freq",
        "learning_rate",
        "num_leaves",
        "max_depth",
        "min_data_in_leaf",
        "min_sum_hessian_in_leaf",
        "min_gain_to_split",
        "feature_fraction",
        "bagging_fraction",
        "lambda_l1",
        "lambda_l2",
        "path_smooth",
        "extra_trees",
        "cat_smooth",
        "cat_l2",
        "max_cat_threshold",
    }
)
"""The LightGBM settings the config may fix or search, by their main names."""

SET_BY_THE_CODE = frozenset(
    {
        "seed",  # params.yaml's seeds
        "metric",  # the early-stopping metric
        "num_iterations",  # the rounds
        "early_stopping_round",  # tuning.early_stopping_rounds
        "scale_pos_weight",  # the class weighting, chosen on the validation year (protocol §5)
        "is_unbalance",  # the same
    }
)
"""Settings the code sets: the config may not, in either section."""


class BoostingError(ValueError):
    """LightGBM cannot be configured, fitted or asked for predictions as specified."""


class Range(BaseModel):
    """One hyperparameter's search range."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    low: StrictFloat | StrictInt
    high: StrictFloat | StrictInt
    log: StrictBool = False
    """Sample on a log scale."""
    integer: StrictBool = False
    """Draw whole numbers."""

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not self.low < self.high:
            raise ValueError(f"the range must be increasing: {self.low} to {self.high}")
        if self.log and self.low <= 0:
            raise ValueError("a log-scale range must be positive")
        if self.integer and not (float(self.low).is_integer() and float(self.high).is_integer()):
            raise ValueError("an integer range needs whole-number ends")
        return self


class BoostingConfig(BaseModel):
    """``ml/configs/lightgbm.yaml``: LightGBM's fixed settings and its search space."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fixed: dict[str, Setting]
    max_rounds: StrictInt = Field(gt=0)
    early_stopping_metric: str
    search_space: dict[str, Range]

    @model_validator(mode="after")
    def _check(self) -> Self:
        overlap = sorted(set(self.fixed) & set(self.search_space))
        if overlap:
            raise ValueError(f"both fixed and searched: {overlap}")
        named = set(self.fixed) | set(self.search_space)
        reserved = sorted(named & SET_BY_THE_CODE)
        if reserved:
            raise ValueError(f"set by the code, never in the config: {reserved}")
        unknown = sorted(named - SETTINGS)
        if unknown:
            raise ValueError(f"not a setting the config may use, or not its main name: {unknown}")
        if self.fixed.get("objective") != "binary":
            raise ValueError("the objective must be fixed to binary")
        if not self.search_space:
            raise ValueError("the search space is empty")
        return self


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> BoostingConfig:
    """Read and validate LightGBM's settings.

    Args:
        path: The YAML file.

    Returns:
        The validated config.
    """
    with path.open(encoding="utf-8") as handle:
        return BoostingConfig.model_validate(yaml.safe_load(handle))


@dataclass(frozen=True)
class EarlyStopping:
    """Stop boosting when ``metric`` on ``features`` has not improved for ``rounds`` rounds."""

    features: pd.DataFrame
    target: npt.NDArray[np.float64]
    rounds: int
    metric: str


class Boosting:
    """A LightGBM binary classifier with the interface :mod:`goldenhour.models.gate` expects.

    The fitted model keeps the categories each categorical feature had in the fit, the LightGBM
    booster, and the number of rounds its predictions use. Only the gate calls :meth:`fit`,
    :meth:`predict_proba` and :meth:`predict_contributions`, after checking the columns against
    the allowlist.
    """

    def __init__(
        self,
        params: Mapping[str, Setting],
        rounds: int,
        *,
        early_stopping: EarlyStopping | None = None,
    ) -> None:
        """Set up an unfitted model.

        Args:
            params: LightGBM's parameters, the seed included.
            rounds: The most boosting rounds; with ``early_stopping``, the fit may stop sooner.
            early_stopping: The frame and settings that end the fit early, if any. The fit
                releases it.

        Raises:
            BoostingError: Without a seed, or with no boosting round.
        """
        if "seed" not in params:
            raise BoostingError("every LightGBM fit needs its seed")
        if rounds <= 0:
            raise BoostingError("at least one boosting round")
        self.params = dict(params)
        self.rounds = rounds
        self.early_stopping = early_stopping
        self.columns_: list[str] | None = None
        self.categories_: dict[str, list[str]] = {}
        self.booster_: lightgbm.Booster | None = None
        self.best_iteration_ = 0

    def fit(self, features: pd.DataFrame, target: pd.Series) -> Boosting:
        """Fit on ``features`` and the binary ``target``; the gate has checked the columns.

        Args:
            features: The training frame, with the feature table's types.
            target: The binary label, one value per row of ``features``.

        Returns:
            The fitted model.

        Raises:
            BoostingError: If a column has a type the feature table does not use, or the
                early-stopping frame's columns differ from ``features``'.
        """
        columns = [str(name) for name in features.columns]
        categories = {
            str(name): sorted(str(value) for value in features[name].dropna().unique())
            for name in features.columns
            if isinstance(features[name].dtype, pd.StringDtype)
        }
        labels = np.asarray(target, dtype=np.float64)
        train = lightgbm.Dataset(
            _encode(features, columns, categories), label=labels, free_raw_data=True
        )
        params: dict[str, Setting] = dict(self.params)
        valid_sets: list[lightgbm.Dataset] = []
        callbacks: list[Callable[..., Any]] = []
        if self.early_stopping is not None:
            stopping = self.early_stopping
            valid_sets.append(
                lightgbm.Dataset(
                    _encode(stopping.features, columns, categories),
                    label=stopping.target,
                    reference=train,
                )
            )
            params["metric"] = stopping.metric
            callbacks.append(lightgbm.early_stopping(stopping.rounds, verbose=False))
        booster = lightgbm.train(
            params, train, num_boost_round=self.rounds, valid_sets=valid_sets, callbacks=callbacks
        )
        self.columns_, self.categories_, self.booster_ = columns, categories, booster
        # Early stopping sets the best round; without it, LightGBM may still stop adding trees
        # when no split is left, so the rounds used are the trees built.
        self.best_iteration_ = int(booster.best_iteration) or int(booster.current_iteration())
        self.early_stopping = None
        return self

    def predict_proba(self, features: pd.DataFrame) -> npt.NDArray[np.float64]:
        """Each collision's probability of each class, the positive class last.

        Args:
            features: A frame with exactly the fit's columns, in the fit's order.

        Returns:
            An array of shape (rows, 2).

        Raises:
            BoostingError: If the model is not fitted, or the columns differ from the fit's.
        """
        if self.booster_ is None or self.columns_ is None:
            raise BoostingError("the model is not fitted")
        encoded = _encode(features, self.columns_, self.categories_)
        positive = np.asarray(
            self.booster_.predict(encoded, num_iteration=self.best_iteration_), dtype=np.float64
        )
        return np.column_stack([1.0 - positive, positive])

    def predict_contributions(self, features: pd.DataFrame) -> npt.NDArray[np.float64]:
        """Each feature's contribution to each collision's log-odds, by TreeSHAP (ADR-0024).

        LightGBM computes them itself (``pred_contrib``), with the rounds and the encoding that
        :meth:`predict_proba` uses.

        Args:
            features: A frame with exactly the fit's columns, in the fit's order.

        Returns:
            An array of shape (rows, features + 1): one column per feature, then the model's base
            value. Each row sums to the collision's log-odds before calibration.

        Raises:
            BoostingError: If the model is not fitted, or the columns differ from the fit's.
        """
        if self.booster_ is None or self.columns_ is None:
            raise BoostingError("the model is not fitted")
        encoded = _encode(features, self.columns_, self.categories_)
        return np.asarray(
            self.booster_.predict(encoded, num_iteration=self.best_iteration_, pred_contrib=True),
            dtype=np.float64,
        )


def _encode(
    features: pd.DataFrame, columns: list[str], categories: Mapping[str, list[str]]
) -> pd.DataFrame:
    """LightGBM's input: categorical features with the fit's categories, the rest as floats.

    Raises:
        BoostingError: If the columns differ from ``columns``, or a column has another type.
    """
    if list(features.columns) != columns:
        raise BoostingError(
            f"the columns differ from the fit's: {list(features.columns)} != {columns}"
        )
    encoded: dict[str, pd.Categorical | npt.NDArray[np.float64]] = {}
    for name in columns:
        column = features[name]
        if name in categories:
            # A value not seen in training becomes missing.
            known = categories[name]
            encoded[name] = pd.Categorical(column.where(column.isin(known)), categories=known)
        elif pd.api.types.is_bool_dtype(column.dtype):
            encoded[name] = column.to_numpy(dtype=np.float64)
        elif pd.api.types.is_float_dtype(column.dtype):
            encoded[name] = column.to_numpy(dtype=np.float64, na_value=np.nan)
        else:
            raise BoostingError(f"{name}: no encoding for type {column.dtype}")
    return pd.DataFrame(encoded, index=features.index)
