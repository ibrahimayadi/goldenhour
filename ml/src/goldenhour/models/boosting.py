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
given in :class:`EarlyStopping` and must have exactly the columns the gate checked for the fit.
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
        reserved = sorted({"seed", "metric", "scale_pos_weight"} & set(self.fixed))
        if reserved:
            raise ValueError(f"set by the code, never in the config: {reserved}")
        if not self.search_space:
            raise ValueError("the search space is empty")
        return self


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> BoostingConfig:
    """Read and validate LightGBM's settings."""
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
    booster, and the number of rounds its predictions use.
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
            early_stopping: The frame and settings that end the fit early, if any.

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

    def _encode(self, features: pd.DataFrame) -> pd.DataFrame:
        if list(features.columns) != self.columns_:
            raise BoostingError(
                f"the columns differ from the fit's: {list(features.columns)} != {self.columns_}"
            )
        encoded: dict[str, pd.Categorical | npt.NDArray[np.float64]] = {}
        for name in features.columns:
            column = features[name]
            if name in self.categories_:
                # A value not seen in training becomes missing.
                known = self.categories_[name]
                encoded[name] = pd.Categorical(column.where(column.isin(known)), categories=known)
            elif pd.api.types.is_bool_dtype(column.dtype):
                encoded[name] = column.to_numpy(dtype=np.float64)
            elif pd.api.types.is_float_dtype(column.dtype):
                encoded[name] = column.to_numpy(dtype=np.float64, na_value=np.nan)
            else:
                raise BoostingError(f"{name}: no encoding for type {column.dtype}")
        return pd.DataFrame(encoded, index=features.index)

    def fit(self, features: pd.DataFrame, target: pd.Series) -> Boosting:
        """Fit on ``features`` and the binary ``target``, through the gate.

        Raises:
            BoostingError: If a column has a type the feature table does not use, or the
                early-stopping frame's columns differ from ``features``'.
        """
        self.columns_ = [str(name) for name in features.columns]
        self.categories_ = {
            str(name): sorted(str(value) for value in features[name].dropna().unique())
            for name in features.columns
            if isinstance(features[name].dtype, pd.StringDtype)
        }
        labels = np.asarray(target, dtype=np.float64)
        train = lightgbm.Dataset(self._encode(features), label=labels, free_raw_data=True)
        params: dict[str, Setting] = dict(self.params)
        valid_sets: list[lightgbm.Dataset] = []
        callbacks: list[Callable[..., Any]] = []
        if self.early_stopping is not None:
            stopping = self.early_stopping
            valid_sets.append(
                lightgbm.Dataset(
                    self._encode(stopping.features), label=stopping.target, reference=train
                )
            )
            params["metric"] = stopping.metric
            callbacks.append(lightgbm.early_stopping(stopping.rounds, verbose=False))
        booster = lightgbm.train(
            params, train, num_boost_round=self.rounds, valid_sets=valid_sets, callbacks=callbacks
        )
        self.booster_ = booster
        self.best_iteration_ = int(booster.best_iteration) or self.rounds
        return self

    def predict_proba(self, features: pd.DataFrame) -> npt.NDArray[np.float64]:
        """Each collision's probability of each class, the positive class last.

        Raises:
            BoostingError: If the model is not fitted, or the columns differ from the fit's.
        """
        if self.booster_ is None:
            raise BoostingError("the model is not fitted")
        positive = np.asarray(
            self.booster_.predict(self._encode(features), num_iteration=self.best_iteration_),
            dtype=np.float64,
        )
        return np.column_stack([1.0 - positive, positive])
