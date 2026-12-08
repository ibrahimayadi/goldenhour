"""The only entry points that fit a model or ask it for predictions (issue #49, ADR-0007).

Each call checks the exact columns of the frame it hands to the model with
:func:`goldenhour.features.allowlist.enforce`, so a column that is not allowlisted for the run, such
as the label, raises :class:`~goldenhour.features.allowlist.LeakageError` before the model sees it.
Build the frame with :func:`goldenhour.features.table.select`; this check is the second line.

Calibrators (protocol §5) are fitted and applied here too, by :func:`fit_calibrator` and
:func:`calibrate`. They take one model's probabilities, a 1-D array in [0, 1], and refuse
anything with more than one column, so a feature frame can never reach them.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd

from goldenhour.features.allowlist import Allowlist, Group, LeakageError, enforce


class Classifier(Protocol):
    """A binary classifier with the scikit-learn interface."""

    def fit(self, features: pd.DataFrame, target: pd.Series, /) -> object:
        """Fit on the features and the binary target."""

    def predict_proba(self, features: pd.DataFrame, /) -> npt.NDArray[np.float64]:
        """Class probabilities, one column per class, the positive class last."""


def fit[ModelT: Classifier](
    model: ModelT,
    features: pd.DataFrame,
    target: pd.Series,
    allowlist: Allowlist,
    *,
    include_borderline: bool = False,
    drop_groups: Collection[Group] = (),
) -> ModelT:
    """Fit ``model`` on ``features`` after checking every column against the allowlist.

    Args:
        model: The classifier to fit.
        features: The model input; every column must be permitted for this run.
        target: The binary label, aligned with ``features``.
        allowlist: The loaded allowlist.
        include_borderline: Whether this run may use borderline features.
        drop_groups: Groups excluded from this run.

    Returns:
        The fitted model.

    Raises:
        LeakageError: If any column is not permitted for this run.
    """
    enforce(
        features.columns, allowlist, include_borderline=include_borderline, drop_groups=drop_groups
    )
    model.fit(features, target)
    return model


def predict_risk(
    model: Classifier,
    features: pd.DataFrame,
    allowlist: Allowlist,
    *,
    include_borderline: bool = False,
    drop_groups: Collection[Group] = (),
) -> npt.NDArray[np.float64]:
    """The model's probability of the positive class, after the same check as :func:`fit`.

    Raises:
        LeakageError: If any column is not permitted for this run.
    """
    enforce(
        features.columns, allowlist, include_borderline=include_borderline, drop_groups=drop_groups
    )
    return np.asarray(model.predict_proba(features), dtype=np.float64)[:, 1]


class Calibrator(Protocol):
    """A calibrator: a map from one model's probability to a calibrated probability."""

    def predict(self, probability: npt.NDArray[np.float64], /) -> npt.ArrayLike:
        """The calibrated probability of each collision."""


class FittableCalibrator(Calibrator, Protocol):
    """A calibrator with the scikit-learn ``fit`` interface."""

    def fit(
        self, probability: npt.NDArray[np.float64], target: npt.NDArray[np.float64], /
    ) -> object:
        """Fit on the probabilities and the binary target."""


def _probabilities(probability: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """One model's probabilities, after checking they cannot be a feature frame."""
    values = np.asarray(probability, dtype=np.float64)
    if values.ndim != 1:
        raise LeakageError("a calibrator takes one model's probabilities, never a feature frame")
    if not np.isfinite(values).all() or ((values < 0.0) | (values > 1.0)).any():
        raise LeakageError("a calibrator takes probabilities in [0, 1]")
    return values


def fit_calibrator[CalibratorT: FittableCalibrator](
    calibrator: CalibratorT, probability: npt.ArrayLike, target: npt.ArrayLike
) -> CalibratorT:
    """Fit ``calibrator`` on one model's probabilities and the binary target.

    Raises:
        LeakageError: If ``probability`` is not a 1-D array of probabilities.
    """
    calibrator.fit(_probabilities(probability), np.asarray(target, dtype=np.float64))
    return calibrator


def calibrate(calibrator: Calibrator, probability: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """The calibrated probabilities of one model's probabilities.

    Raises:
        LeakageError: If ``probability`` is not a 1-D array of probabilities.
    """
    return np.asarray(calibrator.predict(_probabilities(probability)), dtype=np.float64)
