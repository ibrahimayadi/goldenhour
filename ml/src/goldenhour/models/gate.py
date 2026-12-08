"""The only entry points that fit a model or ask it for predictions (issue #49, ADR-0007).

Each call checks the exact columns of the frame it hands to the model with
:func:`goldenhour.features.allowlist.enforce`, so a column that is not allowlisted for the run, such
as the label, raises :class:`~goldenhour.features.allowlist.LeakageError` before the model sees it.
Build the frame with :func:`goldenhour.features.table.select`; this check is the second line.
"""

from __future__ import annotations

import warnings
from collections.abc import Collection
from typing import Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from goldenhour.features.allowlist import Allowlist, Group, enforce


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
        ConvergenceWarning: If the model's solver warns that it did not converge: an unconverged
            fit is an error, not a warning. Other warnings stay warnings.

    Not thread-safe: Python's warning filters are global to the process, so do not call this
    from several threads at once.
    """
    enforce(
        features.columns, allowlist, include_borderline=include_borderline, drop_groups=drop_groups
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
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
