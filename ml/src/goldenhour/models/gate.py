"""The only entry points that fit a model, or ask it for predictions or SHAP values (ADR-0007).

Each call checks the exact columns of the frame it hands to the model with
:func:`goldenhour.features.allowlist.enforce`, so a column that is not allowlisted for the run, such
as the label, raises :class:`~goldenhour.features.allowlist.LeakageError` before the model sees it.
Build the frame with :func:`goldenhour.features.table.select`; this check is the second line.

:func:`explain_risk` says how much each feature moved each prediction (ADR-0024). It makes the
same check, and refuses contributions that do not add up to the model's own prediction.

Calibrators (protocol §5) take one model's output, never columns. That output is a :class:`Risk`,
which only this module makes: :func:`predict_risk` makes one after checking the model's input
columns, and :func:`calibrate` makes one by applying a calibrator to another. Every calibration
function refuses anything else (:func:`require_risk`), so neither a feature column nor the label
can reach a calibrator; a test checks that no other module constructs a ``Risk`` (ADR-0007).
scikit-learn calibrators are fitted here, by :func:`fit_calibrator`, and every calibrator is
applied here, by :func:`calibrate`.
"""

from __future__ import annotations

import warnings
from collections.abc import Collection
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from goldenhour.evaluation.metrics import sigmoid
from goldenhour.features.allowlist import Allowlist, Group, LeakageError, enforce

ADDITIVITY_TOLERANCE = 1e-9
"""How far a prediction may be from its contributions' sum, as a probability: rounding only."""


class Classifier(Protocol):
    """A binary classifier with the scikit-learn interface."""

    def fit(self, features: pd.DataFrame, target: pd.Series, /) -> object:
        """Fit on the features and the binary target."""

    def predict_proba(self, features: pd.DataFrame, /) -> npt.NDArray[np.float64]:
        """Class probabilities, one column per class, the positive class last."""


class Explainable(Classifier, Protocol):
    """A classifier that also splits each prediction into its features' contributions."""

    def predict_contributions(self, features: pd.DataFrame, /) -> npt.NDArray[np.float64]:
        """Contributions to the log-odds, one column per feature, then the base value."""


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
) -> Risk:
    """The model's probability of the positive class, after the same check as :func:`fit`.

    Raises:
        LeakageError: If any column is not permitted for this run.
        ValueError: If a prediction is not a finite probability in [0, 1].
    """
    enforce(
        features.columns, allowlist, include_borderline=include_borderline, drop_groups=drop_groups
    )
    return Risk(np.asarray(model.predict_proba(features), dtype=np.float64)[:, 1])


class Risk:
    """One model's probability of KSI for each collision, made only by this module.

    :func:`predict_risk` makes one from a model whose input columns it has checked, and
    :func:`calibrate` makes one by applying a calibrator to another. A calibrator takes only a
    ``Risk``, never an array or a column. A ``Risk`` cannot be subclassed or changed once made.
    This stops accidental misuse, not deliberately written code (ADR-0013).
    """

    __slots__ = ("_values",)
    _values: npt.NDArray[np.float64]

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Refuse subclasses: one defined elsewhere could make a ``Risk`` from any array."""
        raise TypeError("a Risk cannot be subclassed")

    def __init__(self, values: npt.ArrayLike, /) -> None:
        """Keep a read-only copy of ``values``, one probability per collision.

        Raises:
            LeakageError: Unless ``values`` is 1-D: a feature frame is never a risk.
            ValueError: Unless every value is a finite probability in [0, 1].
        """
        array = np.array(values, dtype=np.float64)
        if array.ndim != 1:
            raise LeakageError("a risk is one model's probabilities, never a feature frame")
        if not np.isfinite(array).all() or ((array < 0.0) | (array > 1.0)).any():
            raise ValueError("a risk holds probabilities in [0, 1]")
        array.setflags(write=False)
        object.__setattr__(self, "_values", array)

    def __setattr__(self, name: str, value: object) -> None:
        """Refuse every change: a ``Risk`` keeps the values it was made with."""
        raise AttributeError("a Risk cannot be changed")

    @property
    def values(self) -> npt.NDArray[np.float64]:
        """The probabilities, read-only."""
        return self._values

    def __len__(self) -> int:
        """The number of collisions."""
        return int(self._values.size)

    def rows(self, which: npt.NDArray[np.bool_]) -> Risk:
        """The same model's probabilities for the collisions that ``which`` selects."""
        return Risk(self._values[which])


@dataclass(frozen=True)
class Explanation:
    """One model's risk for each collision, split into its features' contributions.

    They explain the model's prediction, not what causes a severe collision (ADR-0024).
    """

    risk: Risk
    """The model's uncalibrated risk, as :func:`predict_risk` gives it."""
    contributions: pd.DataFrame
    """One row per collision and one column per feature, in log-odds."""
    base: float
    """The model's base value, in log-odds: what the contributions are added to."""


def explain_risk(
    model: Explainable,
    features: pd.DataFrame,
    allowlist: Allowlist,
    *,
    include_borderline: bool = False,
    drop_groups: Collection[Group] = (),
) -> Explanation:
    """Each feature's contribution to the model's risk, after the same check as :func:`fit`.

    Raises:
        LeakageError: If any column is not permitted for this run.
        ValueError: If a prediction is not a finite probability in [0, 1], or the contributions
            are not one per feature and a constant base value that add up to the prediction.
    """
    risk = predict_risk(
        model,
        features,
        allowlist,
        include_borderline=include_borderline,
        drop_groups=drop_groups,
    )
    values = np.asarray(model.predict_contributions(features), dtype=np.float64)
    if values.shape != (len(features), features.shape[1] + 1):
        raise ValueError("one contribution per feature and a base value are needed per collision")
    base = values[:, -1]
    if (base != base[0]).any():
        raise ValueError("the base value must be the same for every collision")
    total = sigmoid(values.sum(axis=1))
    if not np.allclose(total, risk.values, rtol=0.0, atol=ADDITIVITY_TOLERANCE):
        raise ValueError("the contributions do not add up to the model's prediction")
    return Explanation(
        risk=risk,
        contributions=pd.DataFrame(values[:, :-1], index=features.index, columns=features.columns),
        base=float(base[0]),
    )


def require_risk(risk: object) -> Risk:
    """``risk`` itself, after checking that it is a :class:`Risk`.

    Raises:
        LeakageError: If it is anything else, such as an array, a feature column or the label.
    """
    if not isinstance(risk, Risk):
        raise LeakageError(
            "a calibrator takes only a Risk from gate.predict_risk, never an array or a column"
        )
    return risk


class CalibrationMap(Protocol):
    """A fitted calibrator: a map from one model's probability to a calibrated probability."""

    def predict(self, probability: npt.NDArray[np.float64], /) -> npt.ArrayLike:
        """The calibrated probability of each collision."""


class FittableCalibrationMap(CalibrationMap, Protocol):
    """A calibrator with the scikit-learn ``fit`` interface."""

    def fit(
        self, probability: npt.NDArray[np.float64], target: npt.NDArray[np.float64], /
    ) -> object:
        """Fit on the probabilities and the binary target."""


def fit_calibrator[CalibratorT: FittableCalibrationMap](
    calibrator: CalibratorT, risk: Risk, target: npt.ArrayLike
) -> CalibratorT:
    """Fit ``calibrator`` on one model's risk and the binary target.

    Raises:
        LeakageError: If ``risk`` is not a :class:`Risk`.
        ValueError: If ``target`` is not one 0/1 outcome per collision.
    """
    values = require_risk(risk).values
    outcomes = np.asarray(target, dtype=np.float64)
    if outcomes.shape != values.shape or not np.isin(outcomes, (0.0, 1.0)).all():
        raise ValueError("the target must be one 0/1 outcome per collision")
    calibrator.fit(values, outcomes)
    return calibrator


def calibrate(calibrator: CalibrationMap, risk: Risk) -> Risk:
    """The calibrated risk: ``calibrator`` applied to one model's risk.

    Raises:
        LeakageError: If ``risk`` is not a :class:`Risk`.
        ValueError: If the calibrator's output is not one probability in [0, 1] per collision.
    """
    source = require_risk(risk)
    calibrated = Risk(calibrator.predict(source.values))
    if len(calibrated) != len(source):
        raise ValueError("a calibrator returns one probability per collision")
    return calibrated
