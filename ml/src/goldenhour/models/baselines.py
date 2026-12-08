"""The baselines of ``docs/EVALUATION_PROTOCOL.md`` §5 (issue #12, ADR-0012).

* **Prior rate:** every collision gets the training years' KSI rate.
* **Rule heuristic**, fixed by the protocol and not redesigned on 2023 data. A collision scores one
  point for each criterion it meets:

  * vulnerable road user: a pedestrian casualty or a motorcycle involved. The build's two flags
    use exactly the protocol's codes (``ml/configs/involvement.yaml``);
  * speed: a speed limit of at least ``baselines.heuristic_min_speed_limit_mph``. A missing
    limit never counts. STATS19's 99, "unknown (self reported)", cannot reach the feature table
    (ADR-0008);
  * unlit darkness: ``light_conditions`` 6, "Darkness - no lighting".

  The score (0-3) ranks collisions at fixed budgets. In the decision curve the heuristic is the
  rule "score >= 1".
* **Logistic regression:** one-hot categorical features, standardised numeric features and the
  binary flags as 0/1, with an L2 penalty of strength ``baselines.logistic_regression_c``, not
  tuned. A category not seen in training gets no column. A missing numeric value is imputed with
  the training median, and a 0/1 missing-value indicator is added (ADR-0012). The solver must
  converge within ``baselines.logistic_regression_max_iter`` iterations: the gate turns a
  convergence warning into an error.

Every fitted baseline is fitted and asked for predictions only through
:mod:`goldenhour.models.gate`. The heuristic is not fitted: it checks its four inputs against the
allowlist itself.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from goldenhour.features.allowlist import Allowlist, Group, enforce
from goldenhour.features.table import Kind

if TYPE_CHECKING:
    from goldenhour.evaluation.calibration import Calibrator

HEURISTIC_FEATURES = (
    "pedestrian_casualty",
    "motorcycle_involved",
    "speed_limit",
    "light_conditions",
)
UNLIT_DARKNESS = "6"
"""The ``light_conditions`` code for "Darkness - no lighting"."""
HEURISTIC_MAX_SCORE = 3
"""One point per criterion: vulnerable road user, speed, unlit darkness."""
DECISION_RULE_MIN_SCORE = 1
"""In the decision curve the heuristic is the rule "score >= 1" (protocol §5)."""


class BaselineError(ValueError):
    """A baseline cannot be built or scored as specified."""


@dataclass(frozen=True)
class FrozenBaselines:
    """The fitted baselines and their refit calibrators, applied unchanged to later years.

    Defined here, not in the stage that pickles it: that stage runs as ``__main__``, and a class
    defined there would be pickled under a name no other process can import.
    """

    prior_rate: Any
    prior_rate_calibrator: Calibrator
    logistic_regression: Any
    logistic_regression_calibrator: Calibrator
    min_speed_limit: int
    sklearn_version: str


def feature_kinds(features: pd.DataFrame) -> dict[str, Kind]:
    """Each column's kind, from the type the feature table gives it.

    The table stores categorical features as pandas text, numeric ones as floats and flags as
    booleans (ADR-0011); any other type, a generic ``object`` column included, is an error.
    """
    kinds: dict[str, Kind] = {}
    for name, dtype in features.dtypes.items():
        if pd.api.types.is_bool_dtype(dtype):
            kinds[str(name)] = "binary"
        elif pd.api.types.is_float_dtype(dtype):
            kinds[str(name)] = "numeric"
        elif isinstance(dtype, pd.StringDtype):
            kinds[str(name)] = "categorical"
        else:
            raise BaselineError(f"{name}: no feature kind for type {dtype}")
    return kinds


def prior_rate() -> DummyClassifier:
    """The prior-rate baseline, to fit through the gate on the training years."""
    return DummyClassifier(strategy="prior")


def _as_float(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
    return np.asarray(values, dtype=np.float64)


def logistic_regression(kinds: Mapping[str, Kind], c: float, max_iter: int) -> Pipeline:
    """The logistic-regression baseline for features of the given kinds, to fit through the gate.

    Only the columns named in ``kinds`` are encoded: build it with :func:`feature_kinds` of the
    frame it will be fitted on.

    Args:
        kinds: Each model feature's kind, in the order of the model input.
        c: The inverse L2 regularisation strength (``baselines.logistic_regression_c``).
        max_iter: The solver's iteration limit (``baselines.logistic_regression_max_iter``).
    """

    def named(kind: Kind) -> list[str]:
        return [name for name, k in kinds.items() if k == kind]

    numeric = named("numeric")
    encode = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), named("categorical")),
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            # 0/1 like the flags, not standardised; a feature never missing in training gets none.
            ("missing", MissingIndicator(features="missing-only", error_on_new=False), numeric),
            (
                "binary",
                FunctionTransformer(_as_float, feature_names_out="one-to-one"),
                named("binary"),
            ),
        ]
    )
    # L2 explicitly: scikit-learn 1.9 deprecates `penalty`, and l1_ratio=0 is the pure L2 penalty.
    return make_pipeline(encode, LogisticRegression(C=c, l1_ratio=0.0, max_iter=max_iter))


def heuristic_score(
    features: pd.DataFrame,
    allowlist: Allowlist,
    min_speed_limit: float,
    *,
    drop_groups: Collection[Group] = (),
) -> npt.NDArray[np.int64]:
    """The rule heuristic's score: the number of criteria each collision meets (0-3).

    Args:
        features: The model input, with at least the heuristic's four features.
        allowlist: The loaded allowlist.
        min_speed_limit: ``baselines.heuristic_min_speed_limit_mph``.
        drop_groups: Groups excluded from this run.

    Raises:
        LeakageError: If one of the heuristic's features is not permitted for this run.
        BaselineError: If an input does not have the feature table's type: boolean flags, a
            float speed limit and text lighting codes. A code stored as a number would
            otherwise never match and silently weaken the heuristic.
    """
    columns = enforce(HEURISTIC_FEATURES, allowlist, drop_groups=drop_groups)
    frame = features.loc[:, list(columns)]
    flags = frame[["pedestrian_casualty", "motorcycle_involved"]]
    if not all(pd.api.types.is_bool_dtype(dtype) for dtype in flags.dtypes):
        raise BaselineError("the pedestrian and motorcycle flags must be boolean")
    if not pd.api.types.is_float_dtype(frame["speed_limit"].dtype):
        raise BaselineError("speed_limit must be a float column, a missing limit as NaN")
    if not isinstance(frame["light_conditions"].dtype, pd.StringDtype):
        raise BaselineError("light_conditions must hold text codes, as the feature table does")
    vulnerable = flags.any(axis=1)
    fast = frame["speed_limit"].ge(min_speed_limit).fillna(False).astype(bool)
    unlit = frame["light_conditions"].eq(UNLIT_DARKNESS).fillna(False).astype(bool)
    score = vulnerable.astype(np.int64) + fast.astype(np.int64) + unlit.astype(np.int64)
    return np.asarray(score, dtype=np.int64)
