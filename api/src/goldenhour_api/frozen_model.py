"""The frozen model: its calibrated risk, priority level and largest factors for one call.

This is the only module of the API that uses LightGBM. ``ml/tests/test_features.py`` allows its two
calls, in ``FrozenModel.answer`` and nowhere else (ADR-0007). It is given the contents that
``model_files.read_approved`` has checked, because LightGBM's parser trusts the text it reads
(SECURITY.md, CVE-2026-92786).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping

import lightgbm
import numpy as np

from goldenhour_api.call import Value
from goldenhour_api.schemas import Factor, Triage

FACTORS = 5
# One thread for each request. The server already answers several at once, and one call is little
# work to share.
THREADS = 1


class FrozenModel:
    """The model, its calibration and its cut-offs, as the pipeline exported them."""

    def __init__(self, files: Mapping[str, bytes], version: str) -> None:
        """Load the model once, from checked contents.

        Args:
            files: The approved files, from ``model_files.read_approved``.
            version: The model's version, which each answer repeats.
        """
        # LightGBM prints its messages by default, and every line of the logs must be JSON.
        lightgbm.register_logger(logging.getLogger("lightgbm"))
        self._booster = lightgbm.Booster(model_str=files["model.txt"].decode("ascii"))
        self._features = json.loads(files["metadata.json"])["features"]
        self._calibration = json.loads(files["calibration.json"])
        self._thresholds = json.loads(files["thresholds.json"])
        self._version = version

    def answer(self, inputs: Mapping[str, Value]) -> Triage:
        """Score one call, and say which inputs weighed most.

        Args:
            inputs: The model's inputs by their names, from ``Call.inputs``.

        Returns:
            The answer.

        Raises:
            ValueError: If the inputs are not exactly the model's.
        """
        if set(inputs) != {feature["name"] for feature in self._features}:
            raise ValueError("the inputs are not the model's")
        row = np.array([[_number(feature, inputs) for feature in self._features]])
        probability = self._booster.predict(row, num_threads=THREADS)
        shap = self._booster.predict(row, pred_contrib=True, num_threads=THREADS)
        risk = self._calibrated(np.asarray(probability, dtype=np.float64))
        # The last number is the base, which belongs to no input.
        contributions = np.asarray(shap, dtype=np.float64)[0, :-1].tolist()
        factors = [
            Factor(feature=feature["name"], label=feature["label"], contribution=contribution)
            for feature, contribution in zip(self._features, contributions, strict=True)
        ]
        factors.sort(key=lambda factor: abs(factor.contribution), reverse=True)
        return Triage(
            risk=risk,
            priority=self._level(risk),
            factors=factors[:FACTORS],
            model_version=self._version,
        )

    def _calibrated(self, probability: np.ndarray[tuple[int, ...], np.dtype[np.float64]]) -> float:
        """Apply the pipeline's Platt scaling. The steps are its own, so the digits are too."""
        platt = self._calibration
        clipped = np.clip(probability, platt["epsilon"], 1 - platt["epsilon"])
        log_odds = np.log(clipped) - np.log1p(-clipped)
        calibrated = platt["intercept"] + platt["slope"] * log_odds
        return float(0.5 * (1 + np.tanh(calibrated[0] / 2)))

    def _level(self, risk: float) -> str:
        """Give the first level whose cut-off the risk reaches: exactly at one is enough."""
        for level in self._thresholds["levels"]:
            if risk >= level["at_or_above"]:
                return str(level["level"])
        return str(self._thresholds["otherwise"])


def _number(feature: Mapping[str, object], inputs: Mapping[str, Value]) -> float:
    """Turn one input into the number the model was trained on (``encoding``, metadata.json)."""
    value, codes = inputs[str(feature["name"])], feature["codes"]
    if isinstance(codes, list) and codes:
        return float(codes.index(value))
    return float("nan") if value is None else float(value)
