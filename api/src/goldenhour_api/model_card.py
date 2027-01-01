"""The model's description for ``/v1/model``, read from its approved files."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from goldenhour_api.schemas import DataSource, ModelCard, Score, Scores

VERSION_LENGTH = 12


def model_card(files: Mapping[str, bytes]) -> ModelCard:
    """Describe the model with what its files say, and nothing else.

    Args:
        files: The approved files, from ``model_files.read_approved``.

    Returns:
        The description.
    """
    metadata = json.loads(files["metadata.json"])
    record = json.loads(files["record.json"])
    years, metrics = metadata["years"], record["metrics"]
    (validation_year,) = years["calibration_and_thresholds"]
    return ModelCard(
        name=record["name"],
        version=hashlib.sha256(files["model.txt"]).hexdigest()[:VERSION_LENGTH],
        description=metadata["description"],
        training_years=years["train"],
        calibration_years=years["calibration_and_thresholds"],
        pr_auc=Scores(
            validation=_score(validation_year, metrics["validation"]),
            test=_score(metrics["test"]["year"], metrics["test"]["results"]),
        ),
        data=DataSource(**metadata["data"]),
    )


def _score(year: int, results: Mapping[str, Any]) -> Score:
    return Score(
        year=year,
        **results["pr_auc"],
        calibrated=results["calibrated"],
        chosen_on_this_year=results["chosen_on_this_year"],
    )
