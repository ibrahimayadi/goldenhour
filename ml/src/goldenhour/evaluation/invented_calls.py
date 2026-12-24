"""Three invented calls, explained by the primary model: the DVC ``explain_calls`` stage (#18).

The spec asks for local explanations: why the model gives one call the risk it does. No real
collision may serve as an example (ADR-0024, "K7 amended"), so ``ml/configs/invented_calls.yaml``
describes three invented ones. They were committed before any was scored.

For each call the stage gives the primary model's calibrated risk, its priority level by the
thresholds frozen from the validation year (ADR-0021), and each feature's SHAP contribution, in
log-odds, before calibration. They explain the model, not what causes a severe collision.

**No collision data is read**: only the calls, the frozen model and the lookups that name their
codes. The model is loaded after an MD5 check (:mod:`goldenhour.models.frozen_files`) and is called
through :mod:`goldenhour.models.gate`. The stage stops if a call

* lacks a feature of the primary model, or has another;
* has a code without a label, or one the model never saw in training, which it would silently treat
  as missing;
* gives its police force the wrong severity reporting system for its month of the validation year;
* has a risk exactly at a priority threshold: how a single tied call is ranked is not decided yet
  (ADR-0021 leaves it to M4).

Output: ``reports/metrics/lightgbm_calls.json`` (DVC metrics). The ``report_calls`` stage draws the
figure and writes the table (:mod:`goldenhour.evaluation.invented_calls_report`).

Run with ``python -m goldenhour.evaluation.invented_calls``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from goldenhour.data import reporting_systems
from goldenhour.data.codebook import Codebook, read_codebook
from goldenhour.evaluation import explanations
from goldenhour.evaluation.explanations import (
    DEFAULT_LOCK_PATH,
    PRIMARY_STAGE,
    REPO_ROOT,
    ExplanationConfig,
    Labels,
    Scored,
    codes_of,
)
from goldenhour.evaluation.lightgbm_validation import DEFAULT_MODELS_PATH as PRIMARY_PATH
from goldenhour.evaluation.lightgbm_validation import StageError
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.features.table import Forces, feature_specs, load_forces
from goldenhour.models import frozen_files, gate
from goldenhour.models.frozen import FrozenLightGBM
from goldenhour.params import Params, load_params

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "invented_calls.yaml"
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_calls.json"
LOWEST_LEVEL = "P3"
"""The priority level of a call that no threshold flags (ADR-0021, D2)."""


class Call(BaseModel):
    """One invented call: its name, what the caller reports, and the model's inputs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str = Field(min_length=1)
    story: str = Field(min_length=1)
    features: dict[str, bool | float | str]


class CallsConfig(BaseModel):
    """``ml/configs/invented_calls.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    calls: dict[str, Call] = Field(min_length=1)
    shown: int = Field(gt=0)
    words: dict[str, dict[str, str]]


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> CallsConfig:
    """Read and validate the invented calls."""
    return CallsConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def frame_of(calls: Mapping[str, Call], allowlist: Allowlist) -> pd.DataFrame:
    """The calls as rows of the feature table, with its types and in the allowlist's order.

    Raises:
        StageError: If a call does not give exactly the primary model's features, or two calls
            give one feature different types.
    """
    names = list(allowlist.permitted())
    for key, call in calls.items():
        if set(call.features) != set(names):
            wrong = sorted(set(call.features) ^ set(names))
            raise StageError(f"{key} must give exactly the primary model's features: {wrong}")
    columns = {}
    for name in names:
        values = [call.features[name] for call in calls.values()]
        kinds = {type(value) for value in values}
        if len(kinds) != 1:
            raise StageError(f"{name} has values of different types")
        dtype = {str: "string", bool: "bool", float: "float64"}[kinds.pop()]
        columns[name] = pd.Series(values, index=list(calls), dtype=dtype)
    return pd.DataFrame(columns)


def check_seen(frame: pd.DataFrame, categories: Mapping[str, Sequence[str]]) -> None:
    """Check that the model saw every code of the calls in training.

    Raises:
        StageError: If it did not, or if a feature is not of the type it was in training.
    """
    texts = {str(name) for name in frame if isinstance(frame[name].dtype, pd.StringDtype)}
    if texts != set(categories):
        raise StageError(f"not of the type in training: {sorted(texts ^ set(categories))}")
    for name, seen in categories.items():
        unseen = sorted(set(frame[name]) - set(seen))
        if unseen:
            raise StageError(f"the model never saw these codes of {name} in training: {unseen}")


def check_reporting(frame: pd.DataFrame, forces: Forces, year: int) -> None:
    """Check each call's severity reporting system, as the feature table derives it.

    Raises:
        StageError: If a call's ``reporting_regime`` is not its force's in its month of ``year``.
    """
    dates = [f"01/{int(month):02d}/{year}" for month in frame["month"]]
    derived = feature_specs(forces)["reporting_regime"].derive(frame.assign(date=dates))
    wrong = sorted(frame.index[frame["reporting_regime"] != derived])
    if wrong:
        raise StageError(f"not their force's severity reporting system in {year}: {wrong}")


def level_of(risk: float, cutoffs: Mapping[str, float]) -> str:
    """The priority level of one calibrated risk: the first level whose cut-off it exceeds.

    Args:
        risk: The call's calibrated risk.
        cutoffs: Each level's cut-off, from the highest: P1's, then P2's.

    Raises:
        StageError: If the cut-offs are in another order, or the risk is exactly at one.
    """
    if list(cutoffs.values()) != sorted(cutoffs.values(), reverse=True):
        raise StageError(f"the priority thresholds do not run from the highest: {dict(cutoffs)}")
    if risk in cutoffs.values():
        raise StageError("a call's risk is exactly at a priority threshold (ADR-0021)")
    return next((level for level, cutoff in cutoffs.items() if risk > cutoff), LOWEST_LEVEL)


def run(
    *,
    params: Params,
    allowlist: Allowlist,
    config: CallsConfig,
    words: ExplanationConfig,
    codebook: Codebook,
    forces: Forces,
    model_path: Path = PRIMARY_PATH,
    lock_path: Path = DEFAULT_LOCK_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> dict[str, Any]:
    """Score and explain the invented calls, and write the result.

    Args:
        params: The pipeline's parameters: the validation year and the first seed.
        allowlist: The feature allowlist the gate checks.
        config: The invented calls.
        words: The explanations' plain words for features and their groups.
        codebook: DfT's data guide, for the codes' labels.
        forces: When each police force adopted injury-based severity reporting.
        model_path: The primary model's frozen file.
        lock_path: The pipeline's ``dvc.lock``, which records that file's MD5.
        metrics_path: Where to write the output.

    Returns:
        The output written to ``metrics_path``.

    Raises:
        FrozenFileError: If the model's file is not the one the pipeline wrote.
        StageError: If a call cannot be scored as the module's docstring says.
    """
    (year,) = params.splits.validation_years
    frozen = frozen_files.load(
        model_path, lock_path=lock_path, stage=PRIMARY_STAGE, kind=FrozenLightGBM
    )
    primary = frozen.primary
    if primary.seed != params.seeds[0]:
        raise StageError(f"the primary model must be the first seed's, {params.seeds[0]}")
    frame = frame_of(config.calls, allowlist)
    check_seen(frame, primary.model.categories_)
    check_reporting(frame, forces, year)
    named = words.model_copy(update={"values": {**words.values, **config.words}})
    labels = Labels(named, codebook)
    names = [str(name) for name in frame.columns]
    values = {name: codes_of(frame[name]).map(labels.of(name, frame[name])) for name in names}

    scored = Scored.of(primary, frame, allowlist)
    explained = scored.explain(np.arange(len(frame)), allowlist)
    risks = gate.calibrate(primary.calibrator, scored.risk).values
    cutoffs = {
        level: float(primary.thresholds[budget].score)
        for level, budget in frozen.priority_levels.items()
    }
    group_of = {feature.name: feature.group for feature in allowlist.features}
    calls = {}
    for row, (key, call) in enumerate(config.calls.items()):
        own = dict(zip(names, explained.contributions.to_numpy()[row].tolist(), strict=True))
        calls[key] = {
            "title": call.title,
            "story": call.story,
            "level": level_of(float(risks[row]), cutoffs),
            "risk": float(risks[row]),
            "risk_before_calibration": float(scored.risk.values[row]),
            "log_odds": explained.base + sum(own.values()),
            "groups": {
                str(group): {
                    "label": label,
                    "contribution": sum(own[name] for name in names if group_of[name] == group),
                }
                for group, label in words.groups.items()
            },
            "features": {
                name: {
                    "label": words.features[name],
                    "value": str(values[name].loc[key]),
                    "contribution": own[name],
                }
                for name in names
            },
        }
    payload = {
        "description": (
            "Three invented emergency calls, scored by the frozen primary LightGBM (the first "
            "seed). None is a real collision, and no collision data was read. The risk is "
            "calibrated. The level is P1 above the first cut-off, P2 above the second, else P3: "
            "the cut-offs that flag 10% and 20% of the validation year. The contributions are SHAP "
            "values in log-odds, before calibration. They explain the model, not what causes a "
            "severe collision (ADR-0024)."
        ),
        "seed": primary.seed,
        "shown": config.shown,
        "base": explained.base,
        "cutoffs": cutoffs,
        "calls": calls,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    metrics_path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Wrote %s", metrics_path)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``explain_calls`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    codebook = read_codebook()
    run(
        params=load_params(),
        allowlist=load_allowlist(),
        config=load_config(),
        words=explanations.load_config(),
        codebook=codebook,
        forces=load_forces(
            codebook, reporting_systems.DEFAULT_CONFIG_PATH, reporting_systems.DEFAULT_TABLE_PATH
        ),
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
