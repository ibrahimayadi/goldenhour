"""The frozen primary model as plain files for the API: the DVC ``export_model`` stage (#22).

The API must not unpickle anything, and must not need pandas or scikit-learn (spec §5). So this
stage writes what it needs as text (ADR-0032), without changing the model:

* ``model.txt``: LightGBM's own text format, which it parses but which runs no code;
* ``calibration.json``: the two parameters of Platt scaling, and its clipping bound;
* ``thresholds.json``: the P1 and P2 cut-offs. A risk exactly at one gets the more urgent level;
* ``metadata.json``: which model it is, the years behind it, and how each input is encoded.

**The files must give the frozen model's answers.** The stage scores the invented calls of
``ml/configs/invented_calls.yaml`` and calls it makes up, which use every code the model knows. It
does so twice: with the frozen model, and with a model rebuilt from the text of the files. Any
difference, in the last digit of a risk or of a SHAP contribution, stops it. The calibration and the
cut-offs are also compared themselves, because no call may fall where a small change in them would
show. The answers are kept in ``reports/metrics/lightgbm_export.json``, for the API's tests.

No collision data is read. The frozen model is loaded after an MD5 check
(:mod:`goldenhour.models.frozen_files`), and both models are asked through
:mod:`goldenhour.models.gate`.

The four files are DVC outputs, not in git: ``make export`` (:mod:`goldenhour.export`) copies them
to ``api/model/``. Run with ``python -m goldenhour.models.bundle``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from goldenhour.data import reporting_systems
from goldenhour.data.codebook import Codebook, read_codebook
from goldenhour.evaluation import explanations, invented_calls
from goldenhour.evaluation.calibration import Platt
from goldenhour.evaluation.explanations import (
    DEFAULT_LOCK_PATH,
    PRIMARY_STAGE,
    REPO_ROOT,
    ExplanationConfig,
)
from goldenhour.evaluation.invented_calls import LOWEST_LEVEL, CallsConfig
from goldenhour.evaluation.lightgbm_validation import DEFAULT_MODELS_PATH as PRIMARY_PATH
from goldenhour.evaluation.lightgbm_validation import StageError
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.features.table import (
    DEFAULT_REPORT_PATH,
    MISSING_CODE,
    Forces,
    feature_specs,
    load_forces,
)
from goldenhour.models import frozen_files, gate
from goldenhour.models.boosting import Boosting
from goldenhour.models.frozen import FrozenLightGBM
from goldenhour.params import Params, load_params

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "export.yaml"
DEFAULT_DIRECTORY = REPO_ROOT / "models" / "export"
DEFAULT_ANSWERS_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_export.json"
MODEL = "model.txt"
CALIBRATION = "calibration.json"
THRESHOLDS = "thresholds.json"
METADATA = "metadata.json"
FILES = (MODEL, CALIBRATION, THRESHOLDS, METADATA)
"""What the stage writes for the API, and ``make export`` copies."""
COORDINATE_DECIMALS = 4
"""The made-up calls' coordinates, to about 10 metres."""
ENCODING = {
    "row": "One row of numbers per call, in the order of `features`.",
    "categorical": (
        "The code's position in `codes`, from 0. Where `codes` has -1, that is the code of a "
        "missing value. A code that is not in `codes` was never seen in training."
    ),
    "numeric": "The number. NaN is a missing value, seen in training if `missing_in_training`.",
    "binary": "1 for true, 0 for false.",
    "reporting_regime": (
        "True if the call's date is on or after the one that `injury_based_reporting_from` gives "
        "for its police force. False before that date, or if there is none (null)."
    ),
}
"""How a call becomes the numbers the model takes. The reporting system is the one input that the
caller does not give: it follows from two others."""

type Value = str | float | bool | None
type Levels = Mapping[str, float]
"""Each priority level's cut-off on the calibrated risk, from the highest."""


class DataSource(BaseModel):
    """The data behind the model, and the credit its licence asks for."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    publisher: str
    licence: str
    attribution: str


class ExportConfig(BaseModel):
    """``ml/configs/export.yaml``: the made-up calls, and what no other file says."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    made_up_calls: int = Field(gt=0)
    ranges: dict[str, tuple[float, float]]
    """Numeric features drawn evenly between two values."""
    numbers: dict[str, tuple[float, ...]]
    """Numeric features that take one of a few values."""
    own_codes: dict[str, str]
    """The features whose codes DfT's data guide does not list, and what their codes are."""
    notes: dict[str, str]
    """What the codes and labels of a feature do not say, and its user must know."""
    data: DataSource


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> ExportConfig:
    """Read and validate the export's configuration."""
    return ExportConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class Scorer:
    """What turns a call into a risk and a priority level."""

    model: Boosting
    calibrator: Platt
    levels: Levels


def level_of(risk: float, levels: Levels) -> str:
    """The most urgent level whose cut-off the risk reaches: at a cut-off, the more urgent one.

    ADR-0021 left a tied call to M4; the owner chose the more urgent level (ADR-0032).
    """
    return next((level for level, cutoff in levels.items() if risk >= cutoff), LOWEST_LEVEL)


def primary_of(frozen: FrozenLightGBM, seed: int) -> Scorer:
    """The frozen primary model, its calibrator and its cut-offs.

    Raises:
        StageError: If it is not the first seed's, not calibrated by Platt scaling, or its
            cut-offs do not run from the highest.
    """
    primary = frozen.primary
    if primary.seed != seed:
        raise StageError(f"the primary model must be the first seed's, {seed}")
    if not isinstance(primary.calibrator, Platt):
        raise StageError(f"only Platt scaling is exported, not {type(primary.calibrator).__name__}")
    levels = {
        level: float(primary.thresholds[budget].score)
        for level, budget in frozen.priority_levels.items()
    }
    if list(levels.values()) != sorted(set(levels.values()), reverse=True):
        raise StageError(f"the priority cut-offs do not run from the highest: {levels}")
    return Scorer(primary.model, primary.calibrator, levels)


def missing_in_training(quality: Mapping[str, Any], years: Sequence[int]) -> dict[str, bool]:
    """Whether each feature was missing in at least one training collision.

    Args:
        quality: ``reports/data_quality/features.json``: each year's share of missing values.
        years: The training years.
    """
    shares = [quality["years"][str(year)]["missing_share"] for year in years]
    return {name: any(share[name] > 0 for share in shares) for name in shares[0]}


def describe_features(
    categories: Mapping[str, Sequence[str]],
    missing: Mapping[str, bool],
    *,
    allowlist: Allowlist,
    kinds: Mapping[str, str],
    config: ExportConfig,
    words: ExplanationConfig,
    codebook: Codebook,
) -> list[dict[str, Any]]:
    """Each input in the model's order: its name in words, its kind, and its codes.

    A categorical input is given to LightGBM as its code's position in ``codes``.

    Raises:
        StageError: If a code has no label, the model and the data-quality report disagree on
            whether a feature was missing in training, or the configuration describes a feature
            that the model does not have.
    """
    strangers = sorted((set(config.own_codes) | set(config.notes)) - set(allowlist.permitted()))
    if strangers:
        raise StageError(f"the configuration describes what is not an input: {strangers}")
    group_of = {feature.name: str(feature.group) for feature in allowlist.features}
    described = []
    for name in allowlist.permitted():
        codes = list(categories.get(name, ()))
        labels: dict[str, str] = {}
        if codes and (MISSING_CODE in codes) != missing[name]:
            raise StageError(f"{name}: the model and the data report disagree on missing values")
        if codes and name not in config.own_codes:
            known = codebook.field("collision", name).codes
            unlabelled = sorted(set(codes) - set(known))
            if unlabelled:
                raise StageError(f"{name} has codes without a label: {unlabelled}")
            labels = {code: known[code] for code in codes}
        described.append(
            {
                "name": name,
                "label": words.features[name],
                "group": group_of[name],
                "kind": kinds[name],
                "missing_in_training": missing[name],
                "codes": codes,
                "labels": labels,
                "codes_are": config.own_codes.get(name),
                "note": config.notes.get(name),
            }
        )
    return described


def check_text(text: str, features: Sequence[Mapping[str, Any]]) -> None:
    """Check that LightGBM's text has the inputs and the codes of the metadata, in their order.

    Raises:
        StageError: If it does not: the API would give the model the wrong inputs.
    """
    lines = text.splitlines()
    names = " ".join(feature["name"] for feature in features)
    codes = json.dumps([feature["codes"] for feature in features if feature["codes"]])
    for line in (f"feature_names={names}", f"pandas_categorical:{codes}"):
        if lines.count(line) != 1:
            raise StageError(f"the model's text does not have the line {line[:60]!r}...")


def made_up_calls(
    features: Sequence[Mapping[str, Any]], config: ExportConfig, seed: int
) -> dict[str, list[Value]]:
    """Calls that use every code the model knows, and a missing number wherever training had one.

    Each feature's values are repeated to fill the calls, then shuffled on their own. The
    combinations are not plausible: the calls test that the files are read right, and say nothing
    about collisions.

    Raises:
        StageError: If the calls are too few to use every value, or the configuration does not
            name exactly the numeric features.
    """
    size = config.made_up_calls
    numeric = {feature["name"] for feature in features if feature["kind"] == "numeric"}
    if numeric != set(config.ranges) | set(config.numbers):
        raise StageError(f"the configuration must name the numeric features: {sorted(numeric)}")
    generator = np.random.default_rng(seed)
    calls: dict[str, list[Value]] = {}
    for feature in features:
        name = feature["name"]
        values: list[Value]
        if feature["kind"] == "categorical":
            values = list(feature["codes"])
        elif feature["kind"] == "binary":
            values = [False, True]
        else:
            values = [None] if feature["missing_in_training"] else []
            if name in config.ranges:
                grid = np.linspace(*config.ranges[name], size - len(values))
                values += np.round(grid, COORDINATE_DECIMALS).tolist()
            else:
                values += config.numbers[name]
        if len(values) > size:
            raise StageError(f"{size} calls are too few for the {len(values)} values of {name}")
        filled = (values * math.ceil(size / len(values)))[:size]
        calls[name] = [filled[place] for place in generator.permutation(size)]
    return calls


def frame_of(calls: Mapping[str, Sequence[Any]], kinds: Mapping[str, str]) -> pd.DataFrame:
    """The calls as rows of the feature table, with its types; ``None`` is a missing number."""
    dtypes = {"categorical": "string", "numeric": "float64", "binary": "bool"}
    return pd.DataFrame(
        {name: pd.Series(values, dtype=dtypes[kinds[name]]) for name, values in calls.items()}
    )


def answers_of(scorer: Scorer, frame: pd.DataFrame, allowlist: Allowlist) -> dict[str, Any]:
    """Each call's risk, priority level and SHAP contributions, asked through the gate."""
    explained = gate.explain_risk(scorer.model, frame, allowlist)
    risks = gate.calibrate(scorer.calibrator, explained.risk).values.tolist()
    return {
        "risk_before_calibration": explained.risk.values.tolist(),
        "risk": risks,
        "level": [level_of(risk, scorer.levels) for risk in risks],
        "base": explained.base,
        "contributions": {
            str(name): column.tolist() for name, column in explained.contributions.items()
        },
    }


def rebuilt(files: Mapping[str, str], model: Boosting) -> Scorer:
    """The model that the files describe.

    The order of the codes is checked in the text, because the answers would not show an error in
    it: given a table, LightGBM puts the codes back in its own order. The API gives it numbers.

    Args:
        files: The text of each of :data:`FILES`.
        model: The frozen model. Its copy takes its trees from the text, and its codes from the
            metadata.

    Raises:
        StageError: If the metadata's inputs or codes are not those of the model's text.
    """
    metadata = json.loads(files[METADATA])
    check_text(files[MODEL], metadata["features"])
    copy = deepcopy(model)
    if copy.booster_ is None:
        raise StageError("the frozen model is not fitted")
    copy.booster_.model_from_string(files[MODEL])
    copy.columns_ = [feature["name"] for feature in metadata["features"]]
    copy.categories_ = {f["name"]: f["codes"] for f in metadata["features"] if f["codes"]}
    copy.best_iteration_ = metadata["model"]["rounds"]
    calibration = json.loads(files[CALIBRATION])
    levels = json.loads(files[THRESHOLDS])["levels"]
    return Scorer(
        model=copy,
        calibrator=Platt(**{name: calibration[name] for name in ("intercept", "slope", "epsilon")}),
        levels={item["level"]: item["at_or_above"] for item in levels},
    )


def _json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, allow_nan=False) + "\n"


def files_of(
    frozen: FrozenLightGBM,
    scorer: Scorer,
    features: Sequence[Mapping[str, Any]],
    *,
    params: Params,
    config: ExportConfig,
    words: ExplanationConfig,
    forces: Forces,
    source: Mapping[str, str],
) -> dict[str, str]:
    """The text of each of :data:`FILES`.

    Args:
        frozen: The frozen models.
        scorer: The primary model, its calibrator and its cut-offs.
        features: The model's inputs, from :func:`describe_features`.
        params: The pipeline's parameters: the years.
        config: The export's configuration.
        words: The plain words for the groups.
        forces: When each police force adopted injury-based severity reporting.
        source: The stage, path and MD5 of the frozen model's file.

    Raises:
        StageError: If the model is not fitted.
    """
    booster, rounds = scorer.model.booster_, scorer.model.best_iteration_
    if booster is None:
        raise StageError("the frozen model is not fitted")
    (known_forces,) = [f["codes"] for f in features if f["name"] == "police_force"]
    years = {
        "train": list(params.splits.train_years),
        "calibration_and_thresholds": list(params.splits.validation_years),
    }
    used = {feature["group"] for feature in features}
    metadata = {
        "description": (
            "The frozen primary LightGBM: the probability that a reported road collision is fatal "
            "or serious. A research prototype, not for operational use."
        ),
        "model": {
            "seed": frozen.primary.seed,
            "rounds": rounds,
            "lightgbm_version": frozen.lightgbm_version,
            "source": dict(source),
        },
        "years": years,
        "data": config.data.model_dump(),
        "groups": {str(g): label for g, label in words.groups.items() if str(g) in used},
        "encoding": ENCODING,
        "features": list(features),
        "injury_based_reporting_from": {
            code: None if start is None else start.isoformat()
            for code, (_, start) in forces.adoption.items()
            if code in known_forces
        },
    }
    calibration = {
        "description": (
            "Platt scaling: risk = sigmoid(intercept + slope * logit(p)), with the model's "
            "probability p first clipped to [epsilon, 1 - epsilon]."
        ),
        "method": "platt",
        **asdict(scorer.calibrator),
    }
    thresholds = {
        "description": (
            "The first level whose cut-off the calibrated risk reaches, so a risk exactly at a "
            "cut-off gets the more urgent level. Each cut-off flags its alert budget of the "
            "validation year, in percent."
        ),
        "levels": [
            {
                "level": level,
                "at_or_above": cutoff,
                "alert_budget": int(frozen.priority_levels[level]),
            }
            for level, cutoff in scorer.levels.items()
        ],
        "otherwise": LOWEST_LEVEL,
    }
    return {
        MODEL: booster.model_to_string(num_iteration=rounds),
        CALIBRATION: _json(calibration),
        THRESHOLDS: _json(thresholds),
        METADATA: _json(metadata),
    }


def run(
    *,
    params: Params,
    allowlist: Allowlist,
    config: ExportConfig,
    calls: CallsConfig,
    words: ExplanationConfig,
    codebook: Codebook,
    forces: Forces,
    quality_path: Path = DEFAULT_REPORT_PATH,
    model_path: Path = PRIMARY_PATH,
    lock_path: Path = DEFAULT_LOCK_PATH,
    directory: Path = DEFAULT_DIRECTORY,
    answers_path: Path = DEFAULT_ANSWERS_PATH,
) -> dict[str, Any]:
    """Write the primary model's files, after checking that they give its answers.

    Args:
        params: The pipeline's parameters: the years and the first seed.
        allowlist: The feature allowlist the gate checks.
        config: The export's configuration.
        calls: The invented calls.
        words: The plain words for features and their groups.
        codebook: DfT's data guide, for the codes' labels.
        forces: When each police force adopted injury-based severity reporting.
        quality_path: The feature table's report, with each year's share of missing values.
        model_path: The primary model's frozen file.
        lock_path: The pipeline's ``dvc.lock``, which records that file's MD5.
        directory: Where to write the four files.
        answers_path: Where to write the calls and the frozen model's answers.

    Returns:
        The payload written to ``answers_path``.

    Raises:
        FrozenFileError: If the model's file is not the one the pipeline wrote.
        StageError: If the files cannot describe the model, or do not give its exact answers.
            Nothing is written then.
    """
    frozen = frozen_files.load(
        model_path, lock_path=lock_path, stage=PRIMARY_STAGE, kind=FrozenLightGBM
    )
    path = (model_path.parent.resolve() / model_path.name).relative_to(lock_path.parent.resolve())
    md5 = frozen_files.recorded_md5(lock_path, PRIMARY_STAGE, path.as_posix())
    source = {"stage": PRIMARY_STAGE, "path": path.as_posix(), "md5": md5}
    seed = params.seeds[0]
    scorer = primary_of(frozen, seed)
    kinds = {name: str(spec.kind) for name, spec in feature_specs(forces).items()}
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    features = describe_features(
        scorer.model.categories_,
        missing_in_training(quality, params.splits.train_years),
        allowlist=allowlist,
        kinds=kinds,
        config=config,
        words=words,
        codebook=codebook,
    )
    files = files_of(
        frozen,
        scorer,
        features,
        params=params,
        config=config,
        words=words,
        forces=forces,
        source=source,
    )

    invented = invented_calls.frame_of(calls.calls, allowlist)
    invented_calls.check_seen(invented, scorer.model.categories_)
    made_up = made_up_calls(features, config, seed)
    inputs = {name: [*invented[name].tolist(), *made_up[name]] for name in made_up}
    frame = frame_of(inputs, kinds)
    answers = answers_of(scorer, frame, allowlist)
    copy = rebuilt(files, scorer.model)
    if (copy.calibrator, [*copy.levels.items()]) != (scorer.calibrator, [*scorer.levels.items()]):
        raise StageError("the exported calibration or cut-offs are not the frozen model's")
    if answers_of(copy, frame, allowlist) != answers:
        raise StageError("the exported files do not give the frozen model's exact answers")

    payload = {
        "description": (
            "The frozen primary LightGBM's answers to calls that no collision data was read for "
            "(ADR-0032): the invented calls of ml/configs/invented_calls.yaml, then made-up ones "
            "that use every code the model knows. The made-up combinations are not plausible: "
            "they test that a copy of the model gives the same answers, and are not results. The "
            "contributions are SHAP values in log-odds, before calibration."
        ),
        "seed": seed,
        "calls": [*calls.calls, *(f"made_up_{n}" for n in range(1, config.made_up_calls + 1))],
        "inputs": inputs,
        "answers": answers,
    }
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (directory / name).write_bytes(text.encode("utf-8"))
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    answers_path.write_bytes(_json(payload).encode("utf-8"))
    logger.info("%d calls: the files give the frozen model's exact answers", len(frame))
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``export_model`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    codebook = read_codebook()
    run(
        params=load_params(),
        allowlist=load_allowlist(),
        config=load_config(),
        calls=invented_calls.load_config(),
        words=explanations.load_config(),
        codebook=codebook,
        forces=load_forces(
            codebook, reporting_systems.DEFAULT_CONFIG_PATH, reporting_systems.DEFAULT_TABLE_PATH
        ),
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
