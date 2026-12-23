"""What moves the frozen models' risk, by SHAP values: the DVC ``explain_lightgbm`` stage (#18).

LightGBM's own TreeSHAP splits each prediction into one contribution per feature, in log-odds,
before calibration (ADR-0024, K2). :func:`goldenhour.models.gate.explain_risk` checks the columns
against the allowlist and that the contributions add up to the prediction. They explain the model,
not what causes a severe collision. On the validation year (2023), with
``ml/configs/explanations.yaml``:

* **global importance** (primary model): the mean absolute contribution of each feature, and of
  each allowlist group, whose features are added within a collision first;
* **dependence**: the contributions at each value of the features the spec names. Age is known
  only to the model with the borderline tier, so that part is about that model (K4);
* **three examples** (K7, primary model): the collision at the median risk of each priority level,
  without its index, its time, its place or the values that would point to them.

The first two describe a random sample drawn with the first seed (K6). The examples' medians are
over the whole year.

Both models are loaded from the pipeline's own files, after an MD5 check
(:mod:`goldenhour.models.frozen_files`). Each must have its published PR-AUC on the year, or the
stage stops before it explains either. The outcomes serve that check only. Only the validation
year is read.

Output: ``reports/metrics/lightgbm_shap.json`` (DVC metrics). The ``report_explanations`` stage
draws the figures and writes the table (:mod:`goldenhour.evaluation.explanation_report`).

Run with ``python -m goldenhour.evaluation.explanations``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from goldenhour.data.codebook import Codebook, read_codebook
from goldenhour.evaluation import metrics
from goldenhour.evaluation.borderline_lightgbm import (
    DEFAULT_METRICS_PATH as VARIANT_METRICS_PATH,
)
from goldenhour.evaluation.borderline_lightgbm import DEFAULT_MODEL_PATH as VARIANT_PATH
from goldenhour.evaluation.lightgbm_validation import DEFAULT_METRICS_PATH as PRIMARY_METRICS_PATH
from goldenhour.evaluation.lightgbm_validation import DEFAULT_MODELS_PATH as PRIMARY_PATH
from goldenhour.evaluation.lightgbm_validation import StageError
from goldenhour.evaluation.validation import outcomes, read_years
from goldenhour.features.allowlist import Allowlist, Group, load_allowlist
from goldenhour.features.borderline import DEFAULT_BORDERLINE_PATH, with_borderline
from goldenhour.features.table import DEFAULT_FEATURES_PATH, MISSING_CODE, select
from goldenhour.models import frozen_files, gate
from goldenhour.models.frozen import FrozenLightGBM, FrozenSeed
from goldenhour.models.frozen_variant import FrozenVariant
from goldenhour.params import DEFAULT_PARAMS_PATH, Params, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "explanations.yaml"
DEFAULT_LOCK_PATH = REPO_ROOT / "dvc.lock"
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_shap.json"
PRIMARY_STAGE = "validate_lightgbm"
VARIANT_STAGE = "borderline_lightgbm"
PRIMARY, BORDERLINE = "primary", "borderline"
LOWEST = "P3"
"""The priority level of the collisions below every level's cut-off (ADR-0021)."""
AGREEMENT = 1e-9
"""How far a loaded model's PR-AUC may be from the published one: ADR-0015's tolerance."""

Array = npt.NDArray[np.float64]


class Panel(BaseModel):
    """One dependence panel: its title and the features drawn in it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str
    features: tuple[str, ...] = Field(min_length=1)


class Dependence(BaseModel):
    """The panels drawn from each model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    primary: dict[str, Panel]
    borderline: dict[str, Panel]


class ExplanationConfig(BaseModel):
    """``ml/configs/explanations.yaml``: the sample, what is described, and the plain words."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_size: int = Field(gt=0)
    min_collisions: int = Field(gt=0)
    quantiles: tuple[float, float, float, float]
    """Increasing and symmetric: the outer two bound a wide middle share, the inner two a narrow."""
    dependence: Dependence
    hidden_groups: tuple[Group, ...]
    hidden_features: tuple[str, ...]
    groups: dict[Group, str]
    features: dict[str, str]
    flags: dict[str, str]
    missing: str
    units: dict[str, str]
    values: dict[str, dict[str, str]]

    @model_validator(mode="after")
    def _check(self) -> Self:
        if any(low >= high for low, high in pairwise((0.0, *self.quantiles, 1.0))):
            raise ValueError("the quantiles must increase, strictly between 0 and 1")
        lowest, low, high, highest = self.quantiles
        if not (math.isclose(lowest + highest, 1.0) and math.isclose(low + high, 1.0)):
            raise ValueError("the quantiles must be symmetric")
        if set(self.flags) != {"True", "False"}:
            raise ValueError("flags must name True and False")
        panels = [*self.dependence.primary.values(), *self.dependence.borderline.values()]
        described = {name for panel in panels for name in panel.features}
        used = described | set(self.hidden_features) | set(self.units) | set(self.values)
        unnamed = sorted(used - set(self.features))
        if unnamed:
            raise ValueError(f"features without a plain name: {unnamed}")
        return self


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> ExplanationConfig:
    """Read and validate the explanations' configuration."""
    return ExplanationConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def codes_of(column: pd.Series) -> pd.Series:
    """A feature's values as text codes: whole numbers without decimals, missing as ``-1``."""
    if pd.api.types.is_float_dtype(column.dtype):
        texts = [MISSING_CODE if math.isnan(value) else f"{value:g}" for value in column]
        return pd.Series(texts, index=column.index, dtype="string")
    return column.astype("string")


@dataclass(frozen=True)
class Labels:
    """The words for the features' values: the configuration's, then DfT's data guide's."""

    config: ExplanationConfig
    codebook: Codebook

    def of(self, name: str, column: pd.Series) -> dict[str, str]:
        """Each code present in ``column`` with its label, in display order.

        Raises:
            StageError: If a code has no label.
        """
        present = set(codes_of(column))
        known: Mapping[str, str]
        if name in self.config.values:
            known = self.config.values[name]
        elif pd.api.types.is_bool_dtype(column.dtype):
            known = self.config.flags
        elif pd.api.types.is_float_dtype(column.dtype):
            unit = self.config.units.get(name)
            numbers = sorted(present - {MISSING_CODE}, key=float)
            known = {n: f"{n} {unit}" if unit else n for n in numbers}
            known = {**known, MISSING_CODE: self.config.missing}
        else:
            known = self.codebook.field("collision", name).codes
        unknown = sorted(present - set(known))
        if unknown:
            raise StageError(f"{name} has codes without a label: {unknown}")
        return {code: label for code, label in known.items() if code in present}


def importance(
    contributions: pd.DataFrame, allowlist: Allowlist, config: ExplanationConfig
) -> dict[str, dict[str, dict[str, Any]]]:
    """The mean absolute contribution of each feature and of each allowlist group.

    A group's features are added within each collision first: related features share credit, so
    their absolute contributions would count it twice (ADR-0024).
    """
    group_of = {f.name: f.group for f in allowlist.features if f.name in contributions.columns}
    by_feature = {
        name: {
            "label": config.features[name],
            "group": group_of[name],
            "mean_absolute": float(contributions[name].abs().mean()),
        }
        for name in contributions.columns
    }
    by_group = {}
    for group, label in config.groups.items():
        members = [name for name in contributions.columns if group_of[name] == group]
        if members:
            total = contributions[members].sum(axis=1)
            by_group[str(group)] = {
                "label": label,
                "features": len(members),
                "mean_absolute": float(total.abs().mean()),
            }
    return {"groups": by_group, "features": by_feature}


def dependence(
    panels: Mapping[str, Panel],
    values: pd.DataFrame,
    contributions: pd.DataFrame,
    labels: Labels,
) -> dict[str, dict[str, Any]]:
    """How the contributions of each panel's features vary with their values.

    A value with fewer than the configured number of collisions is listed with its size only.
    """
    config = labels.config
    result = {}
    for key, panel in panels.items():
        features = {}
        for name in panel.features:
            codes = codes_of(values[name])
            levels = {}
            for code, label in labels.of(name, values[name]).items():
                own = contributions.loc[codes == code, name].to_numpy()
                enough = own.size >= config.min_collisions
                level: dict[str, Any] = {
                    "label": label,
                    "collisions": int(own.size),
                    "reported": enough,
                }
                if enough:
                    level["mean"] = float(own.mean())
                    level["quantiles"] = {
                        f"p{100 * q:g}": float(np.quantile(own, q)) for q in config.quantiles
                    }
                levels[code] = level
            features[name] = {"label": config.features[name], "values": levels}
        result[key] = {"title": panel.title, "features": features}
    return result


def priority_of(
    calibrated: Array, frozen: FrozenSeed, levels: Mapping[str, str]
) -> npt.NDArray[Any]:
    """Each collision's priority level: the first whose cut-off its calibrated risk exceeds.

    Args:
        calibrated: The refit calibrator's risk, which the frozen cut-offs apply to.
        frozen: The model's frozen thresholds.
        levels: Each level's alert budget, from the highest level down (ADR-0021).

    Returns:
        The level of each collision. A collision exactly at a cut-off gets the level below: the
        tie rule for single calls is M4's (ADR-0021).
    """
    above = [calibrated > frozen.thresholds[budget].score for budget in levels.values()]
    return np.select(above, list(levels), default=LOWEST)


def median_row(calibrated: Array, keys: npt.NDArray[Any], rows: npt.NDArray[np.int64]) -> int:
    """The row at the lower median of the risk among ``rows``, equal risks ordered by key."""
    order = np.lexsort((keys[rows], calibrated[rows]))
    return int(rows[order[(rows.size - 1) // 2]])


def examples(
    model: FrozenSeed,
    levels: Mapping[str, str],
    values: pd.DataFrame,
    keys: npt.NDArray[Any],
    risk: gate.Risk,
    allowlist: Allowlist,
    labels: Labels,
) -> dict[str, dict[str, Any]]:
    """For each priority level, the collision at its median risk, explained (K7).

    The result has no collision index and no value of the configuration's hidden groups and
    features: only their contributions.

    Raises:
        StageError: If a level has no collision.
    """
    config = labels.config
    calibrated = gate.calibrate(model.calibrator, risk).values
    level_of = priority_of(calibrated, model, levels)
    group_of = {feature.name: feature.group for feature in allowlist.features}
    result = {}
    for level in [*levels, LOWEST]:
        rows = np.flatnonzero(level_of == level)
        if rows.size == 0:
            raise StageError(f"no collision has priority level {level}")
        row = median_row(calibrated, keys, rows)
        own = values.iloc[[row]]
        explanation = gate.explain_risk(model.model, own, allowlist)
        features = {}
        for name in values.columns:
            hidden = group_of[name] in config.hidden_groups or name in config.hidden_features
            shown = None if hidden else next(iter(labels.of(name, own[name]).values()))
            features[name] = {
                "label": config.features[name],
                "value": shown,
                "contribution": float(explanation.contributions[name].iloc[0]),
            }
        result[level] = {
            "collisions": int(rows.size),
            "risk": float(calibrated[row]),
            "risk_before_calibration": float(explanation.risk.values[0]),
            "features": features,
        }
    return result


@dataclass(frozen=True, eq=False)
class Scored:
    """A frozen model with its inputs and its risk for every collision of the validation year."""

    model: FrozenSeed
    values: pd.DataFrame
    risk: gate.Risk
    """Before calibration."""
    include_borderline: bool
    drop_groups: Collection[Group]

    @classmethod
    def of(
        cls,
        model: FrozenSeed,
        frame: pd.DataFrame,
        allowlist: Allowlist,
        *,
        include_borderline: bool = False,
        drop_groups: Collection[Group] = (),
    ) -> Self:
        """Score ``frame``'s collisions through the gate, with the settings of the model's fit."""
        values = select(
            frame, allowlist, include_borderline=include_borderline, drop_groups=drop_groups
        )
        risk = gate.predict_risk(
            model.model,
            values,
            allowlist,
            include_borderline=include_borderline,
            drop_groups=drop_groups,
        )
        return cls(model, values, risk, include_borderline, drop_groups)

    def explain(self, rows: npt.NDArray[np.int64], allowlist: Allowlist) -> gate.Explanation:
        """The contributions for the collisions in ``rows``, through the gate."""
        return gate.explain_risk(
            self.model.model,
            self.values.iloc[rows],
            allowlist,
            include_borderline=self.include_borderline,
            drop_groups=self.drop_groups,
        )


def check_published(name: str, y: Array, risk: gate.Risk, metrics_path: Path) -> float:
    """The model's PR-AUC on the year, after checking that it is the published one.

    Raises:
        StageError: If it is further than :data:`AGREEMENT` from the published estimate.
    """
    found = metrics.pr_auc(y, risk.values)
    published = json.loads(metrics_path.read_text(encoding="utf-8"))
    expected = published[name]["metrics"]["pr_auc"]["estimate"]
    if not math.isclose(found, expected, rel_tol=AGREEMENT, abs_tol=AGREEMENT):
        raise StageError(f"the {name} model has PR-AUC {found}, not the published {expected}")
    return found


def run(
    features_path: Path = DEFAULT_FEATURES_PATH,
    *,
    params: Params,
    allowlist: Allowlist,
    config: ExplanationConfig,
    codebook: Codebook,
    borderline_path: Path = DEFAULT_BORDERLINE_PATH,
    primary_path: Path = PRIMARY_PATH,
    variant_path: Path = VARIANT_PATH,
    primary_metrics_path: Path = PRIMARY_METRICS_PATH,
    variant_metrics_path: Path = VARIANT_METRICS_PATH,
    lock_path: Path = DEFAULT_LOCK_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> dict[str, Any]:
    """Explain the frozen models on the validation year, and write the result.

    Args:
        features_path: The feature table.
        params: The pipeline's parameters: the validation year and the first seed.
        allowlist: The feature allowlist the gate checks.
        config: The sample, what is described, and the plain words.
        codebook: DfT's data guide, for the codes' labels.
        borderline_path: The borderline table (ADR-0022).
        primary_path: The primary model's frozen file.
        variant_path: The frozen file of the model with the borderline tier.
        primary_metrics_path: The primary model's published metrics.
        variant_metrics_path: The published metrics of the model with the borderline tier.
        lock_path: The pipeline's ``dvc.lock``, which records both files' MD5s.
        metrics_path: Where to write the output.

    Returns:
        The output written to ``metrics_path``.

    Raises:
        ValueError: If there is not exactly one validation year, or it has fewer collisions than
            the sample.
        FrozenFileError: If a model's file is not the one the pipeline wrote.
        StageError: If a model is not the published one, or a value has no label.
    """
    if len(params.splits.validation_years) != 1:
        raise ValueError("the stage explains exactly one validation year")
    (year,) = params.splits.validation_years
    seed = params.seeds[0]
    primary = frozen_files.load(
        primary_path, lock_path=lock_path, stage=PRIMARY_STAGE, kind=FrozenLightGBM
    )
    variant = frozen_files.load(
        variant_path, lock_path=lock_path, stage=VARIANT_STAGE, kind=FrozenVariant
    )
    if {primary.primary.seed, variant.frozen.seed} != {seed}:
        raise StageError(f"both models must be the first seed's, {seed}")
    frame = with_borderline(read_years(features_path, [year]), read_years(borderline_path, [year]))
    if len(frame) < config.sample_size:
        raise ValueError(f"{year} has fewer than {config.sample_size} collisions")
    y = outcomes(frame)
    generator = np.random.default_rng(seed)
    sample = np.sort(generator.choice(len(frame), size=config.sample_size, replace=False))
    labels = Labels(config, codebook)

    own = Scored.of(primary.primary, frame, allowlist)
    wider = Scored.of(
        variant.frozen,
        frame,
        allowlist,
        include_borderline=variant.include_borderline,
        drop_groups=variant.drop_groups,
    )
    own_pr_auc = check_published(PRIMARY, y, own.risk, primary_metrics_path)
    wider_pr_auc = check_published(BORDERLINE, y, wider.risk, variant_metrics_path)
    own_sample = own.explain(sample, allowlist)
    wider_sample = wider.explain(sample, allowlist)
    logger.info("both models checked, then explained on %d collisions", len(sample))

    payload = {
        "description": (
            "SHAP values of the frozen LightGBM models on the validation year, by LightGBM's own "
            "TreeSHAP: contributions to the log-odds of KSI, before calibration. They explain the "
            "models, not what causes a severe collision. Importance and dependence describe a "
            "random sample; the examples are the collisions at each priority level's median risk "
            "over the whole year (ADR-0024)."
        ),
        "year": year,
        "collisions": len(frame),
        "sample": {"collisions": config.sample_size, "seed": seed},
        "min_collisions": config.min_collisions,
        PRIMARY: {
            "pr_auc": own_pr_auc,
            "base": own_sample.base,
            "priority_levels": dict(primary.priority_levels),
            "importance": importance(own_sample.contributions, allowlist, config),
            "dependence": dependence(
                config.dependence.primary,
                own.values.iloc[sample],
                own_sample.contributions,
                labels,
            ),
            "examples": examples(
                primary.primary,
                primary.priority_levels,
                own.values,
                frame["collision_index"].to_numpy(dtype=str),
                own.risk,
                allowlist,
                labels,
            ),
        },
        BORDERLINE: {
            "pr_auc": wider_pr_auc,
            "base": wider_sample.base,
            "dependence": dependence(
                config.dependence.borderline,
                wider.values.iloc[sample],
                wider_sample.contributions,
                labels,
            ),
        },
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    metrics_path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Wrote %s", metrics_path)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``explain_lightgbm`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        params=load_params(),
        allowlist=load_allowlist(),
        config=load_config(),
        codebook=read_codebook(),
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
