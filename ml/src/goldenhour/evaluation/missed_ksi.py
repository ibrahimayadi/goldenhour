"""The KSI collisions the primary LightGBM misses: the DVC ``missed_ksi_lightgbm`` stage (#18).

ADR-0024 (K5): a missed KSI collision is a KSI collision that would get priority level P3, outside
the 20% of the validation year (2023) with the highest risk. The cut-off is the year's matched
budget on the uncalibrated score, with its tied fraction, so a collision tied at the cut-off counts
as partly missed. The results describe the frozen model and change no development decision.

* **How many:** the share of KSI collisions missed, over the year, for fatal and serious collisions
  apart, for each subgroup of protocol §8 and at each value listed in
  ``ml/configs/missed_ksi.yaml``. A group is reported only with the protocol's minimum size.
  Intervals are the project's percentile bootstrap over the same resamples of the whole year as
  the primary model's, with the cut-off recomputed in each. Groups' shares are rounded, and their
  numbers of missed collisions left out: exact ones, subtracted from the year's, would give the
  number missed in a group too small to report.
* **What sets them apart:** each feature's mean SHAP contribution over the missed and over the
  caught KSI collisions, on the sample that ``explain_lightgbm`` drew (K6), without intervals.
  Part of this holds by construction: the missed collisions are those with the lower scores. The
  comparison says which features hold them down, for the model, not why the collisions were severe.

The stage stops unless what it builds on is what the project published: the year's metrics; the
year's missed share and its interval, which must be 1 minus the published recall at the budget; the
frozen model's scores; and the sample's SHAP importance. No single collision is described.

Output: ``reports/metrics/lightgbm_missed_ksi.json``. The ``report_missed_ksi`` stage draws the
figures and writes the table (:mod:`goldenhour.evaluation.missed_ksi_report`).

Run with ``python -m goldenhour.evaluation.missed_ksi``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from goldenhour.evaluation import explanations, metrics, subgroups, suite
from goldenhour.evaluation.bootstrap import Interval, percentile_interval, resampled_rows
from goldenhour.evaluation.explanations import DEFAULT_METRICS_PATH as SHAP_PATH
from goldenhour.evaluation.explanations import (
    PRIMARY,
    PRIMARY_STAGE,
    ExplanationConfig,
    Scored,
    codes_of,
)
from goldenhour.evaluation.lightgbm_validation import DEFAULT_METRICS_PATH as PRIMARY_METRICS_PATH
from goldenhour.evaluation.lightgbm_validation import DEFAULT_MODELS_PATH as PRIMARY_PATH
from goldenhour.evaluation.lightgbm_validation import (
    DEFAULT_PREDICTIONS_PATH as PRIMARY_PREDICTIONS_PATH,
)
from goldenhour.evaluation.lightgbm_validation import StageError
from goldenhour.evaluation.subgroups import AGREEMENT, Dimension, Mask, SubgroupConfig, Year
from goldenhour.evaluation.validation import read_years
from goldenhour.features.allowlist import Allowlist, load_allowlist
from goldenhour.features.table import DEFAULT_FEATURES_PATH
from goldenhour.models import frozen_files, gate
from goldenhour.models.frozen import FrozenLightGBM
from goldenhour.params import DEFAULT_PARAMS_PATH, Params, load_params

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "missed_ksi.yaml"
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "lightgbm_missed_ksi.json"
FATAL = "fatal"
"""The feature table's label for a fatal collision, which is also a KSI collision."""
SHARE_DECIMALS = 3
"""The decimals written of a group's missed share. Over a year with about 23,000 KSI collisions,
rounding leaves the groups' missed numbers uncertain by up to about 11 in all, so subtracting them
from the year's says little about a handful of collisions (ADR-0024)."""

Array = npt.NDArray[np.float64]


class MissedConfig(BaseModel):
    """``ml/configs/missed_ksi.yaml``: the values shown beside the protocol's subgroups."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dimensions: dict[str, Dimension] = Field(min_length=1)
    caps: dict[str, int]

    @model_validator(mode="after")
    def _check(self) -> Self:
        unused = sorted(set(self.caps) - {item.column for item in self.dimensions.values()})
        if unused:
            raise ValueError(f"caps on columns that no dimension reads: {unused}")
        return self

    def beside(self, protocol: SubgroupConfig) -> SubgroupConfig:
        """The protocol's subgroups with these dimensions after its own.

        Raises:
            ValueError: If a dimension has the name of one of the protocol's.
        """
        shared = sorted(set(self.dimensions) & set(protocol.dimensions))
        if shared:
            raise ValueError(f"dimensions that the subgroups already have: {shared}")
        return SubgroupConfig(
            dimensions={**protocol.dimensions, **self.dimensions}, road_users=protocol.road_users
        )


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> MissedConfig:
    """Load and validate ``missed_ksi.yaml``."""
    return MissedConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def with_codes(frame: pd.DataFrame, config: MissedConfig) -> pd.DataFrame:
    """``frame`` with the columns of ``config`` as text codes, numbers capped first."""
    coded = {}
    for dimension in config.dimensions.values():
        values = frame[dimension.column]
        cap = config.caps.get(dimension.column)
        coded[dimension.column] = codes_of(values if cap is None else values.clip(upper=cap))
    return frame.assign(**coded)


def missed_share(missed: Array, count: Array, members: Mask) -> float:
    """The share missed of the KSI collisions ``members``.

    Args:
        missed: Each KSI collision's missed part, times how often the resample has it.
        count: How often the resample has each KSI collision.
        members: The group's KSI collisions.
    """
    return float(missed[members].sum() / count[members].sum())


def missed_shares(
    year: Year, masks: Sequence[Mask], settings: suite.Settings, *, budget: float
) -> list[Interval]:
    """Each group's share of KSI collisions missed, with its bootstrap interval.

    Args:
        year: The whole year, with its cut-off at ``budget``.
        masks: Each group's collisions, KSI or not.
        settings: The protocol's settings.
        budget: The primary alert budget.
    """
    ksi = year.y == 1.0
    members = [mask[ksi] for mask in masks]
    score = year.score[ksi]
    once = np.ones(score.size)
    missed = 1.0 - year.alert[ksi]
    draws = np.empty((settings.resamples, len(masks)))
    resamples = resampled_rows(year.y.size, settings.resamples, settings.seed)
    for index, rows in enumerate(resamples):
        count = np.bincount(rows, minlength=year.y.size)[ksi].astype(np.float64)
        cutoff = metrics.budget_cutoff(year.score[rows], budget)
        parts = count * (1.0 - metrics.alert_weights(score, cutoff))
        draws[index] = [missed_share(parts, count, own) for own in members]
    return [
        percentile_interval(missed_share(missed, once, own), draws[:, column], settings.confidence)
        for column, own in enumerate(members)
    ]


def check_recall(found: Interval, published: Mapping[str, Any], budget: float) -> Interval:
    """The year's missed share: 1 minus the published recall at ``budget``, checked.

    Raises:
        StageError: If an end or the estimate is further than ``AGREEMENT`` from the one found.
    """
    recall = published["primary"]["metrics"][f"recall_at_{suite.budget_name(budget)}"]
    expected = Interval(
        estimate=1.0 - recall["estimate"],
        lower=1.0 - recall["upper"],
        upper=1.0 - recall["lower"],
    )
    here, there = (list(asdict(interval).values()) for interval in (found, expected))
    if not np.allclose(here, there, rtol=AGREEMENT, atol=AGREEMENT):
        raise StageError("the year's missed share is not 1 minus the published recall: rerun")
    return expected


def severities(frame: pd.DataFrame, ksi: Mask) -> dict[str, tuple[str, Mask]]:
    """The fatal and the serious collisions: each one's label and rows.

    Raises:
        StageError: If a fatal collision is not a KSI collision.
    """
    fatal = frame[FATAL].to_numpy(dtype=np.bool_)
    if (fatal & ~ksi).any():
        raise StageError("a fatal collision is not a KSI collision: rebuild the feature table")
    return {"fatal": ("Fatal", fatal), "serious": ("Serious", ksi & ~fatal)}


def analyse(
    year: Year,
    frame: pd.DataFrame,
    config: SubgroupConfig,
    settings: suite.Settings,
    *,
    budget: float,
    min_collisions: int,
    min_ksi: int,
) -> tuple[Interval, dict[str, dict[str, Any]]]:
    """The missed share of the year, by severity and in every group large enough.

    Returns:
        The year's own share, then per dimension its label and its groups: each one's label,
        numbers of collisions and KSI collisions, whether it is ``reported`` and, if so, its
        missed share to :data:`SHARE_DECIMALS`.
    """
    ksi = year.y == 1.0
    labels = {name: item.label for name, item in config.dimensions.items()}
    labels[subgroups.ROAD_USERS] = config.road_users.label
    wanted = [
        ("severity", "Severity", key, *found) for key, found in severities(frame, ksi).items()
    ]
    for split in subgroups.splits_of(frame, config):
        wanted += [
            (split.dimension, labels[split.dimension], key, label, split.mask(key))
            for key, label in split.labels.items()
        ]
    dimensions: dict[str, dict[str, Any]] = {}
    entries, masks = [], [np.ones(ksi.size, dtype=np.bool_)]
    for name, title, key, label, mask in wanted:
        collisions, severe = int(mask.sum()), int((mask & ksi).sum())
        entry: dict[str, Any] = {"label": label, "collisions": collisions, "ksi": severe}
        entry["reported"] = collisions >= min_collisions and severe >= min_ksi
        dimensions.setdefault(name, {"label": title, "groups": {}})["groups"][key] = entry
        if entry["reported"]:
            entries.append(entry)
            masks.append(mask)
    whole, *shares = missed_shares(year, masks, settings, budget=budget)
    for entry, share in zip(entries, shares, strict=True):
        entry["missed_share"] = {
            key: round(value, SHARE_DECIMALS) for key, value in asdict(share).items()
        }
    return whole, dimensions


def compare(
    contributions: pd.DataFrame,
    base: float,
    missed: Array,
    allowlist: Allowlist,
    config: ExplanationConfig,
) -> dict[str, Any]:
    """Each feature's mean contribution over the missed and over the caught KSI collisions.

    Args:
        contributions: The contributions of KSI collisions only, one row each.
        base: The model's base value.
        missed: Each one's missed part: 1 below the cut-off, 0 above it, a fraction if tied.
        allowlist: The features' groups.
        config: The plain names.

    Returns:
        The two expected numbers of collisions, their mean log-odds, and per group of features and
        per feature the two mean contributions. A group's are the sums of its features'.
    """
    weights = {"missed": missed, "caught": 1.0 - missed}
    names = list(contributions.columns)
    means = {
        kind: pd.Series(np.average(contributions.to_numpy(), axis=0, weights=weight), index=names)
        for kind, weight in weights.items()
    }
    group_of = {feature.name: feature.group for feature in allowlist.features}
    features = {
        name: {
            "label": config.features[name],
            "group": group_of[name],
            **{kind: float(mean[name]) for kind, mean in means.items()},
        }
        for name in names
    }
    groups = {}
    for group, label in config.groups.items():
        own = [name for name in names if group_of[name] == group]
        if own:
            groups[str(group)] = {
                "label": label,
                **{kind: float(mean[own].sum()) for kind, mean in means.items()},
            }
    return {
        "collisions": {kind: float(weight.sum()) for kind, weight in weights.items()},
        "log_odds": {kind: base + float(mean.sum()) for kind, mean in means.items()},
        "groups": groups,
        "features": features,
    }


def explain_sample(
    model: FrozenLightGBM,
    frame: pd.DataFrame,
    year: Year,
    shap: Mapping[str, Any],
    *,
    allowlist: Allowlist,
    config: ExplanationConfig,
    seed: int,
) -> tuple[npt.NDArray[np.int64], gate.Explanation]:
    """``explain_lightgbm``'s sample and its contributions, both checked against its output.

    Args:
        model: The frozen primary model.
        frame: The year's collisions.
        year: Their saved predictions.
        shap: ``lightgbm_shap.json``.
        allowlist: The feature allowlist the gate checks.
        config: The sample's size and the plain names.
        seed: The first seed, which drew the sample.

    Raises:
        StageError: If the model does not give the saved scores, or the sample or its importance is
            not the published one.
    """
    scored = Scored.of(model.primary, frame, allowlist)
    if not np.allclose(scored.risk.values, year.score, rtol=AGREEMENT, atol=AGREEMENT):
        raise StageError("the frozen model does not give the saved scores: rerun")
    if shap["sample"] != {"collisions": config.sample_size, "seed": seed}:
        raise StageError("the published explanations are of another sample: rerun")
    generator = np.random.default_rng(seed)
    sample = np.sort(generator.choice(len(frame), size=config.sample_size, replace=False))
    explained = scored.explain(sample, allowlist)
    own = explanations.importance(explained.contributions, allowlist, config)["features"]
    published = shap[PRIMARY]["importance"]["features"]
    if own.keys() != published.keys() or not np.allclose(
        [item["mean_absolute"] for item in own.values()],
        [published[name]["mean_absolute"] for name in own],
        rtol=AGREEMENT,
        atol=AGREEMENT,
    ):
        raise StageError("the sample's importance is not the published one: rerun")
    return sample, explained


def run(
    features_path: Path = DEFAULT_FEATURES_PATH,
    *,
    params: Params,
    allowlist: Allowlist,
    config: MissedConfig,
    protocol: SubgroupConfig,
    words: ExplanationConfig,
    model_path: Path = PRIMARY_PATH,
    lock_path: Path = explanations.DEFAULT_LOCK_PATH,
    predictions_path: Path = PRIMARY_PREDICTIONS_PATH,
    primary_metrics_path: Path = PRIMARY_METRICS_PATH,
    shap_path: Path = SHAP_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> dict[str, Any]:
    """Analyse the validation year's missed KSI collisions and write ``metrics_path``.

    Only the validation year's rows are read, and any other year stops the stage.

    Args:
        features_path: The feature table.
        params: The pipeline's parameters.
        allowlist: The feature allowlist the gate checks.
        config: The values shown beside the protocol's subgroups.
        protocol: The protocol's subgroups.
        words: The explanations' sample size and plain names.
        model_path: The primary model's frozen file.
        lock_path: The pipeline's ``dvc.lock``, which records that file's MD5.
        predictions_path: The primary model's saved predictions.
        primary_metrics_path: Its published metrics.
        shap_path: Its published explanations.
        metrics_path: Where to write the output.

    Returns:
        The output written to ``metrics_path``.
    """
    if len(params.splits.validation_years) != 1:
        raise ValueError("the stage analyses exactly one validation year")
    (number,) = params.splits.validation_years
    evaluation, seed = params.evaluation, params.seeds[0]
    budget = evaluation.primary_alert_budget
    settings = suite.Settings.from_params(params)
    frame = read_years(features_path, [number])
    year = subgroups.read_primary(predictions_path, frame, params)
    published = json.loads(primary_metrics_path.read_text(encoding="utf-8"))
    subgroups.check_published(published, year, number, params)
    model = frozen_files.load(
        model_path, lock_path=lock_path, stage=PRIMARY_STAGE, kind=FrozenLightGBM
    )
    if model.primary.seed != seed:
        raise StageError(f"the primary model must be the first seed's, {seed}")
    shap = json.loads(shap_path.read_text(encoding="utf-8"))
    sample, explained = explain_sample(
        model, frame, year, shap, allowlist=allowlist, config=words, seed=seed
    )
    whole, dimensions = analyse(
        year,
        with_codes(frame, config),
        config.beside(protocol),
        settings,
        budget=budget,
        min_collisions=evaluation.subgroup_min_collisions,
        min_ksi=evaluation.subgroup_min_ksi,
    )
    whole = check_recall(whole, published, budget)
    logger.info("the scores, the recall and the sample are the published ones")
    severe = year.y[sample] == 1.0
    contributions = compare(
        explained.contributions.loc[severe],
        explained.base,
        1.0 - year.alert[sample][severe],
        allowlist,
        words,
    )
    payload = {
        "description": (
            "The KSI collisions that the primary LightGBM (the first seed) misses: those outside "
            "the primary budget's share of the year with the highest uncalibrated score, priority "
            "level P3. A collision tied at the cut-off counts as partly missed. Intervals are "
            "percentile bootstrap intervals over resamples of the whole year. Groups' shares are "
            "rounded, so that the number missed in a group too small to report cannot be worked "
            "out exactly from the others. The contributions "
            "are SHAP values in log-odds, before calibration, averaged over the missed and over "
            "the caught KSI collisions of explain_lightgbm's sample. They explain the model, not "
            "what causes a severe collision (ADR-0024)."
        ),
        "year": number,
        "collisions": int(year.y.size),
        "ksi": int(year.y.sum()),
        "seed": seed,
        "bootstrap": subgroups.bootstrap_settings(settings),
        "primary_alert_budget": budget,
        "minimum": {
            "collisions": evaluation.subgroup_min_collisions,
            "ksi": evaluation.subgroup_min_ksi,
        },
        "missed": whole.estimate * float(year.y.sum()),
        "missed_share": asdict(whole),
        "dimensions": dimensions,
        "contributions": {
            "sample": shap["sample"],
            "base": explained.base,
            **contributions,
        },
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    # A NaN would be written as invalid JSON; refuse it instead.
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    metrics_path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Wrote %s", metrics_path)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``missed_ksi_lightgbm`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        params=load_params(),
        allowlist=load_allowlist(),
        config=load_config(),
        protocol=subgroups.load_config(),
        words=explanations.load_config(),
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
