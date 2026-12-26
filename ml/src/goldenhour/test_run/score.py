"""Step 3 of the run: score the test year and the drift year, without their outcomes (protocol §10).

Every model, calibrator and threshold is frozen from the validation year. What can be checked
without asking a model is checked first: the models are loaded, every file is compared with its
hash, each model's columns are selected, and the disk is tried. Only then is the start of scoring
recorded, which uses the run up. The predictions are saved year by year, the test year first, and
only their hashes are published. From the start of scoring on, a write that fails is tried again
until it succeeds, because nothing may be scored a second time.

* :func:`load_models` loads the five frozen files, each only if ``dvc.lock`` records its bytes.
* :func:`score_year` scores the validation year again, for the rehearsal.
* :func:`score` scores the test year and the drift year, once. No other function scores them. It
  also scores the test year again with each of S4b's shifted dates (:mod:`.shifts`).

The thresholds are saved as well, because the metrics are computed without opening a model.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from goldenhour.data import reporting_systems
from goldenhour.data.codebook import read_codebook
from goldenhour.evaluation import baseline_thresholds
from goldenhour.evaluation.ablation import S3_GROUP
from goldenhour.evaluation.variants import variant_risk
from goldenhour.features.allowlist import Allowlist, Group, LeakageError, load_allowlist
from goldenhour.features.borderline import with_borderline
from goldenhour.features.table import KEYS, LABELS, load_forces, select
from goldenhour.models import frozen_files
from goldenhour.models.baselines import FrozenBaselines
from goldenhour.models.frozen import FrozenLightGBM, FrozenSeed
from goldenhour.models.frozen_variant import FrozenVariant
from goldenhour.models.gate import calibrate
from goldenhour.params import Params, Splits, load_params
from goldenhour.test_run import shifts
from goldenhour.test_run.approval import MODEL_STAGES, STORE, NotApprovedError
from goldenhour.test_run.fetch import stored_rows
from goldenhour.test_run.prepare import FEATURES, GUIDE, OUTCOMES, SYSTEMS, Prepared
from goldenhour.test_run.run_log import Event
from goldenhour.test_run.seal import Pass, require_pass
from goldenhour.test_run.store import read, read_table, save, table_bytes, until_written

LOGGER = logging.getLogger(__name__)

PREDICTIONS = f"{STORE}/predictions"
"""One Parquet file per year, and one for S4b."""
SHIFTED = "shifted_dates"
"""S4b's file."""
SWITCHER = "switcher"
"""S4b's column that marks the collisions of the forces whose dates are shifted."""
THRESHOLDS = f"{STORE}/thresholds.json"
"""Every scored model's frozen cut-offs, by the name of its predictions."""
BASELINE_THRESHOLDS = "reports/metrics/baselines_thresholds.json"
DRIFT_FEATURES = "data/features/collisions.parquet"
DRIFT_BORDERLINE = "data/features/borderline.parquet"
BASELINES_STAGE = baseline_thresholds.STAGE
LIGHTGBM_STAGE = "validate_lightgbm"
BORDERLINE = "borderline"
WITHOUT_REGIME = "without_regime"
"""S3."""
FLAG_MONTHS = "flag_switch_months"
"""S4a."""
VARIANT_SETTINGS: Mapping[str, tuple[bool, tuple[Group, ...]]] = {
    BORDERLINE: (True, ()),
    WITHOUT_REGIME: (False, (S3_GROUP,)),
    FLAG_MONTHS: (False, ()),
}
"""Each variant the run scores, by the name in its frozen file: if it uses the borderline tier, and
the groups it leaves out. No module but their own table may import S3's and S4a's stage (ADR-0025),
so the names are written here, and a test compares them with the committed results."""
BYTES_PER_COLLISION = 512
"""More than a collision's predictions take: its keys, and two numbers for each model and each of
S4b's offsets."""

Array = npt.NDArray[np.float64]


class ScoringError(RuntimeError):
    """The models or their inputs are not the ones the protocol names."""


@dataclass(frozen=True)
class Models:
    """Every frozen model that the run may score."""

    baselines: FrozenBaselines
    lightgbm: FrozenLightGBM
    variants: Mapping[str, FrozenVariant]


def load_models(repo: Path, seeds: Collection[int]) -> Models:
    """Load the five frozen files.

    Args:
        repo: The repository.
        seeds: The seeds of ``params.yaml``, in order.

    Returns:
        The models, with their calibrators.

    Raises:
        StageError: If the baselines' file is not the pipeline's, or of another version.
        FrozenFileError: The same for a LightGBM file.
        ScoringError: If the files hold other models than the protocol names.
    """
    lock = repo / "dvc.lock"
    frozen: list[FrozenLightGBM] = []
    baselines: list[FrozenBaselines] = []
    variants: dict[str, FrozenVariant] = {}
    for name, stage in MODEL_STAGES.items():
        if stage == BASELINES_STAGE:
            baselines.append(baseline_thresholds.load_frozen(repo / name, lock))
        elif stage == LIGHTGBM_STAGE:
            frozen.append(
                frozen_files.load(repo / name, lock_path=lock, stage=stage, kind=FrozenLightGBM)
            )
        else:
            variant = frozen_files.load(
                repo / name, lock_path=lock, stage=stage, kind=FrozenVariant
            )
            variants[variant.name] = variant
    settings = {name: (v.include_borderline, tuple(v.drop_groups)) for name, v in variants.items()}
    if settings != VARIANT_SETTINGS:
        raise ScoringError(f"the variants are {settings}, not {dict(VARIANT_SETTINGS)}")
    (lightgbm,), (own,) = frozen, baselines
    found = [item.seed for item in lightgbm.seeds]
    if found != list(seeds) or {v.frozen.seed for v in variants.values()} != {found[0]}:
        raise ScoringError(f"the models' seeds are not {list(seeds)}, with the first for variants")
    return Models(baselines=own, lightgbm=lightgbm, variants=variants)


def scored_variants(models: Models, year: int, splits: Splits) -> list[FrozenVariant]:
    """The variants that the protocol has scored on ``year``: S4a on the test year only (§3, §10).

    On the test year, S4a's switch months give the same regime as DfT's dates, so its inputs are
    the ones built here. On the validation year they are not, and this frame would give it a score
    that nothing published.
    """
    return [
        variant
        for name, variant in models.variants.items()
        if name != FLAG_MONTHS or year in splits.test_years
    ]


def score_year(
    frame: pd.DataFrame,
    models: Models,
    allowlist: Allowlist,
    *,
    year: int,
) -> pd.DataFrame:
    """Every frozen model's predictions for the validation year, by the run's own code.

    No pass opens another year here: a run whose scoring was cut short could score it again.

    Args:
        frame: The year's features, both tables', without any outcome.
        models: The frozen models.
        allowlist: The feature allowlist, which the gate checks at every call.
        year: The validation year.

    Returns:
        The collisions' keys; each model's ``_score``, uncalibrated, which ranks the validation
        year; and its ``_calibrated`` risk, which its frozen thresholds are on and which ranks the
        later years (ADR-0014). The heuristic has only its score.

    Raises:
        NotApprovedError: If it is asked for any other year.
        LeakageError: If the frame holds an outcome, or a column a model may not see.
        ScoringError: If it holds another year.
    """
    splits = load_params().splits
    if year not in splits.validation_years:
        raise NotApprovedError(f"this function scores the validation year only, not {year}")
    _check_frame(frame, year)
    return _predict(frame, models, allowlist, year, splits)


def _predict(
    frame: pd.DataFrame, models: Models, allowlist: Allowlist, year: int, splits: Splits
) -> pd.DataFrame:
    """One year's predictions, once the caller has checked that it may be scored, and the frame."""
    columns: dict[str, Array] = {}
    scored = baseline_thresholds.score(models.baselines, select(frame, allowlist), allowlist)
    for name, item in scored.items():
        columns[f"{name}_score"] = item.raw
        if name != "heuristic":
            columns[f"{name}_calibrated"] = item.thresholded
    for seed in models.lightgbm.seeds:
        columns |= _applied(f"seed_{seed.seed}", seed, frame, allowlist)
    for variant in scored_variants(models, year, splits):
        columns |= _applied(
            variant.name,
            variant.frozen,
            frame,
            allowlist,
            include_borderline=variant.include_borderline,
            drop_groups=variant.drop_groups,
        )
    return frame.loc[:, list(KEYS)].assign(**columns)


def _applied(
    name: str,
    frozen: FrozenSeed,
    frame: pd.DataFrame,
    allowlist: Allowlist,
    *,
    include_borderline: bool = False,
    drop_groups: Collection[Group] = (),
) -> dict[str, Array]:
    """One LightGBM model's two columns, through the gate."""
    risk = variant_risk(
        frozen.model,
        frame,
        allowlist,
        include_borderline=include_borderline,
        drop_groups=drop_groups,
    )
    return {
        f"{name}_score": risk.values,
        f"{name}_calibrated": calibrate(frozen.calibrator, risk).values,
    }


def _predict_shifted(
    frame: pd.DataFrame, models: Models, allowlist: Allowlist, changed: shifts.Shifts
) -> pd.DataFrame:
    """S4b: the primary model's predictions with each offset's regimes, and nothing else changed."""
    columns: dict[str, npt.NDArray[np.float64] | npt.NDArray[np.bool_]] = {
        SWITCHER: changed.switchers
    }
    for offset, regime in changed.regimes.items():
        name = shifts.column(offset)
        columns[f"{name}_regime"] = regime
        columns |= _applied(
            name,
            models.lightgbm.primary,
            frame.assign(**{shifts.REGIME: regime}),
            allowlist,
        )
    return frame.loc[:, list(KEYS)].assign(**columns)


def frozen_cutoffs(baselines: Mapping[str, Any], models: Models) -> dict[str, dict[str, Any]]:
    """Every model's frozen cut-offs, by the name of its predictions and by alert budget.

    Args:
        baselines: The content of the baselines' thresholds file.
        models: The frozen models, which hold LightGBM's cut-offs.

    Returns:
        Each cut-off's score, and the share of the collisions tied at it that are flagged.
    """
    found = {
        name: {
            budget: {"score": cut["score"], "tied_fraction": cut["tied_fraction"]}
            for budget, cut in entry["thresholds"].items()
        }
        for name, entry in baselines["models"].items()
    }
    frozen = {f"seed_{seed.seed}": seed for seed in models.lightgbm.seeds}
    frozen |= {name: variant.frozen for name, variant in models.variants.items()}
    for name, model in frozen.items():
        found[name] = {budget: asdict(cut) for budget, cut in model.thresholds.items()}
    return found


def _thresholds(passed: Pass, models: Models) -> bytes:
    """The frozen cut-offs as they are saved, so that the metrics need no model.

    The baselines' come from the file the owner approved, LightGBM's from the models themselves.
    """
    approved = passed.approval.files[BASELINE_THRESHOLDS]
    baselines = json.loads(read(passed.repo / BASELINE_THRESHOLDS, approved))
    return json.dumps(frozen_cutoffs(baselines, models), indent=2, allow_nan=False).encode()


def _check_frame(frame: pd.DataFrame, year: int) -> None:
    outcomes = sorted(set(LABELS) & set(frame.columns))
    if outcomes:
        raise LeakageError(f"the scoring may not see the outcomes: {outcomes}")
    if set(frame["collision_year"]) != {year}:
        raise ScoringError(f"the frame does not hold the collisions of {year} alone")


def score(
    given: object, prepared: Prepared, *, sleep: Callable[[float], None] = time.sleep
) -> dict[str, str]:
    """Score both years once, save the predictions and record their hashes.

    Args:
        given: The pass.
        prepared: What :func:`goldenhour.test_run.prepare.prepare` wrote.
        sleep: Waits before a write is tried again.

    Returns:
        The SHA-256 of each file of predictions, by its name: the two years, then
        :data:`SHIFTED`.

    Raises:
        NotApprovedError: If ``given`` is not a pass for this step, or anything changed since the
            run started.
        ScoringError: If the models or their inputs are not as the protocol says.
        ShiftError: If S4b would change anything but the switchers' dates.
        StoreError: If a file is not the one the run wrote or the owner approved.
        OSError: If the disk has no room for the predictions. All of these come before any model
            sees the test year.
    """
    passed = require_pass(given, at={Event.FETCHED})
    params, allowlist = load_params(), load_allowlist()
    (test,), (drift,) = params.splits.test_years, params.splits.drift_years
    models = load_models(passed.repo, params.seeds)
    frames = {
        test: read_table(passed.repo / FEATURES, prepared.features),
        drift: _drift_features(passed, drift, allowlist),
    }
    _check_inputs(frames, models, allowlist, params)
    codebook = read_codebook(passed.repo / GUIDE)
    adoption = load_forces(
        codebook, reporting_systems.DEFAULT_CONFIG_PATH, passed.repo / SYSTEMS
    ).adoption
    changed = shifts.shifted(frames[test], adoption, year=test, by=shifts.offsets(params))
    if (passed.repo / PREDICTIONS).exists():
        raise ScoringError(f"{PREDICTIONS} exists already: the owner decides")
    stored_rows(passed)  # The rows are still the ones fetched.
    # The outcomes are needed once the models have scored. Their bytes are hashed, and not parsed.
    read(passed.repo / OUTCOMES, prepared.outcomes)
    thresholds = save(passed.repo / THRESHOLDS, _thresholds(passed, models))
    _check_room(passed.repo / STORE, sum(len(frame) for frame in frames.values()))
    # From here on the run is used up, whatever happens.
    passed.record(
        Event.SCORING,
        features=prepared.features,
        outcomes=prepared.outcomes,
        thresholds=thresholds,
        test_collisions=len(frames[test]),
        drift_collisions=len(frames[drift]),
    )
    hashes: dict[str, str] = {}

    def keep(name: str, table: pd.DataFrame) -> None:
        path = passed.repo / PREDICTIONS / f"{name}.parquet"
        write = functools.partial(save, path, table_bytes(table))
        hashes[name] = until_written(write, path.name, sleep)
        LOGGER.info("The predictions of %s are saved, with SHA-256 %s", name, hashes[name])

    def recorded(event: Event, **names: str) -> None:
        details = {detail: hashes[name] for detail, name in names.items()}
        until_written(functools.partial(passed.record, event, **details), "the log", sleep)

    # The test year first.
    for year, frame in frames.items():
        keep(str(year), _predict(frame, models, allowlist, year, params.splits))
    # S4b is the least of the results. The log vouches for the others before it starts.
    recorded(Event.PREDICTED, test_predictions=str(test), drift_predictions=str(drift))
    keep(SHIFTED, _predict_shifted(frames[test], models, allowlist, changed))
    recorded(Event.SCORED, shifted_predictions=SHIFTED)
    return hashes


def _drift_features(passed: Pass, year: int, allowlist: Allowlist) -> pd.DataFrame:
    """The drift year's features from the approved tables. Its outcomes are never read."""
    approved = passed.approval.files
    columns = [*KEYS, *allowlist.permitted()]
    table = read_table(
        passed.repo / DRIFT_FEATURES, approved[DRIFT_FEATURES], columns=columns, years=[year]
    )
    extra = read_table(passed.repo / DRIFT_BORDERLINE, approved[DRIFT_BORDERLINE], years=[year])
    return with_borderline(table, extra)


def _check_inputs(
    frames: Mapping[int, pd.DataFrame], models: Models, allowlist: Allowlist, params: Params
) -> None:
    """Find, before the run is used up, whatever would stop a model from being asked.

    The drift year's table is the pipeline's own, so the test year's must have the same columns and
    types. No model is asked for anything here.
    """
    kinds = []
    for year, frame in frames.items():
        _check_frame(frame, year)
        if frame["collision_index"].duplicated().any():
            raise ScoringError(f"a collision of {year} is listed twice")
        inputs = [select(frame, allowlist)]
        inputs += [
            select(
                frame,
                allowlist,
                include_borderline=variant.include_borderline,
                drop_groups=variant.drop_groups,
            )
            for variant in scored_variants(models, year, params.splits)
        ]
        kinds.append({name: str(t) for part in inputs for name, t in part.dtypes.items()})
    if kinds[0] != kinds[1]:
        raise ScoringError("the two years' features differ in name or type")


def _check_room(folder: Path, collisions: int) -> None:
    """Write as many bytes as the predictions can take, and delete them."""
    try:
        save(folder / "room", os.urandom(collisions * BYTES_PER_COLLISION))
    finally:
        for left in folder.glob("room*"):
            left.unlink()
