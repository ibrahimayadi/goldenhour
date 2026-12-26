"""The test run's third step: every frozen model scores once, without the outcomes (issue #21).

The models were made by the pipeline's own stages from an invented release (``run_world``), and no
test uses the network.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from goldenhour.evaluation import baseline_thresholds
from goldenhour.evaluation.variants import variant_risk
from goldenhour.features.allowlist import LeakageError
from goldenhour.features.table import KEYS, LABELS, select
from goldenhour.models import frozen_files
from goldenhour.models.gate import calibrate
from goldenhour.params import load_params
from goldenhour.test_run import fetch, prepare, score, seal, shifts, store
from goldenhour.test_run.approval import MODEL_STAGES, PUBLIC_LOG, STORE, NotApprovedError
from goldenhour.test_run.run_log import Event
from goldenhour.test_run.score import FLAG_MONTHS, WITHOUT_REGIME
from goldenhour.test_run.store import StoreError, read_table, table_bytes
from run_repo import refuse_network
from run_world import (
    DRIFT_YEAR,
    IDENTIFIER,
    SWITCHERS,
    TEST_YEAR,
    VALIDATION_YEAR,
    Rows,
    World,
    population,
    write_lock,
)
from variant_fixtures import ALLOWLIST, SPLITS

ROOT = Path(__file__).resolve().parents[2]
SEEDS = load_params().seeds
OFFSETS = shifts.offsets(load_params())
BASELINES = ["prior_rate_score", "prior_rate_calibrated", "heuristic_score"]
BASELINES += ["logistic_regression_score", "logistic_regression_calibrated"]


def both(*names: str) -> list[str]:
    return [f"{name}_{kind}" for name in names for kind in ("score", "calibrated")]


ON_BOTH_YEARS = [*BASELINES, *both(*(f"seed_{s}" for s in SEEDS), "borderline", WITHOUT_REGIME)]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    refuse_network(monkeypatch)


@pytest.fixture
def here(world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return world.own(tmp_path, monkeypatch)


@pytest.fixture(scope="session")
def models(world: World) -> score.Models:
    return score.load_models(world.path, SEEDS)


def ready(world: World) -> tuple[seal.Pass, prepare.Prepared]:
    """A run whose models' inputs are written."""
    given = world.start()
    release = world.release
    fetch.fetch(given, sources=release.sources, published=release.published, opener=release.open)
    return given, prepare.prepare(given)


def last(given: seal.Pass) -> Event:
    return given.log.entries()[-1].event


def predictions(world: World, name: int | str) -> pd.DataFrame:
    return pd.read_parquet(world.path / score.PREDICTIONS / f"{name}.parquet")


def pipeline_table(world: World, year: int) -> pd.DataFrame:
    """The year's rows of the pipeline's two feature tables, without the outcomes."""
    folder = world.path / "data" / "features"
    table = pd.read_parquet(folder / "collisions.parquet").drop(columns=list(LABELS))
    joined = table.merge(
        pd.read_parquet(folder / "borderline.parquet"), on=list(KEYS), validate="one_to_one"
    )
    rows = joined.loc[joined["collision_year"] == year]
    return rows.sort_values("collision_index").reset_index(drop=True)


# --- one year ----------------------------------------------------------------------------------


def test_the_validation_year_s_saved_scores_come_out_again(
    world: World, models: score.Models
) -> None:
    """The comparison that the rehearsal will make on the real validation year."""
    frame = pipeline_table(world, VALIDATION_YEAR)
    scored = score.score_year(frame, models, ALLOWLIST, year=VALIDATION_YEAR)
    for kind, count in (("baselines", 3), ("lightgbm", len(SEEDS))):
        saved = pd.read_parquet(world.predictions[kind])
        names = [name for name in saved.columns if name.endswith("_score")]
        assert len(names) == count
        pd.testing.assert_frame_equal(
            scored[["collision_index", *names]], saved[["collision_index", *names]]
        )
    # S4a was fitted on other regimes for this year, so these inputs are not its own.
    assert list(scored.columns) == [*KEYS, *ON_BOTH_YEARS]


def test_the_baselines_calibrated_risks_are_what_their_thresholds_are_on(
    world: World, models: score.Models
) -> None:
    frame = pipeline_table(world, VALIDATION_YEAR)
    scored = score.score_year(frame, models, ALLOWLIST, year=VALIDATION_YEAR)
    expected = baseline_thresholds.score(models.baselines, select(frame, ALLOWLIST), ALLOWLIST)
    for name in ("prior_rate", "logistic_regression"):
        risks = expected[name]
        np.testing.assert_array_equal(scored[f"{name}_calibrated"], risks.thresholded)
        assert not np.array_equal(risks.raw, risks.thresholded)


def test_each_frozen_threshold_flags_its_budget_of_the_validation_year(
    world: World, models: score.Models
) -> None:
    """The thresholds were frozen on these risks, so another calibrator or seed would not fit."""
    frame = pipeline_table(world, VALIDATION_YEAR)
    scored = score.score_year(frame, models, ALLOWLIST, year=VALIDATION_YEAR)
    frozen = {f"seed_{seed.seed}": seed for seed in models.lightgbm.seeds}
    for variant in score.scored_variants(models, VALIDATION_YEAR, SPLITS):
        frozen[variant.name] = variant.frozen
    assert list(frozen) == [*(f"seed_{seed}" for seed in SEEDS), "borderline", WITHOUT_REGIME]
    for name, model in frozen.items():
        risks = scored[f"{name}_calibrated"].to_numpy()
        assert list(model.thresholds) == ["10", "20", "30"]
        for budget, cut in model.thresholds.items():
            tied = np.count_nonzero(risks == cut.score)
            assert tied, f"no collision is at {name}'s cut-off for {budget}%"
            flagged = np.count_nonzero(risks > cut.score) + cut.tied_fraction * tied
            assert flagged == pytest.approx(len(risks) * int(budget) / 100)


def test_each_variant_is_scored_as_it_was_fitted(world: World, models: score.Models) -> None:
    frame = pipeline_table(world, VALIDATION_YEAR)
    scored = score.score_year(frame, models, ALLOWLIST, year=VALIDATION_YEAR)
    check_variants(scored, frame, models, ["borderline", WITHOUT_REGIME])


def check_variants(
    scored: pd.DataFrame, frame: pd.DataFrame, models: score.Models, names: list[str]
) -> None:
    """Each variant's two columns are its own model's and calibrator's, on its own features."""
    settings: dict[str, dict[str, Any]] = {
        "borderline": {"include_borderline": True},
        WITHOUT_REGIME: {"drop_groups": ("reporting",)},
        FLAG_MONTHS: {},
    }
    assert set(models.variants) == set(settings)
    for name in names:
        frozen = models.variants[name].frozen
        risk = variant_risk(frozen.model, frame, ALLOWLIST, **settings[name])
        np.testing.assert_array_equal(scored[f"{name}_score"], risk.values)
        calibrated = calibrate(frozen.calibrator, risk).values
        np.testing.assert_array_equal(scored[f"{name}_calibrated"], calibrated)
    # These are LightGBM models with one seed: no two may give the same scores.
    columns = [scored[f"{name}_score"].to_numpy() for name in [*names, f"seed_{SEEDS[0]}"]]
    assert len({column.tobytes() for column in columns}) == len(columns)


@pytest.mark.parametrize("year", [*SPLITS.train_years, TEST_YEAR, DRIFT_YEAR])
def test_only_the_run_itself_scores_another_year(models: score.Models, year: int) -> None:
    with pytest.raises(NotApprovedError, match=f"the validation year only, not {year}"):
        score.score_year(pd.DataFrame(), models, ALLOWLIST, year=year)


@pytest.mark.parametrize("label", LABELS)
def test_a_frame_that_holds_an_outcome_is_refused(
    world: World, models: score.Models, label: str
) -> None:
    frame = pipeline_table(world, VALIDATION_YEAR).assign(**{label: True})
    with pytest.raises(LeakageError, match=label):
        score.score_year(frame, models, ALLOWLIST, year=VALIDATION_YEAR)


def test_a_frame_that_holds_another_year_is_refused(world: World, models: score.Models) -> None:
    frame = pd.concat([pipeline_table(world, year) for year in (VALIDATION_YEAR, TEST_YEAR - 2)])
    with pytest.raises(score.ScoringError, match="alone"):
        score.score_year(frame, models, ALLOWLIST, year=VALIDATION_YEAR)


# --- the whole step ----------------------------------------------------------------------------


def test_both_years_are_scored_once_and_recorded(
    here: World, models: score.Models, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("DEBUG"):
        given, prepared = ready(here)
        hashes = score.score(given, prepared)
    # In the order in which they were scored.
    assert list(hashes) == [str(TEST_YEAR), str(DRIFT_YEAR), score.SHIFTED]
    size = 0
    for name, digest in hashes.items():
        content = (here.path / score.PREDICTIONS / f"{name}.parquet").read_bytes()
        assert hashlib.sha256(content).hexdigest() == digest
        assert f"The predictions of {name} are saved, with SHA-256 {digest}" in caplog.text
        size += len(content)
    collisions = sum(len(population(here.rows, year)) for year in (TEST_YEAR, DRIFT_YEAR))
    assert size < score.BYTES_PER_COLLISION * collisions
    assert not (here.path / STORE / "room").exists()

    test, drift = predictions(here, TEST_YEAR), predictions(here, DRIFT_YEAR)
    assert list(test.columns) == [*KEYS, *ON_BOTH_YEARS, *both(FLAG_MONTHS)]
    assert list(drift.columns) == [*KEYS, *ON_BOTH_YEARS]
    for table, year in ((test, TEST_YEAR), (drift, DRIFT_YEAR)):
        assert table["collision_index"].tolist() == list(population(here.rows, year))
        assert np.isfinite(table.drop(columns="collision_index").to_numpy()).all()
    frame = read_table(here.path / prepare.FEATURES, prepared.features)
    check_variants(test, frame, models, ["borderline", WITHOUT_REGIME, FLAG_MONTHS])
    # The drift year's scores are the frozen models' on the pipeline's own table.
    frame = pipeline_table(here, DRIFT_YEAR)
    primary = variant_risk(models.lightgbm.primary.model, frame, ALLOWLIST)
    np.testing.assert_array_equal(drift[f"seed_{SEEDS[0]}_score"], primary.values)

    *_, scoring, predicted, scored = given.log.entries()
    assert (scoring.event, scoring.details) == (
        Event.SCORING,
        {
            "features": prepared.features,
            "outcomes": prepared.outcomes,
            "thresholds": hashlib.sha256((here.path / score.THRESHOLDS).read_bytes()).hexdigest(),
            "test_collisions": len(test),
            "drift_collisions": len(drift),
        },
    )
    assert (predicted.event, predicted.details) == (
        Event.PREDICTED,
        {
            "test_predictions": hashes[str(TEST_YEAR)],
            "drift_predictions": hashes[str(DRIFT_YEAR)],
        },
    )
    assert (scored.event, scored.details) == (
        Event.SCORED,
        {"shifted_predictions": hashes[score.SHIFTED]},
    )
    public = caplog.text + (here.path / PUBLIC_LOG).read_text(encoding="utf-8")
    assert not re.search(IDENTIFIER, public)
    assert here.repo.git("status", "--porcelain", "-uall").split() == ["??", PUBLIC_LOG]


def test_s4b_changes_the_switchers_regime_and_nothing_else(
    here: World, models: score.Models
) -> None:
    """Protocol §3: the frozen primary model, asked again with each offset's regimes."""
    given, prepared = ready(here)
    score.score(given, prepared)
    test, shifted = predictions(here, TEST_YEAR), predictions(here, score.SHIFTED)
    names = [shifts.column(offset) for offset in OFFSETS]
    kinds = ("regime", "score", "calibrated")
    assert list(shifted.columns) == [
        *KEYS,
        score.SWITCHER,
        *(f"{name}_{kind}" for name in names for kind in kinds),
    ]
    pd.testing.assert_frame_equal(shifted[list(KEYS)], test[list(KEYS)])
    frame = read_table(here.path / prepare.FEATURES, prepared.features)
    rows = population(here.rows, TEST_YEAR).values()
    switchers = np.array([int(row["police_force"]) in SWITCHERS for row in rows])
    np.testing.assert_array_equal(shifted[score.SWITCHER], switchers)
    regime = frame["reporting_regime"].to_numpy(dtype=bool)
    primary = models.lightgbm.primary
    for name in names:
        changed = shifted[f"{name}_regime"].to_numpy()
        differs = changed != regime
        assert differs.any()
        assert not (differs & ~switchers).any()
        risk = variant_risk(primary.model, frame.assign(reporting_regime=changed), ALLOWLIST)
        np.testing.assert_array_equal(shifted[f"{name}_score"], risk.values)
        np.testing.assert_array_equal(
            shifted[f"{name}_calibrated"], calibrate(primary.calibrator, risk).values
        )
        # Where the regime stays, so does the primary model's prediction.
        same = shifted.loc[~differs, f"{name}_calibrated"]
        assert same.equals(test.loc[~differs, f"seed_{SEEDS[0]}_calibrated"])


def test_the_thresholds_are_the_frozen_ones(here: World, models: score.Models) -> None:
    """The metrics read them here, so that no model is opened after the scoring."""
    given, prepared = ready(here)
    score.score(given, prepared)
    found = json.loads((here.path / score.THRESHOLDS).read_bytes())
    committed = json.loads((here.path / score.BASELINE_THRESHOLDS).read_bytes())["models"]
    baselines = ["prior_rate", "heuristic", "logistic_regression"]
    assert list(found) == [*baselines, *(f"seed_{s}" for s in SEEDS), *models.variants]
    for name in baselines:
        for budget in ("10", "20", "30"):
            cut = committed[name]["thresholds"][budget]
            assert found[name][budget] == {key: cut[key] for key in ("score", "tied_fraction")}
    frozen = {f"seed_{seed.seed}": seed for seed in models.lightgbm.seeds}
    frozen |= {name: variant.frozen for name, variant in models.variants.items()}
    for name, model in frozen.items():
        assert found[name] == {budget: asdict(cut) for budget, cut in model.thresholds.items()}


def turned_round(rows: Rows) -> None:
    """Every collision that was slight becomes serious, and the others slight."""
    other = {"1": "3", "2": "3", "3": "2"}
    for row in rows["collision"]:
        severity = other[row["collision_severity"]]
        row["collision_severity"] = severity
        row["collision_adjusted_severity_serious"] = str(int(severity == "2"))
        row["collision_adjusted_severity_slight"] = str(int(severity == "3"))
    for row in rows["casualty"]:
        row["casualty_severity"] = other[row["casualty_severity"]]


def test_the_outcomes_change_no_prediction(world: World, tmp_path: Path, monkeypatch: Any) -> None:
    """Every outcome of both years is turned round in the second of two runs."""
    outcomes, scores = [], []
    for name in ("first", "second"):
        with monkeypatch.context() as patch:
            here = world.own(tmp_path / name, patch)
            path = here.path / score.DRIFT_FEATURES
            if name == "second":
                here = here.changed(turned_round)
                table = pd.read_parquet(path)
                other = {"ksi": ~table["ksi"], "fatal": ~table["fatal"]}
                other["ksi_adjusted"] = 1.0 - table["ksi_adjusted"]
                assert set(other) == set(LABELS)
                table.assign(**other).to_parquet(path, index=False)
            given, prepared = ready(here)
            score.score(given, prepared)
            test = read_table(here.path / prepare.OUTCOMES, prepared.outcomes)["ksi"]
            drift = pd.read_parquet(path).query("collision_year == @DRIFT_YEAR")["ksi"]
            outcomes.append([test, drift])
            names = (TEST_YEAR, DRIFT_YEAR, score.SHIFTED)
            scores.append([predictions(here, name) for name in names])
    for before, after in zip(*outcomes, strict=True):
        assert (before != after).all()
    for before, after in zip(*scores, strict=True):
        pd.testing.assert_frame_equal(before, after, check_exact=True)


def test_no_model_is_asked_before_the_run_is_used_up(
    here: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    given, prepared = ready(here)
    seen: list[Event] = []

    def watch(module: object, name: str) -> None:
        real = getattr(module, name)

        def asked(*args: object, **kwargs: object) -> object:
            seen.append(last(given))
            return real(*args, **kwargs)

        monkeypatch.setattr(module, name, asked)

    watch(score, "variant_risk")
    watch(score, "calibrate")
    watch(baseline_thresholds, "score")
    score.score(given, prepared)
    # On both years the baselines together, each seed and two variants, with their calibrators; on
    # the test year S4a too.
    both_years = 2 * (1 + 2 * (len(SEEDS) + 2)) + 2
    # The primary model once for each of S4b's offsets, when the years' predictions are recorded.
    assert seen == [Event.SCORING] * both_years + [Event.PREDICTED] * 2 * len(OFFSETS)


def test_a_crash_while_scoring_ends_the_run(here: World, monkeypatch: pytest.MonkeyPatch) -> None:
    given, prepared = ready(here)

    def crash(*args: object, **kwargs: object) -> None:
        raise RuntimeError("invented crash")

    with monkeypatch.context() as patch:
        patch.setattr(score, "variant_risk", crash)
        with pytest.raises(RuntimeError, match="invented crash"):
            score.score(given, prepared)
    assert last(given) is Event.SCORING
    with pytest.raises(NotApprovedError, match="not at this step"):
        score.score(given, prepared)
    for continuing in (True, False):
        with pytest.raises(NotApprovedError):
            here.repo.open(continuing=continuing)


def test_s4b_cannot_cost_the_years_results(here: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """The run is used up, but the log vouches for what the primary comparison needs."""
    given, prepared = ready(here)

    def crash(*args: object, **kwargs: object) -> None:
        raise RuntimeError("invented crash")

    monkeypatch.setattr(score, "_predict_shifted", crash)
    with pytest.raises(RuntimeError, match="invented crash"):
        score.score(given, prepared)
    entry = given.log.entries()[-1]
    assert entry.event is Event.PREDICTED
    for name, year in (("test_predictions", TEST_YEAR), ("drift_predictions", DRIFT_YEAR)):
        path = here.path / score.PREDICTIONS / f"{year}.parquet"
        assert read_table(path, str(entry.details[name]))["seed_0_calibrated"].notna().all()
    with pytest.raises(NotApprovedError, match="not at this step"):
        score.score(given, prepared)
    with pytest.raises(NotApprovedError):
        here.repo.open(continuing=True)


def test_no_write_that_fails_loses_the_only_scores(
    here: World, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Each prediction file and the log's last steps are held twice by another program."""
    given, prepared = ready(here)
    real_save, real_record, real_risk = score.save, seal.Pass.record, score.variant_risk
    files = [f"{name}.parquet" for name in (TEST_YEAR, DRIFT_YEAR, score.SHIFTED)]
    held = [*files, Event.PREDICTED, Event.SCORED] * 2
    waits: list[float] = []
    asked: list[object] = []

    def hold(name: str) -> None:
        if name in held:
            held.remove(name)
            raise PermissionError("held")

    def save(path: Path, content: bytes) -> str:
        hold(path.name)
        return real_save(path, content)

    def record(self: seal.Pass, event: Event, **details: Any) -> None:
        hold(event)
        real_record(self, event, **details)

    def risk(model: object, *args: Any, **kwargs: Any) -> object:
        asked.append(model)
        return real_risk(model, *args, **kwargs)

    monkeypatch.setattr(score, "save", save)
    monkeypatch.setattr(seal.Pass, "record", record)
    monkeypatch.setattr(score, "variant_risk", risk)
    hashes = score.score(given, prepared, sleep=waits.append)
    assert waits == [store.RETRY_SECONDS] * 10
    assert caplog.text.count("Do not close this window") == 10
    # Nothing was scored again.
    assert len(asked) == 2 * (len(SEEDS) + 2) + 1 + len(OFFSETS)
    events = [entry.event for entry in given.log.entries()]
    assert events == [
        Event.STARTED,
        Event.FETCHED,
        Event.SCORING,
        Event.PREDICTED,
        Event.SCORED,
    ]
    for name, digest in hashes.items():
        content = (here.path / score.PREDICTIONS / f"{name}.parquet").read_bytes()
        assert hashlib.sha256(content).hexdigest() == digest


# --- what must stop the step before a model is asked -------------------------------------------


def another_feature_file(world: World) -> None:
    path = world.path / prepare.FEATURES
    path.write_bytes(table_bytes(pd.read_parquet(path).assign(speed_limit=30.0)))


def other_rows(world: World) -> None:
    path = world.path / fetch.RAW / "casualty" / f"{TEST_YEAR}.csv"
    path.write_bytes(path.read_bytes() + b"\n")


def other_outcomes(world: World) -> None:
    (world.path / prepare.OUTCOMES).write_bytes(b"something else")


def no_outcomes(world: World) -> None:
    (world.path / prepare.OUTCOMES).unlink()


def another_model(world: World) -> None:
    path = world.path / "models/lightgbm_no_regime_frozen.pkl"
    path.write_bytes((world.path / "models/lightgbm_flag_months_frozen.pkl").read_bytes())


def another_drift_year(world: World) -> None:
    path = world.path / score.DRIFT_BORDERLINE
    table = pd.read_parquet(path)
    table.assign(number_of_casualties=2.0).to_parquet(path, index=False)


def earlier_predictions(world: World) -> None:
    (world.path / score.PREDICTIONS).mkdir()


def other_thresholds(world: World) -> None:
    path = world.path / score.BASELINE_THRESHOLDS
    path.write_bytes(path.read_bytes().replace(b"0.", b"1."))


def another_setting(world: World) -> None:
    world.repo.write("params.yaml", "changed\n")


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (another_feature_file, StoreError),
        (other_rows, StoreError),
        (other_outcomes, StoreError),
        (no_outcomes, StoreError),
        (another_model, frozen_files.FrozenFileError),
        (another_drift_year, StoreError),
        (earlier_predictions, score.ScoringError),
        (other_thresholds, StoreError),
        (another_setting, NotApprovedError),
    ],
)
def test_a_change_before_scoring_stops_it_and_does_not_use_the_run_up(
    here: World, change: Callable[[World], None], error: type[Exception]
) -> None:
    given, prepared = ready(here)
    change(here)
    with pytest.raises(error):
        score.score(given, prepared)
    assert last(given) is Event.FETCHED
    assert not list((here.path / score.PREDICTIONS).glob("*.parquet"))


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        (lambda t: t.assign(speed_limit=t["speed_limit"].astype("Int64")), None, "type"),
        (lambda t: t.drop(columns="road_type"), Exception, "road_type"),
        (lambda t: t.assign(ksi=True), LeakageError, "ksi"),
        (lambda t: t.assign(collision_index=t["collision_index"].iloc[0]), None, "twice"),
        (lambda t: t.assign(collision_year=DRIFT_YEAR), None, "alone"),
        # S4b would then change more than the switchers' dates.
        (
            lambda t: t.assign(reporting_regime=~t["reporting_regime"]),
            shifts.ShiftError,
            "do not give the regime",
        ),
    ],
)
def test_inputs_no_model_could_use_are_found_before_scoring(
    here: World,
    change: Callable[[pd.DataFrame], pd.DataFrame],
    error: type[Exception] | None,
    match: str,
) -> None:
    given, prepared = ready(here)
    path = here.path / prepare.FEATURES
    content = table_bytes(change(read_table(path, prepared.features)))
    path.write_bytes(content)
    other = prepare.Prepared(hashlib.sha256(content).hexdigest(), prepared.outcomes)
    with pytest.raises(error or score.ScoringError, match=match):
        score.score(given, other)
    assert last(given) is Event.FETCHED


def test_a_disk_without_room_does_not_use_the_run_up(
    here: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    given, prepared = ready(here)
    tried: list[int] = []

    def full(path: Path, content: bytes) -> str:
        if path.name != "room":
            return store.save(path, content)
        tried.append(len(content))
        path.with_name(f"{path.name}.partial").write_bytes(content[:10])
        raise OSError("no space left")

    with monkeypatch.context() as patch:
        patch.setattr(score, "save", full)
        with pytest.raises(OSError, match="no space left"):
            score.score(given, prepared, sleep=lambda seconds: pytest.fail("it waits"))
    rows = sum(len(population(here.rows, year)) for year in (TEST_YEAR, DRIFT_YEAR))
    assert tried == [rows * score.BYTES_PER_COLLISION]
    assert not list((here.path / STORE).glob("room*"))
    assert last(given) is Event.FETCHED
    score.score(given, prepared)
    assert last(given) is Event.SCORED


def test_no_pass_or_another_step_scores_nothing(here: World) -> None:
    given = here.start()
    for held in (None, given):
        with pytest.raises(NotApprovedError):
            score.score(held, prepare.Prepared("0" * 64, "0" * 64))


# --- the models --------------------------------------------------------------------------------


def test_a_variant_in_another_s_file_is_refused(here: World) -> None:
    """Even if ``dvc.lock`` recorded it: the names inside the files decide."""
    source = here.path / "models/lightgbm_flag_months_frozen.pkl"
    (here.path / "models/lightgbm_no_regime_frozen.pkl").write_bytes(source.read_bytes())
    write_lock(here.path)
    with pytest.raises(score.ScoringError, match="the variants are"):
        score.load_models(here.path, SEEDS)


@pytest.mark.parametrize("seeds", [SEEDS[:-1], SEEDS[::-1], (9, *SEEDS[1:])])
def test_models_of_other_seeds_are_refused(world: World, seeds: tuple[int, ...]) -> None:
    with pytest.raises(score.ScoringError, match="seeds"):
        score.load_models(world.path, seeds)


def test_a_variant_of_another_seed_is_refused(here: World, models: score.Models) -> None:
    variant = models.variants[WITHOUT_REGIME]
    other = replace(variant, frozen=replace(variant.frozen, seed=SEEDS[1]))
    (here.path / "models/lightgbm_no_regime_frozen.pkl").write_bytes(pickle.dumps(other))
    write_lock(here.path)
    with pytest.raises(score.ScoringError, match="seeds"):
        score.load_models(here.path, SEEDS)


def test_no_other_model_is_opened(here: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """The candidates that were not chosen, and the fatal-only model, are never scored (§10)."""
    opened: list[str] = []
    real = Path.read_bytes

    def read(self: Path) -> bytes:
        opened.append(self.name)
        return real(self)

    (here.path / "models" / "lightgbm_fatal_frozen.pkl").write_bytes(b"not chosen")
    monkeypatch.setattr(Path, "read_bytes", read)
    score.load_models(here.path, SEEDS)
    assert sorted(opened) == sorted(Path(name).name for name in MODEL_STAGES)


def test_each_model_is_the_named_stage_s_output() -> None:
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    for path, stage in MODEL_STAGES.items():
        outs = [next(iter(out)) if isinstance(out, dict) else out for out in stages[stage]["outs"]]
        assert path in outs


def test_the_variants_are_the_ones_the_validation_year_compared() -> None:
    folder = ROOT / "reports" / "metrics"
    committed: Mapping[str, Any] = json.loads(
        (folder / "lightgbm_regime_variants.json").read_text(encoding="utf-8")
    )["variants"]
    found = {name: (False, tuple(v["dropped_groups"])) for name, v in committed.items()}
    assert found | {"borderline": (True, ())} == score.VARIANT_SETTINGS
