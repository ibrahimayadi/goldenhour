"""An invented release, and the models the pipeline makes from it, for the test run's steps.

Nothing here is real (ADR-0028). :func:`make_world` writes DfT's three tables with invented
collisions of every year, the test year included, and runs the project's own stages on them: the
download, the build, both feature tables and the frozen models. The stages leave the test year out,
as they do with the real files. So the repository it returns is what the owner would approve.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
import pytest
import yaml

import stats19_fixtures as fx
from goldenhour.data import build, download, reference, reporting_systems
from goldenhour.data.codebook import read_codebook
from goldenhour.evaluation import baseline_thresholds, borderline_lightgbm, regime_variants
from goldenhour.features import borderline, table
from goldenhour.test_run import approval, fetch, prepare, score, seal
from run_repo import RunRepo
from variant_fixtures import ALL_YEARS, ALLOWLIST, CONFIG, PARAMS, SPLITS, freeze

(TEST_YEAR,) = SPLITS.test_years
(DRIFT_YEAR,) = SPLITS.drift_years
(VALIDATION_YEAR,) = SPLITS.validation_years
PER_YEAR = 540
"""Invented collisions a year: enough for every metric of the test year's switchers."""
IDENTIFIER = r"(?<![\w.])20(19|2[0-5])[0-9A-Z]{9}\b"
"""How a collision's identifier looks, in the invented data and in DfT's, and not a decimal."""

FORCES = {
    1: "Metropolitan Police",
    5: "Merseyside",
    7: "Cheshire",
    17: "Cleveland",
    31: "Nottinghamshire",
    47: "Sussex",
    55: "Dorset",
    63: "Dyfed-Powys",
    99: "Police Scotland",
}
"""The four forces whose months S4a corrects, one that switched before the data, one that never did,
two that switch in the test year and one in the drift year."""
DATES = {
    1: ("CRASH", "2015-11"),
    7: ("Other", f"{TEST_YEAR}-05"),
    17: ("Other", f"{TEST_YEAR}-08"),
    31: ("CRASH", "2021-02"),
    47: ("CRASH", "2019-04"),
    55: ("Other", f"{DRIFT_YEAR}-04"),
    63: ("CRASH", "2023-06"),
    99: ("CRASH", "2019-06"),
}
"""Each force's system, and the month it adopted it."""
SWITCHERS = {code for code, (_, month) in DATES.items() if month.startswith(str(TEST_YEAR))}
SYSTEMS = pd.DataFrame(
    {
        "force": [FORCES[code] for code in DATES],
        "system": [system for system, _ in DATES.values()],
        "adopted": [month for _, month in DATES.values()],
    }
)
SYSTEMS_CONFIG = "ml/configs/reporting_systems.yaml"
GUIDE_LABELS = {("collision", "police_force"): FORCES, **fx.BORDERLINE_LABELS}

QUICK = PARAMS.model_copy(
    update={
        "evaluation": PARAMS.evaluation.model_copy(
            update={
                "bootstrap_resamples": 5,
                "subgroup_min_collisions": 40,
                "subgroup_min_ksi": 10,
            }
        )
    }
)
"""The settings of the metrics for a world this small: few resamples, and small groups."""

Rows = dict[str, list[dict[str, str]]]


def collisions(year: int) -> Rows:
    """One year's collisions, whose severity rises with the speed limit and with a pedestrian."""
    rng = np.random.default_rng(year)
    rows: Rows = {"collision": [], "vehicle": [], "casualty": []}
    for number in rng.permutation(PER_YEAR):
        speed = int(rng.choice([20, 30, 60, 70]))
        pedestrian = bool(rng.random() < 0.25)
        risk = 0.05 + 0.007 * speed + 0.3 * pedestrian
        severity = int(rng.choice([1, 2, 3], p=[0.1 * risk, 0.9 * risk, 1 - risk]))
        day = date(year, 1, 1) + timedelta(days=int(number) * 365 // PER_YEAR)
        row = fx.collision_row(year, int(number), severity=severity) | {
            "date": day.strftime("%d/%m/%Y"),
            "day_of_week": str(day.isoweekday() % 7 + 1),
            "time": f"{rng.integers(0, 24):02d}:{rng.integers(0, 60):02d}",
            "latitude": f"{rng.uniform(50.5, 58.5):.6f}",
            "longitude": f"{rng.uniform(-4.0, 1.0):.6f}",
            # In turn, so that every force has collisions in every month.
            "police_force": str(list(FORCES)[number % len(FORCES)]),
            "speed_limit": str(speed),
            "urban_or_rural_area": str(rng.integers(1, 3)),
            "light_conditions": "9" if number % 20 == 0 else str(rng.choice([1, 4, 6, -1])),
        }
        rows["collision"].append(row)
        vehicle = fx.vehicle_row(row, 1, vehicle_type=int(rng.choice([9, 9, 3, 1, 19])))
        turned = {"vehicle_manoeuvre": "7", "vehicle_manoeuvre_historic": "7"}
        ahead = {"vehicle_manoeuvre": "19", "vehicle_manoeuvre_historic": "18"}
        rows["vehicle"].append(vehicle | (turned if rng.random() < 0.3 else ahead))
        band = int(rng.choice([2, 6, 11]))
        rows["casualty"].append(
            fx.casualty_row(row, 1, casualty_class=3 if pedestrian else 1, age_band=band)
        )
    return rows


def totals(rows: Rows) -> dict[int, dict[str, float]]:
    """What DfT's RAS0101 says of these collisions."""
    found: dict[int, Counter[str]] = {}
    for row in rows["collision"]:
        found.setdefault(int(row["collision_year"]), Counter())[row["collision_severity"]] += 1
    return {
        year: {
            "collisions": count.total(),
            "fatal": count["1"],
            "fsc_unadjusted": count["1"] + count["2"],
            "fsc_adjusted": float(count["1"] + count["2"]),
        }
        for year, count in found.items()
    }


def population(rows: Rows, year: int) -> dict[str, dict[str, str]]:
    """The year's collisions that a model may score, by identifier.

    The build leaves out those whose light conditions have the code of an online self-report.
    """
    self_reported = "9"
    return {
        row["collision_index"]: row
        for row in sorted(rows["collision"], key=lambda row: row["collision_index"])
        if row["collision_year"] == str(year) and row["light_conditions"] != self_reported
    }


class Response(io.BytesIO):
    """A response that says how long its body is, as DfT's server does."""

    def __init__(self, body: bytes, declared: int) -> None:
        super().__init__(body)
        self.headers = {"Content-Length": str(declared)}


@dataclass(frozen=True)
class Release:
    """DfT's files as they can be downloaded, and what the project's configuration says of them."""

    bodies: Mapping[str, bytes]
    sources: download.DataSources
    published: reference.ReferenceConfig
    requests: list[str] = field(default_factory=list)
    """Every address asked for, in order."""

    @contextlib.contextmanager
    def open(self, url: str) -> Iterator[BinaryIO]:
        """The file at ``url``, as :func:`goldenhour.data.download.make_fetch`'s function."""
        self.requests.append(url)
        yield Response(self.bodies[url], len(self.bodies[url]))

    def address(self, name: str) -> str:
        """Where a table is, or ``"ras0101"``."""
        if name == "ras0101":
            return str(self.published.url)
        return str(self.sources.tables[name].url)

    def with_file(self, name: str, body: bytes) -> Release:
        """The same release, but for one file. Its configuration does not change."""
        return replace(self, bodies={**self.bodies, self.address(name): body}, requests=[])


def make_release(rows: Rows, guide: bytes) -> Release:
    """The files of these collisions, with DfT's totals for them."""
    site = "https://example.test"
    published = fx.reference_bytes(totals(rows))
    sources = download.DataSources.model_validate(
        {
            "page": f"{site}/page",
            "verified_on": date(2026, 12, 2),
            "release": "invented",
            "tables": {name: {"url": f"{site}/{name}.csv"} for name in rows},
            "year_column": "collision_year",
            "data_guide": {"url": f"{site}/guide.xlsx"},
            "http": {
                "user_agent": "test",
                "timeout_seconds": 5,
                "chunk_bytes": 4096,
                "attempts": 2,
                "retry_wait_seconds": 1,
            },
        }
    )
    config = reference.load_config().model_copy(
        update={"sha256": hashlib.sha256(published).hexdigest()}
    )
    bodies = {str(sources.tables[name].url): fx.csv_bytes(name, rows[name]) for name in rows}
    bodies |= {str(sources.data_guide.url): guide, str(config.url): published}
    return Release(bodies=bodies, sources=sources, published=config)


@dataclass(frozen=True)
class World:
    """The invented repository at STOP 1, not approved yet, and what it was made from."""

    repo: RunRepo
    rows: Rows
    release: Release
    predictions: Mapping[str, Path]
    """The scores that the pipeline saved for the validation year, by the stage's kind of model."""

    @property
    def path(self) -> Path:
        """The repository's folder."""
        return self.repo.path

    def own(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
        """A copy for one test, whose settings are the ones that run."""
        made = replace(
            self,
            repo=self.repo.own(tmp_path, monkeypatch),
            release=replace(self.release, requests=[]),
        )
        config = made.path / SYSTEMS_CONFIG
        monkeypatch.setattr(reporting_systems, "DEFAULT_CONFIG_PATH", config)
        return made

    def changed(self, change: Callable[[Rows], None]) -> World:
        """The same repository, trained on a release whose test year ``change`` edits.

        The stages never saw the test year, so only the tables' hashes differ.
        """
        rows: Rows = {name: [dict(row) for row in found] for name, found in self.rows.items()}
        change({name: [r for r in found if _is_test(r)] for name, found in rows.items()})
        release = make_release(rows, self.release.bodies["https://example.test/guide.xlsx"])
        path = self.path / "data" / "manifest.json"
        manifest = download.read_manifest(path)
        tables = tuple(
            table.model_copy(
                update={"sha256": hashlib.sha256(release.bodies[table.url]).hexdigest()}
            )
            for table in manifest.tables
        )
        path.write_text(manifest.model_copy(update={"tables": tables}).model_dump_json())
        return replace(self, rows=rows, release=release)

    def start(self, **changes: object) -> seal.Pass:
        """Approve the repository as it is, and start the run."""
        self.repo.approve()
        return self.repo.open(**changes)

    def score(self) -> World:
        """Start the run and score both years, so that only the measuring is left."""
        given, release = self.start(), self.release
        fetch.fetch(
            given, sources=release.sources, published=release.published, opener=release.open
        )
        score.score(given, prepare.prepare(given))
        return self


def _is_test(row: Mapping[str, str]) -> bool:
    return row["collision_year"] == str(TEST_YEAR)


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


OUTPUTS = {
    **approval.MODEL_STAGES,
    "data/manifest.json": "download",
    "data/reference/ras0101_unsealed.csv": "reference",
    "data/reference/reporting_systems.csv": "reporting_systems",
    "data/features/collisions.parquet": "features",
    "data/features/borderline.parquet": "borderline_features",
    "data/predictions/baselines_validation.parquet": "validate_baselines",
    "data/predictions/lightgbm_validation.parquet": "validate_lightgbm",
    "reports/metrics/baselines_thresholds.json": "freeze_baseline_thresholds",
}
"""What the run and its rehearsal read, and the stage that writes it, as in ``dvc.yaml``."""


def write_lock(repo: Path, stages: Mapping[str, str] = OUTPUTS) -> None:
    """The ``dvc.lock`` that records each file as its stage's output."""
    outs: dict[str, dict[str, Sequence[object]]] = {}
    for name, stage in stages.items():
        entry = {"path": name, "md5": _md5(repo / name)}
        outs.setdefault(stage, {"outs": []})["outs"] = [
            *outs.get(stage, {"outs": []})["outs"],
            entry,
        ]
    text = yaml.safe_dump({"schema": "2.0", "stages": outs})
    (repo / "dvc.lock").write_text(text, encoding="utf-8", newline="\n")


def make_world(directory: Path) -> World:
    """Invent a release and run the pipeline's own stages on it, in an invented repository."""
    rows: Rows = {"collision": [], "vehicle": [], "casualty": []}
    for year in ALL_YEARS:
        for name, found in collisions(year).items():
            rows[name].extend(found)
    guide = fx.write_guide(directory / "guide.xlsx", GUIDE_LABELS).read_bytes()
    release = make_release(rows, guide)
    repo = RunRepo.make(directory / "world" / "repo")
    root, data = repo.path, repo.path / "data"
    for invented in (data / "raw").iterdir():
        invented.unlink()
    download.run(
        release.sources,
        SPLITS,
        raw_dir=data / "raw",
        manifest_path=data / "manifest.json",
        fetch=release.open,
        allow_new_release=True,
    )
    unsealed = data / "reference" / "ras0101_unsealed.csv"
    reference.run(release.published, SPLITS, unsealed, release.open)
    systems = data / "reference" / "reporting_systems.csv"
    systems.write_bytes(reporting_systems.canonical_csv(SYSTEMS))
    config = {
        "url": "https://example.test/guide",
        "verified_on": "2026-12-03",
        "header": ["Police Force", "System Used", "Adoption Date"],
        "sha256": hashlib.sha256(systems.read_bytes()).hexdigest(),
        "not_adopted": [FORCES[5]],
    }
    repo.write(SYSTEMS_CONFIG, yaml.safe_dump(config))

    processed = directory / "processed.parquet"
    build.run(
        raw_dir=data / "raw",
        manifest_path=data / "manifest.json",
        reference_path=unsealed,
        output_path=processed,
        report_path=directory / "contracts.json",
        params=PARAMS,
    )
    features = data / "features" / "collisions.parquet"
    table.run(
        processed,
        data / "raw" / "data-guide.xlsx",
        features,
        directory / "features.json",
        SPLITS.train_years,
        systems_config=root / SYSTEMS_CONFIG,
        systems_table=systems,
    )
    borderline.run(
        processed_path=processed,
        raw_dir=data / "raw",
        manifest_path=data / "manifest.json",
        config_path=borderline.DEFAULT_CONFIG_PATH,
        output=data / "features" / "borderline.parquet",
        report=directory / "borderline.json",
        splits=SPLITS,
        allowlist=ALLOWLIST,
    )

    made = freeze(directory, features, allowlist=ALLOWLIST)
    metrics = root / "reports" / "metrics"
    predictions = {
        "baselines": data / "predictions" / "baselines_validation.parquet",
        "lightgbm": data / "predictions" / "lightgbm_validation.parquet",
    }
    predictions["baselines"].parent.mkdir()
    predictions["baselines"].write_bytes(made["baseline_predictions"].read_bytes())
    predictions["lightgbm"].write_bytes(made["primary_predictions"].read_bytes())
    models = {name: root / name for name in approval.MODEL_STAGES}
    baselines, primary, tier, *regime = models.values()
    baselines.write_bytes(made["baseline_models"].read_bytes())
    primary.write_bytes(made["primary_models"].read_bytes())
    borderline_lightgbm.run(
        features,
        params=PARAMS,
        allowlist=ALLOWLIST,
        config=CONFIG,
        borderline_path=data / "features" / "borderline.parquet",
        record_path=made["record"],
        tuning_path=made["tuning"],
        primary_metrics_path=made["primary_metrics"],
        metrics_path=metrics / "lightgbm_borderline.json",
        model_path=tier,
    )
    forces = table.load_forces(
        read_codebook(data / "raw" / "data-guide.xlsx"), root / SYSTEMS_CONFIG, systems
    )
    regime_variants.run(
        features,
        params=PARAMS,
        allowlist=ALLOWLIST,
        config=CONFIG,
        adoption=forces.adoption,
        record_path=made["record"],
        tuning_path=made["tuning"],
        primary_metrics_path=made["primary_metrics"],
        primary_curves_path=made["primary_curves"],
        metrics_path=metrics / "lightgbm_regime_variants.json",
        model_paths=dict(
            zip((regime_variants.WITHOUT_REGIME, regime_variants.FLAG_MONTHS), regime, strict=True)
        ),
    )
    write_lock(root, approval.MODEL_STAGES)
    baseline_thresholds.run(
        features,
        params=PARAMS,
        allowlist=ALLOWLIST,
        models_path=baselines,
        lock_path=root / "dvc.lock",
        predictions_path=predictions["baselines"],
        thresholds_path=metrics / "baselines_thresholds.json",
    )
    write_lock(root)
    repo.commit("feat: every model frozen (#1)")
    release.requests.clear()
    return World(
        repo=repo,
        rows=rows,
        release=release,
        predictions=predictions,
    )
