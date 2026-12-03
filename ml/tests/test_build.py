"""Tests for the join, labels and reconciliation (goldenhour.data.build) and the reference table."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import BinaryIO

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import stats19_fixtures as fx
from goldenhour.data import build, contracts, download, reference
from goldenhour.data.build import collision_level, load_involvement, processed_schema, reconcile
from goldenhour.data.reference import ReferenceConfig, ReferenceError
from goldenhour.params import Splits

YEAR = 2019
INVOLVEMENT = load_involvement()


def _tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    c1 = fx.collision_row(YEAR, 1, severity=3, vehicles=2, casualties=2)
    c2 = fx.collision_row(YEAR, 2, severity=1)
    c3 = fx.collision_row(YEAR, 3, severity=2)
    vehicles = [
        fx.vehicle_row(c1, 1, vehicle_type=9),
        fx.vehicle_row(c1, 2, vehicle_type=4),  # motorcycle
        fx.vehicle_row(c2, 1, vehicle_type=21),  # HGV
        fx.vehicle_row(c3, 1, vehicle_type=1),  # cyclist
    ]
    vehicles[0]["skidding_and_overturning"] = "5"
    casualties = [
        fx.casualty_row(c1, 1, vehicle=1, casualty_class=3, age_band=2),  # child pedestrian
        fx.casualty_row(c1, 2, vehicle=2),
        fx.casualty_row(c2, 1, age_band=11),
        fx.casualty_row(c3, 1),
    ]
    return (
        fx.frame("collision", [c1, c2, c3]),
        fx.frame("vehicle", vehicles),
        fx.frame("casualty", casualties),
    )


def test_join_is_one_row_per_collision_with_correct_flags_and_labels() -> None:
    collisions, vehicles, casualties = _tables()
    out = collision_level(collisions, vehicles, casualties, INVOLVEMENT)
    assert out["collision_index"].tolist() == collisions["collision_index"].tolist()
    assert out["vehicle_rows"].tolist() == [2, 1, 1]
    assert out["casualty_rows"].tolist() == [2, 1, 1]
    assert out["motorcycle_involved"].tolist() == [True, False, False]
    assert out["hgv_involved"].tolist() == [False, True, False]
    assert out["cyclist_involved"].tolist() == [False, False, True]
    assert out["pedestrian_casualty"].tolist() == [True, False, False]
    assert out["child_casualty"].tolist() == [True, False, False]
    assert out["older_casualty"].tolist() == [False, True, False]
    assert out["vehicle_overturned"].tolist() == [True, False, False]
    assert out["fatal"].tolist() == [False, True, False]
    assert out["ksi"].tolist() == [False, True, True]
    assert out["ksi_adjusted"].tolist() == [0.0, 1.0, 1.0]
    assert out["vehicle_manoeuvre_codes"].tolist() == ["18", "18", "18"]
    processed_schema([YEAR]).validate(out)


def test_collisions_without_vehicles_or_casualties_get_zero_counts() -> None:
    collisions, _, casualties = _tables()
    out = collision_level(collisions, fx.frame("vehicle", []), casualties, INVOLVEMENT)
    assert out["vehicle_rows"].tolist() == [0, 0, 0]
    assert not out["cyclist_involved"].any()
    with pytest.raises(Exception, match="vehicle_rows"):
        processed_schema([YEAR]).validate(out, lazy=True)


@settings(max_examples=40, deadline=None)
@given(
    st.lists(
        st.tuples(st.integers(1, 4), st.integers(1, 4), st.sampled_from([1, 2, 3])),
        min_size=1,
        max_size=12,
    )
)
def test_join_never_duplicates_or_drops_collisions(shape: list[tuple[int, int, int]]) -> None:
    collisions, vehicles, casualties = [], [], []
    for number, (n_vehicles, n_casualties, severity) in enumerate(shape, start=1):
        collision = fx.collision_row(
            YEAR, number, severity=severity, vehicles=n_vehicles, casualties=n_casualties
        )
        collisions.append(collision)
        vehicles += [
            fx.vehicle_row(collision, v, vehicle_type=1 if v == n_vehicles else 9)
            for v in range(1, n_vehicles + 1)
        ]
        casualties += [fx.casualty_row(collision, c, vehicle=1) for c in range(1, n_casualties + 1)]
    out = collision_level(
        fx.frame("collision", collisions),
        fx.frame("vehicle", vehicles),
        fx.frame("casualty", casualties),
        INVOLVEMENT,
    )
    assert len(out) == len(shape)
    assert out["collision_index"].is_unique
    assert out["vehicle_rows"].tolist() == [v for v, _, _ in shape]
    assert out["casualty_rows"].tolist() == [c for _, c, _ in shape]
    assert out["cyclist_involved"].all()
    assert out["ksi"].tolist() == [s in (1, 2) for _, _, s in shape]


def test_reconcile_flags_differences_beyond_tolerance() -> None:
    collisions, vehicles, casualties = _tables()
    out = collision_level(collisions, vehicles, casualties, INVOLVEMENT)
    published = {"collisions": 3.0, "fatal": 1.0, "fsc_unadjusted": 2.0, "fsc_adjusted": 2.0}
    observed, failures = reconcile(out, published, year=YEAR, tolerance=0.001)
    assert failures == []
    assert observed == published
    _, failures = reconcile(out, {**published, "collisions": 4.0}, year=YEAR, tolerance=0.001)
    assert [f.column for f in failures] == ["collisions"]
    _, failures = reconcile(out, {**published, "collisions": 4.0}, year=YEAR, tolerance=0.5)
    assert failures == []


def test_involvement_codes_exist_in_the_guide_codes_used_by_fixtures() -> None:
    """Every configured code is a real code of its field (fixture mirrors the guide's codes)."""
    for table, groups in (("vehicle", INVOLVEMENT.vehicle), ("casualty", INVOLVEMENT.casualty)):
        for column, flags in groups.items():
            codes = set(fx.CATEGORICAL[(table, column)])
            for name, listed in flags.items():
                assert set(listed) <= codes, (table, column, name)


# --- reference table ---------------------------------------------------------------------------

TOTALS = {
    2019: {"collisions": 3, "fatal": 1, "fsc_unadjusted": 2, "fsc_adjusted": 2.0},
    2024: {"collisions": 999, "fatal": 9, "fsc_unadjusted": 99, "fsc_adjusted": 99.5},
    2025: {"collisions": 1, "fatal": 0, "fsc_unadjusted": 0, "fsc_adjusted": 0.0},
}


def _reference_config(sha256: str = "0" * 64) -> ReferenceConfig:
    return ReferenceConfig.model_validate(
        {
            "url": "https://example.test/ras0101.ods",
            "sha256": sha256,
            "verified_on": "2026-12-02",
            "sheet": "Collisions",
            "columns": reference.load_config().columns,
        }
    )


def test_reference_reads_only_the_requested_years(tmp_path: Path) -> None:
    path = fx.write_reference(tmp_path / "r.ods", TOTALS)
    totals = reference.read_reference(path, _reference_config(), [2019, 2025])
    assert set(totals) == {2019, 2025}
    assert totals[2019] == {
        "fatal": 1.0,
        "fsc_unadjusted": 2.0,
        "fsc_adjusted": 2.0,
        "collisions": 3.0,
    }


def test_reference_reports_missing_years_and_columns(tmp_path: Path) -> None:
    path = fx.write_reference(tmp_path / "r.ods", TOTALS)
    with pytest.raises(ReferenceError, match="2023"):
        reference.read_reference(path, _reference_config(), [2019, 2023])
    config = _reference_config().model_copy(
        update={"columns": {"Year": "year", "Serious": "serious"}}
    )
    with pytest.raises(ReferenceError, match="Serious"):
        reference.read_reference(path, config, [2019])


def test_reference_hash_is_pinned(tmp_path: Path) -> None:
    payload = b"ods bytes"

    @contextlib.contextmanager
    def fetch(url: str) -> Iterator[BinaryIO]:
        yield io.BytesIO(payload)

    with pytest.raises(ReferenceError, match="changed"):
        reference.fetch_reference(_reference_config(), tmp_path / "r.ods", fetch)
    reference.fetch_reference(
        _reference_config(hashlib.sha256(payload).hexdigest()), tmp_path / "r.ods", fetch
    )
    assert (tmp_path / "r.ods").read_bytes() == payload


def test_repository_reference_config_is_valid() -> None:
    config = reference.load_config()
    assert set(config.columns.values()) == {
        "year",
        "fatal",
        "fsc_unadjusted",
        "fsc_adjusted",
        "collisions",
    }


# --- end to end ----------------------------------------------------------------------------------


def test_download_then_build_end_to_end(tmp_path: Path) -> None:
    """Upstream files contain a sealed year; it never reaches disk, the parquet or the report."""
    sealed = 2024
    rows: dict[str, list[dict[str, str]]] = {"collision": [], "vehicle": [], "casualty": []}
    years = ((YEAR, (3, 1, 2)), (2020, (3,)), (2023, (2,)), (sealed, (2, 2)), (2025, (3,)))
    for year, severities in years:
        for number, severity in enumerate(severities, start=1):
            collision = fx.collision_row(year, number, severity=severity)
            rows["collision"].append(collision)
            rows["vehicle"].append(fx.vehicle_row(collision, 1))
            rows["casualty"].append(fx.casualty_row(collision, 1))
    guide = fx.write_guide(tmp_path / "guide.xlsx").read_bytes()
    bodies = {f"https://example.test/{t}.csv": fx.csv_bytes(t, r) for t, r in rows.items()}
    bodies["https://example.test/guide.xlsx"] = guide

    @contextlib.contextmanager
    def fetch(url: str) -> Iterator[BinaryIO]:
        yield io.BytesIO(bodies[url])

    sources = download.DataSources.model_validate(
        {
            "page": "https://www.gov.uk/x",
            "verified_on": date(2026, 12, 2),
            "release": "test",
            "tables": {t: {"url": f"https://example.test/{t}.csv"} for t in rows},
            "year_column": "collision_year",
            "data_guide": {"url": "https://example.test/guide.xlsx"},
            "http": {
                "user_agent": "t",
                "timeout_seconds": 5,
                "chunk_bytes": 64,
                "attempts": 1,
                "retry_wait_seconds": 0,
            },
        }
    )
    splits = Splits(
        train_years=(YEAR, 2020),
        validation_years=(2023,),
        test_years=(sealed,),
        drift_years=(2025,),
        inner_train_years=(YEAR,),
        inner_validation_years=(2020,),
    )
    raw_dir, manifest_path = tmp_path / "raw", tmp_path / "manifest.json"
    download.run(sources, splits, raw_dir=raw_dir, manifest_path=manifest_path, fetch=fetch)
    reference_path = fx.write_reference(
        tmp_path / "ras0101.ods",
        {
            YEAR: {"collisions": 3, "fatal": 1, "fsc_unadjusted": 2, "fsc_adjusted": 2.0},
            2020: {"collisions": 1, "fatal": 0, "fsc_unadjusted": 0, "fsc_adjusted": 0.0},
            2023: {"collisions": 1, "fatal": 0, "fsc_unadjusted": 1, "fsc_adjusted": 1.0},
            sealed: {"collisions": 2, "fatal": 0, "fsc_unadjusted": 2, "fsc_adjusted": 2.0},
            2025: {"collisions": 1, "fatal": 0, "fsc_unadjusted": 0, "fsc_adjusted": 0.0},
        },
    )
    output, report_path = tmp_path / "collisions.parquet", tmp_path / "contracts.json"
    report = build.run(
        raw_dir=raw_dir,
        manifest_path=manifest_path,
        reference_path=reference_path,
        output_path=output,
        report_path=report_path,
    )
    assert report.ok
    table = pd.read_parquet(output)
    assert sorted(table["collision_year"].unique().tolist()) == [YEAR, 2020, 2023, 2025]
    assert sealed not in set(table["collision_year"])
    assert len(table) == 6
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert str(sealed) not in payload["years"]
    assert payload["years"][str(YEAR)]["observed"]["fsc_unadjusted"] == 2.0
    assert payload["failures"] == []


def test_build_writes_the_report_then_fails_on_a_broken_contract(tmp_path: Path) -> None:
    rows = {"collision": [fx.collision_row(YEAR, 1)], "vehicle": [], "casualty": []}
    rows["vehicle"].append(fx.vehicle_row(rows["collision"][0], 1))
    rows["casualty"].append(fx.casualty_row(rows["collision"][0], 1))
    rows["collision"][0]["speed_limit"] = "35"
    raw_dir = tmp_path / "raw"
    for table, table_rows in rows.items():
        (raw_dir / table).mkdir(parents=True)
        (raw_dir / table / f"{YEAR}.csv").write_bytes(fx.csv_bytes(table, table_rows))
    fx.write_guide(raw_dir / "data-guide.xlsx")
    shards = []
    tables = []
    for table in rows:
        path = raw_dir / table / f"{YEAR}.csv"
        shard = download.Shard(
            year=YEAR, path=f"{table}/{YEAR}.csv", rows=1, sha256=download.file_sha256(path)
        )
        shards.append(shard)
        tables.append(
            download.TableRecord(
                name=table,
                url="u",
                retrieved_at="2026-12-02T00:00:00Z",
                sha256="s",
                bytes=1,
                shards=(shard,),
            )
        )
    guide_sha = download.file_sha256(raw_dir / "data-guide.xlsx")
    manifest = download.Manifest(
        manifest_version=1,
        sources_page="p",
        sources_verified_on=date(2026, 12, 2),
        kept_years=(YEAR,),
        tables=tuple(tables),
        files=(
            download.FileRecord(
                name="g",
                url="u",
                retrieved_at="2026-12-02T00:00:00Z",
                sha256=guide_sha,
                bytes=1,
                path="data-guide.xlsx",
            ),
        ),
    )
    download.write_manifest(tmp_path / "m.json", manifest)
    reference_path = fx.write_reference(
        tmp_path / "r.ods",
        {YEAR: {"collisions": 1, "fatal": 0, "fsc_unadjusted": 0, "fsc_adjusted": 0.0}},
    )
    report_path = tmp_path / "contracts.json"
    with pytest.raises(contracts.ContractError, match="speed_limit"):
        build.run(
            raw_dir=raw_dir,
            manifest_path=tmp_path / "m.json",
            reference_path=reference_path,
            output_path=tmp_path / "out.parquet",
            report_path=report_path,
        )
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["failures"][0]["column"] == "speed_limit"
    assert not (tmp_path / "out.parquet").exists()


# --- population (ADR-0008) ---


def _codebook_for_tests(tmp_path: Path) -> object:
    from goldenhour.data.codebook import read_codebook

    return read_codebook(fx.write_guide(tmp_path / "guide.xlsx"))


def test_self_completion_reports_are_flagged() -> None:
    collisions, vehicles, casualties = _tables()
    collisions.loc[1, build.ATTENDANCE_COLUMN] = build.SELF_COMPLETION
    out = collision_level(collisions, vehicles, casualties, INVOLVEMENT)
    assert out["self_completion_report"].tolist() == [False, True, False]


def test_self_report_codes_are_counted_only_in_the_population(tmp_path: Path) -> None:
    codebook = _codebook_for_tests(tmp_path)
    collisions, vehicles, casualties = _tables()
    collisions.loc[0, "light_conditions"] = "9"  # labelled "unknown (self reported)" in the guide
    collisions.loc[1, "light_conditions"] = "9"
    collisions.loc[1, build.ATTENDANCE_COLUMN] = build.SELF_COMPLETION
    out = collision_level(collisions, vehicles, casualties, INVOLVEMENT)
    population = out.loc[~out["self_completion_report"], "collision_index"]
    frames = {"collision": collisions, "vehicle": vehicles, "casualty": casualties}
    counts = build.self_report_codes_in_population(
        frames,
        population,
        codebook,
        ["collision.light_conditions", "collision.speed_limit"],  # type: ignore[arg-type]
    )
    assert counts == {"collision.light_conditions": 1}, (
        "only the collision in the population counts"
    )


def test_a_self_report_code_in_the_population_is_reported(tmp_path: Path) -> None:
    rows = {"collision": [fx.collision_row(YEAR, 1)], "vehicle": [], "casualty": []}
    rows["collision"][0]["light_conditions"] = "9"
    rows["vehicle"].append(fx.vehicle_row(rows["collision"][0], 1))
    rows["casualty"].append(fx.casualty_row(rows["collision"][0], 1))
    raw_dir = tmp_path / "raw"
    for table, table_rows in rows.items():
        (raw_dir / table).mkdir(parents=True)
        (raw_dir / table / f"{YEAR}.csv").write_bytes(fx.csv_bytes(table, table_rows))
    fx.write_guide(raw_dir / "data-guide.xlsx")
    codebook = _codebook_for_tests(tmp_path)
    processed, stats, failures = build.build_year(
        raw_dir,
        YEAR,
        columns=fx.COLUMNS,
        codebook=codebook,  # type: ignore[arg-type]
        config=contracts.load_contracts(),
        involvement=INVOLVEMENT,
        sources=["collision.light_conditions"],
    )
    assert processed is not None
    assert stats["population"] == {"collisions": 1, "self_completion_reports_excluded": 0}
    assert failures == [], "reported, not a contract failure (masked in M2)"
    assert stats["self_report_codes_in_population"] == {"collision.light_conditions": 1}
