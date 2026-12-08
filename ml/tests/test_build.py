"""Tests for the join, labels, population and reconciliation (goldenhour.data.build) and RAS0101."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import BinaryIO

import pandas as pd
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st
from pandera.errors import SchemaErrors

import stats19_fixtures as fx
from goldenhour.data import build, contracts, download, reference
from goldenhour.data.build import (
    add_population,
    collision_level,
    load_involvement,
    processed_schema,
    reconcile,
)
from goldenhour.data.codebook import DEFAULT_GUIDE_PATH, Codebook, read_codebook
from goldenhour.data.download import SealedYearError, unsealed_years
from goldenhour.data.reference import ReferenceConfig, ReferenceError
from goldenhour.features.allowlist import load_allowlist
from goldenhour.params import Params, Splits, load_params

YEAR = 2019
INVOLVEMENT = load_involvement()
TOLERANCE = load_params().data.adjusted_total_tolerance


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


@pytest.fixture(scope="module")
def codebook(tmp_path_factory: pytest.TempPathFactory) -> Codebook:
    return read_codebook(fx.write_guide(tmp_path_factory.mktemp("guide") / "guide.xlsx"))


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
    processed_schema(YEAR, raw_columns=fx.COLUMNS["collision"], involvement=INVOLVEMENT).validate(
        add_population(out, {})
    )


def test_a_fatal_collision_is_certainly_ksi_although_dft_records_zero() -> None:
    """DfT records fatal collisions' adjusted values as 0; the adjusted label must still be 1."""
    collisions, vehicles, casualties = _tables()
    assert collisions.loc[1, "collision_adjusted_severity_serious"] == "0"
    out = collision_level(collisions, vehicles, casualties, INVOLVEMENT)
    assert out.loc[1, "ksi_adjusted"] == 1.0


def test_collisions_without_vehicles_or_casualties_fail_the_processed_schema() -> None:
    collisions, _, casualties = _tables()
    out = collision_level(collisions, fx.frame("vehicle", []), casualties, INVOLVEMENT)
    assert out["vehicle_rows"].tolist() == [0, 0, 0]
    assert not out["cyclist_involved"].any()
    schema = processed_schema(YEAR, raw_columns=fx.COLUMNS["collision"], involvement=INVOLVEMENT)
    with pytest.raises(SchemaErrors, match="vehicle_rows"):
        schema.validate(add_population(out, {}), lazy=True)


def test_processed_schema_rejects_a_broken_population_rule_and_unknown_columns() -> None:
    collisions, vehicles, casualties = _tables()
    out = add_population(collision_level(collisions, vehicles, casualties, INVOLVEMENT), {})
    schema = processed_schema(YEAR, raw_columns=fx.COLUMNS["collision"], involvement=INVOLVEMENT)
    broken = out.copy()
    broken.loc[0, "self_completion_report"] = True  # still marked in the population
    with pytest.raises(SchemaErrors, match="population_rule"):
        schema.validate(broken, lazy=True)
    with pytest.raises(SchemaErrors, match="extra"):
        schema.validate(out.assign(extra=1), lazy=True)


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


# --- reconciliation --------------------------------------------------------------------------

PUBLISHED = {"collisions": 3.0, "fatal": 1.0, "fsc_unadjusted": 2.0, "fsc_adjusted": 2.0}


def _processed() -> pd.DataFrame:
    return collision_level(*_tables(), INVOLVEMENT)


def test_reconcile_passes_on_matching_totals() -> None:
    observed, failures = reconcile(_processed(), PUBLISHED, year=YEAR, adjusted_tolerance=TOLERANCE)
    assert failures == []
    assert observed == PUBLISHED


@pytest.mark.parametrize("name", ["collisions", "fatal", "fsc_unadjusted"])
def test_reconcile_counts_must_match_exactly(name: str) -> None:
    """One collision more or less fails, however large the tolerance of the adjusted total."""
    for published in (PUBLISHED[name] + 1, PUBLISHED[name] - 1):
        _, failures = reconcile(
            _processed(), {**PUBLISHED, name: published}, year=YEAR, adjusted_tolerance=0.99
        )
        assert [(f.column, f.check) for f in failures] == [(name, "equals_ras0101")]


def test_reconcile_adjusted_total_uses_an_absolute_tolerance() -> None:
    within = {**PUBLISHED, "fsc_adjusted": 2.0 + TOLERANCE / 2}
    assert reconcile(_processed(), within, year=YEAR, adjusted_tolerance=TOLERANCE)[1] == []
    beyond = {**PUBLISHED, "fsc_adjusted": 2.0 + 2 * TOLERANCE}
    _, failures = reconcile(_processed(), beyond, year=YEAR, adjusted_tolerance=TOLERANCE)
    assert [f.column for f in failures] == ["fsc_adjusted"]


def test_reconcile_never_skips_a_missing_adjusted_label() -> None:
    processed = _processed()
    processed.loc[0, "ksi_adjusted"] = float("nan")  # a slight collision: the sum is unchanged
    _, failures = reconcile(processed, PUBLISHED, year=YEAR, adjusted_tolerance=TOLERANCE)
    assert {(f.column, f.check) for f in failures} == {
        ("ksi_adjusted", "not_missing"),
        ("fsc_adjusted", f"matches_ras0101_within_{TOLERANCE:g}"),
    }


# --- involvement codes ------------------------------------------------------------------------

INVOLVEMENT_LABELS = {
    "cyclist_involved": r"^Pedal cycle$",
    "motorcycle_involved": r"^(Electric motorcycle|Motorcycle\b)",
    "hgv_involved": r"^Goods (over 3\.5t|7\.5 tonnes)",
    "bus_or_coach_involved": r"^Bus or coach",
    "vehicle_overturned": r"[Oo]verturned",
    "vehicle_left_carriageway": r"^(Nearside|Offside|Straight ahead)",
    "vehicle_hit_object_off_carriageway": r".",
    "pedestrian_casualty": r"^Pedestrian$",
    "child_casualty": r"^(0 - 5|6 - 10|11 - 15)$",
    "older_casualty": r"^(66 - 75|Over 75)$",
}


@pytest.mark.skipif(not DEFAULT_GUIDE_PATH.is_file(), reason="needs the downloaded data guide")
def test_involvement_codes_have_the_expected_labels_in_the_real_guide() -> None:
    """Checked against DfT's guide itself, not a fixture: each code exists with the right label."""
    guide = read_codebook()
    for table, groups in (("vehicle", INVOLVEMENT.vehicle), ("casualty", INVOLVEMENT.casualty)):
        for column, flags in groups.items():
            labels = guide.field(table, column).codes
            for name, codes in flags.items():
                for code in codes:
                    label = labels[str(code)]
                    assert re.search(INVOLVEMENT_LABELS[name], label), (name, code, label)
    vehicle_types = guide.field("vehicle", "vehicle_type").codes
    assert vehicle_types["98"] == "Goods vehicle - unknown weight", "left out of hgv_involved"
    assert set(INVOLVEMENT_LABELS) == set(INVOLVEMENT.flag_names())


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


def _fetch(payload: bytes) -> download.Fetch:
    @contextlib.contextmanager
    def fetch(url: str) -> Iterator[BinaryIO]:
        yield io.BytesIO(payload)

    return fetch


def test_reference_parses_only_the_requested_years() -> None:
    totals = reference.parse_reference(
        fx.reference_bytes(TOTALS), _reference_config(), [2019, 2025]
    )
    assert set(totals) == {2019, 2025}
    assert totals[2019] == {
        "fatal": 1.0,
        "fsc_unadjusted": 2.0,
        "fsc_adjusted": 2.0,
        "collisions": 3.0,
    }


def test_reference_reports_missing_years_and_columns() -> None:
    payload = fx.reference_bytes(TOTALS)
    with pytest.raises(ReferenceError, match="2023"):
        reference.parse_reference(payload, _reference_config(), [2019, 2023])
    config = _reference_config().model_copy(
        update={"columns": {"Year": "year", "Serious": "serious"}}
    )
    with pytest.raises(ReferenceError, match="Serious"):
        reference.parse_reference(payload, config, [2019])


def test_reference_rejects_a_year_listed_twice() -> None:
    table = pd.read_excel(io.BytesIO(fx.reference_bytes(TOTALS)), header=None, engine="odf")
    doubled = pd.concat([table, table.iloc[[2]]], ignore_index=True)  # 2019 again
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="odf") as writer:
        doubled.to_excel(writer, sheet_name="Collisions", header=False, index=False)
    with pytest.raises(ReferenceError, match="more than once"):
        reference.parse_reference(buffer.getvalue(), _reference_config(), [2019, 2025])


def test_reference_hash_is_pinned() -> None:
    payload = b"ods bytes"
    with pytest.raises(ReferenceError, match="changed"):
        reference.fetch_reference(_reference_config(), _fetch(payload))
    pinned = _reference_config(hashlib.sha256(payload).hexdigest())
    assert reference.fetch_reference(pinned, _fetch(payload)) == payload


def _published(years: list[int]) -> bytes:
    """A published table with one row per year, as DfT's holds every year, the sealed one too."""
    return fx.reference_bytes(
        {
            year: {"collisions": 3, "fatal": 1, "fsc_unadjusted": 2, "fsc_adjusted": 2.5}
            for year in years
        }
    )


def test_reference_stage_writes_only_the_unsealed_years(tmp_path: Path) -> None:
    """The published table holds the sealed year; only the kept years' rows reach the disk."""
    payload = _published([2019, 2020, 2023, SEALED, 2025])
    config = _reference_config(hashlib.sha256(payload).hexdigest())
    output = tmp_path / "reference" / "ras0101_unsealed.csv"
    totals = reference.run(config, SPLITS, output, _fetch(payload))
    kept = list(unsealed_years(SPLITS))
    assert sorted(totals) == kept == [2019, 2020, 2023, 2025]
    assert [p.name for p in tmp_path.rglob("*") if p.is_file()] == ["ras0101_unsealed.csv"]
    stored = pd.read_csv(output)
    assert list(stored.columns) == ["year", "fatal", "fsc_unadjusted", "fsc_adjusted", "collisions"]
    assert stored["year"].tolist() == kept
    assert reference.read_unsealed(output, config, kept) == totals


def test_reference_stage_writes_nothing_when_the_hash_changed(tmp_path: Path) -> None:
    output = tmp_path / "ras0101_unsealed.csv"
    payload = _published([2019, 2020, 2023, SEALED, 2025])
    with pytest.raises(ReferenceError, match="changed"):
        reference.run(_reference_config(), SPLITS, output, _fetch(payload))
    assert list(tmp_path.iterdir()) == []


def test_reference_stage_refuses_a_sealed_year_even_if_splits_validation_is_bypassed(
    tmp_path: Path,
) -> None:
    """A second check where data is written: a test year in the kept set stops the stage."""
    leaky = Splits.model_construct(
        train_years=(2019,),
        validation_years=(2023,),
        test_years=(SEALED,),
        drift_years=(SEALED,),
        inner_train_years=(2019,),
        inner_validation_years=(2019,),
    )

    @contextlib.contextmanager
    def never(url: str) -> Iterator[BinaryIO]:
        raise AssertionError("fetched before the seal check")
        yield io.BytesIO()  # pragma: no cover

    with pytest.raises(SealedYearError):
        reference.run(_reference_config(), leaky, tmp_path / "ras0101_unsealed.csv", never)
    assert list(tmp_path.iterdir()) == []


def test_reference_main_stores_the_repository_unsealed_years(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stage's entry point keeps exactly the unsealed years of ``params.yaml``."""
    payload = _published(list(range(2019, 2026)))
    config_path = tmp_path / "reference_counts.yaml"
    config = _reference_config(hashlib.sha256(payload).hexdigest())
    config_path.write_text(yaml.safe_dump(config.model_dump(mode="json")), encoding="utf-8")
    monkeypatch.setattr(reference, "make_fetch", lambda _http: _fetch(payload))
    output = tmp_path / "ras0101_unsealed.csv"
    assert reference.main(["--config", str(config_path), "--output", str(output)]) == 0
    kept = list(unsealed_years(load_params().splits))
    assert pd.read_csv(output)["year"].tolist() == kept
    assert SEALED not in kept
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([config_path.name, output.name])


def _stored(path: Path, rows: list[list[object]], columns: list[str] | None = None) -> Path:
    names = columns or _reference_config().names()
    pd.DataFrame(rows, columns=names).to_csv(path, index=False)
    return path


@pytest.mark.parametrize(
    ("rows", "columns", "message"),
    [
        (
            [[2019, 1, 2, 2.0, 3], [2024, 9, 99, 99.5, 999]],
            None,
            r"outside the unsealed years: \[2024\]",
        ),
        ([[2019, 1, 2, 2.0, 3]], None, r"missing from .*: \[2025\]"),
        (
            [[2019, 1, 2, 2.0, 3], [2019, 1, 2, 2.0, 3], [2025, 0, 0, 0.0, 1]],
            None,
            "more than once",
        ),
        ([[2019, 1, 2, None, 3], [2025, 0, 0, 0.0, 1]], None, "missing values"),
        ([["2019.0", 1, 2, 2.0, 3], [2025, 0, 0, 0.0, 1]], None, "four_digit_year"),
        ([[" 2019", 1, 2, 2.0, 3], [2025, 0, 0, 0.0, 1]], None, "four_digit_year"),
        ([["+2019", 1, 2, 2.0, 3], [2025, 0, 0, 0.0, 1]], None, "four_digit_year"),
        ([["2019\n", 1, 2, 2.0, 3], [2025, 0, 0, 0.0, 1]], None, "four_digit_year"),
        ([[2019, "inf", 2, 2.0, 3], [2025, 0, 0, 0.0, 1]], None, "non_negative_decimal"),
        ([[2019, -1, 2, 2.0, 3], [2025, 0, 0, 0.0, 1]], None, "non_negative_decimal"),
        ([[2019, "1e3", 2, 2.0, 3], [2025, 0, 0, 0.0, 1]], None, "non_negative_decimal"),
        ([[2019, "abc", 2, 2.0, 3], [2025, 0, 0, 0.0, 1]], None, "non_negative_decimal"),
        ([[2019, "1\n", 2, 2.0, 3], [2025, 0, 0, 0.0, 1]], None, "finite_non_negative"),
        ([["\u0662\u0660\u0661\u0669", 1, 2, 2.0, 3], [2025, 0, 0, 0.0, 1]], None, "four_digit"),
        ([[2019, "9" * 400, 2, 2.0, 3], [2025, 0, 0, 0.0, 1]], None, "finite_non_negative"),
        (
            [[2019, 1, 2, 3], [2025, 0, 0, 1]],
            ["year", "fatal", "fsc_unadjusted", "collisions"],
            "columns",
        ),
    ],
)
def test_build_refuses_a_stored_reference_with_other_years_or_columns(
    tmp_path: Path, rows: list[list[object]], columns: list[str] | None, message: str
) -> None:
    path = _stored(tmp_path / "ras0101_unsealed.csv", rows, columns)
    with pytest.raises(ReferenceError, match=message) as raised:
        reference.read_unsealed(path, _reference_config(), [2019, 2025])
    for value in ("999", "99.5", "inf", "abc", "1e3", "-1"):  # no stored value is quoted
        assert value not in str(raised.value)


def test_reference_write_leaves_nothing_when_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(reference.os, "replace", fail)
    output = tmp_path / "ras0101_unsealed.csv"
    totals = {2019: {"fatal": 1.0, "fsc_unadjusted": 2.0, "fsc_adjusted": 2.0, "collisions": 3.0}}
    with pytest.raises(OSError, match="disk full"):
        reference.write_unsealed(totals, _reference_config(), output)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("content", ["", 'year,fatal\n"2019,1\n', "\xff\xfe\x00"])
def test_reference_read_turns_unreadable_files_into_reference_errors(
    tmp_path: Path, content: str
) -> None:
    path = tmp_path / "ras0101_unsealed.csv"
    path.write_bytes(content.encode("latin-1"))
    with pytest.raises(ReferenceError):
        reference.read_unsealed(path, _reference_config(), [2019, 2025])


def test_repository_reference_config_is_valid() -> None:
    config = reference.load_config()
    assert set(config.columns.values()) == {
        "year",
        "fatal",
        "fsc_unadjusted",
        "fsc_adjusted",
        "collisions",
    }


# --- population (ADR-0008) ---------------------------------------------------------------------


def test_self_report_codes_come_from_guide_labels(codebook: Codebook) -> None:
    codes = build.self_report_codes(codebook, fx.COLUMNS)
    assert codes == {
        "collision.light_conditions": frozenset({"9"}),
        "vehicle.vehicle_manoeuvre": frozenset({"99"}),
    }


def test_population_excludes_self_completion_and_self_report_codes_in_any_table(
    codebook: Codebook,
) -> None:
    collisions, vehicles, casualties = _tables()
    collisions.loc[0, build.ATTENDANCE_COLUMN] = build.SELF_COMPLETION
    vehicles.loc[2, "vehicle_manoeuvre"] = "99"  # a vehicle of the second collision
    frames = {"collision": collisions, "vehicle": vehicles, "casualty": casualties}
    flagged = build.collisions_with_codes(frames, build.self_report_codes(codebook, fx.COLUMNS))
    out = add_population(collision_level(collisions, vehicles, casualties, INVOLVEMENT), flagged)
    assert out["self_completion_report"].tolist() == [True, False, False]
    assert out["self_report_coded"].tolist() == [False, True, False]
    assert out["in_population"].tolist() == [False, False, True]


def test_the_guard_fails_on_any_self_report_code_left_in_the_population(
    codebook: Codebook,
) -> None:
    collisions, vehicles, casualties = _tables()
    collisions.loc[0, "light_conditions"] = "9"
    frames = {"collision": collisions, "vehicle": vehicles, "casualty": casualties}
    codes = build.self_report_codes(codebook, fx.COLUMNS)
    everyone = collisions["collision_index"]
    failures = build.self_report_codes_in_population(frames, everyone, codes, year=YEAR)
    assert [(f.table, f.column, f.check, f.count) for f in failures] == [
        ("collision", "light_conditions", "no_self_report_code_in_population", 1)
    ]
    others = everyone.iloc[1:]
    assert build.self_report_codes_in_population(frames, others, codes, year=YEAR) == []


def _write_year(raw_dir: Path, rows: dict[str, list[dict[str, str]]]) -> None:
    for table, table_rows in rows.items():
        (raw_dir / table).mkdir(parents=True)
        (raw_dir / table / f"{YEAR}.csv").write_bytes(fx.csv_bytes(table, table_rows))


def test_build_year_reports_who_was_excluded_and_why(tmp_path: Path, codebook: Codebook) -> None:
    first, second, third, fourth = (fx.collision_row(YEAR, n) for n in (1, 2, 3, 4))
    first["light_conditions"] = "9"  # self-report code in a feature column, attendance not 3
    second[build.ATTENDANCE_COLUMN] = build.SELF_COMPLETION
    second["light_conditions"] = "9"  # also coded, but excluded as a self-completion report
    collisions = [first, second, third, fourth]
    vehicles = [fx.vehicle_row(c, 1) for c in collisions]
    vehicles[3]["vehicle_manoeuvre"] = "99"  # a column outside this test's feature sources
    rows = {
        "collision": collisions,
        "vehicle": vehicles,
        "casualty": [fx.casualty_row(c, 1) for c in collisions],
    }
    _write_year(tmp_path, rows)
    processed, stats, failures = build.build_year(
        tmp_path,
        YEAR,
        columns=fx.COLUMNS,
        codebook=codebook,
        config=contracts.load_contracts(),
        involvement=INVOLVEMENT,
        feature_sources={"collision.light_conditions"},
    )
    assert failures == []
    assert processed is not None
    assert processed["in_population"].tolist() == [False, False, True, False]
    # ADR-0008: the rule excludes both coded collisions that are not self-completion reports;
    # the feature-column count sees only the first; the denominator is every such collision.
    assert stats["population"] == {
        "collisions": 1,
        "self_completion_reports_excluded": 1,
        "not_self_completion_reports": 3,
        "self_report_coded_excluded": 2,
        "self_report_coded_in_feature_columns": 1,
    }
    assert stats["self_report_coded_by_source"] == {
        "collision.light_conditions": 1,
        "vehicle.vehicle_manoeuvre": 1,
    }
    assert stats["accepted_exceptions"]["casualty.casualty_type"] == {"33": 0}


def test_build_year_enforces_cross_table_invariants(tmp_path: Path, codebook: Codebook) -> None:
    collision = fx.collision_row(YEAR, 1, severity=2)
    rows = {
        "collision": [collision],
        "vehicle": [fx.vehicle_row(collision, 1)],
        "casualty": [fx.casualty_row(collision, 1, severity=3)],  # collision says serious
    }
    _write_year(tmp_path, rows)
    processed, _, failures = build.build_year(
        tmp_path,
        YEAR,
        columns=fx.COLUMNS,
        codebook=codebook,
        config=contracts.load_contracts(),
        involvement=INVOLVEMENT,
        feature_sources=(),
    )
    assert processed is None
    assert [(f.column, f.check) for f in failures] == [
        ("collision_severity", "is_worst_casualty_severity")
    ]


# --- end to end ----------------------------------------------------------------------------------

SEALED = 2024
SPLITS = Splits(
    train_years=(YEAR, 2020),
    validation_years=(2023,),
    test_years=(SEALED,),
    drift_years=(2025,),
    inner_train_years=(YEAR,),
    inner_validation_years=(2020,),
)
PARAMS = load_params().model_copy(update={"seeds": (0,), "splits": SPLITS})


@dataclass(frozen=True)
class Pipeline:
    """Paths of a pipeline run on synthetic upstream files."""

    raw_dir: Path
    manifest: Path
    reference: Path
    output: Path
    report: Path

    def build(self, params: Params = PARAMS) -> contracts.ContractReport:
        return build.run(
            raw_dir=self.raw_dir,
            manifest_path=self.manifest,
            reference_path=self.reference,
            output_path=self.output,
            report_path=self.report,
            params=params,
        )


def _download(
    tmp_path: Path, mutate: Callable[[dict[str, list[dict[str, str]]]], None] | None = None
) -> Pipeline:
    """Download synthetic upstream files that contain the sealed year, as the real ones do."""
    rows: dict[str, list[dict[str, str]]] = {"collision": [], "vehicle": [], "casualty": []}
    years = ((YEAR, (3, 1, 2)), (2020, (3,)), (2023, (2,)), (SEALED, (2, 2)), (2025, (3,)))
    for year, severities in years:
        for number, severity in enumerate(severities, start=1):
            collision = fx.collision_row(year, number, severity=severity)
            rows["collision"].append(collision)
            rows["vehicle"].append(fx.vehicle_row(collision, 1))
            rows["casualty"].append(fx.casualty_row(collision, 1))
    if mutate is not None:
        mutate(rows)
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
    pipeline = Pipeline(
        raw_dir=tmp_path / "raw",
        manifest=tmp_path / "manifest.json",
        reference=tmp_path / "ras0101_unsealed.csv",
        output=tmp_path / "collisions.parquet",
        report=tmp_path / "contracts.json",
    )
    download.run(
        sources, SPLITS, raw_dir=pipeline.raw_dir, manifest_path=pipeline.manifest, fetch=fetch
    )
    published = fx.reference_bytes(  # DfT's table holds every year, the sealed one included
        {
            YEAR: {"collisions": 3, "fatal": 1, "fsc_unadjusted": 2, "fsc_adjusted": 2.0},
            2020: {"collisions": 1, "fatal": 0, "fsc_unadjusted": 0, "fsc_adjusted": 0.0},
            2023: {"collisions": 1, "fatal": 0, "fsc_unadjusted": 1, "fsc_adjusted": 1.0},
            SEALED: {"collisions": 2, "fatal": 0, "fsc_unadjusted": 2, "fsc_adjusted": 2.0},
            2025: {"collisions": 1, "fatal": 0, "fsc_unadjusted": 0, "fsc_adjusted": 0.0},
        },
    )
    config = reference.load_config().model_copy(
        update={"sha256": hashlib.sha256(published).hexdigest()}
    )
    reference.run(config, SPLITS, pipeline.reference, _fetch(published))
    return pipeline


def test_download_then_build_end_to_end(tmp_path: Path) -> None:
    """Upstream files contain a sealed year; it never reaches disk, the parquet or the report."""
    pipeline = _download(tmp_path)
    assert pipeline.build().ok
    table = pd.read_parquet(pipeline.output)
    assert sorted(table["collision_year"].unique().tolist()) == [YEAR, 2020, 2023, 2025]
    assert SEALED not in set(table["collision_year"])
    assert len(table) == 6
    assert table["in_population"].all()
    stored = pd.read_csv(pipeline.reference)
    assert SEALED not in set(stored["year"])
    payload = json.loads(pipeline.report.read_text(encoding="utf-8"))
    assert str(SEALED) not in payload["years"]
    assert payload["years"][str(YEAR)]["observed"]["fsc_unadjusted"] == 2.0
    assert payload["failures"] == []
    assert not list(tmp_path.glob("*.partial"))


def test_build_refuses_a_stored_reference_that_holds_the_sealed_year(tmp_path: Path) -> None:
    """End to end: a sealed-year row added to the stored totals stops the build before output."""
    pipeline = _download(tmp_path)
    with pipeline.reference.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{SEALED},0,2,2.0,2\n")
    with pytest.raises(ReferenceError, match=rf"outside the unsealed years: \[{SEALED}\]"):
        pipeline.build()
    assert not pipeline.output.exists()
    assert not pipeline.report.exists()


def test_build_reports_feature_column_exclusions_against_the_real_allowlist(
    tmp_path: Path,
) -> None:
    """`run()` passes the repository allowlist; the report says which one it was."""

    def code_light_conditions(rows: dict[str, list[dict[str, str]]]) -> None:
        rows["collision"][0]["light_conditions"] = "9"  # a source of an allowlisted feature

    pipeline = _download(tmp_path, code_light_conditions)
    assert pipeline.build().ok
    payload = json.loads(pipeline.report.read_text(encoding="utf-8"))
    assert payload["years"][str(YEAR)]["population"] == {
        "collisions": 2,
        "self_completion_reports_excluded": 0,
        "not_self_completion_reports": 3,
        "self_report_coded_excluded": 1,
        "self_report_coded_in_feature_columns": 1,
    }
    allowlist = load_allowlist()
    assert "collision.light_conditions" in allowlist.sources()
    assert payload["feature_columns"] == {
        "allowlist_version": allowlist.version,
        "sources_sha256": hashlib.sha256(
            "\n".join(sorted(allowlist.sources())).encode()
        ).hexdigest(),
    }


def test_build_writes_the_report_then_fails_and_removes_a_stale_table(tmp_path: Path) -> None:
    def break_speed_limit(rows: dict[str, list[dict[str, str]]]) -> None:
        rows["collision"][0]["speed_limit"] = "35"

    pipeline = _download(tmp_path, break_speed_limit)
    pipeline.output.write_bytes(b"stale table from an earlier build")
    with pytest.raises(contracts.ContractError, match="speed_limit"):
        pipeline.build()
    payload = json.loads(pipeline.report.read_text(encoding="utf-8"))
    assert [f["column"] for f in payload["failures"]] == ["speed_limit"]
    assert not pipeline.output.exists()


def test_build_refuses_a_manifest_whose_years_differ_from_the_splits(tmp_path: Path) -> None:
    """Defence in depth for the seal: the manifest's years must be exactly the unsealed years."""
    pipeline = _download(tmp_path)
    other = PARAMS.model_copy(
        update={"splits": SPLITS.model_copy(update={"validation_years": (2022,)})}
    )
    with pytest.raises(contracts.ContractError, match="differ from the unsealed years"):
        pipeline.build(other)
    assert not pipeline.report.exists()
