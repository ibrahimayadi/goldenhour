"""Tests for DfT's adoption table of injury-based reporting (goldenhour.data.reporting_systems)."""

from __future__ import annotations

import contextlib
import hashlib
import io
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import BinaryIO

import pandas as pd
import pytest

import stats19_fixtures as fx
from goldenhour.data import reporting_systems as rs
from goldenhour.data.codebook import DEFAULT_GUIDE_PATH, Codebook, read_codebook

HEADER = ("Police Force", "System Used", "Adoption Date")
PAGE = """<html><body><p>Intro &amp; text</p>
<table><thead><tr><th>Injury</th><th>Severity</th></tr></thead><tbody>
<tr><td>Deceased</td><td>Killed</td></tr></tbody></table>
<table><thead><tr><th>Police Force</th><th>System Used</th><th>Adoption Date</th></tr></thead>
<tbody>
<tr><td>Alpha Police Service</td><td><abbr title="x">CRASH</abbr></td><td>November 2015</td></tr>
<tr><td>Beta</td><td>Other</td><td>March
 2021</td></tr>
</tbody></table></body></html>"""


def _config(sha256: str = "0" * 64, **update: object) -> rs.ReportingSystemsConfig:
    values: dict[str, object] = {
        "url": "https://example.test/guide",
        "verified_on": "2026-12-03",
        "header": HEADER,
        "sha256": sha256,
        "force_aliases": {"Alpha Police Service": "Alpha"},
        "merged_forces": {"Old Alpha": "Alpha"},
        "not_adopted": ["Gamma"],
    }
    values.update(update)
    return rs.ReportingSystemsConfig.model_validate(values)


def test_parse_finds_the_table_by_its_header() -> None:
    table = rs.parse_table(PAGE, HEADER)
    assert table.to_dict(orient="records") == [
        {"force": "Alpha Police Service", "system": "CRASH", "adopted": "2015-11"},
        {"force": "Beta", "system": "Other", "adopted": "2021-03"},
    ]


@pytest.mark.parametrize(
    ("page", "message"),
    [
        (PAGE.replace("Police Force", "Force"), "expected one table"),
        (PAGE.replace("November 2015", "Late 2015"), "unreadable adoption dates"),
        (PAGE.replace("<td>Other</td>", ""), "malformed rows"),
        (PAGE.replace("Beta", "Alpha Police Service"), "listed twice"),
    ],
)
def test_parse_fails_closed(page: str, message: str) -> None:
    with pytest.raises(rs.ReportingSystemsError, match=message):
        rs.parse_table(page, HEADER)


def test_the_parsed_table_is_pinned(tmp_path: Path) -> None:
    @contextlib.contextmanager
    def fetch(url: str) -> Iterator[BinaryIO]:
        yield io.BytesIO(PAGE.encode("utf-8"))

    with pytest.raises(rs.ReportingSystemsError, match="changed"):
        rs.fetch_table(_config(), tmp_path / "t.csv", fetch)
    pinned = hashlib.sha256(rs.canonical_csv(rs.parse_table(PAGE, HEADER))).hexdigest()
    rs.fetch_table(_config(pinned), tmp_path / "t.csv", fetch)
    assert rs.read_table(_config(pinned), tmp_path / "t.csv")["adopted"].tolist() == [
        "2015-11",
        "2021-03",
    ]
    # A hand edit of the saved table is refused: reviewed overrides belong in the config.
    edited = (tmp_path / "t.csv").read_text(encoding="utf-8").replace("2021-03", "2022-01")
    (tmp_path / "t.csv").write_bytes(edited.encode("utf-8"))
    with pytest.raises(rs.ReportingSystemsError, match="does not match the pinned table"):
        rs.read_table(_config(pinned), tmp_path / "t.csv")


def _codebook(tmp_path: Path, labels: dict[int, str]) -> Codebook:
    """The fixture guide, with these police_force codes and labels."""
    path = fx.write_guide(tmp_path / "guide.xlsx", {("collision", "police_force"): labels})
    return read_codebook(path)


def test_every_force_code_is_mapped_by_name_alias_or_merger(tmp_path: Path) -> None:
    codebook = _codebook(tmp_path, {1: "Alpha", 2: "Beta", 3: "Gamma", 9: "Old Alpha"})
    adoption = rs.adoption_by_force_code(rs.parse_table(PAGE, HEADER), codebook, _config())
    assert adoption == {
        "1": ("Alpha", date(2015, 11, 1)),
        "2": ("Beta", date(2021, 3, 1)),
        "3": ("Gamma", None),
        "9": ("Alpha", date(2015, 11, 1)),
    }


def test_an_unaccounted_force_fails(tmp_path: Path) -> None:
    table = rs.parse_table(PAGE, HEADER)
    codebook = _codebook(tmp_path, {1: "Alpha", 2: "Beta", 3: "Gamma", 4: "Delta"})
    with pytest.raises(rs.ReportingSystemsError, match="Delta"):
        rs.adoption_by_force_code(table, codebook, _config())
    no_alias = _config(force_aliases={})
    codebook = _codebook(tmp_path, {1: "Alpha", 2: "Beta", 3: "Gamma"})
    with pytest.raises(rs.ReportingSystemsError, match="Alpha Police Service"):
        rs.adoption_by_force_code(table, codebook, no_alias)


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"force_aliases": {"Alpha Police Service": "Beta"}}, "same force"),
        ({"not_adopted": ["Gamma", "Beta"]}, "both in Table 2 and not adopted"),
    ],
)
def test_inconsistent_configs_fail(tmp_path: Path, update: dict[str, object], message: str) -> None:
    codebook = _codebook(tmp_path, {1: "Alpha", 2: "Beta", 3: "Gamma"})
    with pytest.raises(rs.ReportingSystemsError, match=message):
        rs.adoption_by_force_code(rs.parse_table(PAGE, HEADER), codebook, _config(**update))


def test_former_forces_take_their_successor_s_code(tmp_path: Path) -> None:
    codebook = _codebook(tmp_path, {1: "Alpha", 2: "Beta", 3: "Gamma", 9: "Old Alpha"})
    codes = rs.harmonised_force_codes(codebook, _config())
    assert codes == {"1": "1", "2": "2", "3": "3", "9": "1"}


def test_harmonisation_fails_on_an_unknown_successor_or_a_shared_label(tmp_path: Path) -> None:
    codebook = _codebook(tmp_path, {1: "Alpha", 2: "Beta"})
    with pytest.raises(rs.ReportingSystemsError, match="Delta"):
        rs.harmonised_force_codes(codebook, _config(merged_forces={"Old Alpha": "Delta"}))
    shared = _codebook(tmp_path, {1: "Alpha", 2: "Alpha"})
    with pytest.raises(rs.ReportingSystemsError, match="share a label"):
        rs.harmonised_force_codes(shared, _config())


def test_no_date_can_be_overridden_in_the_config() -> None:
    """DfT's Table 2 is used as published (decision J): the config has no override field."""
    assert set(rs.ReportingSystemsConfig.model_fields) == {
        "url",
        "verified_on",
        "header",
        "sha256",
        "force_aliases",
        "merged_forces",
        "not_adopted",
    }
    with pytest.raises(ValueError, match="overrides"):
        _config(overrides={"Sussex": "2019-06"})


def test_a_force_code_without_a_regime_fails() -> None:
    collisions = pd.DataFrame({"police_force": ["1", "7"], "date": ["01/01/2021"] * 2})
    with pytest.raises(rs.ReportingSystemsError, match="7"):
        rs.injury_based_period(collisions, {"1": ("Alpha", None)})
    assert not rs.injury_based_period(collisions.iloc[:1], {"1": ("Alpha", None)}).any()


def test_injury_based_period_starts_on_the_first_day_of_the_month() -> None:
    adoption = {"1": ("Alpha", date(2021, 3, 1)), "3": ("Gamma", None)}
    collisions = pd.DataFrame(
        {
            "police_force": ["1", "1", "1", "3"],
            "date": ["28/02/2021", "01/03/2021", "15/06/2022", "01/01/2023"],
        }
    )
    assert rs.injury_based_period(collisions, adoption).tolist() == [False, True, True, False]


@pytest.mark.skipif(not DEFAULT_GUIDE_PATH.is_file(), reason="needs the downloaded data guide")
@pytest.mark.skipif(not rs.DEFAULT_TABLE_PATH.is_file(), reason="needs the reporting_systems stage")
def test_the_real_table_maps_every_force_of_the_real_guide() -> None:
    config = rs.load_config()
    adoption = rs.adoption_by_force_code(rs.read_table(config), read_codebook(), config)
    assert len({force for force, _ in adoption.values()}) == 44, "DfT: 44 forces"
    assert sum(start is not None for _, start in set(adoption.values())) == 39
    assert adoption["1"] == ("Metropolitan Police", date(2015, 11, 1))
    assert {adoption[str(code)][0] for code in range(91, 100)} == {"Police Scotland"}
    codes = rs.harmonised_force_codes(read_codebook(), config)
    assert {code: codes[code] for code in map(str, range(91, 100))} == dict.fromkeys(
        map(str, range(91, 100)), "99"
    )
    assert all(codes[code] == code for code in codes if not 91 <= int(code) <= 98)


def test_repository_config_is_valid() -> None:
    config = rs.load_config()
    assert config.header == HEADER
    assert len(config.not_adopted) == 5
