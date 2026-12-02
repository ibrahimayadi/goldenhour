"""Tests for goldenhour.data.codebook on a small fixture of the data guide."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from openpyxl import Workbook

from goldenhour.data.codebook import (
    CODE_LIST_HEADER,
    CONVERSION_HEADER,
    DEFAULT_GUIDE_PATH,
    Codebook,
    CodebookConfig,
    GuideFormatError,
    NotCategoricalError,
    UnknownFieldError,
    load_config,
    normalise_code,
    read_codebook,
)

CODE_LIST = [
    ("collision", "collision_index", None, None, "unique value for each collision"),
    ("collision", "date", "(DD/MM/YYYY)", None, None),
    ("collision", "speed_limit", None, None, "20,30,40,50,60,70 are the only valid speed limits"),
    ("collision", "speed_limit", -1, "Data missing or out of range", None),
    ("collision", "speed_limit", 99, "unknown (self reported)", None),
    ("collision", "light_conditions", 1, "Daylight", None),
    ("collision", "light_conditions", 4, "Darkness - lights lit", None),
    ("collision", "light_conditions", -1, "Data missing or out of range", None),
    ("collision", "local_authority_ons_district", "E06000001", "Hartlepool", None),
    ("collision", "local_authority_ons_district", "-1", "Data missing or out of range", None),
    ("collision", "first_road_number", "1 to 9999", "Number range", None),
    ("collision", "first_road_number", 0, "first_road_class is C or Unclassified", None),
    ("collision", "enhanced_collision_severity", 1, "Fatal", "introduced in 2023"),
    ("collision", "enhanced_collision_severity", 5, "Very Serious", None),
    ("collision", "junction_detail_historic", 3, "T or staggered junction", None),
    ("collision", "junction_detail", 13, "T or staggered junction", None),
]
CONVERSIONS = [
    (
        "collision",
        "junction_detail_historic",
        3,
        "T, Y or staggered junction",
        "junction_detail",
        13,
        "T or staggered junction",
    ),
]
CONFIG = CodebookConfig(
    code_list_sheet="2024_code_list",
    conversion_sheet="2011_to_2024_conversion",
    column_aliases={"collision": {"enhanced_severity_collision": "enhanced_collision_severity"}},
)


def _write_guide(
    path: Path,
    code_list: list[tuple[object, ...]] = CODE_LIST,
    conversions: list[tuple[object, ...]] = CONVERSIONS,
    code_list_header: tuple[str, ...] = CODE_LIST_HEADER,
) -> Path:
    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = "2024_code_list"
    sheet.append(code_list_header)
    for row in code_list:
        sheet.append(row)
    sheet.append((None, None, None, None, None))  # trailing blank row, as Excel files often have
    conversion = workbook.create_sheet("2011_to_2024_conversion")
    conversion.append(CONVERSION_HEADER)
    for row in conversions:
        conversion.append(row)
    workbook.save(path)
    return path


@pytest.fixture(scope="module")
def shared_codebook(tmp_path_factory: pytest.TempPathFactory) -> Codebook:
    """Module-scoped, so hypothesis examples can share it."""
    return read_codebook(_write_guide(tmp_path_factory.mktemp("guide") / "guide.xlsx"), CONFIG)


@pytest.fixture
def codebook(tmp_path: Path) -> Codebook:
    return read_codebook(_write_guide(tmp_path / "guide.xlsx"), CONFIG)


def test_fields_are_classified_from_the_guide(codebook: Codebook) -> None:
    light = codebook.field("collision", "light_conditions")
    assert light.kind == "categorical"
    assert dict(light.codes) == {
        "1": "Daylight",
        "4": "Darkness - lights lit",
        "-1": "Data missing or out of range",
    }
    speed = codebook.field("collision", "speed_limit")
    assert speed.kind == "value"
    assert dict(speed.codes) == {
        "-1": "Data missing or out of range",
        "99": "unknown (self reported)",
    }
    assert codebook.field("collision", "date").formats == ("(DD/MM/YYYY)",)
    assert codebook.field("collision", "first_road_number").kind == "value"
    assert codebook.field("collision", "collision_index").kind == "value"
    ons = codebook.field("collision", "local_authority_ons_district")
    assert ons.kind == "categorical"
    assert dict(ons.codes) == {"E06000001": "Hartlepool", "-1": "Data missing or out of range"}


def test_aliases_resolve_csv_names_to_guide_names(codebook: Codebook) -> None:
    spec = codebook.field("collision", "enhanced_severity_collision")
    assert spec.name == "enhanced_collision_severity"
    assert codebook.guide_name("collision", "light_conditions") == "light_conditions"


def test_unknown_field_is_an_error(codebook: Codebook) -> None:
    with pytest.raises(UnknownFieldError, match="no_such_column"):
        codebook.field("collision", "no_such_column")


def test_decode_maps_codes_and_surfaces_unknown_ones(codebook: Codebook) -> None:
    raw = pd.Series(["1", "4", " 4 ", "-1", "7", "", None, "7", "9"], index=range(10, 19))
    decoded = codebook.decode("collision", "light_conditions", raw)
    assert list(decoded.labels.index) == list(raw.index)
    assert decoded.labels.tolist()[:4] == [
        "Daylight",
        "Darkness - lights lit",
        "Darkness - lights lit",
        "Data missing or out of range",
    ]
    assert decoded.labels.iloc[4:].isna().all()
    assert dict(decoded.unknown) == {"7": 2, "9": 1}


def test_decode_refuses_value_fields(codebook: Codebook) -> None:
    with pytest.raises(NotCategoricalError):
        codebook.decode("collision", "speed_limit", pd.Series(["30"]))


def test_conversions_map_2011_codes_to_2024_codes(codebook: Codebook) -> None:
    assert codebook.conversion_map("collision", "junction_detail_historic") == {
        "3": ("junction_detail", "13")
    }
    assert codebook.conversion_map("collision", "light_conditions") == {}


def test_changed_header_is_rejected(tmp_path: Path) -> None:
    path = _write_guide(
        tmp_path / "g.xlsx", code_list_header=("table", "field", "code", "label", "note")
    )
    with pytest.raises(GuideFormatError, match="header changed"):
        read_codebook(path, CONFIG)


def test_missing_sheet_is_rejected(tmp_path: Path) -> None:
    path = _write_guide(tmp_path / "g.xlsx")
    config = CONFIG.model_copy(update={"conversion_sheet": "nope"})
    with pytest.raises(GuideFormatError, match="nope"):
        read_codebook(path, config)


def test_unreviewed_label_conflict_is_rejected(tmp_path: Path) -> None:
    rows = [*CODE_LIST, ("collision", "light_conditions", 1, "Night", None)]
    with pytest.raises(GuideFormatError, match="more than one label"):
        read_codebook(_write_guide(tmp_path / "g.xlsx", code_list=rows), CONFIG)


def test_reviewed_label_conflict_keeps_both_labels(tmp_path: Path) -> None:
    rows = [
        *CODE_LIST,
        ("collision", "light_conditions", 1, "Night", None),
        ("collision", "light_conditions", 1, "Daylight", None),
    ]
    config = CONFIG.model_copy(
        update={"known_label_conflicts": {"collision": {"light_conditions": ["1"]}}}
    )
    spec = read_codebook(_write_guide(tmp_path / "g.xlsx", code_list=rows), config).field(
        "collision", "light_conditions"
    )
    assert spec.codes["1"] == "Daylight / Night"
    assert dict(spec.conflicts) == {"1": ("Daylight", "Night")}


def test_stale_reviewed_conflict_is_rejected(tmp_path: Path) -> None:
    config = CONFIG.model_copy(
        update={"known_label_conflicts": {"collision": {"light_conditions": ["4"]}}}
    )
    with pytest.raises(GuideFormatError, match="no longer in the guide"):
        read_codebook(_write_guide(tmp_path / "g.xlsx"), config)


def test_conversion_rows_without_a_counterpart_are_skipped(tmp_path: Path) -> None:
    rows = [
        *CONVERSIONS,
        ("casualty", "car_passenger", "-", "-", "car_passenger", 3, "Pillion passenger"),
    ]
    codebook = read_codebook(_write_guide(tmp_path / "g.xlsx", conversions=rows), CONFIG)
    assert codebook.conversion_map("casualty", "car_passenger") == {}
    assert len(codebook.conversions) == 1


def test_alias_to_a_missing_field_is_rejected(tmp_path: Path) -> None:
    config = CONFIG.model_copy(update={"column_aliases": {"collision": {"x": "not_in_guide"}}})
    with pytest.raises(GuideFormatError, match="not_in_guide"):
        read_codebook(_write_guide(tmp_path / "g.xlsx"), config)


def test_repository_config_is_valid() -> None:
    config = load_config()
    assert config.code_list_sheet == "2024_code_list"
    assert set(config.column_aliases) == {"collision", "casualty"}


@pytest.mark.skipif(not DEFAULT_GUIDE_PATH.is_file(), reason="needs the downloaded data guide")
def test_the_downloaded_guide_parses_with_the_repository_config() -> None:  # pragma: no cover
    codebook = read_codebook()
    assert codebook.field("collision", "light_conditions").kind == "categorical"
    assert codebook.field("collision", "speed_limit").kind == "value"
    assert codebook.field("casualty", "casualty_type").conflicts


@pytest.mark.parametrize("bad", [None, True, 1.5])
def test_normalise_code_rejects_non_codes(bad: object) -> None:
    with pytest.raises(TypeError):
        normalise_code(bad)


@given(st.integers(min_value=-(10**6), max_value=10**6))
def test_normalise_code_agrees_across_representations(code: int) -> None:
    assert (
        normalise_code(code)
        == normalise_code(str(code))
        == normalise_code(float(code))
        == str(code)
    )
    assert normalise_code(f" {code} ") == str(code)


@given(
    st.lists(
        st.one_of(st.sampled_from(["1", "4", "-1", "2", "8", "", " 1"]), st.none()), max_size=40
    )
)
def test_decode_never_drops_or_invents_values(
    shared_codebook: Codebook, values: list[str | None]
) -> None:
    codebook = shared_codebook
    decoded = codebook.decode("collision", "light_conditions", pd.Series(values, dtype="object"))
    assert len(decoded.labels) == len(values)
    known = {"1", "4", "-1"}
    stripped = [v.strip() if v is not None else "" for v in values]
    assert int(decoded.labels.notna().sum()) == sum(v in known for v in stripped)
    expected_unknown: dict[str, int] = {}
    for v in stripped:
        if v and v not in known:
            expected_unknown[v] = expected_unknown.get(v, 0) + 1
    assert dict(decoded.unknown) == expected_unknown
