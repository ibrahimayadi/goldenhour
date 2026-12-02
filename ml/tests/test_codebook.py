"""Tests for goldenhour.data.codebook on a small fixture of the data guide."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from openpyxl import Workbook

from goldenhour.data.codebook import (
    CODE_LIST_HEADER,
    CONVERSION_HEADER,
    DEFAULT_GUIDE_PATH,
    LABEL_SEPARATOR,
    UNLABELLED,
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
    ("collision", "road_surface_conditions", 1, "Dry", None),
    ("collision", "road_surface_conditions", 5, "Flood over 3cm. deep", None),
    ("collision", "road_surface_conditions", 6, "Oil or diesel", None),
    ("collision", "carriageway_hazards", 14, "Oil or diesel", None),
    ("vehicle", "vehicle_type", 9, "Car", None),
    ("vehicle", "vehicle_type", 33, "Personal powered transporter", None),
    ("vehicle", "vehicle_type", 90, "Other vehicle", None),
    ("casualty", "car_passenger", 1, "Front seat passenger", None),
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
    # DfT's defect: the road-surface block is named weather_conditions in the conversion sheet.
    ("collision", "weather_conditions", 1, "Dry", "weather_conditions", 1, "Dry"),
    # Same code, new meaning in the 2024 specification (respecified field).
    (
        "collision",
        "weather_conditions",
        5,
        "Flood over 3cm. deep",
        "weather_conditions",
        5,
        "Flood or standing water (over 3mm)",
    ),
    (
        "collision",
        "weather_conditions",
        6,
        "Oil or diesel",
        "carriageway_hazards",
        14,
        "Oil or diesel",
    ),
    (
        "vehicle",
        "vehicle_type",
        90,
        "Other vehicle + free text field",
        "vehicle_type",
        33,
        "Personal Powered Transporter",
    ),
    ("casualty", "car_passenger", "-", "-", "car_passenger", 3, "Pillion passenger"),
]
CONFIG = CodebookConfig(
    code_list_sheet="2024_code_list",
    conversion_sheet="2011_to_2024_conversion",
    column_aliases={"collision": {"enhanced_severity_collision": "enhanced_collision_severity"}},
    conversion_field_corrections={"collision": {"weather_conditions": "road_surface_conditions"}},
    conditional_conversions={"vehicle": {"vehicle_type": ["90"]}},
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


def _read(
    tmp_path: Path,
    config: CodebookConfig = CONFIG,
    code_list: list[tuple[object, ...]] = CODE_LIST,
    conversions: list[tuple[object, ...]] = CONVERSIONS,
    code_list_header: tuple[str, ...] = CODE_LIST_HEADER,
) -> Codebook:
    path = _write_guide(tmp_path / "guide.xlsx", code_list, conversions, code_list_header)
    return read_codebook(path, config)


@pytest.fixture(scope="module")
def shared_codebook(tmp_path_factory: pytest.TempPathFactory) -> Codebook:
    """Module-scoped, so hypothesis examples can share it."""
    return read_codebook(_write_guide(tmp_path_factory.mktemp("guide") / "guide.xlsx"), CONFIG)


@pytest.fixture
def codebook(tmp_path: Path) -> Codebook:
    return _read(tmp_path)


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
    assert len(list(codebook)) == len({(r[0], r[1]) for r in CODE_LIST})


def test_aliases_resolve_csv_names_to_guide_names(codebook: Codebook) -> None:
    spec = codebook.field("collision", "enhanced_severity_collision")
    assert spec.name == "enhanced_collision_severity"
    assert codebook.guide_name("collision", "light_conditions") == "light_conditions"
    assert codebook.guide_name("vehicle", "vehicle_type") == "vehicle_type"


def test_unknown_field_is_an_error(codebook: Codebook) -> None:
    with pytest.raises(UnknownFieldError, match="no_such_column"):
        codebook.field("collision", "no_such_column")


def test_decode_maps_codes_and_surfaces_unknown_and_missing(codebook: Codebook) -> None:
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
    assert decoded.missing == 2


@pytest.mark.parametrize(
    "values",
    [
        pd.Series(["1", "4", None], dtype=object),
        pd.Series(["1", "4", None], dtype="string"),
        pd.Series(["1", "4", None], dtype="str"),
        pd.Series([1, 4, None], dtype="Int64"),
        pd.Series([1.0, 4.0, np.nan], dtype="float64"),
    ],
    ids=["object", "string", "str", "Int64", "float64-nan"],
)
def test_decode_handles_every_dtype(codebook: Codebook, values: pd.Series) -> None:
    """Regression: floats such as 1.0 used to be counted as unknown code '1.0'."""
    decoded = codebook.decode("collision", "light_conditions", values)
    assert decoded.labels.tolist()[:2] == ["Daylight", "Darkness - lights lit"]
    assert dict(decoded.unknown) == {}
    assert decoded.missing == 1


def test_decode_counts_non_integral_numbers_as_unknown(codebook: Codebook) -> None:
    decoded = codebook.decode("collision", "light_conditions", pd.Series([1.5, 4.0]))
    assert dict(decoded.unknown) == {"1.5": 1}


def test_decode_refuses_value_fields(codebook: Codebook) -> None:
    with pytest.raises(NotCategoricalError):
        codebook.decode("collision", "speed_limit", pd.Series(["30"]))


def test_conversions_are_validated_corrected_and_filtered(codebook: Codebook) -> None:
    assert codebook.conversion_map("collision", "junction_detail_historic") == {
        "3": ("junction_detail", "13")
    }
    # The mislabelled block lands on the field it really describes.
    assert codebook.conversion_map("collision", "road_surface_conditions") == {
        "1": ("road_surface_conditions", "1"),
        "5": ("road_surface_conditions", "5"),
        "6": ("carriageway_hazards", "14"),
    }
    assert codebook.conversion_map("collision", "weather_conditions") == {}
    # Conditional and "no counterpart" rows are never applied.
    assert codebook.conversion_map("vehicle", "vehicle_type") == {}
    assert codebook.conversion_map("casualty", "car_passenger") == {}
    assert codebook.respecified_fields() == {("collision", "road_surface_conditions")}


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (
            ("collision", "light_conditions", 8, "x", "light_conditions", 1, "Daylight"),
            "from collision.light_conditions 8",
        ),
        (
            ("collision", "light_conditions", 1, "x", "light_conditions", 8, "y"),
            "to collision.light_conditions 8",
        ),
        (("collision", "light_conditions", "1,2", "x", "light_conditions", 1, "y"), "malformed"),
        (("collision", "light_conditions", None, "x", "light_conditions", 1, "y"), "malformed"),
    ],
)
def test_invalid_conversion_rows_are_rejected(
    tmp_path: Path, row: tuple[object, ...], message: str
) -> None:
    with pytest.raises(GuideFormatError, match=message):
        _read(tmp_path, conversions=[*CONVERSIONS, row])


def test_reviewed_missing_conversion_target_is_accepted(tmp_path: Path) -> None:
    row = ("collision", "light_conditions", 1, "x", "light_conditions", 8, "y")
    config = CONFIG.model_copy(
        update={
            "conversion_targets_missing_from_code_list": {"collision": {"light_conditions": ["8"]}}
        }
    )
    codebook = _read(tmp_path, config, conversions=[*CONVERSIONS, row])
    assert codebook.conversion_map("collision", "light_conditions") == {
        "1": ("light_conditions", "8")
    }


def test_a_dash_in_the_2024_column_is_also_skipped(tmp_path: Path) -> None:
    row = ("collision", "light_conditions", 4, "x", "light_conditions", "-", "-")
    assert (
        _read(tmp_path, conversions=[*CONVERSIONS, row]).conversion_map(
            "collision", "light_conditions"
        )
        == {}
    )


def test_changed_header_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(GuideFormatError, match="header changed"):
        _read(tmp_path, code_list_header=("table", "field", "code", "label", "note"))


def test_missing_sheet_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(GuideFormatError, match="nope"):
        _read(tmp_path, CONFIG.model_copy(update={"conversion_sheet": "nope"}))


def test_unreviewed_label_conflict_is_rejected(tmp_path: Path) -> None:
    rows = [*CODE_LIST, ("collision", "light_conditions", 1, "Night", None)]
    with pytest.raises(GuideFormatError, match="unreviewed labels"):
        _read(tmp_path, code_list=rows)


def test_reviewed_label_conflict_must_match_labels_and_order(tmp_path: Path) -> None:
    rows = [*CODE_LIST, ("collision", "light_conditions", 1, "Night", None)]
    reviewed = {"collision": {"light_conditions": {"1": ["Daylight", "Night"]}}}
    config = CONFIG.model_copy(update={"known_label_conflicts": reviewed})
    spec = _read(tmp_path, config, code_list=rows).field("collision", "light_conditions")
    assert spec.codes["1"] == f"Daylight{LABEL_SEPARATOR}Night"
    assert dict(spec.conflicts) == {"1": ("Daylight", "Night")}
    swapped = {"collision": {"light_conditions": {"1": ["Night", "Daylight"]}}}
    with pytest.raises(GuideFormatError, match="unreviewed labels"):
        _read(
            tmp_path, CONFIG.model_copy(update={"known_label_conflicts": swapped}), code_list=rows
        )
    third = [*rows, ("collision", "light_conditions", 1, "Dusk", None)]
    with pytest.raises(GuideFormatError, match="unreviewed labels"):
        _read(tmp_path, config, code_list=third)


def test_stale_reviewed_conflict_is_rejected(tmp_path: Path) -> None:
    stale = {"collision": {"light_conditions": {"4": ["a", "b"]}}}
    with pytest.raises(GuideFormatError, match="no longer in the guide"):
        _read(tmp_path, CONFIG.model_copy(update={"known_label_conflicts": stale}))


def test_unlabelled_codes_must_be_reviewed(tmp_path: Path) -> None:
    rows = [*CODE_LIST, ("collision", "light_conditions", 9, None, None)]
    with pytest.raises(GuideFormatError, match="without a label"):
        _read(tmp_path, code_list=rows)
    config = CONFIG.model_copy(
        update={"known_unlabelled_codes": {"collision": {"light_conditions": ["9"]}}}
    )
    assert (
        _read(tmp_path, config, code_list=rows).field("collision", "light_conditions").codes["9"]
        == UNLABELLED
    )


@pytest.mark.parametrize(
    ("aliases", "message"),
    [
        ({"collision": {"x": "not_in_guide"}}, "not_in_guide"),
        ({"collision": {"light_conditions": "date"}}, "already has that field"),
        ({"collision": {"a": "date", "b": "date"}}, "two columns to one field"),
    ],
)
def test_bad_aliases_are_rejected(
    tmp_path: Path, aliases: dict[str, dict[str, str]], message: str
) -> None:
    with pytest.raises(GuideFormatError, match=message):
        _read(tmp_path, CONFIG.model_copy(update={"column_aliases": aliases}))


def test_repository_config_is_valid() -> None:
    config = load_config()
    assert config.code_list_sheet == "2024_code_list"
    assert set(config.column_aliases) == {"collision", "casualty"}
    assert config.conversion_field_corrections == {
        "collision": {"weather_conditions": "road_surface_conditions"}
    }


@pytest.mark.skipif(not DEFAULT_GUIDE_PATH.is_file(), reason="needs the downloaded data guide")
def test_the_downloaded_guide_parses_with_the_repository_config() -> None:
    codebook = read_codebook()
    kinds = [spec.kind for spec in codebook if spec.table != "historical_revisions"]
    assert (kinds.count("categorical"), kinds.count("value")) == (65, 37)
    assert len(codebook.conversions) == 94
    assert codebook.conversion_map("collision", "road_surface_conditions")["6"] == (
        "carriageway_hazards",
        "14",
    )
    assert codebook.conversion_map("collision", "weather_conditions") == {}
    assert codebook.field("casualty", "casualty_type").conflicts


@pytest.mark.parametrize("bad", [None, True, 1.5])
def test_normalise_code_rejects_non_codes(bad: object) -> None:
    with pytest.raises(TypeError):
        normalise_code(bad)


@given(st.integers(min_value=-(10**6), max_value=10**6))
def test_normalise_code_agrees_across_representations(code: int) -> None:
    expected = str(code)
    assert (
        normalise_code(code) == normalise_code(str(code)) == normalise_code(float(code)) == expected
    )
    assert normalise_code(f" {code} ") == normalise_code(f"{code}.0") == expected


LABELS = {"1": "Daylight", "4": "Darkness - lights lit", "-1": "Data missing or out of range"}
CELLS = st.one_of(
    st.sampled_from(["1", "4", "-1", "2", "8", "", " 1", "4.0"]),
    st.sampled_from([1, 4, -1, 2, 1.0, 4.0, 2.5]),
    st.none(),
)


@given(values=st.lists(CELLS, max_size=40), as_text=st.booleans())
def test_decode_labels_every_element_correctly(
    shared_codebook: Codebook, values: list[object], as_text: bool
) -> None:
    series = pd.Series(values, dtype=object)
    if as_text:
        series = series.map(lambda v: None if v is None else str(v)).astype("string")
    decoded = shared_codebook.decode("collision", "light_conditions", series)
    assert len(decoded.labels) == len(values)
    expected_unknown: dict[str, int] = {}
    missing = 0
    for cell, label in zip(series.tolist(), decoded.labels.tolist(), strict=True):
        text = None if cell is None or cell is pd.NA else str(cell).strip()
        if not text:
            missing += 1
            assert label is pd.NA
            continue
        code = str(int(float(text))) if float(text).is_integer() else text
        if code in LABELS:
            assert label == LABELS[code]
        else:
            assert label is pd.NA
            expected_unknown[code] = expected_unknown.get(code, 0) + 1
    assert dict(decoded.unknown) == expected_unknown
    assert decoded.missing == missing
