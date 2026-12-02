"""Decode STATS19 coded fields from DfT's official data guide.

No code table is typed by hand: every code and label is read from the data guide workbook (the
``download`` stage fetches and hashes it, see ADR-0005). Two sheets are used:

* the **code list** (``2024_code_list``): one row per code of each field. A field whose every row
  has a code is *categorical*. A field with a row that has no code, or a format description such
  as ``(DD/MM/YYYY)`` or ``1 to 9999``, holds *values*; its coded rows (for example ``-1`` "Data
  missing or out of range") are sentinels.
* the **conversion** sheet (``2011_to_2024_conversion``): how codes of the 2011 STATS19
  specification map onto the 2024 specification.

The guide has defects (ADR-0009). Each one is handled by an explicit, reviewed entry in
``ml/configs/codebook.yaml``, and anything new fails parsing, so a change in DfT's guide is never
absorbed silently:

* label conflicts (one code, two labels) must match the reviewed labels exactly;
* coded rows without a label must be listed;
* every conversion row must use codes that exist in the code list of its fields; a mislabelled
  block is corrected by name; conversions that depend on free text are never applied.

**Labels and specifications.** Labels are those of the code list. For a few fields DfT recoded the
same column in the 2024 specification (:meth:`Codebook.respecified_fields`), and the code list does
not always give the 2024 meaning. Decoded labels of those fields are therefore for validation and
exploration only; models use codes, harmonised per specification in M2.

Decoding never drops a value: codes missing from the guide are counted as unknown and blank cells
as missing, so the data contracts can fail on them.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import pandas as pd
import yaml
from openpyxl import load_workbook
from pydantic import BaseModel, ConfigDict, Field

from goldenhour.params import DEFAULT_PARAMS_PATH

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "codebook.yaml"
DEFAULT_GUIDE_PATH = REPO_ROOT / "data" / "raw" / "data-guide.xlsx"

CODE_LIST_HEADER = ("table", "field name", "code/format", "label", "note")
CONVERSION_HEADER = (
    "table",
    "2011 format variable",
    "2011 format value",
    "2011 format label",
    "2024 format variable",
    "2024 format value",
    "2024 format label",
)
NO_COUNTERPART = "-"
"""Conversion-sheet marker for a category that has no counterpart in the other specification."""
LABEL_SEPARATOR = " / "
"""Joins the reviewed labels of a conflicting code, so the ambiguity stays visible."""
UNLABELLED = "(no label in the data guide)"
_INTEGER = re.compile(r"-?\d+")
_IDENTIFIER = re.compile(r"[A-Za-z0-9_]+")
"""A guide string is a code if it is an integer or an identifier (e.g. ONS code ``E06000001``)."""

FieldKind = Literal["categorical", "value"]
TableCodes = dict[str, dict[str, list[str]]]
"""table -> field -> codes."""


class GuideFormatError(ValueError):
    """The data guide does not have the structure, or the defects, this module expects."""


class UnknownFieldError(KeyError):
    """A column has no entry in the data guide."""


class NotCategoricalError(ValueError):
    """Decoding was requested for a field that holds values rather than codes."""


class CodebookConfig(BaseModel):
    """How to read the guide (``ml/configs/codebook.yaml``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code_list_sheet: str = Field(min_length=1)
    conversion_sheet: str = Field(min_length=1)
    column_aliases: dict[str, dict[str, str]] = Field(default_factory=dict)
    known_label_conflicts: dict[str, dict[str, dict[str, list[str]]]] = Field(default_factory=dict)
    """table -> field -> code -> its labels, in guide order."""
    known_unlabelled_codes: TableCodes = Field(default_factory=dict)
    conversion_field_corrections: dict[str, dict[str, str]] = Field(default_factory=dict)
    """table -> field named by the conversion sheet -> the field its rows really describe."""
    conditional_conversions: TableCodes = Field(default_factory=dict)
    """table -> historic field -> codes whose mapping depends on data DfT does not publish."""
    conversion_targets_missing_from_code_list: TableCodes = Field(default_factory=dict)


@dataclass(frozen=True)
class FieldSpec:
    """Everything the guide says about one field of one table."""

    table: str
    name: str
    kind: FieldKind
    codes: Mapping[str, str] = field(default_factory=dict)
    """Code -> label. For a value field these are its sentinel codes."""
    formats: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    conflicts: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    """Codes the guide lists with more than one label (reviewed); their label joins them."""


@dataclass(frozen=True)
class Conversion:
    """One 2011-specification code and the 2024-specification code it maps to."""

    table: str
    historic_field: str
    historic_code: str
    historic_label: str
    field: str
    code: str
    label: str


@dataclass(frozen=True)
class Decoded:
    """Labels aligned with the input, plus counts of what could not be decoded."""

    labels: pd.Series
    unknown: Mapping[str, int]
    """Count of each value that is not a code of the field."""
    missing: int
    """Blank or missing cells (STATS19 codes "missing" as -1, so these are anomalies too)."""


def normalise_code(value: object) -> str:
    """Return the canonical string form of a code as found in the guide or in a CSV.

    Integers and integral floats become their decimal form (``3``, ``3.0``, ``"3.0"`` and ``" 3 "``
    all become ``"3"``). Other strings are stripped.

    Args:
        value: A code from the guide workbook or a CSV cell.

    Returns:
        Canonical code string.

    Raises:
        TypeError: For values that cannot be a code (``None``, booleans, non-integral numbers).
    """
    if isinstance(value, bool) or value is None:
        raise TypeError(f"not a code: {value!r}")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not value.is_integer():
            raise TypeError(f"not a code: {value!r}")
        return str(int(value))
    text = str(value).strip()
    if _INTEGER.fullmatch(text):
        return str(int(text))
    if re.fullmatch(r"-?\d+\.0+", text):
        return str(int(float(text)))
    return text


def _is_code(value: object) -> bool:
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return value.is_integer()
    text = str(value).strip()
    return bool(_INTEGER.fullmatch(text) or _IDENTIFIER.fullmatch(text))


class Codebook:
    """Codes and labels of every STATS19 field, read from the data guide."""

    def __init__(
        self,
        fields: Mapping[tuple[str, str], FieldSpec],
        conversions: tuple[Conversion, ...],
        aliases: Mapping[str, Mapping[str, str]],
    ) -> None:
        """Build a codebook; use :func:`read_codebook` to parse one from the guide."""
        self._fields = MappingProxyType(dict(fields))
        self.conversions = conversions
        self._aliases = MappingProxyType({t: MappingProxyType(dict(a)) for t, a in aliases.items()})

    def __iter__(self) -> Iterator[FieldSpec]:
        """Iterate over every field of every table."""
        return iter(self._fields.values())

    def guide_name(self, table: str, column: str) -> str:
        """Return the guide's name for a CSV column (they differ for a few columns).

        Args:
            table: Table name.
            column: CSV column name.

        Returns:
            The field name used by the guide.
        """
        aliases = self._aliases.get(table)
        return aliases.get(column, column) if aliases is not None else column

    def field(self, table: str, column: str) -> FieldSpec:
        """Return the guide entry for a CSV column.

        Raises:
            UnknownFieldError: If the guide has no such field.
        """
        key = (table, self.guide_name(table, column))
        try:
            return self._fields[key]
        except KeyError:
            raise UnknownFieldError(f"{table}.{column} is not in the data guide") from None

    def decode(self, table: str, column: str, values: pd.Series) -> Decoded:
        """Map codes to labels for a categorical column.

        Args:
            table: Table name.
            column: CSV column name.
            values: Raw codes, of any dtype (text, integers, floats with NaN).

        Returns:
            Labels aligned with ``values`` (missing where the value is blank, missing or unknown),
            the count of each unknown value, and the number of blank or missing cells.

        Raises:
            NotCategoricalError: If the field holds values rather than codes.
        """
        spec = self.field(table, column)
        if spec.kind != "categorical":
            raise NotCategoricalError(f"{table}.{column} holds values, not codes")
        codes = values.astype(object).map(_code_or_na).astype("string")
        labels = codes.map(dict(spec.codes)).astype("string")
        unknown = codes[codes.notna() & labels.isna()].value_counts()
        return Decoded(
            labels=labels,
            unknown={str(k): int(v) for k, v in unknown.items()},
            missing=int(codes.isna().sum()),
        )

    def conversion_map(self, table: str, historic_field: str) -> dict[str, tuple[str, str]]:
        """Return the applicable conversions of one historic field.

        Args:
            table: Table name.
            historic_field: Field as recorded under the 2011 specification.

        Returns:
            ``{2011 code: (2024 field, 2024 code)}``; conditional conversions are not included.
        """
        return {
            c.historic_code: (c.field, c.code)
            for c in self.conversions
            if c.table == table and c.historic_field == historic_field
        }

    def respecified_fields(self) -> set[tuple[str, str]]:
        """Fields whose own column was recoded between the 2011 and 2024 specifications.

        For these, a code can mean different things depending on the specification a row was
        recorded under, and the code list's label is not always the 2024 one.
        """
        return {
            (c.table, c.field)
            for c in self.conversions
            if c.historic_field == c.field
            and (c.historic_code != c.code or c.historic_label != c.label)
        }


def _code_or_na(value: object) -> object:
    if value is None or value is pd.NA or (isinstance(value, float) and value != value):
        return pd.NA
    if isinstance(value, str) and not value.strip():
        return pd.NA
    try:
        return normalise_code(value)
    except TypeError:  # e.g. 1.5: not a code; counted as unknown
        return str(value)


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> CodebookConfig:
    """Load ``codebook.yaml``.

    Args:
        path: Location of the configuration.

    Returns:
        The validated configuration.
    """
    with path.open(encoding="utf-8") as handle:
        return CodebookConfig.model_validate(yaml.safe_load(handle))


def _sheets(path: Path, config: CodebookConfig) -> dict[str, list[tuple[object, ...]]]:
    """Read both sheets in one pass over the workbook, checking their headers."""
    expected = {
        config.code_list_sheet: CODE_LIST_HEADER,
        config.conversion_sheet: CONVERSION_HEADER,
    }
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheets: dict[str, list[tuple[object, ...]]] = {}
        for sheet, header in expected.items():
            if sheet not in workbook.sheetnames:
                raise GuideFormatError(f"sheet {sheet!r} not found; sheets: {workbook.sheetnames}")
            rows = list(workbook[sheet].iter_rows(values_only=True))
            if not rows or tuple(rows[0][: len(header)]) != header:
                raise GuideFormatError(
                    f"sheet {sheet!r} header changed: {rows[0] if rows else None}"
                )
            sheets[sheet] = [
                row[: len(header)] for row in rows[1:] if any(cell is not None for cell in row)
            ]
    finally:
        workbook.close()
    return sheets


def _text(value: object) -> str:
    return "" if value is None else str(value).strip()


def _parse_fields(
    rows: list[tuple[object, ...]], config: CodebookConfig
) -> dict[tuple[str, str], FieldSpec]:
    entries: dict[tuple[str, str], list[tuple[object, str, str]]] = {}
    for table, name, code, label, note in rows:
        entries.setdefault((_text(table), _text(name)), []).append(
            (code, _text(label), _text(note))
        )
    fields: dict[tuple[str, str], FieldSpec] = {}
    for (table, name), field_rows in entries.items():
        labels: dict[str, list[str]] = {}
        formats: list[str] = []
        for code, label, _note in field_rows:
            if _is_code(code):
                seen = labels.setdefault(normalise_code(code), [])
                if label not in seen:
                    seen.append(label)
            elif code is not None:
                formats.append(_text(code))
        conflicts = {code: tuple(found) for code, found in labels.items() if len(found) > 1}
        reviewed = config.known_label_conflicts.get(table, {}).get(name, {})
        unexpected = {
            code: found for code, found in conflicts.items() if list(found) != reviewed.get(code)
        }
        if unexpected:
            raise GuideFormatError(
                f"{table}.{name}: codes with unreviewed labels {unexpected}; review them and "
                "list the exact labels under known_label_conflicts in codebook.yaml"
            )
        unlabelled = sorted(code for code, found in labels.items() if found == [""])
        accepted = set(config.known_unlabelled_codes.get(table, {}).get(name, []))
        if set(unlabelled) != accepted:
            raise GuideFormatError(
                f"{table}.{name}: coded rows without a label {unlabelled}, "
                f"reviewed {sorted(accepted)}"
            )
        fields[(table, name)] = FieldSpec(
            table=table,
            name=name,
            kind="categorical" if all(_is_code(c) for c, _l, _n in field_rows) else "value",
            codes=MappingProxyType(
                {
                    code: LABEL_SEPARATOR.join(found) if found != [""] else UNLABELLED
                    for code, found in labels.items()
                }
            ),
            formats=tuple(formats),
            notes=tuple(note for _code, _label, note in field_rows if note),
            conflicts=MappingProxyType(conflicts),
        )
    return fields


def _parse_conversions(
    rows: list[tuple[object, ...]],
    fields: Mapping[tuple[str, str], FieldSpec],
    config: CodebookConfig,
) -> tuple[Conversion, ...]:
    conversions: list[Conversion] = []
    skipped = 0
    for (
        table_cell,
        old_field_cell,
        old_code,
        old_label,
        new_field_cell,
        new_code,
        new_label,
    ) in rows:
        table = _text(table_cell)
        named = _text(old_field_cell)
        old_field = config.conversion_field_corrections.get(table, {}).get(named, named)
        new_field = _text(new_field_cell)
        if new_field == named:
            new_field = old_field
        if NO_COUNTERPART in (_text(old_code), _text(new_code)):
            skipped += 1
            continue
        if not (_is_code(old_code) and _is_code(new_code)):
            raise GuideFormatError(
                f"conversion row with a malformed code: {old_code!r} -> {new_code!r}"
            )
        old, new = normalise_code(old_code), normalise_code(new_code)
        if old in config.conditional_conversions.get(table, {}).get(old_field, []):
            skipped += 1
            continue
        old_codes = fields.get((table, old_field))
        if old_codes is None or old not in old_codes.codes:
            raise GuideFormatError(
                f"conversion from {table}.{old_field} {old}: not in the code list"
            )
        target = fields.get((table, new_field))
        missing_ok = config.conversion_targets_missing_from_code_list.get(table, {}).get(
            new_field, []
        )
        if target is None or (new not in target.codes and new not in missing_ok):
            raise GuideFormatError(f"conversion to {table}.{new_field} {new}: not in the code list")
        conversions.append(
            Conversion(table, old_field, old, _text(old_label), new_field, new, _text(new_label))
        )
    logger.info(
        "Conversions: %d used, %d without counterpart or conditional", len(conversions), skipped
    )
    return tuple(conversions)


def _check_aliases(fields: Mapping[tuple[str, str], FieldSpec], config: CodebookConfig) -> None:
    for table, aliases in config.column_aliases.items():
        targets = list(aliases.values())
        if len(set(targets)) != len(targets):
            raise GuideFormatError(f"aliases of {table} map two columns to one field: {targets}")
        for column, guide_name in aliases.items():
            if (table, guide_name) not in fields:
                raise GuideFormatError(f"alias {table}.{column} -> {guide_name}: not in the guide")
            if (table, column) in fields:
                raise GuideFormatError(f"alias {table}.{column}: the guide already has that field")


def _check_reviews_are_current(
    fields: Mapping[tuple[str, str], FieldSpec], config: CodebookConfig
) -> None:
    for table, by_field in config.known_label_conflicts.items():
        for name, codes in by_field.items():
            spec = fields.get((table, name))
            stale = set(codes) - set(spec.conflicts if spec is not None else {})
            if stale:
                raise GuideFormatError(
                    f"known_label_conflicts {table}.{name} {sorted(stale)}: no longer in the guide"
                )


def read_codebook(
    path: Path = DEFAULT_GUIDE_PATH, config: CodebookConfig | None = None
) -> Codebook:
    """Parse the data guide workbook into a :class:`Codebook`.

    Args:
        path: The data guide ``.xlsx``.
        config: Sheet names, aliases and reviewed guide defects (defaults to ``codebook.yaml``).

    Returns:
        The parsed codebook.

    Raises:
        GuideFormatError: If a sheet or header is missing, an alias is wrong, or the guide has a
            defect that ``codebook.yaml`` does not list exactly (so changes are never absorbed).
    """
    if config is None:
        config = load_config()
    sheets = _sheets(path, config)
    fields = _parse_fields(sheets[config.code_list_sheet], config)
    _check_reviews_are_current(fields, config)
    _check_aliases(fields, config)
    conversions = _parse_conversions(sheets[config.conversion_sheet], fields, config)
    logger.info("Codebook: %d fields, %d conversions from %s", len(fields), len(conversions), path)
    return Codebook(fields, conversions, config.column_aliases)
