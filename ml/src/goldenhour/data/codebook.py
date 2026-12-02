"""Decode STATS19 coded fields from DfT's official data guide.

No code table is typed by hand: every code and label is read from the data guide workbook that the
``download`` stage fetched and hashed. Two sheets are used:

* the **code list** (``2024_code_list``): one row per code of each field. A field whose every row
  has a code is *categorical*. A field with a row that has no code, or a format description such
  as ``(DD/MM/YYYY)`` or ``1 to 9999``, holds *values*; its coded rows (for example ``-1`` "Data
  missing or out of range") are sentinels.
* the **conversion** sheet (``2011_to_2024_conversion``): how codes of the 2011 STATS19
  specification map onto the 2024 specification. Pre-2024 years were recorded in the 2011
  specification, so this matters for harmonising features across the train and test years.

Decoding never drops a value silently: codes missing from the guide are returned with their
counts, so the data contracts can fail on them (issue #5).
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
_INTEGER = re.compile(r"-?\d+")
_IDENTIFIER = re.compile(r"[A-Za-z0-9_]+")
"""A guide string is a code if it is an integer or an identifier (e.g. ONS code ``E06000001``)."""

FieldKind = Literal["categorical", "value"]


class GuideFormatError(ValueError):
    """The data guide does not have the structure this module was written against."""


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
    known_label_conflicts: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    """Codes that the guide lists twice with different labels, reviewed and accepted."""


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
    """Codes the guide lists with more than one label; their decoded label joins them."""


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
    """Result of decoding a column: labels aligned with the input, plus any unknown codes."""

    labels: pd.Series
    unknown: Mapping[str, int]


def normalise_code(value: object) -> str:
    """Return the canonical string form of a code as found in the guide or in a CSV.

    Integers and integral floats become their decimal form (``3``, ``3.0`` and ``" 3 "`` all
    become ``"3"``). Other strings are stripped.

    Args:
        value: A code from the guide workbook or a CSV cell.

    Returns:
        Canonical code string.

    Raises:
        TypeError: For values that cannot be a code (``None``, booleans, non-integral floats).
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
    return str(int(text)) if _INTEGER.fullmatch(text) else text


def _is_code(value: object) -> bool:
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return value.is_integer()
    return bool(_INTEGER.fullmatch(str(value).strip()) or _IDENTIFIER.fullmatch(str(value).strip()))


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
        """Return the guide's name for a CSV column (they differ for a few columns)."""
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

        Empty cells and missing values stay missing and are not counted as unknown.

        Args:
            table: Table name.
            column: CSV column name.
            values: Raw codes (strings or integers).

        Returns:
            Labels aligned with ``values`` (missing where the code is missing or unknown) and the
            count of each code that the guide does not list.

        Raises:
            NotCategoricalError: If the field holds values rather than codes.
        """
        spec = self.field(table, column)
        if spec.kind != "categorical":
            raise NotCategoricalError(f"{table}.{column} holds values, not codes")
        codes = values.map(_code_or_na, na_action="ignore").astype("string")
        labels = codes.map(dict(spec.codes)).astype("string")
        unknown = codes[codes.notna() & labels.isna()].value_counts()
        return Decoded(labels=labels, unknown={str(k): int(v) for k, v in unknown.items()})

    def conversion_map(self, table: str, historic_field: str) -> dict[str, tuple[str, str]]:
        """Return ``{2011 code: (2024 field, 2024 code)}`` for one historic field."""
        return {
            c.historic_code: (c.field, c.code)
            for c in self.conversions
            if c.table == table and c.historic_field == historic_field
        }


def _code_or_na(value: object) -> object:
    text = str(value).strip()
    return normalise_code(text) if text else pd.NA


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> CodebookConfig:
    """Load ``codebook.yaml``."""
    with path.open(encoding="utf-8") as handle:
        return CodebookConfig.model_validate(yaml.safe_load(handle))


def _rows(path: Path, sheet: str, header: tuple[str, ...]) -> list[tuple[object, ...]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet not in workbook.sheetnames:
            raise GuideFormatError(f"sheet {sheet!r} not found; sheets: {workbook.sheetnames}")
        rows = list(workbook[sheet].iter_rows(values_only=True))
    finally:
        workbook.close()
    if not rows or tuple(rows[0][: len(header)]) != header:
        raise GuideFormatError(f"sheet {sheet!r} header changed: {rows[0] if rows else None}")
    return [row[: len(header)] for row in rows[1:] if any(cell is not None for cell in row)]


def _text(value: object) -> str:
    return "" if value is None else str(value).strip()


def read_codebook(
    path: Path = DEFAULT_GUIDE_PATH, config: CodebookConfig | None = None
) -> Codebook:
    """Parse the data guide workbook into a :class:`Codebook`.

    Args:
        path: The data guide ``.xlsx``.
        config: Sheet names and column aliases (defaults to ``codebook.yaml``).

    Returns:
        The parsed codebook.

    Raises:
        GuideFormatError: If a sheet or header is missing, an alias points nowhere, or a field
            lists one code with different labels and that conflict is not in
            ``known_label_conflicts`` (so a change in DfT's guide is never absorbed silently).
    """
    config = config or load_config()
    entries: dict[tuple[str, str], list[tuple[object, str, str]]] = {}
    for table, name, code, label, note in _rows(path, config.code_list_sheet, CODE_LIST_HEADER):
        key = (_text(table), _text(name))
        entries.setdefault(key, []).append((code, _text(label), _text(note)))

    fields: dict[tuple[str, str], FieldSpec] = {}
    for (table, name), rows in entries.items():
        labels: dict[str, list[str]] = {}
        formats: list[str] = []
        for code, label, _note in rows:
            if _is_code(code):
                seen = labels.setdefault(normalise_code(code), [])
                if label not in seen:
                    seen.append(label)
            elif code is not None:
                formats.append(_text(code))
        conflicts = {code: tuple(found) for code, found in labels.items() if len(found) > 1}
        accepted = set(config.known_label_conflicts.get(table, {}).get(name, []))
        unexpected = sorted(set(conflicts) - accepted)
        if unexpected:
            raise GuideFormatError(
                f"{table}.{name}: codes {unexpected} have more than one label "
                f"{[conflicts[c] for c in unexpected]}; review them and list them under "
                "known_label_conflicts in codebook.yaml"
            )
        all_coded = all(_is_code(code) for code, _label, _note in rows)
        fields[(table, name)] = FieldSpec(
            table=table,
            name=name,
            kind="categorical" if all_coded else "value",
            codes=MappingProxyType({code: " / ".join(found) for code, found in labels.items()}),
            formats=tuple(formats),
            notes=tuple(note for _code, _label, note in rows if note),
            conflicts=MappingProxyType(conflicts),
        )

    # Rows whose 2011 or 2024 code is "-" describe categories with no counterpart; they map nothing.
    conversions = tuple(
        Conversion(
            table=_text(table),
            historic_field=_text(old_field),
            historic_code=normalise_code(old_code),
            historic_label=_text(old_label),
            field=_text(new_field),
            code=normalise_code(new_code),
            label=_text(new_label),
        )
        for table, old_field, old_code, old_label, new_field, new_code, new_label in _rows(
            path, config.conversion_sheet, CONVERSION_HEADER
        )
        if _is_code(old_code) and _is_code(new_code)
    )
    for table, by_field in config.known_label_conflicts.items():
        for name, codes in by_field.items():
            stale = set(codes) - set(
                fields[(table, name)].conflicts if (table, name) in fields else {}
            )
            if stale:
                raise GuideFormatError(
                    f"known_label_conflicts {table}.{name} {sorted(stale)}: no longer in the guide"
                )
    for table, aliases in config.column_aliases.items():
        for column, guide_name in aliases.items():
            if (table, guide_name) not in fields:
                raise GuideFormatError(f"alias {table}.{column} -> {guide_name}: not in the guide")
    logger.info("Codebook: %d fields, %d conversions from %s", len(fields), len(conversions), path)
    return Codebook(fields, conversions, config.column_aliases)
