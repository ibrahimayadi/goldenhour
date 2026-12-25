"""Step 2 of the run: check the stored rows and build the models' inputs (protocol §10).

The data contracts come first. They are the pipeline's own, with DfT's published totals. If one
fails, the run stops and nothing is scored. The features then come from the functions that built the
training data, and go through a Parquet file as there, so the models get the same types.

The outcomes are written to a file of their own. The scoring never opens it.

A failed contract can quote collision identifiers. The error and the log give only the table, the
column, the check and the count. The examples stay in a private file, for the owner's decision.
"""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from goldenhour.data import contracts, reporting_systems
from goldenhour.data.build import build_year, load_involvement, reconcile, self_report_codes
from goldenhour.data.codebook import read_codebook
from goldenhour.features import borderline
from goldenhour.features.allowlist import load_allowlist
from goldenhour.features.table import (
    KEYS,
    LABELS,
    FeatureBuildError,
    build_table,
    feature_specs,
    load_forces,
)
from goldenhour.params import load_params
from goldenhour.test_run.approval import STORE
from goldenhour.test_run.fetch import RAW, Stored, stored_rows
from goldenhour.test_run.run_log import Event
from goldenhour.test_run.seal import allow, require_pass
from goldenhour.test_run.store import save, table_bytes

LOGGER = logging.getLogger(__name__)

FEATURES = f"{STORE}/features.parquet"
OUTCOMES = f"{STORE}/outcomes.parquet"
FAILURES = f"{STORE}/contract_failures.json"
"""Every failed contract with its examples. It can hold collision identifiers, so it is private."""
GUIDE = "data/raw/data-guide.xlsx"
SYSTEMS = "data/reference/reporting_systems.csv"


class ContractsFailedError(RuntimeError):
    """The year's rows broke a data contract, so nothing may be scored.

    Its message has no example, because an example can be a collision's identifier.
    """

    def __init__(self, failures: Sequence[contracts.Failure]) -> None:
        """Describe the failures by table, column, check and count only."""
        lines = [f"{f.table}.{f.column}: {f.check}, {f.count} rows" for f in failures]
        super().__init__("data contracts failed, so nothing is scored:\n" + "\n".join(lines))
        self.failures = tuple(failures)


@dataclass(frozen=True)
class Prepared:
    """The SHA-256 of the two files that :func:`prepare` wrote."""

    features: str
    outcomes: str


def prepare(given: object) -> Prepared:
    """Check the test year's rows, then write its features and, apart, its outcomes.

    Args:
        given: The pass.

    Returns:
        The hashes of both files.

    Raises:
        NotApprovedError: If ``given`` is not a pass for this step.
        ContractsFailedError: If a contract fails. The run is then stopped, and the owner decides.
        FeatureBuildError: If a feature cannot be built as specified. The same follows.
    """
    passed = require_pass(given, at={Event.FETCHED})
    stored = stored_rows(passed)
    try:
        table = build_inputs(stored, passed.repo / RAW, repo=passed.repo, given=passed)
    except ContractsFailedError as error:
        examples = json.dumps(contracts.failure_records(error.failures), indent=2)
        save(passed.repo / FAILURES, examples.encode())
        passed.record(Event.STOPPED, reason="contracts", checks=len(error.failures))
        raise
    except FeatureBuildError:
        passed.record(Event.STOPPED, reason="features")
        raise
    return Prepared(
        features=save(passed.repo / FEATURES, table_bytes(table.drop(columns=list(LABELS)))),
        outcomes=save(passed.repo / OUTCOMES, table_bytes(table[[*KEYS, *LABELS]])),
    )


def build_inputs(stored: Stored, raw_dir: Path, *, repo: Path, given: object) -> pd.DataFrame:
    """One year's modelling population, with its outcomes and the features of both tables.

    Args:
        stored: The year, its files' hashes and DfT's totals for it.
        raw_dir: The year's raw rows.
        repo: The repository, for the data guide and DfT's adoption dates.
        given: The pass, needed for every year but the validation year.

    Returns:
        One row per collision: keys, outcomes, then every feature, the borderline ones last.

    Raises:
        NotApprovedError: If the year needs a pass and ``given`` is not one for this step.
        ContractsFailedError: If the rows break a contract or do not add up to DfT's totals.
        FeatureBuildError: If a feature cannot be built as specified.
    """
    params = load_params()
    allow(stored.year, given, at={Event.FETCHED})
    allowlist = load_allowlist()
    codebook = read_codebook(repo / GUIDE)
    columns = contracts.load_raw_columns()
    processed, _, failures = build_year(
        raw_dir,
        stored.year,
        columns=columns,
        codebook=codebook,
        config=contracts.load_contracts(),
        involvement=load_involvement(),
        feature_sources=allowlist.sources(),
    )
    if processed is not None:
        _, failures = reconcile(
            processed,
            stored.published,
            year=stored.year,
            adjusted_tolerance=params.data.adjusted_total_tolerance,
        )
    if processed is None or failures:
        raise ContractsFailedError(failures)
    LOGGER.info("Every data contract holds, and the counts are the ones DfT published")

    # The pipeline's stages build the features from the processed table as Parquet gives it back, so
    # this does too. What follows is what they do, in the same order. They also check the grouped
    # codes against the data guide. Both files are the approved ones here, so that is not repeated.
    processed = pd.read_parquet(io.BytesIO(table_bytes(processed)))
    self_reported = self_report_codes(codebook, columns)
    forces = load_forces(codebook, reporting_systems.DEFAULT_CONFIG_PATH, repo / SYSTEMS)
    table = build_table(processed, self_reported, feature_specs(forces))
    specs = borderline.borderline_specs(borderline.load_config(), allowlist)
    reads: dict[borderline.RowTable, list[str]] = {}
    for spec in specs.values():
        if isinstance(spec, borderline.RowSpec):
            reads.setdefault(spec.table, []).extend(spec.reads)
    rows = {
        name: borderline.read_rows(
            raw_dir, stored.manifest, name, [stored.year], list(dict.fromkeys(names))
        )
        for name, names in reads.items()
    }
    extra = borderline.build_borderline(processed, rows, self_reported, specs)
    return borderline.with_borderline(table, extra)
