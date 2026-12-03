"""Tests for goldenhour.data.download (network mocked)."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import logging
import tempfile
import urllib.error
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any, BinaryIO

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from goldenhour.data import download
from goldenhour.data.download import (
    DataSources,
    HttpSettings,
    IncompleteDownloadError,
    Manifest,
    ReleaseChangedError,
    SealedYearError,
    SourceFormatError,
    filter_rows_by_year,
    read_manifest,
    run,
    unsealed_years,
    verify_raw,
)
from goldenhour.params import Splits, load_params

SEALED = 2024
KEPT = (2019, 2020, 2021, 2022, 2023, 2025)
GUIDE_BYTES = b"PK\x03\x04 fake xlsx"
COLLISION_URL = "https://example.test/collision.csv"
GUIDE_URL = "https://example.test/guide.xlsx"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _splits() -> Splits:
    return Splits(
        train_years=(2019, 2020, 2021, 2022),
        validation_years=(2023,),
        test_years=(SEALED,),
        drift_years=(2025,),
        inner_train_years=(2019, 2020, 2021),
        inner_validation_years=(2022,),
    )


def _csv_bytes(
    rows: list[list[str]], header: tuple[str, ...] = ("idx", "collision_year", "x")
) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


TABLE = _csv_bytes(
    [
        ["a", "2019", "1"],
        ["b", "2024", "SEALED-ROW-CONTENT"],
        ["c", "2023", "has, a comma"],
        ["d", "1979", "old"],
        ["e", "2024", "SEALED-ROW-CONTENT"],
        ["f", "2025", 'a "quoted" word'],
        ["g", "2019", "2"],
        ["h", "2020", "3"],
        ["i", "2021", "4"],
        ["j", "2022", "5"],
    ]
)
TABLE_SHA = hashlib.sha256(TABLE).hexdigest()
GUIDE_SHA = hashlib.sha256(GUIDE_BYTES).hexdigest()


def _sources(table_sha: str | None = None, guide_sha: str | None = None) -> DataSources:
    return DataSources.model_validate(
        {
            "page": "https://www.gov.uk/x",
            "verified_on": date(2026, 12, 2),
            "release": "test",
            "tables": {"collision": {"url": COLLISION_URL, "sha256": table_sha}},
            "year_column": "collision_year",
            "data_guide": {"url": GUIDE_URL, "sha256": guide_sha},
            "http": {
                "user_agent": "test",
                "timeout_seconds": 5,
                "chunk_bytes": 7,
                "attempts": 2,
                "retry_wait_seconds": 0,
            },
        }
    )


class _Response(io.BytesIO):
    """A response body that declares a Content-Length, like ``http.client.HTTPResponse``."""

    def __init__(self, body: bytes, declared: int | None = None) -> None:
        super().__init__(body)
        self.headers = {"Content-Length": str(len(body) if declared is None else declared)}


def _fetcher(bodies: dict[str, bytes]) -> download.Fetch:
    @contextlib.contextmanager
    def fetch(url: str) -> Iterator[BinaryIO]:
        yield _Response(bodies[url])

    return fetch


def _scripted_fetch(responses: list[object]) -> tuple[download.Fetch, list[str]]:
    """Each call takes the next scripted response: bytes, a _Response, or an exception."""
    calls: list[str] = []

    @contextlib.contextmanager
    def fetch(url: str) -> Iterator[BinaryIO]:
        calls.append(url)
        item = responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        yield item if isinstance(item, io.BytesIO) else _Response(item)  # type: ignore[arg-type]

    return fetch, calls


def _bodies(table: bytes = TABLE) -> dict[str, bytes]:
    return {COLLISION_URL: table, GUIDE_URL: GUIDE_BYTES}


def _run(
    tmp_path: Path, fetch: download.Fetch, sources: DataSources | None = None, **kwargs: Any
) -> Manifest:
    return run(
        sources or _sources(),
        _splits(),
        raw_dir=tmp_path / "raw",
        manifest_path=tmp_path / "manifest.json",
        fetch=fetch,
        sleep=lambda _seconds: None,
        **kwargs,
    )


def _read(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


# --- the seal ------------------------------------------------------------------------------------


def test_unsealed_years_exclude_the_test_year() -> None:
    assert unsealed_years(_splits()) == KEPT


def test_unsealed_years_refuse_a_sealed_year_even_if_splits_were_bypassed() -> None:
    bad = _splits().model_copy(update={"drift_years": (SEALED,)})  # skips validation on purpose
    with pytest.raises(SealedYearError, match="2024"):
        unsealed_years(bad)


def test_repository_params_never_unseal_the_test_year() -> None:
    splits = load_params().splits
    assert not set(unsealed_years(splits)) & set(splits.test_years)


def test_run_writes_only_unsealed_years_and_hashes_the_whole_upstream_file(tmp_path: Path) -> None:
    manifest = _run(tmp_path, _fetcher(_bodies()))
    (table,) = manifest.tables
    assert table.sha256 == TABLE_SHA
    assert table.bytes == len(TABLE)
    assert {s.year: s.rows for s in table.shards} == {
        2019: 2,
        2020: 1,
        2021: 1,
        2022: 1,
        2023: 1,
        2025: 1,
    }
    raw_dir = tmp_path / "raw"
    written = sorted(p.relative_to(raw_dir).as_posix() for p in raw_dir.rglob("*") if p.is_file())
    assert written == [
        "collision/2019.csv",
        "collision/2020.csv",
        "collision/2021.csv",
        "collision/2022.csv",
        "collision/2023.csv",
        "collision/2025.csv",
        "data-guide.xlsx",
    ]
    for path in raw_dir.rglob("*.csv"):
        assert "SEALED" not in path.read_text(encoding="utf-8")
    assert _read(raw_dir / "collision" / "2025.csv")[1] == ["f", "2025", 'a "quoted" word']
    assert _read(raw_dir / "collision" / "2023.csv")[1] == ["c", "2023", "has, a comma"]
    assert (raw_dir / "data-guide.xlsx").read_bytes() == GUIDE_BYTES
    assert read_manifest(tmp_path / "manifest.json") == manifest
    assert verify_raw(manifest, raw_dir) == []
    assert not list(tmp_path.glob(".download-*")), "staging directory left behind"
    assert not list(tmp_path.glob("*.tmp")), "temporary manifest left behind"


def test_a_stray_quote_cannot_merge_sealed_records_into_a_kept_one(tmp_path: Path) -> None:
    """Regression (PR #51 review, B2): the merged record has the header's field count."""
    body = (
        b"idx,collision_year,x\n"
        + b"".join(f"r{y},{y},ok\n".encode() for y in KEPT)
        + b'a,2023,"broken\nb,2024,SEALED-ROW-CONTENT\nc,2024,more"\n'
    )
    with pytest.raises(SourceFormatError, match="line break inside a field"):
        _run(tmp_path, _fetcher(_bodies(body)))
    assert not list(tmp_path.rglob("*.csv")), "nothing may be written when the stream is rejected"


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"idx,collision_year,x\nshort\n", "1 fields"),
        (b"idx,collision_year,x\na,2019,1,extra\n", "4 fields"),
        (b"idx,collision_year,x\na, 2019,1\n", "four-digit year"),
        (b"idx,collision_year,x\na,2019.0,1\n", "four-digit year"),
        (b"idx,collision_year,x\na,2019,1\n", "no records for kept years"),
        (b"", "empty"),
        (b"a,b\n1,2\n", "collision_year"),
    ],
)
def test_malformed_input_is_rejected_without_quoting_records(
    body: bytes, message: str, tmp_path: Path
) -> None:
    text = io.TextIOWrapper(io.BytesIO(body), encoding="utf-8", newline="")
    with text, pytest.raises(SourceFormatError, match=message) as error:
        filter_rows_by_year(text, "collision_year", KEPT, tmp_path / "t")
    assert "SEALED" not in str(error.value)


def test_logs_never_mention_the_sealed_year_or_its_rows(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG):
        _run(tmp_path, _fetcher(_bodies()))
    assert caplog.text
    assert "SEALED" not in caplog.text
    assert str(SEALED) not in caplog.text


# --- release pinning -----------------------------------------------------------------------------


def test_a_pinned_hash_must_match(tmp_path: Path) -> None:
    pinned = _sources(table_sha="0" * 64)
    with pytest.raises(ReleaseChangedError, match="collision changed upstream"):
        _run(tmp_path, _fetcher(_bodies()), pinned)
    assert not (tmp_path / "raw").exists()
    assert not (tmp_path / "manifest.json").exists()


def test_a_changed_release_is_accepted_only_when_allowed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pinned = _sources(table_sha="0" * 64, guide_sha=GUIDE_SHA)
    with caplog.at_level(logging.WARNING):
        manifest = _run(tmp_path, _fetcher(_bodies()), pinned, allow_new_release=True)
    assert manifest.tables[0].sha256 == TABLE_SHA
    assert "accepted new upstream release" in caplog.text


def test_matching_pins_pass_and_missing_pins_are_reported(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        _run(tmp_path, _fetcher(_bodies()), _sources(table_sha=TABLE_SHA))
    assert "data_guide: no pinned sha256" in caplog.text
    assert "collision: no pinned" not in caplog.text


def test_repository_sources_config_is_valid() -> None:
    sources = download.load_sources()
    assert set(sources.tables) == {"collision", "vehicle", "casualty"}
    assert all(
        str(s.url).startswith("https://") for s in [*sources.tables.values(), sources.data_guide]
    )
    assert sources.tables["collision"].sha256 is not None


def test_dvc_keeps_the_download_outputs_between_runs() -> None:
    """DVC deletes non-persistent outputs before a stage runs; the download must keep its data."""
    stage = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"][
        "download"
    ]
    outs = {next(iter(o)) if isinstance(o, dict) else o: o for o in stage["outs"]}
    for name in ("data/raw", "data/manifest.json"):
        assert isinstance(outs[name], dict), name
        assert outs[name][name].get("persist") is True, name


# --- verification, atomicity, leftovers ----------------------------------------------------------


def test_verify_raw_reports_missing_modified_and_unexpected_files(tmp_path: Path) -> None:
    manifest = _run(tmp_path, _fetcher(_bodies()))
    raw_dir = tmp_path / "raw"
    (raw_dir / "collision" / "2019.csv").write_text("tampered", encoding="utf-8")
    (raw_dir / "data-guide.xlsx").unlink()
    (raw_dir / "collision" / "2024.csv").write_text("x", encoding="utf-8")
    assert verify_raw(manifest, raw_dir) == [
        "sha256 mismatch: collision/2019.csv",
        "missing: data-guide.xlsx",
        "unexpected: collision/2024.csv",
    ]


def test_a_failed_swap_keeps_the_previous_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (review M1): the old data used to be deleted before the new data moved in."""
    first = _run(tmp_path, _fetcher(_bodies()))
    real_rename = Path.rename

    def failing_rename(self: Path, target: Path) -> Path:
        if self.name.startswith(download.STAGING_PREFIX):
            raise PermissionError("a file is open")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", failing_rename)
    with pytest.raises(PermissionError):
        _run(tmp_path, _fetcher(_bodies()))
    assert verify_raw(first, tmp_path / "raw") == []
    assert read_manifest(tmp_path / "manifest.json") == first


def test_leftovers_of_a_killed_run_are_removed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / ".download-old" / "collision").mkdir(parents=True)
    (tmp_path / "raw.previous").mkdir()
    with caplog.at_level(logging.WARNING):
        _run(tmp_path, _fetcher(_bodies()))
    assert not (tmp_path / ".download-old").exists()
    assert not (tmp_path / "raw.previous").exists()
    assert "interrupted download" in caplog.text


def test_failed_download_leaves_previous_data_untouched(tmp_path: Path) -> None:
    first = _run(tmp_path, _fetcher(_bodies()))
    with pytest.raises(SourceFormatError):
        _run(tmp_path, _fetcher({COLLISION_URL: b"no,year\n1,2\n", GUIDE_URL: GUIDE_BYTES}))
    assert verify_raw(first, tmp_path / "raw") == []
    assert not list(tmp_path.glob(".download-*"))


# --- transfers and retries -----------------------------------------------------------------------


def test_a_truncated_transfer_is_detected_not_accepted(tmp_path: Path) -> None:
    """Regression: http.client reports a connection dropped mid-body as a normal end of file."""
    first = _run(tmp_path, _fetcher(_bodies()))
    cut = _Response(TABLE[: len(TABLE) // 2], declared=len(TABLE))
    fetch, _ = _scripted_fetch([cut, _Response(TABLE[:10], declared=len(TABLE))])
    with pytest.raises(IncompleteDownloadError, match=f"received 10 of {len(TABLE)} bytes"):
        _run(tmp_path, fetch)
    assert read_manifest(tmp_path / "manifest.json") == first
    assert verify_raw(first, tmp_path / "raw") == []


def test_a_transfer_cut_inside_a_character_is_reported_as_incomplete(tmp_path: Path) -> None:
    body = _csv_bytes([[f"r{y}", str(y), "é"] for y in KEPT])
    cut = body[: body.index("é".encode()) + 1]  # half of a two-byte character
    fetch, _ = _scripted_fetch([_Response(cut, declared=len(body))] * 2)
    with pytest.raises(IncompleteDownloadError):
        _run(tmp_path, fetch)


def test_a_failed_transfer_is_retried_from_the_start(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    clean = _run(tmp_path / "clean", _fetcher(_bodies()))
    first_row_end = TABLE.index(b"\n", TABLE.index(b"a,2019")) + 1  # cut after one kept row
    fetch, calls = _scripted_fetch(
        [
            _Response(TABLE[:first_row_end], declared=len(TABLE)),
            _Response(TABLE),
            _Response(GUIDE_BYTES),
        ]
    )
    with caplog.at_level(logging.WARNING, logger="goldenhour.data.download"):
        manifest = _run(tmp_path / "retried", fetch)
    assert len(calls) == 3
    assert "retrying" in caplog.text
    shard = tmp_path / "retried" / "raw" / "collision" / "2019.csv"
    assert _read(shard) == [["idx", "collision_year", "x"], ["a", "2019", "1"], ["g", "2019", "2"]]
    assert manifest.tables[0].shards == clean.tables[0].shards, "no rows from the failed try"


@pytest.mark.parametrize(
    ("code", "retried"), [(404, False), (403, False), (429, True), (503, True)]
)
def test_http_errors_are_retried_only_when_transient(
    tmp_path: Path, code: int, retried: bool
) -> None:
    error = urllib.error.HTTPError(COLLISION_URL, code, "error", {}, None)  # type: ignore[arg-type]
    fetch, calls = _scripted_fetch([error, _Response(TABLE), _Response(GUIDE_BYTES)])
    if retried:
        _run(tmp_path, fetch)
        assert len(calls) == 3
    else:
        with pytest.raises(urllib.error.HTTPError):
            _run(tmp_path, fetch)
        assert len(calls) == 1


def test_retries_wait_longer_after_each_failure() -> None:
    waits: list[float] = []
    outcomes: list[object] = [OSError("dns"), IncompleteDownloadError("cut"), "done"]

    def action() -> str:
        item = outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return str(item)

    assert (
        download.with_retries(action, attempts=3, what="t", wait_seconds=60, sleep=waits.append)
        == "done"
    )
    assert waits == [60, 120]


def test_a_missing_content_length_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    @contextlib.contextmanager
    def fetch(url: str) -> Iterator[BinaryIO]:
        yield io.BytesIO(_bodies()[url])

    with caplog.at_level(logging.WARNING, logger="goldenhour.data.download"):
        _run(tmp_path, fetch)
    assert "declared no Content-Length" in caplog.text


def test_declared_length_ignores_non_ascii_digits() -> None:
    response = _Response(b"x")
    response.headers = {"Content-Length": "١٢"}  # Arabic-Indic digits: isdigit() but not ASCII
    assert download.declared_length(response) is None


# --- fetch ---------------------------------------------------------------------------------------


def test_make_fetch_refuses_non_https() -> None:
    fetch = download.make_fetch(
        HttpSettings(
            user_agent="t", timeout_seconds=1, chunk_bytes=1, attempts=1, retry_wait_seconds=0
        )
    )
    with pytest.raises(ValueError, match="non-HTTPS"):
        fetch("file:///etc/passwd")


def test_make_fetch_refuses_a_redirect_to_http(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Redirected(io.BytesIO):
        def geturl(self) -> str:
            return "http://example.test/collision.csv"

    monkeypatch.setattr(download.urllib.request, "urlopen", lambda *_a, **_k: _Redirected(b""))
    fetch = download.make_fetch(
        HttpSettings(
            user_agent="t", timeout_seconds=1, chunk_bytes=1, attempts=1, retry_wait_seconds=0
        )
    )
    with pytest.raises(ValueError, match="redirect to non-HTTPS"):
        fetch("https://example.test/collision.csv")


def test_main_downloads_then_verifies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sources_path = tmp_path / "sources.yaml"
    sources_path.write_text(yaml.safe_dump(_sources().model_dump(mode="json")), encoding="utf-8")
    monkeypatch.setattr(download, "make_fetch", lambda _http: _fetcher(_bodies()))
    paths = [
        "--sources",
        str(sources_path),
        "--raw-dir",
        str(tmp_path / "raw"),
        "--manifest",
        str(tmp_path / "m.json"),
    ]
    assert download.main(paths) == 0
    assert download.main([*paths, "--verify-only"]) == 0
    (tmp_path / "raw" / "collision" / "2019.csv").unlink()
    assert download.main([*paths, "--verify-only"]) == 1


# --- property ------------------------------------------------------------------------------------


@settings(max_examples=50, deadline=None)
@given(
    rows=st.lists(
        st.tuples(
            st.sampled_from(["2018", "2019", "2023", "2024", "2025"]),
            st.text(
                alphabet=st.characters(
                    blacklist_categories=("Cs",), blacklist_characters="\r\n\x00"
                ),
                max_size=8,
            ),
        ),
        max_size=30,
    )
)
def test_filter_keeps_exactly_the_rows_of_kept_years_in_order(rows: list[tuple[str, str]]) -> None:
    keep = {int(y) for y, _ in rows} & {2019, 2023, 2025}
    body = _csv_bytes([[str(i), year, value] for i, (year, value) in enumerate(rows)])
    with (
        io.TextIOWrapper(io.BytesIO(body), encoding="utf-8", newline="") as text,
        tempfile.TemporaryDirectory() as name,
    ):
        out = Path(name)
        shards = filter_rows_by_year(text, "collision_year", keep, out / "t")
        for shard in shards:
            got = _read(out / shard.path)[1:]
            want = [[str(i), y, v] for i, (y, v) in enumerate(rows) if y == str(shard.year)]
            assert got == want
            assert shard.rows == len(want)
        assert {s.year for s in shards} == keep
