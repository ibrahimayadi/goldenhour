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
from typing import BinaryIO

import pytest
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
    check_release_unchanged,
    filter_rows_by_year,
    read_manifest,
    run,
    unsealed_years,
    verify_raw,
)
from goldenhour.params import Splits, load_params

SEALED = 2024
GUIDE_BYTES = b"PK\x03\x04 fake xlsx"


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
        ["b", "2024", "sealed"],
        ["c", "2023", "has, a comma"],
        ["d", "1979", "old"],
        ["e", "2024", "sealed too"],
        ["f", "2025", 'quote " and\nnewline'],
        ["g", "2019", "2"],
    ]
)


def _sources(tables: dict[str, str] | None = None) -> DataSources:
    return DataSources(
        page="https://www.gov.uk/x",
        verified_on=date(2026, 12, 2),
        release="test",
        tables=tables or {"collision": "https://example.test/collision.csv"},
        year_column="collision_year",
        data_guide="https://example.test/guide.xlsx",
        http=HttpSettings(
            user_agent="test", timeout_seconds=5, chunk_bytes=7, attempts=2, retry_wait_seconds=0
        ),
    )


def _fetcher(bodies: dict[str, bytes]) -> download.Fetch:
    @contextlib.contextmanager
    def fetch(url: str) -> Iterator[BinaryIO]:
        yield io.BytesIO(bodies[url])

    return fetch


def _bodies(table: bytes = TABLE) -> dict[str, bytes]:
    return {
        "https://example.test/collision.csv": table,
        "https://example.test/guide.xlsx": GUIDE_BYTES,
    }


def _read(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


def test_unsealed_years_exclude_the_test_year() -> None:
    assert unsealed_years(_splits()) == (2019, 2020, 2021, 2022, 2023, 2025)


def test_unsealed_years_refuse_a_sealed_year_even_if_splits_were_bypassed() -> None:
    bad = _splits().model_copy(update={"drift_years": (SEALED,)})  # skips validation on purpose
    with pytest.raises(SealedYearError, match="2024"):
        unsealed_years(bad)


def test_repository_params_never_unseal_the_test_year() -> None:
    splits = load_params().splits
    assert not set(unsealed_years(splits)) & set(splits.test_years)


def test_run_writes_only_unsealed_years_and_hashes_the_whole_upstream_file(tmp_path: Path) -> None:
    raw_dir, manifest_path = tmp_path / "raw", tmp_path / "manifest.json"
    manifest = run(
        _sources(),
        _splits(),
        raw_dir=raw_dir,
        manifest_path=manifest_path,
        fetch=_fetcher(_bodies()),
    )

    (table,) = manifest.tables
    assert table.sha256 == hashlib.sha256(TABLE).hexdigest()
    assert table.bytes == len(TABLE)
    assert {s.year: s.rows for s in table.shards} == {
        2019: 2,
        2020: 0,
        2021: 0,
        2022: 0,
        2023: 1,
        2025: 1,
    }
    written = sorted(p.relative_to(raw_dir).as_posix() for p in raw_dir.rglob("*") if p.is_file())
    assert "collision/2024.csv" not in written
    assert "collision/1979.csv" not in written
    for path in raw_dir.rglob("*.csv"):
        assert "sealed" not in path.read_text(encoding="utf-8")
        assert all(row[1] != str(SEALED) for row in _read(path)[1:])
    assert _read(raw_dir / "collision" / "2025.csv")[1] == ["f", "2025", 'quote " and\nnewline']
    assert _read(raw_dir / "collision" / "2023.csv")[1] == ["c", "2023", "has, a comma"]
    assert (raw_dir / "data-guide.xlsx").read_bytes() == GUIDE_BYTES
    assert read_manifest(manifest_path) == manifest
    assert verify_raw(manifest, raw_dir) == []
    assert not list(tmp_path.glob(".download-*")), "staging directory left behind"


def test_verify_raw_reports_missing_and_modified_files(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    manifest = run(
        _sources(),
        _splits(),
        raw_dir=raw_dir,
        manifest_path=tmp_path / "m.json",
        fetch=_fetcher(_bodies()),
    )
    (raw_dir / "collision" / "2019.csv").write_text("tampered", encoding="utf-8")
    (raw_dir / "data-guide.xlsx").unlink()
    assert verify_raw(manifest, raw_dir) == [
        "sha256 mismatch: collision/2019.csv",
        "missing: data-guide.xlsx",
    ]


def test_a_changed_upstream_release_stops_the_run_unless_allowed(tmp_path: Path) -> None:
    raw_dir, manifest_path = tmp_path / "raw", tmp_path / "m.json"
    first = run(
        _sources(),
        _splits(),
        raw_dir=raw_dir,
        manifest_path=manifest_path,
        fetch=_fetcher(_bodies()),
    )
    revised = TABLE + b"h,2019,3\n"
    with pytest.raises(ReleaseChangedError, match="collision"):
        run(
            _sources(),
            _splits(),
            raw_dir=raw_dir,
            manifest_path=manifest_path,
            fetch=_fetcher(_bodies(revised)),
        )
    assert read_manifest(manifest_path) == first, "a refused release must not touch the manifest"
    assert verify_raw(first, raw_dir) == [], "a refused release must not touch the raw data"

    second = run(
        _sources(),
        _splits(),
        raw_dir=raw_dir,
        manifest_path=manifest_path,
        fetch=_fetcher(_bodies(revised)),
        allow_new_release=True,
    )
    assert {s.year: s.rows for s in second.tables[0].shards}[2019] == 3


def test_same_release_downloaded_twice_passes(tmp_path: Path) -> None:
    kwargs = {
        "raw_dir": tmp_path / "raw",
        "manifest_path": tmp_path / "m.json",
        "fetch": _fetcher(_bodies()),
    }
    first = run(_sources(), _splits(), **kwargs)  # type: ignore[arg-type]
    second = run(_sources(), _splits(), **kwargs)  # type: ignore[arg-type]
    assert check_release_unchanged(first, second, allow_new_release=False) == []


def test_filter_rejects_empty_input_and_missing_year_column(tmp_path: Path) -> None:
    with pytest.raises(SourceFormatError, match="empty"):
        filter_rows_by_year(io.StringIO(""), "collision_year", [2019], tmp_path / "t")
    with pytest.raises(SourceFormatError, match="collision_year"):
        filter_rows_by_year(io.StringIO("a,b\n1,2\n"), "collision_year", [2019], tmp_path / "t")


def test_filter_skips_rows_too_short_to_have_a_year(tmp_path: Path) -> None:
    shards = filter_rows_by_year(
        io.StringIO("idx,x,collision_year\nshort\nok,1,2019\n"),
        "collision_year",
        [2019],
        tmp_path / "t",
    )
    assert [(s.year, s.rows) for s in shards] == [(2019, 1)]


def test_failed_download_leaves_previous_data_untouched(tmp_path: Path) -> None:
    raw_dir, manifest_path = tmp_path / "raw", tmp_path / "m.json"
    first = run(
        _sources(),
        _splits(),
        raw_dir=raw_dir,
        manifest_path=manifest_path,
        fetch=_fetcher(_bodies()),
    )
    broken = {"https://example.test/collision.csv": b"no,year\n1,2\n"}
    with pytest.raises(SourceFormatError):
        run(
            _sources(),
            _splits(),
            raw_dir=raw_dir,
            manifest_path=manifest_path,
            fetch=_fetcher(broken),
        )
    assert verify_raw(first, raw_dir) == []
    assert not list(tmp_path.glob(".download-*"))


def test_make_fetch_refuses_non_https() -> None:
    fetch = download.make_fetch(
        HttpSettings(
            user_agent="t", timeout_seconds=1, chunk_bytes=1, attempts=1, retry_wait_seconds=0
        )
    )
    with pytest.raises(ValueError, match="non-HTTPS"):
        fetch("file:///etc/passwd")


def test_repository_sources_config_is_valid() -> None:
    sources = download.load_sources()
    assert set(sources.tables) == {"collision", "vehicle", "casualty"}
    assert all(str(url).startswith("https://") for url in sources.tables.values())


def test_main_downloads_then_verifies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sources_path = tmp_path / "sources.yaml"
    sources_path.write_text(
        "page: https://www.gov.uk/x\nverified_on: 2026-12-02\nrelease: t\n"
        "tables: {collision: 'https://example.test/collision.csv'}\nyear_column: collision_year\n"
        "data_guide: https://example.test/guide.xlsx\n"
        "http: {user_agent: t, timeout_seconds: 5, chunk_bytes: 64,"
        " attempts: 1, retry_wait_seconds: 0}\n",
        encoding="utf-8",
    )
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


@settings(max_examples=50, deadline=None)
@given(
    rows=st.lists(
        st.tuples(
            st.sampled_from(["2018", "2019", "2023", "2024", "2025", "", "x"]),
            st.text(
                alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\r\x00"),
                max_size=8,
            ),
        ),
        max_size=30,
    )
)
def test_filter_keeps_exactly_the_rows_of_kept_years_in_order(rows: list[tuple[str, str]]) -> None:
    keep = {2019, 2023, 2025}
    body = _csv_bytes([[str(i), year, value] for i, (year, value) in enumerate(rows)])
    with io.TextIOWrapper(io.BytesIO(body), encoding="utf-8", newline="") as text, _tmpdir() as out:
        shards = filter_rows_by_year(text, "collision_year", keep, out / "t")
        for shard in shards:
            got = _read(out / shard.path)[1:]
            want = [[str(i), y, v] for i, (y, v) in enumerate(rows) if y == str(shard.year)]
            assert got == want
            assert shard.rows == len(want)
        assert {s.year for s in shards} == keep


@contextlib.contextmanager
def _tmpdir() -> Iterator[Path]:
    with tempfile.TemporaryDirectory() as name:
        yield Path(name)


def test_manifest_model_round_trips() -> None:
    manifest = Manifest(
        manifest_version=1,
        sources_page="p",
        sources_verified_on=date(2026, 12, 2),
        kept_years=(2019,),
        tables=(),
        files=(),
    )
    assert Manifest.model_validate_json(manifest.model_dump_json()) == manifest


class _Response(io.BytesIO):
    """A response body that declares a Content-Length, like ``http.client.HTTPResponse``."""

    def __init__(self, body: bytes, declared: int) -> None:
        super().__init__(body)
        self.headers = {"Content-Length": str(declared)}


def _scripted_fetch(responses: list[object]) -> tuple[download.Fetch, list[str]]:
    """Each call takes the next scripted response: bytes, a _Response, or an exception."""
    calls: list[str] = []

    @contextlib.contextmanager
    def fetch(url: str) -> Iterator[BinaryIO]:
        calls.append(url)
        item = responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        yield item if isinstance(item, io.BytesIO) else io.BytesIO(item)  # type: ignore[arg-type]

    return fetch, calls


def test_a_truncated_transfer_is_detected_not_accepted(tmp_path: Path) -> None:
    """Regression: http.client reports a connection dropped mid-body as a normal end of file."""
    raw_dir, manifest_path = tmp_path / "raw", tmp_path / "m.json"
    first = run(
        _sources(),
        _splits(),
        raw_dir=raw_dir,
        manifest_path=manifest_path,
        fetch=_fetcher(_bodies()),
    )
    truncated = _Response(TABLE[: len(TABLE) // 2], declared=len(TABLE))
    fetch, _calls = _scripted_fetch([truncated, _Response(TABLE[:10], declared=len(TABLE))])
    with pytest.raises(IncompleteDownloadError, match=f"received 10 of {len(TABLE)} bytes"):
        run(_sources(), _splits(), raw_dir=raw_dir, manifest_path=manifest_path, fetch=fetch)
    assert read_manifest(manifest_path) == first
    assert verify_raw(first, raw_dir) == []
    assert not list(tmp_path.glob(".download-*"))


def test_a_failed_transfer_is_retried_from_the_start(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    complete = _Response(TABLE, declared=len(TABLE))
    fetch, calls = _scripted_fetch(
        [
            _Response(TABLE[:20], declared=len(TABLE)),
            complete,
            _Response(GUIDE_BYTES, declared=len(GUIDE_BYTES)),
        ]
    )
    with caplog.at_level(logging.WARNING, logger="goldenhour.data.download"):
        manifest = run(
            _sources(),
            _splits(),
            raw_dir=tmp_path / "raw",
            manifest_path=tmp_path / "m.json",
            fetch=fetch,
        )
    assert len(calls) == 3
    assert "retrying" in caplog.text
    assert {s.year: s.rows for s in manifest.tables[0].shards}[2019] == 2, (
        "no rows from the failed try"
    )
    assert manifest.tables[0].sha256 == hashlib.sha256(TABLE).hexdigest()


def test_http_errors_are_not_retried(tmp_path: Path) -> None:
    error = urllib.error.HTTPError("https://example.test/collision.csv", 404, "Not Found", {}, None)  # type: ignore[arg-type]
    fetch, calls = _scripted_fetch([error])
    with pytest.raises(urllib.error.HTTPError):
        run(
            _sources(),
            _splits(),
            raw_dir=tmp_path / "raw",
            manifest_path=tmp_path / "m.json",
            fetch=fetch,
        )
    assert len(calls) == 1


def test_a_missing_content_length_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="goldenhour.data.download"):
        run(
            _sources(),
            _splits(),
            raw_dir=tmp_path / "raw",
            manifest_path=tmp_path / "m.json",
            fetch=_fetcher(_bodies()),
        )
    assert "declared no Content-Length" in caplog.text


def test_retries_wait_longer_after_each_failure() -> None:
    waits: list[float] = []
    outcomes: list[object] = [OSError("dns"), IncompleteDownloadError("cut"), "done"]

    def action() -> str:
        item = outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return str(item)

    result = download.with_retries(
        action, attempts=3, what="t", wait_seconds=60, sleep=waits.append
    )
    assert result == "done"
    assert waits == [60, 120]
