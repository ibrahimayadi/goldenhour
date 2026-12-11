"""Tests for the watch on accepted advisories (SECURITY.md, "Accepted advisories")."""

from __future__ import annotations

import io
import tomllib
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from goldenhour import advisory_watch
from goldenhour.advisory_watch import accepted_advisories, locked_version, main, review

REPO_ROOT = Path(__file__).resolve().parents[2]

SECURITY_MD = """# Security

## Accepted advisories

Intro text, with a table that is not a section.

### PYSEC-2026-2447

| Field | Value |
|---|---|
| Package | `diskcache` (PyPI) |

### PYSEC-2026-4403

| Field | Value |
|---|---|
| Package | `orjson` (PyPI) |

### PYSEC-2026-4405

| Field | Value |
|---|---|
| Package | `orjson` (PyPI) |

## Scope

### Not-an-advisory
"""

UV_LOCK = """version = 1

[[package]]
name = "diskcache"
version = "5.6.3"

[[package]]
name = "orjson"
version = "3.13.0"
"""


def _record(ident: str, aliases: list[str], fixed_in: list[str]) -> dict[str, Any]:
    return {"id": ident, "aliases": aliases, "fixed_in": fixed_in, "withdrawn": None}


class FakePyPI:
    """PyPI's JSON API, as the tool reads it: the latest version and each release's records."""

    def __init__(self) -> None:
        self.latest = {"diskcache": "5.6.3", "orjson": "3.13.0"}
        self.records: dict[str, list[dict[str, Any]]] = {
            # PyPI serves one record from OSV and one from GitHub per diskcache advisory.
            "diskcache/5.6.3": [
                _record("PYSEC-2026-2447", ["GHSA-w8v5-vhqr-4h9v"], []),
                _record("GHSA-w8v5-vhqr-4h9v", ["PYSEC-2026-2447"], []),
            ],
            "orjson/3.13.0": [
                _record("PYSEC-2026-4403", ["GHSA-8w9h-qcf8-jg86"], []),
                _record("PYSEC-2026-4405", ["GHSA-xx49-6mph-j9xm"], []),
            ],
        }
        self.urls: list[str] = []

    def __call__(self, url: str) -> dict[str, Any]:
        self.urls.append(url)
        path = url.removeprefix(f"{advisory_watch.PYPI}/").removesuffix("/json")
        if "/" in path:
            return {"vulnerabilities": self.records[path]}
        return {"info": {"version": self.latest[path]}}


@pytest.fixture
def pypi() -> FakePyPI:
    return FakePyPI()


def _review(pypi: FakePyPI) -> list[str]:
    findings, unchecked = review(accepted_advisories(SECURITY_MD), UV_LOCK, pypi)
    assert unchecked == []
    return findings


def test_the_sections_are_the_advisories() -> None:
    assert accepted_advisories(SECURITY_MD) == {
        "PYSEC-2026-2447": "diskcache",
        "PYSEC-2026-4403": "orjson",
        "PYSEC-2026-4405": "orjson",
    }


def test_a_section_without_a_package_is_an_error() -> None:
    text = SECURITY_MD.replace("| Package | `orjson` (PyPI) |", "| Package | orjson |", 1)
    with pytest.raises(ValueError, match="PYSEC-2026-4403"):
        accepted_advisories(text)


def test_the_locked_version_comes_from_uv_lock() -> None:
    assert locked_version(UV_LOCK, "orjson") == "3.13.0"
    with pytest.raises(KeyError, match="requests"):
        locked_version(UV_LOCK, "requests")


def test_nothing_to_reassess_while_unfixed(pypi: FakePyPI) -> None:
    assert _review(pypi) == []
    assert pypi.urls == [
        f"{advisory_watch.PYPI}/diskcache/json",
        f"{advisory_watch.PYPI}/diskcache/5.6.3/json",
        f"{advisory_watch.PYPI}/orjson/json",
        f"{advisory_watch.PYPI}/orjson/3.13.0/json",
    ]


def test_a_newer_release_is_reported(pypi: FakePyPI) -> None:
    pypi.latest["orjson"] = "3.13.1"
    findings = _review(pypi)
    assert len(findings) == 1
    assert "`orjson`: PyPI's latest release is 3.13.1, `uv.lock` has 3.13.0" in findings[0]
    assert "PYSEC-2026-4403, PYSEC-2026-4405" in findings[0]


def test_a_listed_fix_is_reported(pypi: FakePyPI) -> None:
    pypi.records["orjson/3.13.0"][1]["fixed_in"] = ["3.13.1"]
    assert _review(pypi) == ["PYSEC-2026-4405: PyPI lists a fix for `orjson`: 3.13.1."]


def test_a_fix_in_the_alias_record_is_reported(pypi: FakePyPI) -> None:
    pypi.records["diskcache/5.6.3"][1]["fixed_in"] = ["5.6.4"]
    assert _review(pypi) == ["PYSEC-2026-2447: PyPI lists a fix for `diskcache`: 5.6.4."]


def test_an_advisory_no_longer_listed_is_reported(pypi: FakePyPI) -> None:
    pypi.records["orjson/3.13.0"] = pypi.records["orjson/3.13.0"][:1]
    assert _review(pypi) == [
        "PYSEC-2026-4405: PyPI no longer lists it for `orjson` 3.13.0 (renamed or removed?)."
    ]


def test_a_withdrawn_advisory_is_reported(pypi: FakePyPI) -> None:
    """pip-audit skips withdrawn records, so an ignore would outlive its reason unnoticed."""
    pypi.records["orjson/3.13.0"][1]["withdrawn"] = "2027-01-04T00:00:00Z"
    pypi.records["orjson/3.13.0"][1]["fixed_in"] = ["3.13.1"]
    assert _review(pypi) == ["PYSEC-2026-4405: PyPI marks it withdrawn for `orjson` 3.13.0."]


def test_a_withdrawn_alias_record_does_not_hide_the_standing_one(pypi: FakePyPI) -> None:
    pypi.records["diskcache/5.6.3"][1]["withdrawn"] = "2027-01-04T00:00:00Z"
    assert _review(pypi) == []


def test_a_package_gone_from_the_lock_is_reported(pypi: FakePyPI) -> None:
    lock = UV_LOCK.replace('[[package]]\nname = "diskcache"\nversion = "5.6.3"\n\n', "")
    assert review(accepted_advisories(SECURITY_MD), lock, pypi) == (
        ["`diskcache` is no longer in `uv.lock`: remove the exceptions for PYSEC-2026-2447."],
        [],
    )
    assert all("diskcache" not in url for url in pypi.urls)


@pytest.mark.parametrize(
    "error", [urllib.error.URLError("no route"), TimeoutError("slow"), KeyError("info")]
)
def test_main_says_when_pypi_could_not_be_checked(
    error: Exception,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An outage must not look like a finding: it exits 2, not 1, and judges nothing."""

    def failing(url: str) -> dict[str, Any]:
        raise error

    (tmp_path / "SECURITY.md").write_text(SECURITY_MD, encoding="utf-8")
    (tmp_path / "uv.lock").write_text(UV_LOCK, encoding="utf-8")
    assert main(["--root", str(tmp_path)], fetch=failing) == 2
    out = capsys.readouterr().out
    assert "**Not checked:** PyPI could not be checked for `orjson`." in out
    assert out.rstrip().endswith("**Not judged:** rerun; if it persists, investigate.")
    assert "Could not check `diskcache` on PyPI" in caplog.text


def test_an_outage_for_one_package_never_hides_anothers_finding(
    pypi: FakePyPI, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pypi.latest["diskcache"] = "5.7.0"

    def orjson_down(url: str) -> dict[str, Any]:
        if "/orjson/" in url:
            raise TimeoutError("slow")
        return pypi(url)

    (tmp_path / "SECURITY.md").write_text(SECURITY_MD, encoding="utf-8")
    (tmp_path / "uv.lock").write_text(UV_LOCK, encoding="utf-8")
    assert main(["--root", str(tmp_path)], fetch=orjson_down) == 1
    out = capsys.readouterr().out
    assert "PyPI's latest release is 5.7.0" in out
    assert "**Not checked:** PyPI could not be checked for `orjson`." in out
    assert out.rstrip().endswith("**Not as documented.**")


def test_a_malformed_lock_is_a_local_error_not_an_outage(pypi: FakePyPI) -> None:
    with pytest.raises(tomllib.TOMLDecodeError):
        review(accepted_advisories(SECURITY_MD), "not = [toml", pypi)
    assert pypi.urls == []


def test_main_reports_and_sets_the_exit_status(
    pypi: FakePyPI, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "SECURITY.md").write_text(SECURITY_MD, encoding="utf-8")
    (tmp_path / "uv.lock").write_text(UV_LOCK, encoding="utf-8")
    assert main(["--root", str(tmp_path)], fetch=pypi) == 0
    out = capsys.readouterr().out
    assert "PYSEC-2026-4405 (`orjson`)" in out
    assert out.rstrip().endswith("every acceptance holds as documented.**")
    pypi.latest["diskcache"] = "5.7.0"
    assert main(["--root", str(tmp_path)], fetch=pypi) == 1
    assert capsys.readouterr().out.rstrip().endswith("**Not as documented.**")


def test_fetch_json_reads_the_url(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[tuple[str, float]] = []

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        opened.append((url, timeout))
        return io.BytesIO(b'{"info": {"version": "1.0"}}')

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    url = f"{advisory_watch.PYPI}/orjson/json"
    assert advisory_watch.fetch_json(url) == {"info": {"version": "1.0"}}
    assert opened == [(url, advisory_watch.TIMEOUT_SECONDS)]


def test_the_repository_documents_what_it_watches() -> None:
    """The real SECURITY.md parses, and every documented package is in the real uv.lock."""
    advisories = accepted_advisories((REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8"))
    assert advisories
    lock = (REPO_ROOT / "uv.lock").read_text(encoding="utf-8")
    for package in set(advisories.values()):
        assert locked_version(lock, package)
