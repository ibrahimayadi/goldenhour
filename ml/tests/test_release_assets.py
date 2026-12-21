"""Tests for verifying downloaded release assets (goldenhour.release_assets, issue #99)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from goldenhour import release_assets
from goldenhour.release_assets import Report, asset_name, verify
from goldenhour.reproduction import REPO_ROOT

COMMIT = "a" * 40
# Not a pickle: the tool must hash the model without ever loading it.
MODEL = b"not a pickle; loading it would fail"
TOLERANCE_YAML = b"numbers:\n  relative: 1.0e-9\n  absolute: 1.0e-9\n"
TIGHT_YAML = b"numbers:\n  relative: 1.0e-15\n  absolute: 1.0e-15\n"


def _md5(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def _parquet(path: Path, years: list[int | None], column: str = "collision_year") -> bytes:
    frame = pd.DataFrame({column: pd.array(years, dtype="Int64"), "x": range(len(years))})
    frame.to_parquet(path)
    data = path.read_bytes()
    path.unlink()
    return data


def _lock(outs: dict[str, str], cmd: str = "python -m goldenhour.build") -> dict[str, Any]:
    return {
        "schema": "2.0",
        "stages": {
            "build": {
                "cmd": cmd,
                "deps": [{"path": "ml/src/goldenhour/build.py", "md5": "d" * 32}],
                "params": {"params.yaml": {"splits.test_years": [2024]}},
                "outs": [{"path": path, "md5": md5} for path, md5 in outs.items()],
            }
        },
    }


def _verdict(failures: list[str]) -> str:
    count = len(failures)
    return f"**{count} failure{'' if count == 1 else 's'}.**"


class Assets:
    """A downloaded assets directory and the commit it comes from, both editable by a test."""

    def __init__(self, root: Path) -> None:
        self.directory = root / "dist"
        self.directory.mkdir()
        self.scratch = root / "scratch.parquet"
        processed = _parquet(self.scratch, [2019, 2019, 2023, 2025])
        metrics = json.dumps({"pr_auc": 0.3624401, "n": 82468}).encode()
        self.committed: dict[str, bytes] = {
            "params.yaml": b"splits:\n  test_years: [2024]\n",
            "ml/configs/reproduction.yaml": TOLERANCE_YAML,
            "reports/metrics/baselines.json": metrics,
            "reports/tables/baselines_validation.md": b"| a |\n|---|\n",
            "reports/data_quality/contracts.json": b'{"rows": 3}',
            "data/manifest.json": b'{"files": []}',
            "README.md": b"not published",
        }
        outs = {
            "data/processed/collisions.parquet": _md5(processed),
            "models/baselines.pkl": _md5(MODEL),
            "reports/metrics/baselines.json": _md5(metrics),
            "reports/figures/f.png": "f" * 32,  # not published
        }
        self.build_lock = _lock(outs)
        # The committed lock: the same pipeline, with another platform's hash for the Parquet.
        self.committed["dvc.lock"] = yaml.safe_dump(
            _lock({**outs, "data/processed/collisions.parquet": "e" * 32})
        ).encode()
        self.files: dict[str, bytes] = {
            "collisions_processed.parquet": processed,
            "baselines.pkl": MODEL,
            "baselines.json": metrics,
            "baselines_validation.md": self.committed["reports/tables/baselines_validation.md"],
            "data_quality_contracts.json": self.committed["reports/data_quality/contracts.json"],
            "data_manifest.json": self.committed["data/manifest.json"],
            "SOURCE_COMMIT": f"{COMMIT}\n".encode(),
        }

    def set_processed(self, data: bytes) -> None:
        """Replace the processed Parquet asset, and its md5 in the build's lock."""
        self.files["collisions_processed.parquet"] = data
        self.build_lock["stages"]["build"]["outs"][0]["md5"] = _md5(data)

    def write(self, checksums: bool = True) -> Path:
        """Write the files, the build's lock and, unless told not to, SHA256SUMS."""
        files = {**self.files, "dvc.lock": yaml.safe_dump(self.build_lock).encode()}
        for name, data in files.items():
            (self.directory / name).write_bytes(data)
        if checksums:
            sums = "".join(
                f"{hashlib.sha256(d).hexdigest()}  {n}\n" for n, d in sorted(files.items())
            )
            (self.directory / "SHA256SUMS").write_text(sums, encoding="utf-8")
        return self.directory

    def verify(self) -> Report:
        """Run the tool on the written directory, with the commit's own tolerance."""
        return verify(self.directory, COMMIT, sorted(self.committed), self.committed.__getitem__)


@pytest.fixture
def assets(tmp_path: Path) -> Assets:
    return Assets(tmp_path)


def test_a_faithful_download_passes(assets: Assets) -> None:
    assets.write()
    report = assets.verify()
    assert report.failures == []
    text = report.text()
    assert text.rstrip().endswith("**All checks pass.**")
    # The Parquet hash differs from the committed lock's: listed, not judged (ADR-0015).
    assert "| build | `data/processed/collisions.parquet` |" in text
    assert "| `collisions_processed.parquet` | 4 | 2019: 2, 2023: 1, 2025: 1 |" in text


def test_a_float_within_the_tolerance_is_reproduced(assets: Assets) -> None:
    metrics = json.dumps({"pr_auc": 0.3624401 + 1e-13, "n": 82468}).encode()
    assets.files["baselines.json"] = metrics
    assets.build_lock["stages"]["build"]["outs"][2]["md5"] = _md5(metrics)
    assets.write()
    assert assets.verify().failures == []


def test_the_tolerance_is_the_commits(assets: Assets) -> None:
    """The same gap fails when the commit's reproduction.yaml is tighter."""
    assets.committed["ml/configs/reproduction.yaml"] = TIGHT_YAML
    failures = _gap_failures(assets)
    assert any(f.startswith("reports/metrics/baselines.json: 1 values differ") for f in failures)


def _gap_failures(assets: Assets) -> list[str]:
    metrics = json.dumps({"pr_auc": 0.3624401 + 1e-13, "n": 82468}).encode()
    assets.files["baselines.json"] = metrics
    assets.build_lock["stages"]["build"]["outs"][2]["md5"] = _md5(metrics)
    assets.write()
    return assets.verify().failures


def test_the_sealed_years_are_the_commits(assets: Assets) -> None:
    """With 2023 sealed at the commit, the 2023 rows fail: no year is hard-coded."""
    assets.committed["params.yaml"] = b"splits:\n  test_years: [2023]\n"
    assets.write()
    failures = assets.verify().failures
    assert "collisions_processed.parquet: holds the sealed year(s) [2023]" in failures


@pytest.mark.parametrize(
    "test_years", [b"[]", b"['2024']", b"[2024, '2025']", b"2024", b"[true]", b"null"], ids=repr
)
def test_sealed_years_that_are_not_a_list_of_years_fail(assets: Assets, test_years: bytes) -> None:
    """An empty or malformed list cannot let a sealed-year row through unremarked."""
    assets.committed["params.yaml"] = b"splits:\n  test_years: " + test_years + b"\n"
    assets.set_processed(_parquet(assets.scratch, [2023, 2024]))
    assets.write()
    failures = assets.verify().failures
    assert any(f.startswith("the commit's sealed years are not a non-empty list") for f in failures)


def test_binary_mode_checksum_lines_are_read(assets: Assets) -> None:
    directory = assets.write()
    sums = directory / "SHA256SUMS"
    sums.write_text(sums.read_text(encoding="utf-8").replace("  ", " *"), encoding="utf-8")
    assert assets.verify().failures == []


def test_an_empty_directory_fails(assets: Assets) -> None:
    failures = assets.verify().failures
    for expected in ("no SHA256SUMS", "no SOURCE_COMMIT", "no dvc.lock among the assets"):
        assert expected in failures


def _tamper(assets: Assets) -> None:
    assets.write()
    (assets.directory / "baselines.pkl").write_bytes(MODEL + b"!")


def _unlisted(assets: Assets) -> None:
    assets.write()
    (assets.directory / "extra.txt").write_bytes(b"x")


def _no_checksums(assets: Assets) -> None:
    assets.write(checksums=False)


def _malformed(assets: Assets) -> None:
    assets.write()
    with (assets.directory / "SHA256SUMS").open("a", encoding="utf-8") as handle:
        handle.write("abc  short.txt\n")


def _twice(assets: Assets) -> None:
    assets.write()
    sums = assets.directory / "SHA256SUMS"
    sums.write_text(f"{'0' * 64}  baselines.pkl\n" + sums.read_text(encoding="utf-8"))


def _unexpected(assets: Assets) -> None:
    # A Parquet file under another suffix, listed in SHA256SUMS: only check 2 catches it.
    assets.files["test_rows.bin"] = _parquet(assets.scratch, [2024])
    assets.write()


def _subdirectory(assets: Assets) -> None:
    # Sealed-year rows one level down: no other check reads a subdirectory.
    assets.write()
    (assets.directory / "extra").mkdir()
    (assets.directory / "extra" / "rows.parquet").write_bytes(_parquet(assets.scratch, [2024]))


def _link(assets: Assets) -> None:
    # A link to a faithful copy of the model: every other check reads through it and passes.
    assets.write()
    copy = assets.scratch.with_name("baselines.pkl")
    copy.write_bytes(MODEL)
    (assets.directory / "baselines.pkl").unlink()
    try:
        (assets.directory / "baselines.pkl").symlink_to(copy)
    except OSError:  # Windows without the symlink privilege; CI runs on Linux
        pytest.skip("cannot create a symbolic link here")


def _wrong_commit(assets: Assets) -> None:
    assets.files["SOURCE_COMMIT"] = b"b" * 40
    assets.write()


def _no_source_commit(assets: Assets) -> None:
    del assets.files["SOURCE_COMMIT"]
    assets.write()


def _missing_output(assets: Assets) -> None:
    del assets.files["collisions_processed.parquet"]
    assets.write()


def _lock_md5(assets: Assets) -> None:
    assets.build_lock["stages"]["build"]["outs"][1]["md5"] = "0" * 32
    assets.write()


def _command(assets: Assets) -> None:
    assets.build_lock["stages"]["build"]["cmd"] = "python -m something.else"
    assets.write()


def _params(assets: Assets) -> None:
    assets.build_lock["stages"]["build"]["params"]["params.yaml"]["splits.test_years"] = []
    assets.write()


def _stage(assets: Assets) -> None:
    assets.build_lock["stages"]["extra"] = {"cmd": "true"}
    assets.write()


def _deps(assets: Assets) -> None:
    assets.build_lock["stages"]["build"]["deps"][0]["path"] = "ml/src/goldenhour/other.py"
    assets.write()


def _outs(assets: Assets) -> None:
    assets.build_lock["stages"]["build"]["outs"].pop(3)
    assets.write()


def _no_lock(assets: Assets) -> None:
    assets.write()
    (assets.directory / "dvc.lock").unlink()
    lines = (assets.directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    kept = [line for line in lines if not line.endswith("dvc.lock")]
    (assets.directory / "SHA256SUMS").write_text("\n".join(kept) + "\n", encoding="utf-8")


def _number(assets: Assets) -> None:
    metrics = json.dumps({"pr_auc": 0.37, "n": 82468}).encode()
    assets.files["baselines.json"] = metrics
    assets.build_lock["stages"]["build"]["outs"][2]["md5"] = _md5(metrics)
    assets.write()


def _missing_report(assets: Assets) -> None:
    del assets.files["data_quality_contracts.json"]
    assets.write()


def _sealed_year(assets: Assets) -> None:
    assets.set_processed(_parquet(assets.scratch, [2023, 2024]))
    assets.write()


def _null_years(assets: Assets) -> None:
    assets.set_processed(_parquet(assets.scratch, [2023, None, None]))
    assets.write()


def _no_year_column(assets: Assets) -> None:
    assets.set_processed(_parquet(assets.scratch, [2023], column="year"))
    assets.write()


def _unreadable(assets: Assets) -> None:
    assets.set_processed(b"not a Parquet file")
    assets.write()


@pytest.mark.parametrize(
    ("damage", "failure"),
    [
        (_tamper, "baselines.pkl: its SHA-256 is not the listed one"),
        (_unlisted, "listed and present files differ: ['extra.txt']"),
        (_no_checksums, "no SHA256SUMS"),
        (_malformed, "malformed line in SHA256SUMS"),
        (_twice, "listed twice in SHA256SUMS: ['baselines.pkl']"),
        (_unexpected, "unexpected assets: ['test_rows.bin']"),
        (_subdirectory, "not regular files: ['extra']"),
        (_link, "not regular files: ['baselines.pkl']"),
        (_wrong_commit, f"SOURCE_COMMIT is {'b' * 40}, not {COMMIT}"),
        (_no_source_commit, "no SOURCE_COMMIT"),
        (
            _missing_output,
            "data/processed/collisions.parquet: not among the assets as "
            "collisions_processed.parquet",
        ),
        (_lock_md5, "models/baselines.pkl: the md5 of baselines.pkl is not the build lock's"),
        (_command, "build: a different command or parameters"),
        (_params, "build: a different command or parameters"),
        (_stage, "different stages: ['extra']"),
        (_deps, "build: different deps"),
        (_outs, "build: different outs: ['reports/figures/f.png']"),
        (_no_lock, "no dvc.lock among the assets"),
        (_number, "reports/metrics/baselines.json: 1 values differ: $.pr_auc"),
        (_missing_report, "reports/data_quality/contracts.json: committed, but not among"),
        (_sealed_year, "collisions_processed.parquet: holds the sealed year(s) [2024]"),
        (_null_years, "collisions_processed.parquet: 2 rows without a collision_year"),
        (_no_year_column, "collisions_processed.parquet: no collision_year column"),
        (_unreadable, "collisions_processed.parquet: cannot be read as Parquet"),
    ],
)
def test_each_check_fails_on_its_own_damage(
    assets: Assets, damage: Callable[[Assets], None], failure: str
) -> None:
    damage(assets)
    report = assets.verify()
    assert any(f.startswith(failure) for f in report.failures), report.failures
    assert report.text().rstrip().endswith(_verdict(report.failures))


def test_the_command_line_reads_the_commit_through_git(
    assets: Assets,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    directory = assets.write()
    calls: list[tuple[str, ...]] = []

    def git(*args: str) -> bytes:
        calls.append(args)
        if args[0] == "rev-parse":
            return f"{COMMIT}\n".encode()
        if args[0] == "ls-tree":
            return "\0".join(sorted(assets.committed)).encode() + b"\0"
        return assets.committed[args[1].split(":", 1)[1]]

    monkeypatch.setattr(release_assets, "_git", git)
    assert release_assets.main([str(directory), "--commit", "v0.2.0"]) == 0
    assert calls[0] == ("rev-parse", "--verify", "v0.2.0^{commit}")
    assert ("show", f"{COMMIT}:params.yaml") in calls
    assert ("show", f"{COMMIT}:ml/configs/reproduction.yaml") in calls
    out = capsys.readouterr().out
    assert "(the commit's `ml/configs/reproduction.yaml`)" in out
    assert out.rstrip().endswith("**All checks pass.**")
    # An explicit --config replaces the commit's tolerance.
    tight = tmp_path / "tight.yaml"
    tight.write_bytes(TIGHT_YAML)
    _gap_failures(assets)
    assert release_assets.main([str(directory), "--commit", "v0.2.0"]) == 0
    assert release_assets.main([str(directory), "--commit", "v0.2.0", "--config", str(tight)]) == 1
    out = capsys.readouterr().out
    assert "**given in place of the commit's, for diagnosis only**" in out
    assert out.rstrip().endswith("**1 failure.**")


def test_the_names_match_the_release_workflow() -> None:
    """Each path the collect step of release-assets.yml copies lands where the tool looks."""
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "release-assets.yml").read_text(encoding="utf-8")
    )
    (collect,) = [
        step["run"]
        for step in workflow["jobs"]["build"]["steps"]
        if step.get("name") == "Collect the assets with their checksums"
    ]
    copies = re.findall(r"^cp (\S+) dist/(\S+)$", collect, flags=re.MULTILINE)
    assert len(copies) == 11
    for path, name in copies:
        assert asset_name(path) == name, path
    # The two copies by pattern, and the paths that are not published.
    assert "cp reports/metrics/*.json reports/tables/*.md dist/" in collect
    assert 'cp "$file" "dist/data_quality_$(basename "$file")"' in collect
    assert asset_name("reports/metrics/eda.json") == "eda.json"
    assert asset_name("reports/tables/baselines_validation.md") == "baselines_validation.md"
    assert asset_name("reports/data_quality/features.json") == "data_quality_features.json"
    for path in ("reports/figures/eda_1_rows_per_year.png", "data/raw", "README.md"):
        assert asset_name(path) is None
