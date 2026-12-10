"""Verify a downloaded set of release assets against the commit they come from (#99, ADR-0016).

``release-assets.yml`` rebuilds a tag, stops unless the build reproduced the committed outputs,
and attaches the files with ``SHA256SUMS`` and ``SOURCE_COMMIT``. The upload job checks only the
checksums and the tag's commit, which catch corruption in transit, not a wrong build. This tool
checks a downloaded copy of the assets against the commit they claim to come from:

1. ``SHA256SUMS`` lists every other file, and every hash matches.
2. ``SOURCE_COMMIT`` is the expected commit.
3. Each published DVC output has the md5 that the build's own ``dvc.lock`` records for it.
4. The build's ``dvc.lock`` has the committed one's stages, commands, parameters and paths. Its
   hashes are listed where they differ, not judged: they change with the platform (ADR-0015).
5. Each asset with a committed counterpart is judged by ADR-0015's rules
   (``goldenhour.reproduction.judge``).
6. No Parquet asset holds a sealed test year (``splits.test_years`` in ``params.yaml`` at the
   commit). A Parquet asset without a ``collision_year`` column fails: it cannot show that.

The tool reads and hashes files only. It never unpickles the model.

Run it in a checkout that has the commit:
``python -m goldenhour.release_assets <directory> --commit <tag or sha>``. It prints a Markdown
report and exits with status 1 if any check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
import yaml

from goldenhour.reproduction import DEFAULT_CONFIG_PATH, REPO_ROOT, Tolerance, judge, load_config

Reader = Callable[[str], bytes]
"""A repository file's bytes at the commit the assets claim to come from."""

CHECKSUMS = "SHA256SUMS"
SOURCE_COMMIT = "SOURCE_COMMIT"
LOCK = "dvc.lock"
YEAR_COLUMN = "collision_year"

# The collect step of release-assets.yml: where each repository path lands among the assets.
# A policy test checks this against the workflow.
_FIXED_NAMES = {
    "models/baselines.pkl": "baselines.pkl",
    "data/processed/collisions.parquet": "collisions_processed.parquet",
    "data/features/collisions.parquet": "collisions_features.parquet",
    "data/predictions/baselines_validation.parquet": "baselines_validation_predictions.parquet",
    "data/manifest.json": "data_manifest.json",
    "dvc.lock": LOCK,
}


def asset_name(path: str) -> str | None:
    """The asset a repository path is published as, or ``None`` if it is not published.

    Args:
        path: A repository path, with forward slashes.

    Returns:
        The asset's file name.
    """
    if path in _FIXED_NAMES:
        return _FIXED_NAMES[path]
    pure = PurePosixPath(path)
    parent = str(pure.parent)
    if (parent, pure.suffix) in {("reports/metrics", ".json"), ("reports/tables", ".md")}:
        return pure.name
    if parent == "reports/data_quality" and pure.suffix == ".json":
        return f"data_quality_{pure.name}"
    return None


@dataclass
class Report:
    """The Markdown report and the failures found so far."""

    lines: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    def note(self, text: str) -> None:
        """Add a line to the report."""
        self.lines.append(text)

    def fail(self, text: str) -> None:
        """Record a failure, and show it in the report."""
        self.failures.append(text)
        self.lines.append(f"- **Fails:** {text}")

    def text(self) -> str:
        """The whole report, with the verdict last."""
        verdict = "All checks pass." if not self.failures else f"{len(self.failures)} failures."
        return "\n".join([*self.lines, "", f"**{verdict}**"]) + "\n"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def check_checksums(directory: Path, report: Report) -> None:
    """Check 1: ``SHA256SUMS`` lists every other file, and every hash matches.

    Args:
        directory: The downloaded assets.
        report: Where the result goes.
    """
    report.note(f"## 1. {CHECKSUMS}\n")
    sums = directory / CHECKSUMS
    if not sums.is_file():
        report.fail(f"no {CHECKSUMS}")
        return
    listed: dict[str, str] = {}
    for row in sums.read_text(encoding="utf-8").splitlines():
        parts = row.split(maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            report.fail(f"malformed line in {CHECKSUMS}: {row!r}")
            continue
        # sha256sum marks binary-mode lines with "*" before the name.
        listed[parts[1].removeprefix("*")] = parts[0].lower()
    files = {p.name for p in directory.iterdir() if p.is_file()} - {CHECKSUMS}
    if set(listed) != files:
        report.fail(f"listed and present files differ: {sorted(set(listed) ^ files)}")
    bad = sorted(n for n, d in listed.items() if n in files and _sha256(directory / n) != d)
    for name in bad:
        report.fail(f"{name}: its SHA-256 is not the listed one")
    if not bad and set(listed) == files:
        report.note(f"Every one of the {len(files)} other files is listed, and every hash matches.")


def check_source_commit(directory: Path, commit: str, report: Report) -> None:
    """Check 2: ``SOURCE_COMMIT`` is the expected commit.

    Args:
        directory: The downloaded assets.
        commit: The expected commit's full SHA.
        report: Where the result goes.
    """
    report.note(f"\n## 2. {SOURCE_COMMIT}\n")
    path = directory / SOURCE_COMMIT
    if not path.is_file():
        report.fail(f"no {SOURCE_COMMIT}")
        return
    source = path.read_text(encoding="utf-8").strip()
    if source == commit:
        report.note(f"`{source}`, the expected commit.")
    else:
        report.fail(f"{SOURCE_COMMIT} is {source}, not {commit}")


def _entries(body: dict[str, Any], key: str) -> dict[str, str | None]:
    return {entry["path"]: entry.get("md5") for entry in body.get(key, [])}


def check_lock_outputs(directory: Path, build_lock: dict[str, Any], report: Report) -> None:
    """Check 3: each published DVC output has the md5 the build's ``dvc.lock`` records.

    Args:
        directory: The downloaded assets.
        build_lock: The parsed ``dvc.lock`` among the assets.
        report: Where the result goes.
    """
    report.note("\n## 3. Published DVC outputs against the build's dvc.lock\n")
    report.note("| Output | Asset | Verdict |\n|---|---|---|")
    for body in build_lock["stages"].values():
        for path, md5 in _entries(body, "outs").items():
            name = asset_name(path)
            if name is None:
                continue
            asset = directory / name
            if not asset.is_file():
                report.fail(f"{path}: not among the assets as {name}")
            elif _md5(asset) != md5:
                report.fail(f"{path}: the md5 of {name} is not the build lock's")
            else:
                report.note(f"| `{path}` | `{name}` | the lock's md5 |")


def check_lock_against_committed(
    build_lock: dict[str, Any], committed_lock: dict[str, Any], report: Report
) -> None:
    """Check 4: the build's ``dvc.lock`` has the committed one's structure.

    Stages, commands, parameters and the paths of dependencies and outputs must be equal. Hashes
    that differ are listed, not judged (ADR-0015).

    Args:
        build_lock: The parsed ``dvc.lock`` among the assets.
        committed_lock: The parsed ``dvc.lock`` at the commit.
        report: Where the result goes.
    """
    report.note("\n## 4. The build's dvc.lock against the committed one\n")
    built, committed = build_lock["stages"], committed_lock["stages"]
    if set(built) != set(committed):
        report.fail(f"different stages: {sorted(set(built) ^ set(committed))}")
    report.note("| Stage | Hashes that differ (not judged) |\n|---|---|")
    for stage in sorted(set(built) & set(committed)):
        ours, theirs = built[stage], committed[stage]
        if ours["cmd"] != theirs["cmd"] or ours.get("params") != theirs.get("params"):
            report.fail(f"{stage}: a different command or parameters")
        differing = []
        for key in ("deps", "outs"):
            mine, other = _entries(ours, key), _entries(theirs, key)
            if set(mine) != set(other):
                report.fail(f"{stage}: different {key}: {sorted(set(mine) ^ set(other))}")
            differing += [p for p in sorted(mine) if p in other and mine[p] != other[p]]
        shown = ", ".join(f"`{p}`" for p in differing) or "none"
        report.note(f"| {stage} | {shown} |")


def check_reports(
    directory: Path, tracked: Iterable[str], read: Reader, tolerance: Tolerance, report: Report
) -> None:
    """Check 5: each asset with a committed counterpart is judged by ADR-0015's rules.

    Args:
        directory: The downloaded assets.
        tracked: The repository paths git tracks at the commit.
        read: Reads a repository file at the commit.
        tolerance: Allowed distance between two floats.
        report: Where the result goes.
    """
    report.note("\n## 5. Published reports against the committed files (ADR-0015)\n")
    report.note("| Committed file | Asset | Verdict |\n|---|---|---|")
    for path in sorted(tracked):
        name = asset_name(path)
        if name is None or path == LOCK:
            continue
        asset = directory / name
        if not asset.is_file():
            report.fail(f"{path}: committed, but not among the assets as {name}")
            continue
        verdict = judge(path, read(path), asset.read_bytes(), tolerance)
        if verdict.outcome == "differs":
            report.fail(f"{path}: {verdict.detail}")
        else:
            report.note(f"| `{path}` | `{name}` | {verdict.outcome}: {verdict.detail} |")


def check_years(directory: Path, sealed: Iterable[int], report: Report) -> None:
    """Check 6: no Parquet asset holds a sealed test year.

    Args:
        directory: The downloaded assets.
        sealed: The test years.
        report: Where the result goes.
    """
    report.note("\n## 6. Years in the Parquet assets\n")
    report.note("| Asset | Rows per year |\n|---|---|")
    sealed_years = set(sealed)
    for path in sorted(directory.glob("*.parquet")):
        try:
            years = pd.read_parquet(path, columns=[YEAR_COLUMN])[YEAR_COLUMN]
        except (KeyError, ValueError):
            report.fail(f"{path.name}: no {YEAR_COLUMN} column, so its years cannot be checked")
            continue
        counts = years.value_counts().sort_index()
        per_year = {
            int(year): int(n)
            for year, n in zip(counts.index.tolist(), counts.tolist(), strict=True)
        }
        if set(per_year) & sealed_years:
            found = sorted(set(per_year) & sealed_years)
            report.fail(f"{path.name}: holds the sealed year(s) {found}")
        shown = ", ".join(f"{year}: {n:,}" for year, n in per_year.items())
        report.note(f"| `{path.name}` | {shown} |")


def verify(
    directory: Path, commit: str, tracked: Sequence[str], read: Reader, tolerance: Tolerance
) -> Report:
    """Run every check on a downloaded assets directory.

    Args:
        directory: The downloaded assets.
        commit: The full SHA of the commit they should come from.
        tracked: The repository paths git tracks at that commit.
        read: Reads a repository file at that commit.
        tolerance: Allowed distance between two floats.

    Returns:
        The report, with its failures.
    """
    report = Report()
    names = sorted(p.name for p in directory.iterdir() if p.is_file())
    report.note(f"# Release assets in `{directory.name}`: {len(names)} files\n")
    check_checksums(directory, report)
    check_source_commit(directory, commit, report)
    if (directory / LOCK).is_file():
        build_lock = yaml.safe_load((directory / LOCK).read_text(encoding="utf-8"))
        check_lock_outputs(directory, build_lock, report)
        committed_lock = yaml.safe_load(read(LOCK).decode("utf-8"))
        check_lock_against_committed(build_lock, committed_lock, report)
    else:
        report.fail(f"no {LOCK} among the assets")
    check_reports(directory, tracked, read, tolerance, report)
    params = yaml.safe_load(read("params.yaml").decode("utf-8"))
    check_years(directory, params["splits"]["test_years"], report)
    return report


def _git(*args: str) -> bytes:
    # A fixed git command, run in the repository, on a revision the caller gave.
    command = ["git", *args]
    return subprocess.run(command, check=True, capture_output=True, cwd=REPO_ROOT).stdout  # noqa: S603


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: verify a directory and print the report.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).

    Returns:
        1 if a check fails, else 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("directory", type=Path, help="the downloaded release assets")
    parser.add_argument("--commit", required=True, help="the tag or commit they come from")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args(argv)
    commit = _git("rev-parse", "--verify", f"{args.commit}^{{commit}}").decode("ascii").strip()
    listing = _git("ls-tree", "-r", "--name-only", "-z", commit).decode("utf-8")
    report = verify(
        args.directory,
        commit,
        [name for name in listing.split("\0") if name],
        lambda path: _git("show", f"{commit}:{path}"),
        load_config(args.config).numbers,
    )
    sys.stdout.write(report.text())
    return 1 if report.failures else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
