"""Watch the accepted pip-audit advisories for a fix (SECURITY.md, "Accepted advisories").

pip-audit is told to ignore each accepted advisory's ID, so it cannot report when one is fixed.
This tool can. For every package with an accepted advisory, it reports:

* a newer release on PyPI than the version in ``uv.lock``;
* a fixed version listed in PyPI's record of an accepted advisory;
* an accepted advisory that PyPI no longer lists for the locked version, or marks as withdrawn;
* a package with an accepted advisory that ``uv.lock`` no longer contains.

Each means the acceptance must be reassessed, and the exception removed once a fix is locked and
verified. It cannot notice a fix released only as a pre-release, or one that PyPI's records do
not list. Run it from the repository root: ``python -m goldenhour.advisory_watch``. It reads
``SECURITY.md`` and ``uv.lock``, queries PyPI's JSON API and prints a Markdown report. It exits
with status 1 if anything needs reassessment; otherwise 2 if PyPI could not be checked for a
package, and 0 if every acceptance holds. It uses only the standard library, so CI runs it
without installing the project.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import tomllib
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DESCRIPTION = "Check PyPI for a fix to any advisory accepted in SECURITY.md."
PYPI = "https://pypi.org/pypi"
TIMEOUT_SECONDS = 30
SECTION = re.compile(r"^### (\S+)\s*$", flags=re.MULTILINE)
PACKAGE_FIELD = re.compile(r"^\| Package \| `([^`]+)`", flags=re.MULTILINE)

Fetch = Callable[[str], dict[str, Any]]


def accepted_advisories(security_md: str) -> dict[str, str]:
    """Map each accepted advisory's ID to its package, as SECURITY.md documents them.

    Args:
        security_md: The text of SECURITY.md.

    Returns:
        The package of each advisory section under "Accepted advisories".

    Raises:
        ValueError: If a section names no package in backticks.
    """
    accepted = security_md.split("## Accepted advisories", 1)[1].split("\n## ", 1)[0]
    parts = SECTION.split(accepted)
    advisories: dict[str, str] = {}
    for ident, body in zip(parts[1::2], parts[2::2], strict=True):
        package = PACKAGE_FIELD.search(body)
        if package is None:
            raise ValueError(f"{ident}: its Package field names no package in backticks")
        advisories[ident] = package.group(1)
    return advisories


def locked_version(uv_lock: str, package: str) -> str:
    """The version of a package in uv.lock.

    Args:
        uv_lock: The text of uv.lock.
        package: The package name.

    Returns:
        Its locked version.

    Raises:
        KeyError: If uv.lock has no such package.
    """
    for entry in tomllib.loads(uv_lock)["package"]:
        if entry.get("name") == package:
            return str(entry["version"])
    raise KeyError(f"{package} is not in uv.lock")


def _review_package(package: str, ids: list[str], locked: str, fetch: Fetch) -> list[str]:
    """What calls for reassessing one package's accepted advisories, according to PyPI."""
    findings: list[str] = []
    latest = str(fetch(f"{PYPI}/{package}/json")["info"]["version"])
    if latest != locked:
        findings.append(
            f"`{package}`: PyPI's latest release is {latest}, `uv.lock` has {locked}. "
            f"Check whether it fixes {', '.join(ids)}."
        )
    records = fetch(f"{PYPI}/{package}/{locked}/json").get("vulnerabilities") or []
    for ident in ids:
        listed = [r for r in records if ident in (r.get("id"), *(r.get("aliases") or []))]
        # pip-audit skips withdrawn records too, so only the others still stand.
        standing = [r for r in listed if r.get("withdrawn") is None]
        if not listed:
            findings.append(
                f"{ident}: PyPI no longer lists it for `{package}` {locked} (renamed or removed?)."
            )
        elif not standing:
            findings.append(f"{ident}: PyPI marks it withdrawn for `{package}` {locked}.")
        fixes = sorted({str(v) for r in standing for v in r.get("fixed_in") or []})
        if fixes:
            findings.append(f"{ident}: PyPI lists a fix for `{package}`: {', '.join(fixes)}.")
    return findings


def review(advisories: dict[str, str], uv_lock: str, fetch: Fetch) -> tuple[list[str], list[str]]:
    """Everything that calls for reassessing an accepted advisory.

    Each package is checked on its own, so a PyPI failure for one never hides another's finding.
    A malformed ``uv.lock`` is a local error, not a PyPI failure: it is raised.

    Args:
        advisories: Each accepted advisory's ID, mapped to its package.
        uv_lock: The text of uv.lock.
        fetch: Returns the JSON document at a PyPI URL.

    Returns:
        One line per finding, empty if every checked acceptance holds as documented; and the
        packages PyPI could not be checked for.
    """
    findings: list[str] = []
    unchecked: list[str] = []
    for package in sorted(set(advisories.values())):
        ids = sorted(i for i, p in advisories.items() if p == package)
        try:
            locked = locked_version(uv_lock, package)
        except KeyError:
            findings.append(
                f"`{package}` is no longer in `uv.lock`: remove the exceptions for "
                f"{', '.join(ids)}."
            )
            continue
        try:
            findings += _review_package(package, ids, locked, fetch)
        except (OSError, ValueError, KeyError, TypeError):
            # Network errors and timeouts are OSErrors; an unexpected answer raises the others.
            logger.exception("Could not check `%s` on PyPI", package)
            unchecked.append(package)
    return findings, unchecked


def report(advisories: dict[str, str], findings: list[str], unchecked: list[str]) -> str:
    """The Markdown report.

    Args:
        advisories: Each accepted advisory's ID, mapped to its package.
        findings: What `review` found.
        unchecked: The packages PyPI could not be checked for.

    Returns:
        The report, with the verdict last.
    """
    watched = ", ".join(f"{i} (`{p}`)" for i, p in sorted(advisories.items()))
    lines = ["# Accepted advisories", "", f"Watched: {watched}.", ""]
    lines += [f"- **Reassess:** {f}" for f in findings]
    lines += [f"- **Not checked:** PyPI could not be checked for `{p}`." for p in unchecked]
    if findings:
        lines += ["", "Reassess them (SECURITY.md, 'Accepted advisories'). **Not as documented.**"]
    elif unchecked:
        lines += ["", "**Not judged:** rerun; if it persists, investigate."]
    else:
        lines += ["**No fix and no newer release: every acceptance holds as documented.**"]
    return "\n".join(lines) + "\n"


def fetch_json(url: str) -> dict[str, Any]:
    """The JSON document at a URL.

    Args:
        url: A PyPI JSON API URL, built from package names in SECURITY.md.

    Returns:
        The parsed document.
    """
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310
        document: dict[str, Any] = json.load(response)
    return document


def main(argv: Sequence[str] | None = None, fetch: Fetch = fetch_json) -> int:
    """Command-line entry point: print the report.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).
        fetch: Returns the JSON document at a PyPI URL.

    Returns:
        1 if an acceptance needs reassessing; else 2 if PyPI could not be checked for a package;
        else 0.
    """
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--root", type=Path, default=Path(), help="the repository root")
    args = parser.parse_args(argv)
    advisories = accepted_advisories((args.root / "SECURITY.md").read_text(encoding="utf-8"))
    uv_lock = (args.root / "uv.lock").read_text(encoding="utf-8")
    findings, unchecked = review(advisories, uv_lock, fetch)
    sys.stdout.write(report(advisories, findings, unchecked))
    if findings:
        return 1
    return 2 if unchecked else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
