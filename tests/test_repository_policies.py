"""Repository policy checks that are not tied to the ML package.

Accepted pip-audit advisories must be documented, so that a vulnerability can never be
suppressed silently (SECURITY.md, "Accepted advisories").
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SECURITY_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "security.yml"
SECURITY_POLICY = REPO_ROOT / "SECURITY.md"
REQUIRED_FIELDS = (
    "Advisory",
    "Package",
    "Affected versions",
    "Version in `uv.lock`",
    "Dependency path",
    "Issue",
    "Why it is accepted",
    "Accepted",
    "Revisit when",
)


def _ignored_vulnerabilities() -> list[str]:
    workflow = yaml.safe_load(SECURITY_WORKFLOW.read_text(encoding="utf-8"))
    for step in workflow["jobs"]["pip-audit"]["steps"]:
        if str(step.get("uses", "")).startswith("pypa/gh-action-pip-audit@"):
            raw = str(step.get("with", {}).get("ignore-vulns", ""))
            return [token for token in re.split(r"[\s,]+", raw) if token]
    pytest.fail("pip-audit step not found in security.yml")


def _documented_sections() -> dict[str, str]:
    text = SECURITY_POLICY.read_text(encoding="utf-8")
    accepted = text.split("## Accepted advisories", 1)[1].split("\n## ", 1)[0]
    parts = re.split(r"^### (\S+)\s*$", accepted, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def test_pip_audit_ignores_only_documented_advisories() -> None:
    ignored = _ignored_vulnerabilities()
    documented = _documented_sections()
    undocumented = sorted(set(ignored) - set(documented))
    assert not undocumented, f"ignored in security.yml but not documented: {undocumented}"


def test_documented_advisories_are_actually_ignored() -> None:
    """A stale SECURITY.md section would claim an exception that no longer exists."""
    stale = sorted(set(_documented_sections()) - set(_ignored_vulnerabilities()))
    assert not stale, f"documented in SECURITY.md but not ignored in security.yml: {stale}"


@pytest.mark.parametrize("advisory", sorted(_documented_sections()))
def test_documented_advisory_has_every_field(advisory: str) -> None:
    section = _documented_sections()[advisory]
    for field in REQUIRED_FIELDS:
        match = re.search(rf"^\| {re.escape(field)} \| (.+) \|$", section, flags=re.MULTILINE)
        assert match, f"{advisory}: missing field {field!r}"
        assert match.group(1).strip(), f"{advisory}: empty field {field!r}"
