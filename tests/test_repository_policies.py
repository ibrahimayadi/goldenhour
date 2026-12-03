"""Repository policy checks that are not tied to the ML package.

These run in CI on every pull request without a path filter (`ci.yml`, job `policy`).

* Accepted pip-audit advisories must be documented, must match the locked dependency version,
  and pip-audit must not be weakened by other means (SECURITY.md, "Accepted advisories").
* The project is pinned to Python 3.12; Dependabot must not propose newer Python minors.
* CI, the Docker image and the dev container use the same pinned uv version.
* The coverage-badge job keeps the security properties ADR-0004 relies on.
* The first release is v0.1.0 (spec §9: v0.x releases for M1-M6, v1.0.0 only at M7).
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SECURITY_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "security.yml"
SECURITY_POLICY = REPO_ROOT / "SECURITY.md"
DEPENDABOT = REPO_ROOT / ".github" / "dependabot.yml"
UV_LOCK = REPO_ROOT / "uv.lock"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
LOCAL_ACTIONS = REPO_ROOT / ".github" / "actions"
CI_WORKFLOW = WORKFLOWS / "ci.yml"
DOCKERFILE = REPO_ROOT / "Dockerfile"
RELEASE_CONFIG = REPO_ROOT / "release-please-config.json"
RELEASE_MANIFEST = REPO_ROOT / ".release-please-manifest.json"
DEVCONTAINER = REPO_ROOT / ".devcontainer" / "devcontainer.json"
SETUP_UV_ACTION = "astral-sh/setup-uv@"
PIP_AUDIT_ACTION = "pypa/gh-action-pip-audit@"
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


def _pip_audit_job_and_step() -> tuple[dict[str, Any], dict[str, Any]]:
    workflow = yaml.safe_load(SECURITY_WORKFLOW.read_text(encoding="utf-8"))
    job = workflow["jobs"]["pip-audit"]
    for step in job["steps"]:
        if str(step.get("uses", "")).startswith(PIP_AUDIT_ACTION):
            return job, step
    pytest.fail("pip-audit step not found in security.yml")


def _ignored_vulnerabilities() -> list[str]:
    _, step = _pip_audit_job_and_step()
    # The action splits ignore-vulns on whitespace only (action.py: `.split()`); match it.
    return str(step.get("with", {}).get("ignore-vulns", "")).split()


def _documented_sections() -> dict[str, str]:
    text = SECURITY_POLICY.read_text(encoding="utf-8")
    accepted = text.split("## Accepted advisories", 1)[1].split("\n## ", 1)[0]
    parts = re.split(r"^### (\S+)\s*$", accepted, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def _field(section: str, name: str) -> str | None:
    match = re.search(rf"^\| {re.escape(name)} \| (.+) \|$", section, flags=re.MULTILINE)
    return match.group(1).strip() if match else None


def _locked_version(package: str) -> str | None:
    lock = tomllib.loads(UV_LOCK.read_text(encoding="utf-8"))
    for entry in lock["package"]:
        if entry["name"] == package:
            return str(entry["version"])
    return None


def test_pip_audit_ignores_only_documented_advisories() -> None:
    undocumented = sorted(set(_ignored_vulnerabilities()) - set(_documented_sections()))
    assert not undocumented, f"ignored in security.yml but not documented: {undocumented}"


def test_documented_advisories_are_actually_ignored() -> None:
    """A stale SECURITY.md section would claim an exception that no longer exists."""
    stale = sorted(set(_documented_sections()) - set(_ignored_vulnerabilities()))
    assert not stale, f"documented in SECURITY.md but not ignored in security.yml: {stale}"


def test_pip_audit_is_not_weakened_by_other_means() -> None:
    job, step = _pip_audit_job_and_step()
    risky_inputs = [key for key in step.get("with", {}) if key.startswith("internal-be-careful")]
    assert not risky_inputs, f"pip-audit uses escape-hatch inputs: {risky_inputs}"
    assert not step.get("continue-on-error"), "pip-audit step must not continue on error"
    assert not job.get("continue-on-error"), "pip-audit job must not continue on error"


@pytest.mark.parametrize("advisory", sorted(_documented_sections()))
def test_documented_advisory_has_every_field(advisory: str) -> None:
    section = _documented_sections()[advisory]
    for name in REQUIRED_FIELDS:
        value = _field(section, name)
        assert value, f"{advisory}: missing or empty field {name!r}"


@pytest.mark.parametrize("advisory", sorted(_documented_sections()))
def test_documented_version_matches_lockfile(advisory: str) -> None:
    """When the locked version moves, the acceptance must be revisited."""
    section = _documented_sections()[advisory]
    package_field = _field(section, "Package") or ""
    package = re.search(r"`([^`]+)`", package_field)
    assert package, f"{advisory}: Package field must name the package in backticks"
    documented = (_field(section, "Version in `uv.lock`") or "").split()[0]
    locked = _locked_version(package.group(1))
    assert locked == documented, (
        f"{advisory}: SECURITY.md documents {package.group(1)} {documented}, "
        f"but uv.lock has {locked}. Re-check the advisory and update SECURITY.md."
    )


def test_dependabot_keeps_docker_python_on_3_12() -> None:
    config = yaml.safe_load(DEPENDABOT.read_text(encoding="utf-8"))
    docker = [u for u in config["updates"] if u["package-ecosystem"] == "docker"]
    assert docker, "dependabot.yml has no docker entry"
    ignored = {
        update_type
        for rule in docker[0].get("ignore", [])
        if rule.get("dependency-name") == "python"
        for update_type in rule.get("update-types", [])
    }
    assert {"version-update:semver-minor", "version-update:semver-major"} <= ignored
    assert (REPO_ROOT / ".python-version").read_text(encoding="utf-8").strip() == "3.12"


def _step_lists() -> dict[str, list[dict[str, Any]]]:
    """Every list of steps in workflows and local composite actions, keyed by location."""
    lists: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(WORKFLOWS.glob("*.y*ml")):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for job_name, job in (workflow.get("jobs") or {}).items():
            lists[f"{path.name}:{job_name}"] = job.get("steps") or []
    for path in sorted(LOCAL_ACTIONS.glob("**/action.y*ml")):
        action = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        lists[path.relative_to(REPO_ROOT).as_posix()] = (action.get("runs") or {}).get(
            "steps"
        ) or []
    return lists


def _setup_uv_versions() -> dict[str, str | None]:
    """Map each setup-uv step (`location:index`) to its pinned `version` input."""
    versions: dict[str, str | None] = {}
    for location, steps in _step_lists().items():
        for index, step in enumerate(steps):
            # GitHub resolves owner/repo case-insensitively.
            if str(step.get("uses", "")).lower().startswith(SETUP_UV_ACTION):
                version = (step.get("with") or {}).get("version")
                versions[f"{location}:{index}"] = None if version is None else str(version)
    return versions


def test_uv_version_is_pinned_and_identical_everywhere() -> None:
    """Without a pin, setup-uv installs the latest uv, so CI could differ from local builds."""
    docker = re.search(
        r"ghcr\.io/astral-sh/uv:([0-9][0-9.]*)@", DOCKERFILE.read_text(encoding="utf-8")
    )
    devcontainer = re.search(r"uv==([0-9][0-9.]*)", DEVCONTAINER.read_text(encoding="utf-8"))
    assert docker, "Dockerfile does not copy uv from a version-tagged image"
    assert devcontainer, "devcontainer.json does not install a pinned uv"
    assert docker.group(1) == devcontainer.group(1), "Dockerfile and dev container differ"
    steps = _setup_uv_versions()
    assert steps, "no setup-uv step found in .github/workflows"
    mismatched = {step: v for step, v in steps.items() if v != docker.group(1)}
    assert not mismatched, f"setup-uv steps not pinned to uv {docker.group(1)}: {mismatched}"


def test_coverage_badge_job_keeps_its_security_properties() -> None:
    """The only job with a write token: main pushes only, minimal permissions, no outside code."""
    jobs = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    job = jobs["coverage-badge"]
    condition = job["if"]
    assert "github.event_name == 'push'" in condition
    assert "github.ref == 'refs/heads/main'" in condition
    assert "needs.python.result == 'success'" in condition
    assert job["permissions"] == {"contents": "write"}
    assert "coverage-badge" not in jobs["ci-ok"]["needs"], "a badge failure must not block PRs"
    for step in job["steps"]:
        uses = str(step.get("uses", ""))
        assert not uses or uses.lower().startswith("actions/"), f"third-party action: {uses}"
        # Job outputs reach the shell through `env`, never through `${{ }}` in the script.
        assert "${{" not in str(step.get("run", "")), "expression interpolated into a script"


def test_releases_stay_below_1_0_until_the_last_milestone() -> None:
    """Without `initial-version`, release-please makes the first release 1.0.0 (issue #56)."""
    config = json.loads(RELEASE_CONFIG.read_text(encoding="utf-8"))
    manifest = json.loads(RELEASE_MANIFEST.read_text(encoding="utf-8"))
    package = config["packages"]["."]
    if manifest["."] == "0.0.0":  # no release yet
        assert package["initial-version"] == "0.1.0"
    assert config["bump-minor-pre-major"] is True
    assert int(manifest["."].split(".")[0]) == 0, "v1.0.0 is reserved for M7 (spec section 9)"
