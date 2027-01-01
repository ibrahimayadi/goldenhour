"""Repository policy checks that are not tied to the ML package.

These run in CI on every pull request without a path filter (`ci.yml`, job `policy`).

* Accepted pip-audit advisories must be documented, must match the locked dependency version,
  and pip-audit must not be weakened by other means (SECURITY.md, "Accepted advisories").
* pip-audit audits exactly what the two uv.lock files pin, with fixed commands and settings, and so
  does the audit of the orjson release that meteorjson forks; the audits run on every pull request;
  orjson stays out of the lock, and every advisory that audit ignores is assessed in SECURITY.md
  ("Advisories inherited from orjson", ADR-0017).
* CI, the Docker image and the dev container run the pipeline on the one Python patch release that
  `.python-version` pins (ADR-0015, #87), and the API has its own pin (ADR-0033); Dependabot must
  not propose newer Python minors.
* CI, the Docker image and the dev container use the same pinned uv version, and every action
  is pinned to the same commit wherever it is used.
* The coverage-badge job keeps the security properties ADR-0004 relies on.
* Releases follow spec §9: v0.2.0 to v0.5.0 for M2 to M5 (v0.1.0 was never cut, the owner's
  decision of 2026-12-10), v1.0.0-rc.1 at M6, v1.0.0 at M7.
* `dvc.lock` matches `dvc.yaml`, `params.yaml` and every git-tracked file it records, so the
  committed pipeline state is never stale.
* Every stage that draws a figure or executes a notebook depends on `uv.lock`, so a dependency
  update reruns it, locally and on CI (the owner's decision, #97).
* The ML pipeline workflow checks the raw data against the committed manifest before it reruns
  the pipeline, fails when the rerun does not reproduce the committed outputs, and gives its only
  write token to a job that runs no repository code (issue #13).
* "Reproduce the pipeline" reports on every pull request: the workflow has no path filter, and
  its job is skipped only when a successful change detection found no pipeline file (#98), or when
  a push to main is proven to repeat its pull request's run (ADR-0029). The weekly and the manual
  run never skip it. A stale lock file fails it at once.
* Only the pipeline's `download` stage, and CI's one step that runs it when no raw data are saved,
  may download DfT's files, which hold 2024 too. The stages of DfT's two small tables stay frozen,
  and no other automation that these tests read downloads from DfT or reruns the pipeline
  (ADR-0030).
* Every release gets its model, metrics and processed data as assets, built by a read-only job
  that reproduces the pipeline first (issue #14).
"""

from __future__ import annotations

import csv
import fnmatch
import hashlib
import itertools
import json
import platform
import re
import subprocess
import tomllib
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
import yaml

import repeat_run

REPO_ROOT = Path(__file__).resolve().parents[1]
SECURITY_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "security.yml"
SECURITY_POLICY = REPO_ROOT / "SECURITY.md"
DEPENDABOT = REPO_ROOT / ".github" / "dependabot.yml"
UV_LOCK = REPO_ROOT / "uv.lock"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
LOCAL_ACTIONS = REPO_ROOT / ".github" / "actions"
CI_WORKFLOW = WORKFLOWS / "ci.yml"
ML_PIPELINE_WORKFLOW = WORKFLOWS / "ml-pipeline.yml"
RELEASE_WORKFLOW = WORKFLOWS / "release.yml"
RELEASE_ASSETS_WORKFLOW = WORKFLOWS / "release-assets.yml"
DOCKERFILE = REPO_ROOT / "Dockerfile"
MAKEFILE = REPO_ROOT / "Makefile"
PYTHON_VERSION = REPO_ROOT / ".python-version"
RELEASE_CONFIG = REPO_ROOT / "release-please-config.json"
RELEASE_MANIFEST = REPO_ROOT / ".release-please-manifest.json"
DVC_LOCK = REPO_ROOT / "dvc.lock"
DVC_YAML = REPO_ROOT / "dvc.yaml"
PARAMS_YAML = REPO_ROOT / "params.yaml"
DEVCONTAINER = REPO_ROOT / ".devcontainer" / "devcontainer.json"
SETUP_UV_ACTION = "astral-sh/setup-uv@"
SETUP_UV_INPUTS = {"version", "enable-cache"}
CHECKOUT_ACTION = "actions/checkout@"
# The pip-audit job, step by step: name and exact command (ADR-0017). Any change to how the
# dependency audit runs must change this table too, so that it is reviewed as a security change.
AUDIT_STEP_COMMANDS = {
    "Install pip-audit from uv.lock": "uv sync --locked --only-group audit",
    "Export the locked dependency set": (
        "uv export --locked --all-packages --all-groups --all-extras --no-emit-workspace "
        "--format pylock.toml --output-file audit/pylock.toml --quiet"
    ),
    "Audit the locked dependency set": (
        "ignore=()\n"
        'for id in $ACCEPTED_ADVISORIES; do ignore+=(--ignore-vuln "$id"); done\n'
        "uv run --no-sync pip-audit --locked audit --strict --vulnerability-service pypi "
        '"${ignore[@]}"'
    ),
    "Export the API's locked dependency set": (
        "uv export --project api --locked --all-groups --all-extras --no-emit-project "
        "--format pylock.toml --output-file audit-api/pylock.toml --quiet"
    ),
    "Audit the API's locked dependency set": (
        "ignore=()\n"
        'for id in $ACCEPTED_ADVISORIES; do ignore+=(--ignore-vuln "$id"); done\n'
        "uv run --no-sync pip-audit --locked audit-api --strict --vulnerability-service pypi "
        '"${ignore[@]}"'
    ),
    "Audit the orjson release that meteorjson forks": (
        "mkdir fork-base\n"
        'printf \'lock-version = "1.0"\\ncreated-by = "security.yml"\\n\\n[[packages]]\\n'
        'name = "orjson"\\nversion = "%s"\\n\' "$FORK_BASE_VERSION" > fork-base/pylock.toml\n'
        "ignore=()\n"
        'for id in $ASSESSED_ADVISORIES; do ignore+=(--ignore-vuln "$id"); done\n'
        "uv run --no-sync pip-audit --locked fork-base --strict --vulnerability-service pypi "
        '"${ignore[@]}"\n'
        "uv run --no-sync pip-audit --locked fork-base --strict --vulnerability-service osv "
        '"${ignore[@]}"'
    ),
}
# Everything the security workflow and its pip-audit job may set. Anything else (workflow or job
# `env` and `defaults`, a container, a step's `working-directory` or `shell`, a checkout `ref`)
# could change what the commands above audit, or stub them out, without changing their text.
SECURITY_WORKFLOW_KEYS = {"name", "on", "permissions", "concurrency", "jobs"}
AUDIT_JOB = {"name": "pip-audit", "runs-on": "ubuntu-24.04", "timeout-minutes": 10}
CHECKOUT_INPUTS = {"persist-credentials": False}
SETUP_UV_INPUTS = {"version", "enable-cache"}
AUDIT_STEP_ENV = {
    "Audit the locked dependency set": {"ACCEPTED_ADVISORIES"},
    "Audit the API's locked dependency set": {"ACCEPTED_ADVISORIES"},
    "Audit the orjson release that meteorjson forks": {"FORK_BASE_VERSION", "ASSESSED_ADVISORIES"},
}
INHERITED_FIELDS = (
    "Advisory",
    "Flaw",
    "Fixed in meteorjson",
    "Evidence",
    "Reachable in this project",
)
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


class _DvcLoader(yaml.SafeLoader):
    """A safe loader that also reads exponent floats without a dot, as YAML 1.2 and DVC do.

    PyYAML follows YAML 1.1, where a float needs a dot. DVC writes `params.yaml`'s `1.0e-6` to
    `dvc.lock` as `1e-06`, which PyYAML alone would read as a string.
    """


_DvcLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?[0-9][0-9_]*(?:\.[0-9_]*)?[eE][-+]?[0-9]+$"),
    list("-+0123456789"),
)


def _load_dvc_file(path: Path) -> Any:
    """`dvc.yaml`, `dvc.lock` or `params.yaml`, with YAML 1.2's exponent floats as DVC writes them.

    The loader is otherwise YAML 1.1 (`on` is true, `012` is 10), unlike DVC; none of these files
    relies on that difference.
    """
    return yaml.load(path.read_text(encoding="utf-8"), Loader=_DvcLoader)  # noqa: S506 - safe loader


def _security_workflow() -> dict[Any, Any]:
    workflow: dict[Any, Any] = yaml.safe_load(SECURITY_WORKFLOW.read_text(encoding="utf-8"))
    return workflow


def _pip_audit_step(name: str) -> dict[str, Any]:
    for step in _security_workflow()["jobs"]["pip-audit"]["steps"]:
        if step.get("name") == name:
            return dict(step)
    pytest.fail(f"pip-audit step {name!r} not found in security.yml")


def _ignored_vulnerabilities() -> list[str]:
    step = _pip_audit_step("Audit the locked dependency set")
    # The step's shell loop splits the list on whitespace; match it.
    return str(step["env"]["ACCEPTED_ADVISORIES"]).split()


def _assessed_inherited_advisories() -> list[str]:
    step = _pip_audit_step("Audit the orjson release that meteorjson forks")
    return str(step["env"]["ASSESSED_ADVISORIES"]).split()


def _security_section(heading: str) -> str:
    text = SECURITY_POLICY.read_text(encoding="utf-8")
    marker = f"\n## {heading}\n"
    if marker not in text:
        pytest.fail(f"SECURITY.md has no '## {heading}' section")
    return text.split(marker, 1)[1].split("\n## ", 1)[0]


def _subsections(section: str) -> dict[str, str]:
    parts = re.split(r"^### (\S+)\s*$", section, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def _documented_sections() -> dict[str, str]:
    return _subsections(_security_section("Accepted advisories"))


def _inherited_sections() -> dict[str, str]:
    return _subsections(_security_section("Advisories inherited from orjson"))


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
    """The audit runs exactly the reviewed commands, in order, and its failure fails the job.

    The job and its workflow may set only what is listed above, so nothing can skip a step, ignore
    its failure, run between the export and the audits (it could edit the export), point a step at
    another directory, commit or interpreter, or set pip-audit's `PIP_AUDIT_*` variables.
    """
    workflow = _security_workflow()
    # PyYAML reads the bare key `on` as the boolean True (YAML 1.1).
    assert {"on" if key is True else key for key in workflow} <= SECURITY_WORKFLOW_KEYS
    job = workflow["jobs"]["pip-audit"]
    assert set(job) == {*AUDIT_JOB, "steps"}, "unexpected setting on the pip-audit job"
    assert {key: job[key] for key in AUDIT_JOB} == AUDIT_JOB
    checkout, setup_uv, *steps = job["steps"]
    assert set(checkout) == {"uses", "with"}
    assert str(checkout["uses"]).startswith(CHECKOUT_ACTION)
    assert checkout["with"] == CHECKOUT_INPUTS
    assert set(setup_uv) == {"uses", "with"}
    assert str(setup_uv["uses"]).startswith(SETUP_UV_ACTION)
    assert set(setup_uv["with"]) == SETUP_UV_INPUTS
    assert [step.get("name") for step in steps] == list(AUDIT_STEP_COMMANDS)
    for step in steps:
        expected_keys = {"name", "run"} | ({"env"} if step["name"] in AUDIT_STEP_ENV else set())
        assert set(step) == expected_keys, f"unexpected setting on step {step['name']!r}"
        assert step["run"].strip() == AUDIT_STEP_COMMANDS[step["name"]], step["name"]
        assert set(step.get("env", {})) == AUDIT_STEP_ENV.get(step["name"], set()), step["name"]


def test_the_audits_run_on_every_pull_request_and_weekly() -> None:
    """A path or branch filter would let a pull request that changes the lock skip the audit."""
    workflow = _security_workflow()
    triggers = workflow.get("on", workflow.get(True))
    assert triggers["pull_request"] is None, "the audit must run on every pull request"
    assert triggers["push"] == {"branches": ["main"]}
    assert triggers["schedule"], "the weekly run catches advisories published after a merge"


def test_orjson_stays_out_of_the_lock() -> None:
    """orjson 3.13.0 has unfixed advisories; DVC uses its fork meteorjson (ADR-0017).

    A lock regenerated without the exclusion (by an older uv, say) could bring orjson back. No
    import hook may return either: nothing needs one since DVC 3.68.0.
    """
    lock = tomllib.loads(UV_LOCK.read_text(encoding="utf-8"))
    assert "orjson" in lock["manifest"].get("excludes", [])
    names = {entry["name"] for entry in lock["package"]}
    assert not {"orjson", "meteorjson-orjson"} & names
    assert "meteorjson" in names


def test_fork_base_audit_ignores_only_assessed_advisories() -> None:
    ignored = set(_assessed_inherited_advisories())
    documented = set(_inherited_sections())
    assert ignored == documented, (
        f"ignored but not assessed: {sorted(ignored - documented)}; "
        f"assessed but not ignored: {sorted(documented - ignored)}"
    )


@pytest.mark.parametrize("advisory", sorted(_inherited_sections()))
def test_inherited_advisory_has_every_field(advisory: str) -> None:
    """The fork-base audit may ignore only flaws verified as fixed in meteorjson.

    One that meteorjson does not fix is a vulnerability in the lock, not an inherited advisory: it
    needs the owner's decision, and this test must change with it.
    """
    section = _inherited_sections()[advisory]
    for name in INHERITED_FIELDS:
        assert _field(section, name), f"{advisory}: missing or empty field {name!r}"
    fixed = _field(section, "Fixed in meteorjson") or ""
    assert fixed.startswith("Yes, verified."), f"{advisory}: not verified as fixed: {fixed!r}"


def test_fork_base_and_replacement_match_the_lock() -> None:
    """When meteorjson moves, its fork base and every assessment must be checked again."""
    intro = _security_section("Advisories inherited from orjson").split("\n### ", 1)[0]
    replacement = re.fullmatch(r"`meteorjson` (\S+)\b.*", _field(intro, "Replacement") or "")
    base = re.fullmatch(r"`orjson` (\S+)\b.*", _field(intro, "Forked from") or "")
    assert replacement, "SECURITY.md must name the locked meteorjson version under Replacement"
    assert base, "SECURITY.md must name the orjson release meteorjson forks under Forked from"
    assert replacement.group(1) == _locked_version("meteorjson")
    step = _pip_audit_step("Audit the orjson release that meteorjson forks")
    assert base.group(1) == str(step["env"]["FORK_BASE_VERSION"])
    # meteorjson 3.13.0 keeps the version of the orjson release it forks. A meteorjson release
    # must fail here, so that its base is found again and every assessment redone.
    assert base.group(1) == _locked_version("meteorjson"), (
        "meteorjson's version differs from its documented fork base: find the orjson release it "
        "now forks, update FORK_BASE_VERSION and 'Forked from', reassess every section, and "
        "change this assertion if meteorjson's version no longer equals its base"
    )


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


def _pinned_python() -> str:
    """The Python patch release that `.python-version` pins, such as 3.12.7."""
    pinned = PYTHON_VERSION.read_text(encoding="utf-8").strip()
    assert re.fullmatch(r"3\.12\.\d+", pinned), f"not one patch release of 3.12: {pinned!r}"
    return pinned


def test_these_tests_run_on_the_pinned_python() -> None:
    """The interpreter itself, not only the files: CI runs this test on every pull request."""
    assert platform.python_version() == _pinned_python()


def test_the_docker_image_runs_the_pinned_python() -> None:
    """The base image's tag names the pinned release, and uv may not fetch another Python.

    Without `UV_PYTHON_DOWNLOADS=never`, a base image with another Python would still build: uv
    would download the pinned release beside it. With it, the build on CI fails, so a digest that
    holds another release than its tag says is caught too. The image must set it before its
    first `uv sync`.
    """
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    bases = re.findall(r"^FROM\s+(.+)$", dockerfile, flags=re.MULTILINE)
    assert re.fullmatch(
        rf"python:{re.escape(_pinned_python())}-slim-bookworm@sha256:[0-9a-f]{{64}}", bases[-1]
    ), f"the image is built from {bases[-1]}"
    final_stage = dockerfile[dockerfile.rindex("\nFROM ") :]
    before_sync, sync, _ = final_stage.partition("RUN uv sync")
    assert sync, "the Dockerfile no longer runs uv sync"
    assert re.search(r"^(?:ENV)?\s+UV_PYTHON_DOWNLOADS=never\b", before_sync, flags=re.MULTILINE)
    # The job that builds the image must also run when only the pin changes.
    jobs = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    (filters,) = (s["with"]["filters"] for s in jobs["changes"]["steps"] if s.get("id") == "filter")
    assert ".python-version" in yaml.safe_load(filters)["docker"]


def test_ci_lints_and_types_every_folder_it_should() -> None:
    """The job that runs mypy and the coverage gate runs only when a file of its filter changed: the
    filter covers every folder that mypy and pytest read, `.github/scripts` included (#172)."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    folders = {
        *pyproject["tool"]["mypy"]["files"],
        *pyproject["tool"]["pytest"]["ini_options"]["testpaths"],
    }
    assert {"ml/src", ".github/scripts", "tests"} <= folders
    jobs = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    (filters,) = (s["with"]["filters"] for s in jobs["changes"]["steps"] if s.get("id") == "filter")
    watched = yaml.safe_load(filters)["python"]
    for folder in folders:
        assert any(fnmatch.fnmatchcase(f"{folder}/any.py", glob) for glob in watched), folder
    assert jobs["python"]["if"] == "needs.changes.outputs.python == 'true'"
    assert {"uv run mypy"} <= {step.get("run") for step in jobs["python"]["steps"]}


def test_the_dev_container_gets_the_pinned_python_from_uv() -> None:
    """Microsoft publishes no patch-level tag of this image, so the environment comes from uv.

    `make setup` runs `uv sync`, which follows `.python-version` and downloads that release when
    the image has another one.
    """
    config = json.loads(DEVCONTAINER.read_text(encoding="utf-8"))
    assert re.search(r"/python:(?:[\d.]+-)?3\.12-", config["image"]), config["image"]
    assert config["postCreateCommand"].endswith("&& make setup")
    setup = re.search(
        r"^setup:.*\n((?:\t.*\n)+)", MAKEFILE.read_text(encoding="utf-8"), re.MULTILINE
    )
    assert setup, "the Makefile has no setup target"
    assert "\tuv sync --all-packages\n" in setup.group(1)


# The settings and options that make uv, or a workflow, use another Python than
# `.python-version`'s. An option split over two lines is not seen.
PYTHON_OVERRIDES = re.compile(
    r"UV_PYTHON\w*(?:=\w+)?|setup-python"
    r"|(?<![.\w])python-(?:version|preference|downloads)[\"']?\s*[:=]"
    r"|--(?:no-)?(?:managed-)?python\b"
    r"|\buvx?\b[^&|;\n]*\s-p[\s=]*[\"']?(?:[\d<>=~/.]|c?python|pypy)"
)


def test_nothing_overrides_the_pinned_python() -> None:
    """uv follows `.python-version` unless it is told otherwise, so nothing may tell it.

    The setup-uv action can name a Python too, with `python-version` or with a `version-file`
    that lists one, so its steps may set only uv's version and the cache.
    """
    inputs = _setup_uv_inputs()
    assert inputs, "no setup-uv step found in .github"
    others = {step: set(i) for step, i in inputs.items() if set(i) != SETUP_UV_INPUTS}
    assert not others, f"setup-uv steps with other inputs than {SETUP_UV_INPUTS}: {others}"
    files = [
        *WORKFLOWS.glob("*.y*ml"),
        *LOCAL_ACTIONS.glob("**/action.y*ml"),
        DOCKERFILE,
        DEVCONTAINER,
        MAKEFILE,
        DVC_YAML,
        REPO_ROOT / "pyproject.toml",
        *REPO_ROOT.glob("*/pyproject.toml"),
        *REPO_ROOT.glob("uv.toml"),
    ]
    found = {}
    for path in files:
        text = path.read_text(encoding="utf-8")
        settings = re.sub(r"^\s*#.*$", "", text, flags=re.MULTILINE)
        found[path.relative_to(REPO_ROOT).as_posix()] = PYTHON_OVERRIDES.findall(settings)
    assert {path: hits for path, hits in found.items() if hits} == {
        "Dockerfile": ["UV_PYTHON_DOWNLOADS=never"]
    }
    # One pin for the pipeline, and the API's own (ADR-0033): another one in a subfolder could apply
    # to commands run there.
    pins = {p.relative_to(REPO_ROOT).as_posix() for p in REPO_ROOT.glob(".python-version*")}
    pins |= {p.relative_to(REPO_ROOT).as_posix() for p in REPO_ROOT.glob("*/.python-version*")}
    assert pins == {".python-version", "api/.python-version"}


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


def _setup_uv_inputs() -> dict[str, dict[str, Any]]:
    """Map each setup-uv step (`location:index`) to its inputs."""
    inputs: dict[str, dict[str, Any]] = {}
    for location, steps in _step_lists().items():
        for index, step in enumerate(steps):
            # GitHub resolves owner/repo case-insensitively.
            if str(step.get("uses", "")).lower().startswith(SETUP_UV_ACTION):
                inputs[f"{location}:{index}"] = step.get("with") or {}
    return inputs


def _setup_uv_versions() -> dict[str, str | None]:
    """Map each setup-uv step (`location:index`) to its pinned `version` input."""
    versions = {step: inputs.get("version") for step, inputs in _setup_uv_inputs().items()}
    return {step: None if v is None else str(v) for step, v in versions.items()}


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


def test_each_action_is_pinned_to_one_commit_everywhere() -> None:
    """A partial bump (#83 left the reproduce action on the old setup-uv) fails here.

    The workflows and the composite actions run together, so an action used in several places
    must be the same commit in all of them.
    """
    pins: dict[str, set[str]] = {}
    for steps in _step_lists().values():
        for step in steps:
            uses = str(step.get("uses", ""))
            if "@" in uses and not uses.startswith("./"):
                action, ref = uses.split("@", 1)
                pins.setdefault(action.lower(), set()).add(ref)
    assert pins, "no action found"
    differing = {action: sorted(refs) for action, refs in pins.items() if len(refs) > 1}
    assert not differing, f"actions pinned to more than one commit: {differing}"


def test_coverage_badge_job_keeps_its_security_properties() -> None:
    """The badge job's write token: main pushes only, minimal permissions, no outside code."""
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


# The data and reproduction commands every pipeline rerun on CI runs, in this order.
PIPELINE_COMMANDS = (
    "uv sync --all-packages --locked",
    "uv run pytest"
    " tests/test_repository_policies.py::test_dvc_lock_matches_dvc_yaml_and_params"
    " tests/test_repository_policies.py::test_dvc_lock_matches_the_files_in_git"
    " tests/test_repository_policies.py"
    "::test_every_stage_that_downloads_is_known_and_dfts_tables_stay_frozen"
    " tests/test_repository_policies.py::test_no_automation_downloads_but_the_pipelines_own_step"
    " tests/test_repository_policies.py"
    "::test_a_pipeline_rerun_downloads_only_without_saved_raw_data",
    "uv run python -m goldenhour.data.download --verify-only",
    "uv run dvc commit --force download",
    "uv run dvc repro",
)


def _ml_pipeline() -> dict[Any, Any]:
    workflow: dict[Any, Any] = yaml.safe_load(ML_PIPELINE_WORKFLOW.read_text(encoding="utf-8"))
    return workflow


def _with_local_actions(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A job's steps, with each local composite action's steps in place of the step using it."""
    expanded: list[dict[str, Any]] = []
    for step in steps:
        uses = str(step.get("uses", ""))
        if uses.startswith("./"):
            # The step using the action may not skip it or ignore its failure either.
            assert not {"if", "continue-on-error"} & set(step), f"softened: {uses}"
            action = yaml.safe_load((REPO_ROOT / uses / "action.yml").read_text(encoding="utf-8"))
            expanded += action["runs"]["steps"]
        else:
            expanded.append(step)
    return expanded


def test_the_ml_pipeline_runs_on_pipeline_changes() -> None:
    """Spec section 7: pull requests that change the pipeline rerun it.

    The workflow runs on every pull request and only the job is skipped, so "Reproduce the
    pipeline" reports on every pull request and can be a required check (#98): a workflow
    skipped by path filtering would leave it pending for good. The job is skipped only when the
    detection succeeded and found nothing, so a failed detection cannot pass the check. The one
    other reason to skip it is for pushes to main only (`test_only_a_proven_repeat_is_skipped`).
    """
    workflow = _ml_pipeline()
    triggers = workflow[True]
    # No `pull_request_target`: it would run with a write token on a fork's code.
    assert set(triggers) == {"pull_request", "push", "schedule", "workflow_dispatch"}
    assert triggers["pull_request"] is None, "no filter may skip the whole workflow"
    assert triggers["push"] == {"branches": ["main"]}
    ((minute, hour, *days),) = [entry["cron"].split() for entry in triggers["schedule"]]
    assert minute.isdigit()
    assert hour.isdigit()
    assert days == ["*", "*", "1"], "the whole pipeline runs every week"
    # A run waiting in a shared group is cancelled when another arrives: only the runs of one pull
    # request replace each other, so no push can cancel the weekly run or main's own.
    assert workflow["concurrency"] == {
        "group": (
            "ml-pipeline-${{ github.event_name == 'pull_request' && github.ref || github.run_id }}"
        ),
        "cancel-in-progress": "${{ github.event_name == 'pull_request' }}",
    }
    jobs = workflow["jobs"]
    (_, step) = jobs["changes"]["steps"]
    assert step["uses"].startswith("dorny/paths-filter@")
    filters = yaml.safe_load(step["with"]["filters"])
    assert set(filters) == {"pipeline"}
    assert set(filters["pipeline"]) == {
        "ml/**",
        "params.yaml",
        "dvc.yaml",
        "dvc.lock",
        "data/manifest.json",
        "reports/**",
        "uv.lock",
        "pyproject.toml",
        ".python-version",
        ".github/workflows/ml-pipeline.yml",
        ".github/actions/reproduce/**",
        ".github/scripts/repeat_run.py",
        ".dvc/**",
        ".dvcignore",
        ".gitattributes",
    }
    # paths-filter's `*` does not cross `/` and fnmatch's does: keep to the two forms both read
    # alike, so the coverage check below is exact.
    for glob in filters["pipeline"]:
        assert not set("*?[") & set(glob.removesuffix("/**")), f"{glob}: literal or `dir/**` only"
    # Every file a stage depends on and no stage writes (git-tracked: code, configs, the
    # manifest) is in the filter.
    stages = _load_dvc_file(DVC_YAML)["stages"]
    written = {path for body in stages.values() for path in _dvc_paths(body.get("outs", []))}
    for body in stages.values():
        for path in _dvc_paths(body.get("deps", [])):
            if not any(path == out or path.startswith(f"{out}/") for out in written):
                assert any(fnmatch.fnmatchcase(path, glob) for glob in filters["pipeline"]), path
    assert jobs["changes"]["permissions"] == {"contents": "read", "pull-requests": "read"}
    # The detection reaches the job's condition only through this wiring. A renamed step, a step
    # or job allowed to fail quietly, or another filter option could skip the rerun on every pull
    # request while the check still passes.
    changes = jobs["changes"]
    wiring = {"name", "if", "runs-on", "timeout-minutes", "permissions", "outputs", "steps"}
    assert set(changes) == wiring
    # Skipped on the weekly and the manual run, whose rerun does not depend on it.
    assert changes["if"] == "github.event_name == 'pull_request' || github.event_name == 'push'"
    assert changes["outputs"] == {"pipeline": "${{ steps.filter.outputs.pipeline }}"}
    (checkout, _) = changes["steps"]
    assert set(checkout) == {"uses", "with"}
    assert checkout["uses"].startswith(CHECKOUT_ACTION)
    assert checkout["with"] == CHECKOUT_INPUTS
    assert set(step) == {"uses", "id", "with"}
    assert step["id"] == "filter"
    assert set(step["with"]) == {"filters"}
    repro = jobs["repro"]
    assert "continue-on-error" not in repro, "softened: repro"
    assert repro["name"] == "Reproduce the pipeline"
    assert repro["needs"] == ["changes", "repeat"]
    assert " ".join(repro["if"].split()) == (
        "${{ !cancelled()"
        " && (github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'"
        " || needs.changes.result != 'success' || needs.changes.outputs.pipeline == 'true')"
        " && !(github.event_name == 'push' && needs.repeat.result == 'success'"
        " && needs.repeat.outputs.commit == github.sha) }}"
    )


PUSHED = "a" * 40


def _rerun_happens(
    condition: str, event: str, detection: str, pipeline: str, search: str, commit: str
) -> bool:
    """What the `repro` job's condition gives for one state of the jobs before it."""
    python = condition.strip().removeprefix("${{").removesuffix("}}")
    values = {
        "cancelled()": "False",
        "github.event_name": repr(event),
        "github.sha": repr(PUSHED),
        "needs.changes.result": repr(detection),
        "needs.changes.outputs.pipeline": repr(pipeline),
        "needs.repeat.result": repr(search),
        "needs.repeat.outputs.commit": repr(commit),
    }
    for name, value in values.items():
        python = python.replace(name, value)
    python = re.sub(r"!(?!=)", " not ", python).replace("&&", " and ").replace("||", " or ")
    assert not re.search(r"needs|github", python), python
    return bool(eval(" ".join(python.split()), {"__builtins__": {}}))  # noqa: S307 - our own file


def test_the_rerun_is_skipped_in_two_cases_only() -> None:
    """Every state of the two jobs before it, on every event: the rerun is the default."""
    condition = _ml_pipeline()["jobs"]["repro"]["if"]
    results = ("success", "failure", "cancelled", "skipped")
    for event in ("pull_request", "push", "schedule", "workflow_dispatch"):
        for detection, search in itertools.product(results, results):
            for pipeline, commit in itertools.product(
                ("true", "false", ""), (PUSHED, "b" * 40, "")
            ):
                always = event in {"schedule", "workflow_dispatch"}
                nothing_changed = not always and detection == "success" and pipeline != "true"
                repeat = event == "push" and search == "success" and commit == PUSHED
                state = (event, detection, pipeline, search, commit)
                skipped = nothing_changed or repeat
                assert _rerun_happens(condition, *state) is not skipped, state


def test_only_a_proven_repeat_is_skipped() -> None:
    """ADR-0029: on main, `.github/scripts/repeat_run.py` proves that the pull request's run passed
    on the same files. The proof reaches the rerun's condition only through this wiring."""
    jobs = _ml_pipeline()["jobs"]
    repeat = jobs["repeat"]
    assert set(repeat) == {
        "name",
        "needs",
        "if",
        "runs-on",
        "timeout-minutes",
        "permissions",
        "outputs",
        "steps",
    }
    assert repeat["needs"] == "changes"
    assert repeat["if"] == (
        "github.event_name == 'push' && needs.changes.outputs.pipeline == 'true'"
    )
    # It runs the repository's code, so it reads only.
    assert set(repeat["permissions"].values()) == {"read"}
    assert repeat["outputs"] == {"commit": "${{ steps.decide.outputs.commit }}"}
    checkout, _, sync, raw, decide = repeat["steps"]
    # No `ref`: the pushed commit, and its parent.
    assert checkout["with"] == {**CHECKOUT_INPUTS, "fetch-depth": 2}
    assert sync == {"run": "uv sync --all-packages --locked"}
    # The lookup restores nothing, and asks for the very cache that the rerun restores.
    action = yaml.safe_load((LOCAL_ACTIONS / "reproduce/action.yml").read_text(encoding="utf-8"))
    restored = next(step for step in action["runs"]["steps"] if step.get("id") == "raw")
    assert raw["uses"] == restored["uses"]
    assert raw["with"] == {**restored["with"], "lookup-only": True}
    assert set(decide) == {"name", "id", "shell", "env", "run"}
    assert decide["id"] == "decide"
    assert decide["shell"] == "bash", "with pipefail, a crash fails the job and the rerun happens"
    assert decide["env"] == {
        "GH_TOKEN": "${{ github.token }}",
        "RAW_DATA_SAVED": "${{ steps.raw.outputs.cache-hit }}",
    }
    assert decide["run"] == (
        'uv run python .github/scripts/repeat_run.py --commit "$GITHUB_SHA"'
        ' --repository "$GITHUB_REPOSITORY" --raw-data-saved "$RAW_DATA_SAVED"'
        ' --github-output "$GITHUB_OUTPUT" | tee -a "$GITHUB_STEP_SUMMARY"'
    )
    # What the module looks for is what the workflows write.
    assert REPO_ROOT / repeat_run.WORKFLOW == ML_PIPELINE_WORKFLOW
    assert jobs["repro"]["name"] == repeat_run.PIPELINE_JOB
    # A change to what decides gets its run on main (ADR-0029), so the detection must see it.
    (_, detection) = jobs["changes"]["steps"]
    watched = yaml.safe_load(detection["with"]["filters"])["pipeline"]
    for path in repeat_run.OWN_FILES:
        assert (REPO_ROOT / path).exists(), path
        assert (f"{path}**" if path.endswith("/") else path) in watched, path
    names = {
        job["name"]
        for workflow in (CI_WORKFLOW, SECURITY_WORKFLOW)
        for job in yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"].values()
    }
    assert set(repeat_run.REQUIRED_CHECKS) <= names


def test_no_cache_or_artifact_of_the_pipeline_holds_its_private_outputs() -> None:
    """Anyone can read the repository's caches and artifacts, and the pipeline's tables, predictions
    and models are made from single collisions.

    Its caches hold DfT's public files only. Its artifact holds the changed files that git tracks
    or would track, and `.gitignore` must keep the pipeline's data and models out of those: every
    output that DVC caches, or any file inside it if it is a directory.
    """
    kept = set()
    for location, steps in _step_lists().items():
        if location.startswith(("ml-pipeline.yml", ".github/actions/")):
            for step in steps:
                action = str(step.get("uses", "")).split("@")[0]
                if action.startswith(("actions/cache", "actions/upload-artifact")):
                    kept.add((action, step["with"]["path"]))
    assert kept == {
        ("actions/cache/restore", "data/raw"),
        ("actions/cache/save", "data/raw"),
        ("actions/upload-artifact", "${{ runner.temp }}/regenerated/"),
    }
    stages = _load_dvc_file(DVC_YAML)["stages"]
    cached = {
        path
        for body in stages.values()
        for kind in ("outs", "metrics", "plots")
        for path in _dvc_paths(body.get(kind, []))
        if path not in _uncached_outs(stages)
    }
    # A directory may not exist yet, as on CI, and git then takes its bare name for a file's.
    directories = {path for path in cached if not PurePosixPath(path).suffix}
    private = (cached - directories) | {f"{path}/invented.json" for path in directories}
    names = "".join(f"{path}\n" for path in sorted(private))
    command = ["git", "check-ignore", "--no-index", "--stdin"]
    ignored = subprocess.run(  # noqa: S603
        command, input=names.encode(), capture_output=True, cwd=REPO_ROOT, check=False
    ).stdout.decode()
    assert {"data/raw/invented.json", "data/predictions/lightgbm_validation.parquet"} <= private
    assert ignored.splitlines() == names.splitlines()


@pytest.mark.parametrize(
    ("workflow", "job"), [(ML_PIPELINE_WORKFLOW, "repro"), (RELEASE_ASSETS_WORKFLOW, "build")]
)
def test_a_pipeline_rerun_checks_its_data_and_is_judged(workflow: Path, job: str) -> None:
    """Issues #13 and #14: the raw data are checked against the committed manifest before
    `dvc repro`, and the rerun is judged against the committed outputs (ADR-0015)."""
    own_steps = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"][job]["steps"]
    assert own_steps[0]["uses"].startswith("actions/checkout@")
    assert own_steps[0]["with"]["persist-credentials"] is False
    steps = _with_local_actions(own_steps)
    # A step allowed to fail lets the job pass on a rerun that stopped or that differs (#120).
    for step in steps:
        name = step.get("name") or step.get("uses") or step["run"]
        assert "continue-on-error" not in step, f"softened: {name}"
    restore = next(s for s in steps if s.get("id") == "raw")
    # An exact key only: a partial match would restore shards for another manifest.
    assert set(restore["with"]) == {"path", "key"}
    # Each command runs as written, on every run, and its failure fails the job.
    positions = []
    for command in PIPELINE_COMMANDS:
        (index,) = [i for i, s in enumerate(steps) if str(s.get("run", "")).strip() == command]
        assert not {"if", "continue-on-error"} & set(steps[index]), f"softened: {command}"
        positions.append(index)
    # Only release builds skip saving the cache: a cache saved on a tag serves no other run.
    save = next(s for s in steps if s.get("name") == "Save the raw data")
    assert save["if"] == "steps.raw.outputs.cache-hit != 'true' && inputs.save-cache == 'true'"
    judge = next(i for i, s in enumerate(steps) if "goldenhour.reproduction" in str(s.get("run")))
    assert [*positions, judge] == sorted([*positions, judge]), "steps out of order"
    # A stale lock, or a download that is not known, stops the job before it restores or downloads
    # anything (ADR-0029, ADR-0030): this job does not wait for the one that runs every test. The
    # command names tests of this file: pytest would fail every run on a name that no longer exists.
    assert positions[1] < steps.index(restore)
    named = re.findall(r"tests/test_repository_policies\.py::(\w+)", PIPELINE_COMMANDS[1])
    assert len(named) == 5
    assert all(callable(globals().get(name)) for name in named), named


# The stages that download from DfT and gov.uk, and what each one's module is called.
DOWNLOADS = {
    "download": "goldenhour.data.download",
    "reference": "goldenhour.data.reference",
    "reporting_systems": "goldenhour.data.reporting_systems",
}
# The two whose files git holds. Since STOP 2 only the raw data may be downloaded again.
FROZEN_DOWNLOADS = {"reference", "reporting_systems"}
# CI's one download, when the Actions cache holds no raw data. The manifest it writes goes to a
# temporary file: the committed one is what the next step checks the data against.
CI_DOWNLOAD = 'uv run python -m goldenhour.data.download --manifest "$RUNNER_TEMP/manifest.json"'
# What those two wrote, by SHA-256. Git holds these files, so no rerun needs their download.
KEPT_DOWNLOADS = {
    "data/reference/ras0101_unsealed.csv": (
        "f3eb639a6f56f3d7e711a7bdf4ec30dc1f58789b68a3d2158b5c8b5adf535e95"
    ),
    "data/reference/reporting_systems.csv": (
        "599d6171a8304215fa5e428bc2ad965d6ca572c32593aae80fd8e4627aaa6493"
    ),
}
# A download that a script or a notebook starts. `--verify-only` and `--help` open no address.
_MODULES = r"(?:download|reference|reporting_systems)"
DOWNLOAD_COMMAND = re.compile(
    rf"goldenhour[./]data[./]{_MODULES}\b(?!\s+--(?:verify-only|help)\s*$)"
    rf"|\bgoldenhour\.data\s+import\s*(?:\([^)]*|[^\n]*)\b{_MODULES}\b"
    rf"|\b{_MODULES}\.py\b"
    # Between the two words only options, so that a sentence about dvc.lock does not match.
    r"|\bdvc(?:[ \t]+-\S+(?:[ \t]+[^-\s]\S*)?)*"
    r"[ \t]+(?:unfreeze|update|import|import-url|get|get-url)\b"
    r"|\b(?:data\.dft|assets\.publishing\.service|www)\.gov\.uk\b",
    re.MULTILINE,
)
# What runs the pipeline, and with it the download stage when the raw data are missing: DVC, the
# Makefile's target, or a container started without a command of its own (the image's own command is
# `dvc repro`).
RERUN_COMMAND = re.compile(
    r"\bdvc(?:[ \t]+-\S+(?:[ \t]+[^-\s]\S*)?)*[ \t]+(?:repro|exp|experiments)\b"
    r"|\bmake\b[^\n;&|]*\brepro\b"
    r"|\bdocker\s+(?:container\s+)?run\b(?![^\n]* goldenhour:ci uv run )"
    r"|\bdocker[ \t-]compose\b"
)


def test_every_stage_that_downloads_is_known_and_dfts_tables_stay_frozen() -> None:
    """DfT's files hold 2024 beside the other years, and the owner counts streaming and discarding
    it as access. At STOP 2 they allowed it for future pipeline downloads: the `download` stage.
    The two others stay frozen (ADR-0030): `dvc repro` never runs a frozen stage, even with --force.

    A frozen stage hides that its inputs changed, so no stage that computes a result may be one.
    Like the scans of the test run's code, this catches mistakes, not intent.
    """
    stages = _load_dvc_file(DVC_YAML)["stages"]
    code = REPO_ROOT / "ml" / "src"
    # Only the test run's own command also opens addresses: outside DVC, under its own approval.
    opening = {
        ".".join(path.relative_to(code).with_suffix("").parts)
        for path in code.rglob("*.py")
        if re.search(r"\bmake_fetch\b|\burlopen\b", path.read_text(encoding="utf-8"))
    }
    assert opening == {*DOWNLOADS.values(), "goldenhour.test_run.__main__"}
    assert {name: stages[name]["cmd"] for name in DOWNLOADS} == {
        name: f"python -m {module}" for name, module in DOWNLOADS.items()
    }
    # A stage's command is a text or a list of them.
    commands = {
        n: "\n".join([s["cmd"]] if isinstance(s["cmd"], str) else s["cmd"])
        for n, s in stages.items()
    }
    assert {n for n, c in commands.items() if DOWNLOAD_COMMAND.search(c)} == set(DOWNLOADS)
    # Nothing else in the stage, such as `always_changed`, may make every rerun download again.
    assert set(stages["download"]) == {"desc", "cmd", "deps", "params", "outs"}
    # Nor may another stage's code call what those modules run.
    called = re.compile(
        rf"\b{_MODULES}\.(?:main|run|(?:fetch|download)_\w+)\("
        rf"|\bgoldenhour\.data\.{_MODULES}\s+import\s*(?:\([^)]*|[^\n]*)\b(?:main|run|(?:fetch|download)_\w+)\b"
    )
    others = [path for path in code.rglob("*.py") if path.stem not in DOWNLOADS]
    calling = [p for p in others if called.search(p.read_text(encoding="utf-8"))]
    # The test run's own fetch, under its own approval (ADR-0028).
    assert calling == [code / "goldenhour" / "test_run" / "fetch.py"]
    frozen = {name for name, stage in stages.items() if stage.get("frozen")}
    assert frozen == FROZEN_DOWNLOADS < set(DOWNLOADS)


@pytest.mark.parametrize(
    ("command", "downloads"),
    [
        ("uv run python -m goldenhour.data.download", True),
        ('uv run python -m goldenhour.data.download --manifest "$RUNNER_TEMP/manifest.json"', True),
        ("uv run python -m goldenhour.data.download --verify-only --allow-new-release", True),
        ("python ml/src/goldenhour/data/reference.py", True),
        ("python -m goldenhour.data.reporting_systems && uv run dvc repro", True),
        ("uv run dvc unfreeze download", True),
        ("dvc -q unfreeze reference", True),
        ("dvc --cd . unfreeze reference", True),
        ("from goldenhour.data import (\n    build,\n    reference,\n)", True),
        ("cd ml/src/goldenhour/data && python reference.py", True),
        ('python -c "from goldenhour.data import reference; reference.main([])"', True),
        ("curl -O https://data.dft.gov.uk/road-accidents-safety-data/invented.csv", True),
        ("uv run python -m goldenhour.data.download --verify-only", False),
        ("uv run --no-sync python -m goldenhour.data.download --help\n", False),
        ("uv run dvc commit --force download", False),
        ("uv run dvc repro", False),
        ("uv run dvc repro --force --downstream build", False),
        ('echo "dvc.lock is stale: update it with make repro"', False),
        ("uv run dvc repro  # then get the report", False),
    ],
)
def test_a_command_that_downloads_is_noticed(command: str, *, downloads: bool) -> None:
    assert bool(DOWNLOAD_COMMAND.search(command)) is downloads


@pytest.mark.parametrize(
    ("command", "reruns"),
    [
        ("uv run dvc repro", True),
        ("uv run dvc repro --force download", True),
        ("dvc --cd . repro", True),
        ("uv run dvc exp run", True),
        ("make repro", True),
        ("make -C . setup repro", True),
        ("docker run --rm goldenhour:ci", True),
        ("docker run --rm -v data:/app/data goldenhour:ci", True),
        ("docker run --rm goldenhour:ci uv run --no-sync dvc dag", False),
        ("docker build --tag goldenhour:ci .", False),
        ("uv run dvc commit --force download", False),
        ("uv run python -m goldenhour.reproduction", False),
    ],
)
def test_a_command_that_reruns_the_pipeline_is_noticed(command: str, *, reruns: bool) -> None:
    assert bool(RERUN_COMMAND.search(command)) is reruns


def test_no_automation_downloads_but_the_pipelines_own_step() -> None:
    """The composite action's one step may, exactly as written, and nothing else (ADR-0030)."""
    commands = {
        f"{location}:{index}": str(step.get("run", ""))
        for location, steps in _step_lists().items()
        for index, step in enumerate(steps)
    }
    # Importing a script, as its own tests do, leaves compiled files beside it.
    scripts = [
        path
        for path in (REPO_ROOT / ".github" / "scripts").rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    ]
    assert "repeat_run.py" in [path.name for path in scripts]
    others = [MAKEFILE, DOCKERFILE, DEVCONTAINER, REPO_ROOT / ".pre-commit-config.yaml"]
    commands |= {path.name: path.read_text(encoding="utf-8") for path in [*scripts, *others]}
    # A stage executes the notebook.
    notebooks = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
    assert "01_eda.ipynb" in [path.name for path in notebooks]
    for path in notebooks:
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
        assert code.strip(), path.name
        assert "://" not in code, path.name
        commands[path.name] = code
    # A shell reads a line that ends with a backslash together with the next one.
    commands = {name: re.sub(r"\\\n\s*", " ", text) for name, text in commands.items()}
    assert any("goldenhour.data.download --verify-only" in text for text in commands.values())
    found = {name: text for name, text in commands.items() if DOWNLOAD_COMMAND.search(text)}
    assert [text.strip() for text in found.values()] == [CI_DOWNLOAD], list(found)
    ((location, _),) = found.items()
    assert location.startswith(".github/actions/reproduce/action.yml"), location
    # Since the download stage is not frozen, a second rerun somewhere else could download too.
    reruns = {name: text for name, text in commands.items() if RERUN_COMMAND.search(text)}
    makefile, dockerfile = reruns.pop(MAKEFILE.name), reruns.pop(DOCKERFILE.name)
    assert RERUN_COMMAND.findall(makefile) == ["dvc repro"]
    assert "\n\tuv run dvc repro\n" in makefile
    # The image runs it only when a person starts a container without another command; its comments
    # say how. Building the image does not.
    instructions = [line for line in dockerfile.splitlines() if not line.startswith("#")]
    assert [line for line in instructions if RERUN_COMMAND.search(line)] == []
    assert instructions[-1] == 'CMD ["uv", "run", "--no-sync", "dvc", "repro"]'
    assert [text.strip() for text in reruns.values()] == [PIPELINE_COMMANDS[-1]], list(reruns)
    ((location, _),) = reruns.items()
    assert location.startswith(".github/actions/reproduce/action.yml"), location


def test_git_holds_what_the_frozen_stages_wrote() -> None:
    """Else a clone could not rerun the pipeline without the downloads (ADR-0030)."""
    stages = _load_dvc_file(DVC_YAML)["stages"]
    kept = [
        path
        for name in ("reference", "reporting_systems")
        for path in _dvc_paths(stages[name]["outs"])
    ]
    assert kept == list(KEPT_DOWNLOADS)
    assert set(kept) <= _uncached_outs(stages)
    command = ["git", "ls-files", "--", "data"]
    tracked = subprocess.run(  # noqa: S603
        command, capture_output=True, text=True, cwd=REPO_ROOT, check=True
    ).stdout
    # Every other file under data/ comes from single collisions, or would be raw data.
    assert set(tracked.split()) == {"data/manifest.json", *KEPT_DOWNLOADS}
    found = {path: hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest() for path in kept}
    assert found == KEPT_DOWNLOADS
    splits = _load_dvc_file(PARAMS_YAML)["splits"]
    years = {*splits["train_years"], *splits["validation_years"], *splits["drift_years"]}
    with (REPO_ROOT / kept[0]).open(encoding="utf-8", newline="") as handle:
        rows = [int(row["year"]) for row in csv.DictReader(handle)]
    assert rows == sorted(years)
    assert not set(rows) & set(splits["test_years"])


def test_a_pipeline_rerun_downloads_only_without_saved_raw_data() -> None:
    """GitHub may delete a cache after 7 days without use. Only then does the rerun download DfT's
    files, and the next step checks what it kept against the committed manifest (ADR-0030)."""
    steps = _with_local_actions([{"uses": "./.github/actions/reproduce"}])
    restored = next(i for i, step in enumerate(steps) if step.get("id") == "raw")
    assert steps[restored + 1] == {
        "name": "Download the raw data",
        "if": "steps.raw.outputs.cache-hit != 'true'",
        "shell": "bash",
        "run": CI_DOWNLOAD,
    }
    check = steps[restored + 2]
    assert check["run"] == "uv run python -m goldenhour.data.download --verify-only"
    # The run's report names the source, so a download is never silent.
    action = yaml.safe_load(
        (LOCAL_ACTIONS / "reproduce" / "action.yml").read_text(encoding="utf-8")
    )
    assert action["outputs"]["raw-data"]["value"] == (
        "${{ steps.raw.outputs.cache-hit == 'true' && 'restored from the Actions cache'"
        " || 'downloaded from DfT' }}"
    )


# How the report step turns the reproduction check's exit status into the job's verdict.
VERDICT = [
    'if reproduction="$(uv run python -m goldenhour.reproduction)";'
    " then judged=0; else judged=$?; fi",
    'if [ "$judged" -ne 0 ]; then echo "reproduced=false" >> "$GITHUB_OUTPUT"; fi',
]


def test_the_ml_pipeline_fails_on_a_rerun_that_differs() -> None:
    """The report step records the verdict; the last step fails the job on it.

    The last step runs only on a recorded failure, so with no verdict the job would pass (#120).
    """
    steps = _ml_pipeline()["jobs"]["repro"]["steps"]
    # No `ref`: the job judges the commit that triggered it.
    assert steps[0]["with"] == {**CHECKOUT_INPUTS, "fetch-depth": 2}
    (report,) = [step for step in steps if step.get("id") == "report"]
    assert set(report) == {"name", "id", "env", "run"}, "the report step always runs, as written"
    lines = [line.strip() for line in report["run"].splitlines()]
    assert [line for line in lines if "judged" in line or "reproduced=" in line] == VERDICT
    fail, name_commit = steps[-2:]
    assert fail["if"] == "steps.report.outputs.reproduced == 'false'"
    assert fail["run"].rstrip().endswith("exit 1")
    # Without an `if`, a step runs only when no step before it failed: a run that did not reproduce
    # names no commit, and a run on main can then not be taken for its repeat (ADR-0029).
    assert name_commit == {
        "name": "Name the reproduced commit",
        "run": f'echo "::notice title={repeat_run.NOTICE_TITLE}::$(git rev-parse HEAD)"',
    }


def _release_assets() -> dict[Any, Any]:
    workflow: dict[Any, Any] = yaml.safe_load(RELEASE_ASSETS_WORKFLOW.read_text(encoding="utf-8"))
    return workflow


def test_a_release_publishes_only_a_reproduced_build() -> None:
    """The check fails the build on its own and runs before anything is collected (ADR-0016)."""
    workflow = _release_assets()
    build = workflow["jobs"]["build"]
    # `shell: bash` is `bash -eo pipefail`: the check's status survives `tee`. No default shell
    # may replace it.
    assert "defaults" not in workflow
    for job in workflow["jobs"].values():
        assert "defaults" not in job
    # The build is of the dispatched tag, not of the ref the workflow file was read from.
    assert build["steps"][0]["with"]["ref"] == "${{ inputs.tag }}"
    names = [step.get("name", step.get("uses", "")) for step in build["steps"]]
    check = build["steps"][names.index("Check that the committed outputs were reproduced")]
    assert check["shell"] == "bash"
    assert check["run"].strip() == (
        'uv run python -m goldenhour.reproduction | tee -a "$GITHUB_STEP_SUMMARY"'
    )
    # No build step is conditional or allowed to fail: each runs only if every earlier one passed.
    for step in build["steps"]:
        assert not {"if", "continue-on-error"} & set(step), f"softened: {step}"
    collect = names.index("Collect the assets with their checksums")
    upload = next(i for i, name in enumerate(names) if name.startswith("actions/upload-artifact@"))
    assert names.index("Check that the committed outputs were reproduced") < collect < upload
    (reproduce,) = [s for s in build["steps"] if s.get("uses") == "./.github/actions/reproduce"]
    assert reproduce["with"] == {"save-cache": "false"}
    # The assets are collected exactly so, and any failed copy fails the build.
    assert build["steps"][collect]["shell"] == "bash"
    assert build["steps"][collect]["run"].strip().splitlines() == COLLECT_ASSETS


COLLECT_ASSETS = [
    "mkdir dist",
    "cp models/baselines.pkl dist/baselines.pkl",
    "cp models/lightgbm.pkl dist/lightgbm.pkl",
    "cp models/lightgbm_frozen.pkl dist/lightgbm_frozen.pkl",
    "cp models/lightgbm_borderline_frozen.pkl dist/lightgbm_borderline_frozen.pkl",
    "cp models/lightgbm_no_regime_frozen.pkl dist/lightgbm_no_regime_frozen.pkl",
    "cp models/lightgbm_flag_months_frozen.pkl dist/lightgbm_flag_months_frozen.pkl",
    "cp data/processed/collisions.parquet dist/collisions_processed.parquet",
    "cp data/features/collisions.parquet dist/collisions_features.parquet",
    "cp data/features/borderline.parquet dist/borderline_features.parquet",
    "cp data/predictions/baselines_validation.parquet"
    " dist/baselines_validation_predictions.parquet",
    "cp data/predictions/lightgbm_validation.parquet dist/lightgbm_validation_predictions.parquet",
    "cp reports/metrics/*.json reports/tables/*.md dist/",
    "for file in reports/data_quality/*.json;"
    ' do cp "$file" "dist/data_quality_$(basename "$file")"; done',
    "cp data/manifest.json dist/data_manifest.json",
    "cp dvc.lock dist/dvc.lock",
    "git rev-parse HEAD > dist/SOURCE_COMMIT",
    "(cd dist && sha256sum -- * > SHA256SUMS && cat SHA256SUMS)",
]


# DVC-cached outputs a release does not publish, and why. Every other cached output of
# dvc.yaml must be collected, so a new model (M3) cannot be left out silently, and a new output
# such as test-year predictions needs a decision here before it can ship.
NOT_RELEASED = {
    "data/raw": "DfT's files, which DfT publishes and data/manifest.json pins by hash",
    "data/predictions/expected_risk.parquet": "the spatial layer's risk per collision, rebuilt by"
    " its stage; publishing collision-level scores is the owner's decision (ADR-0027)",
    **{
        f"models/export/{name}": "git holds the same file in api/model/ (ADR-0032)"
        for name in ("model.txt", "calibration.json", "thresholds.json", "metadata.json")
    },
}


def test_a_release_publishes_every_cached_output_or_says_why_not() -> None:
    """Spec section 2: processed files and models are release assets (issue #14)."""
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    cached = set()
    for stage in stages.values():
        for out in stage.get("outs", []) + stage.get("metrics", []) + stage.get("plots", []):
            path, options = (out, None) if isinstance(out, str) else next(iter(out.items()))
            if (options or {}).get("cache", True):
                cached.add(path)
    assert set(NOT_RELEASED) <= cached, "an exclusion names no cached output"
    (collect,) = [
        step["run"]
        for step in _release_assets()["jobs"]["build"]["steps"]
        if step.get("name") == "Collect the assets with their checksums"
    ]
    for path in [*sorted(cached - set(NOT_RELEASED)), "dvc.lock"]:
        assert f"cp {path} dist/" in collect, f"not released: {path}"


def test_the_metrics_comment_is_the_ml_pipelines_only_write_token() -> None:
    """The job that runs the pull request's code reads only; the one that comments runs none."""
    workflow = _ml_pipeline()
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    assert "permissions" not in jobs["repro"]
    comment = jobs["comment"]
    assert comment["permissions"] == {"pull-requests": "write"}
    assert comment["if"] == (
        "${{ github.event_name == 'pull_request'"
        " && github.event.pull_request.head.repo.full_name == github.repository"
        " && !cancelled() && needs.repro.outputs.comment != '' }}"
    )
    (step,) = comment["steps"]
    assert "uses" not in step, f"the comment job uses an action: {step['uses']}"
    # The pull request's number comes from the event, never from the repro job's outputs.
    assert step["env"]["PR"] == "${{ github.event.pull_request.number }}"
    # Job outputs reach the shell through `env`, never through `${{ }}` in the script.
    assert "${{" not in step["run"], "expression interpolated into a script"
    for job in jobs.values():
        assert "timeout-minutes" in job


def test_release_assets_are_attached_by_a_job_that_runs_no_repository_code() -> None:
    """The asset build reads only; the job that writes to the release only checks and uploads."""
    workflow = _release_assets()
    assert set(workflow[True]) == {"workflow_dispatch"}
    # A second dispatch for the same tag, a dry run say, waits rather than cancels a release's run.
    assert workflow["concurrency"] == {
        "group": "release-assets-${{ inputs.tag }}",
        "cancel-in-progress": False,
    }
    dry_run = workflow[True]["workflow_dispatch"]["inputs"]["dry-run"]
    assert dry_run["type"] == "boolean"
    assert dry_run["default"] is False, "a dispatch without the input must attach the assets"
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    assert "permissions" not in jobs["build"]
    upload = jobs["upload"]
    assert upload["permissions"] == {"actions": "read", "contents": "write"}
    assert upload["if"] == "${{ !inputs.dry-run }}"
    (step,) = upload["steps"]
    assert "uses" not in step, f"the upload job uses an action: {step['uses']}"
    # Each check stops the upload only if a failed command fails the step.
    assert step["shell"] == "bash"
    # The checksums and the tag's commit are checked, in that order, before anything is attached.
    assert step["run"].strip().splitlines() == [
        'gh run download "$RUN_ID" --name release-assets --dir dist',
        "(cd dist && sha256sum --check --strict SHA256SUMS)",
        'test "$(cat dist/SOURCE_COMMIT)"'
        ' = "$(gh api "repos/$GH_REPO/commits/refs/tags/$TAG" --jq .sha)"',
        'gh release upload "$TAG" dist/* --clobber',
    ]
    for job in jobs.values():
        assert "timeout-minutes" in job


def test_every_release_dispatches_its_assets() -> None:
    """Every release, the first (v0.2.0) included, gets its assets (the owner, 2026-12-10, #100).

    This replaces the M1 decision that v0.1.0 would have none (item G): v0.1.0 was never cut.
    """
    job = yaml.safe_load(RELEASE_WORKFLOW.read_text(encoding="utf-8"))["jobs"]["release-assets"]
    assert job["if"] == "needs.release-please.outputs.release_created == 'true'"
    assert job["permissions"] == {"actions": "write"}
    (step,) = job["steps"]
    assert step["run"].strip() == (
        'gh workflow run release-assets.yml --repo "$GITHUB_REPOSITORY" --ref "$TAG" -f tag="$TAG"'
    )


def _release_option(config: dict[str, Any], name: str) -> Any:
    """The value release-please uses for the root package: per-package first, then root."""
    return config["packages"]["."].get(name, config.get(name))


def test_release_versions_follow_the_milestones() -> None:
    """Spec section 9: a minor per milestone to v0.5.0 at M5, then v1.0.0-rc.1 at M6.

    The first release is v0.2.0, at M2: M1's v0.1.0 was never cut (the owner, 2026-12-10, #100).
    Without `initial-version`, release-please makes the first release 1.0.0 (issue #56).
    """
    config = json.loads(RELEASE_CONFIG.read_text(encoding="utf-8"))
    manifest = json.loads(RELEASE_MANIFEST.read_text(encoding="utf-8"))
    if manifest["."] == "0.0.0":  # no release yet
        assert _release_option(config, "initial-version") == "0.2.0", "first release is v0.2.0"
    assert _release_option(config, "release-as") is None, "no forced version in the config"
    assert _release_option(config, "bump-minor-pre-major") is True, "breaking change: 0.x minor"
    assert _release_option(config, "bump-patch-for-minor-pre-major") is False, "feat: 0.x minor"
    assert int(manifest["."].split(".")[0]) == 0, (
        "1.x is for M6 (v1.0.0-rc.1) and M7 (v1.0.0, spec section 9): update this test in the "
        "M6 release PR"
    )


def test_documentation_commits_appear_in_the_changelog() -> None:
    """The protocol and the ADRs are `docs:` commits and milestone deliverables."""
    config = json.loads(RELEASE_CONFIG.read_text(encoding="utf-8"))
    sections = {s["type"]: s for s in _release_option(config, "changelog-sections")}
    assert not sections["docs"].get("hidden", False)
    assert not sections["feat"].get("hidden", False)


def _dvc_paths(entries: list[str | dict[str, Any]]) -> list[str]:
    """Paths of a `dvc.yaml` deps/outs list, whose items are a path or `{path: options}`."""
    return [entry if isinstance(entry, str) else next(iter(entry)) for entry in entries]


def _uncached_outs(stages: dict[str, Any]) -> set[str]:
    """Outputs DVC leaves to git (`cache: false`)."""
    return {
        path
        for body in stages.values()
        for kind in ("outs", "metrics", "plots")
        for entry in body.get(kind, [])
        if isinstance(entry, dict)
        for path, options in entry.items()
        if options and options.get("cache") is False
    }


def test_dvc_files_are_read_with_yaml_1_2_floats() -> None:
    # DVC writes params.yaml's 1.0e-6 to dvc.lock as 1e-06; read as YAML 1.1, that is a string,
    # and the lock check below reported a false "changed without a re-run".
    text = "a: 1e-06\nb: 1.0e-6\nc: -2E+3\nd: '1e-06'\ne: 10\nf: v1e-06\ng: 1.5\n"
    loaded = yaml.load(text, Loader=_DvcLoader)  # noqa: S506 - safe loader
    assert loaded == {
        "a": 1e-06,
        "b": 1e-06,
        "c": -2000.0,
        "d": "1e-06",
        "e": 10,
        "f": "v1e-06",
        "g": 1.5,
    }
    assert isinstance(loaded["a"], float)
    # The extra resolver is the subclass's own: PyYAML's safe loader is unchanged.
    assert yaml.safe_load("a: 1e-06") == {"a": "1e-06"}


def test_dvc_lock_matches_dvc_yaml_and_params() -> None:
    """Every stage of `dvc.lock` has the command, deps, outs and params values of the files.

    A `dvc.yaml` or `params.yaml` edit committed without `make repro` fails here.
    """
    stages = _load_dvc_file(DVC_YAML)["stages"]
    lock = _load_dvc_file(DVC_LOCK)["stages"]
    params = _load_dvc_file(PARAMS_YAML)
    assert set(lock) == set(stages)
    for name, body in stages.items():
        locked = lock[name]
        assert locked["cmd"] == body["cmd"], name
        deps = {d["path"] for d in locked.get("deps", [])}
        assert deps == set(_dvc_paths(body.get("deps", []))), name
        declared = [p for kind in ("outs", "metrics", "plots") for p in body.get(kind, [])]
        assert {o["path"] for o in locked.get("outs", [])} == set(_dvc_paths(declared)), name
        values = locked.get("params", {}).get("params.yaml", {})
        assert set(values) == set(body.get("params", [])), name
        for key, value in values.items():
            current: Any = params
            for part in key.split("."):
                current = current[part]
            assert current == value, f"{name}: params.yaml {key} changed without a re-run"


RENDERED_DIRECTORIES = ("reports/figures", "notebooks")
RENDERED_SUFFIXES = (".png", ".svg", ".pdf", ".jpg", ".jpeg", ".html", ".ipynb")


def test_stages_that_render_depend_on_the_lock_file() -> None:
    """A figure or an executed notebook can change with a library version alone (#97).

    A stage renders if any output is a figure or notebook file (by suffix, in any case) or lies
    in, or is, a figure or notebook directory. With `uv.lock` among its dependencies, DVC treats
    the stage as changed after a dependency update and reruns it. This test checks only the
    dependency. `test_dvc_lock_matches_the_files_in_git` then fails until `dvc.lock` records the
    new `uv.lock`, but it cannot tell a rerun from a `dvc commit`: the rerun on CI (ADR-0015) is
    what checks the outputs. M3's figure stages are covered as soon as they are added.
    """
    stages = _load_dvc_file(DVC_YAML)["stages"]
    rendering = {
        name
        for name, body in stages.items()
        for kind in ("outs", "metrics", "plots")
        for path in _dvc_paths(body.get(kind, []))
        if path.lower().endswith(RENDERED_SUFFIXES)
        or any(path == d or path.startswith(f"{d}/") for d in RENDERED_DIRECTORIES)
    }
    assert rendering >= {"eda", "plot_baselines"}
    for name in sorted(rendering):
        assert "uv.lock" in _dvc_paths(stages[name]["deps"]), f"{name}: no dependency on uv.lock"


def test_dvc_lock_matches_the_files_in_git() -> None:
    """Code, configs and uncached outputs recorded in `dvc.lock` must be the committed ones.

    DVC 3 hashes a file's raw bytes (`hash: md5`). `.gitattributes` makes git check files out
    with LF line endings, and every pipeline writer writes LF, so CI sees the bytes DVC hashed. A
    file written with CRLF on Windows would be hashed as CRLF by DVC and fail here in CI. DVC's
    cached outputs (under `data/` and `models/`, both gitignored) are checked only where they
    exist.
    """
    stages = _load_dvc_file(DVC_YAML)["stages"]
    in_git = _uncached_outs(stages)
    lock = _load_dvc_file(DVC_LOCK)["stages"]
    stale = []
    for stage, body in lock.items():
        for entry in [*body.get("deps", []), *body.get("outs", [])]:
            name = entry["path"]
            path = REPO_ROOT / name
            cached_data = name.startswith(("data/", "models/")) and name not in in_git
            if cached_data and not path.exists():
                continue
            assert path.exists(), f"{stage}: {name} is in dvc.lock but missing"
            if path.is_dir():
                assert cached_data, f"{stage}: {name} is a directory outside DVC's cached data"
                continue
            if hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() != entry["md5"]:
                stale.append(f"{stage}: {name}")
    assert stale == [], (
        "dvc.lock is stale; run `make repro` and commit dvc.lock (without make, see"
        f" CONTRIBUTING.md, 'Updating Python dependencies'): {stale}"
    )


def test_a_stale_lock_is_noticed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The two checks above stop a pipeline run early (ADR-0029), so each must notice its case.

    Three invented states of `dvc.lock`: as committed, with the hash of another `uv.lock`, as in a
    dependency update without a rerun, and with another value of a parameter.
    """
    text = DVC_LOCK.read_text(encoding="utf-8")
    current = hashlib.md5(UV_LOCK.read_bytes(), usedforsecurity=False).hexdigest()
    assert current in text
    assert "bootstrap_resamples: 2000" in text
    lock = tmp_path / "dvc.lock"
    monkeypatch.setitem(globals(), "DVC_LOCK", lock)
    lock.write_text(text.replace(current, "0" * 32), encoding="utf-8")
    test_dvc_lock_matches_dvc_yaml_and_params()
    with pytest.raises(AssertionError, match=r"dvc\.lock is stale; run `make repro`.*uv\.lock"):
        test_dvc_lock_matches_the_files_in_git()
    changed = text.replace("bootstrap_resamples: 2000", "bootstrap_resamples: 1999")
    lock.write_text(changed, encoding="utf-8")
    test_dvc_lock_matches_the_files_in_git()
    with pytest.raises(AssertionError, match="changed without a re-run"):
        test_dvc_lock_matches_dvc_yaml_and_params()
