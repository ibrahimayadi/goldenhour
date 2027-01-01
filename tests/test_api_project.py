"""The API is a project of its own, which must still compute as the pipeline did (ADR-0033).

* It needs four packages to answer (spec section 5), and none of the pipeline's others.
* Its LightGBM and NumPy are the pipeline's versions (M4's condition 5).
* Its Python is a patch release of 3.12, never an older one than the pipeline's.
* CI checks it whenever it changes, and audits its lock with the advisories accepted for it.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
API = REPO_ROOT / "api"
SAME_VERSIONS = ("lightgbm", "numpy")
# Names of packages that the API must not need to answer.
PIPELINE_ONLY = {"dvc", "goldenhour", "mlflow-skinny", "pandas", "pyarrow", "scikit-learn", "shap"}


def _toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _locked(project: Path) -> dict[str, dict[str, Any]]:
    return {package["name"]: package for package in _toml(project / "uv.lock")["package"]}


def _workflow(name: str) -> dict[str, Any]:
    text = (REPO_ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
    workflow: dict[str, Any] = yaml.safe_load(text)
    return workflow


def _names(requirements: list[str]) -> set[str]:
    return {re.split(r"[^\w-]", requirement, maxsplit=1)[0] for requirement in requirements}


def test_the_api_needs_four_packages_to_answer() -> None:
    dependencies = _toml(API / "pyproject.toml")["project"]["dependencies"]
    assert _names(dependencies) == {"fastapi", "lightgbm", "numpy", "pydantic"}
    packages = _locked(API)
    own = packages["goldenhour-api"]["dependencies"]
    assert not [needs for needs in own if "extra" in needs], "an extra would bring more packages"
    needed: set[str] = set()
    waiting = ["goldenhour-api"]
    while waiting:
        name = waiting.pop()
        if name not in needed:
            needed.add(name)
            waiting += [needs["name"] for needs in packages[name].get("dependencies", [])]
    assert {"fastapi", "lightgbm", "numpy", "pydantic", "starlette", "scipy"} <= needed
    assert not needed & PIPELINE_ONLY


def test_the_api_computes_with_the_pipelines_versions() -> None:
    """The root lock changes first: its versions made the model."""
    api, pipeline = _locked(API), _locked(REPO_ROOT)
    for name in SAME_VERSIONS:
        assert api[name]["version"] == pipeline[name]["version"], name
    metadata = json.loads((API / "model" / "metadata.json").read_text(encoding="utf-8"))
    assert api["lightgbm"]["version"] == metadata["model"]["lightgbm_version"]


def test_the_apis_python_is_a_3_12_no_older_than_the_pipelines() -> None:
    patches = []
    for folder in (REPO_ROOT, API):
        pin = re.fullmatch(
            r"3\.12\.(\d+)", (folder / ".python-version").read_text(encoding="utf-8").strip()
        )
        assert pin, f"{folder.name}: not one patch release of 3.12"
        patches.append(int(pin.group(1)))
    pipeline, api = patches
    assert api >= pipeline
    requires = {_toml(f / "pyproject.toml")["project"]["requires-python"] for f in (REPO_ROOT, API)}
    assert requires == {">=3.12,<3.13"}


def test_ci_checks_the_api_whenever_it_changes() -> None:
    jobs = _workflow("ci.yml")["jobs"]
    (filters,) = (s["with"]["filters"] for s in jobs["changes"]["steps"] if s.get("id") == "filter")
    watched = yaml.safe_load(filters)
    assert {"api/**", "reports/metrics/lightgbm_export.json"} <= set(watched["api"])
    assert "api/**" in watched["python"], "ruff and the scan for model calls read api/ too"
    assert jobs["changes"]["outputs"]["api"] == "${{ steps.filter.outputs.api }}"
    job = jobs["api"]
    assert job["if"] == "needs.changes.outputs.api == 'true'"
    # Nothing else may be set, such as `continue-on-error`, a step's `if`, or another directory.
    assert set(job) == {"name", "needs", "if", "runs-on", "timeout-minutes", "steps"}
    checkout, setup_uv, *steps = job["steps"]
    assert {"uses", "with"} == set(checkout) == set(setup_uv)
    assert all(set(step) <= {"name", "run"} for step in steps)
    assert [step["run"] for step in steps] == [
        "uv --directory api sync --locked",
        "uv --directory api run --no-sync mypy",
        "uv --directory api run --no-sync pytest --cov --cov-report=term-missing",
    ]
    assert "api" in jobs["ci-ok"]["needs"], "the required check waits for it"
    assert _toml(API / "pyproject.toml")["tool"]["coverage"]["report"]["fail_under"] >= 85
    assert _toml(API / "pyproject.toml")["tool"]["mypy"]["strict"] is True


def test_the_apis_audit_ignores_only_what_was_accepted_for_it() -> None:
    """Each ignored advisory has a section in SECURITY.md, which names a package and a version that
    the API's lock holds."""
    (step,) = (
        step
        for step in _workflow("security.yml")["jobs"]["pip-audit"]["steps"]
        if step.get("name") == "Audit the API's locked dependency set"
    )
    policy = (REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
    packages = _locked(API)
    ignored = step["env"]["ACCEPTED_ADVISORIES"].split()
    assert ignored == ["CVE-2026-92786"]
    for advisory in ignored:
        section = policy.split(f"\n### {advisory}\n", 1)[1].split("\n### ", 1)[0]
        package = re.search(r"^\| Package \| `([^`]+)`", section, re.MULTILINE)
        version = re.search(r"^\| Version in `api/uv\.lock` \| (\S+)", section, re.MULTILINE)
        assert package, advisory
        assert version, advisory
        assert packages[package.group(1)]["version"] == version.group(1)


def test_dependabot_updates_the_api_but_not_the_shared_versions() -> None:
    config = yaml.safe_load((REPO_ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
    (api,) = (u for u in config["updates"] if u.get("directory") == "/api")
    assert api["package-ecosystem"] == "uv"
    kinds = {f"version-update:semver-{kind}" for kind in ("major", "minor", "patch")}
    ignored = {rule["dependency-name"]: set(rule["update-types"]) for rule in api["ignore"]}
    assert ignored == dict.fromkeys(SAME_VERSIONS, kinds)
