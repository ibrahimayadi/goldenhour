"""The API is a project of its own, which must still compute as the pipeline did (ADR-0033).

* It needs four packages to answer (spec section 5) and one to serve: none of the pipeline's others.
* Its LightGBM and NumPy are the pipeline's versions (M4's condition 5).
* Its Python is a patch release of 3.12, never an older one than the pipeline's.
* CI checks it whenever it changes, and audits its lock with the advisories accepted for it.
* Its image holds only the API, and the host deploys previews of it, never `main` (ADR-0035).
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


def test_the_api_needs_four_packages_to_answer_and_one_to_serve() -> None:
    dependencies = _toml(API / "pyproject.toml")["project"]["dependencies"]
    assert _names(dependencies) == {"fastapi", "lightgbm", "numpy", "pydantic", "uvicorn"}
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
    assert {"api", "api-image"} <= set(jobs["ci-ok"]["needs"]), "the required check waits for them"
    assert _toml(API / "pyproject.toml")["tool"]["coverage"]["report"]["fail_under"] >= 85
    assert _toml(API / "pyproject.toml")["tool"]["mypy"]["strict"] is True


def test_ci_runs_the_apis_tests_inside_its_image() -> None:
    job = _workflow("ci.yml")["jobs"]["api-image"]
    assert job["if"] == "needs.changes.outputs.api == 'true'"
    assert set(job) == {"name", "needs", "if", "runs-on", "timeout-minutes", "steps"}
    checkout, *steps = job["steps"]
    assert set(checkout) == {"uses", "with"}
    assert all(set(step) == {"name", "run"} for step in steps)
    assert [step["run"] for step in steps] == [
        "docker build --tag goldenhour-api:ci api",
        "docker build --progress plain --file api/tests/Dockerfile"
        " --build-context tests=api/tests --build-context answers=reports/metrics api",
    ]
    # The image answers by its own command, before anything is added to it. Then its tests run.
    uv, *image = _instructions(API / "tests" / "Dockerfile")
    assert uv.startswith("FROM ghcr.io/astral-sh/uv:")
    assert image == [
        "FROM goldenhour-api:ci",
        "COPY --from=tests . tests",
        "COPY --from=answers lightgbm_export.json /srv/reports/metrics/",
        "RUN python tests/check_image.py",
        "USER root",
        "COPY --from=uv /uv /bin/",
        "COPY pyproject.toml uv.lock .python-version ./",
        "ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never",
        "RUN uv sync --locked",
        "USER nobody",
        "RUN python -m pytest -p no:cacheprovider",
    ]


def _instructions(dockerfile: Path) -> list[str]:
    """Each instruction on one line, without the comments. Docker also takes an instruction that is
    indented or in lower case, which a test that looks for ``RUN`` would miss: none may be."""
    text = re.sub(r"^#.*\n", "", dockerfile.read_text(encoding="utf-8"), flags=re.MULTILINE)
    lines = [line for line in re.sub(r"\s*\\\n\s*", " ", text).splitlines() if line]
    known = re.compile(r"(ADD|CMD|COPY|ENTRYPOINT|ENV|EXPOSE|FROM|RUN|USER|WORKDIR) \S")
    assert not [line for line in lines if not known.match(line)], dockerfile
    return lines


def test_the_image_holds_only_the_api_and_the_pinned_releases() -> None:
    """Its build sees this folder's five entries, and copies each by name."""
    image = _instructions(API / "Dockerfile")
    python = (API / ".python-version").read_text(encoding="utf-8").strip()
    (base,) = (line for line in image if line.startswith("FROM python:"))
    assert re.fullmatch(
        rf"FROM python:{re.escape(python)}-slim-bookworm@sha256:[0-9a-f]{{64}} AS base", base
    )
    (pipelines_uv,) = (
        line for line in _instructions(REPO_ROOT / "Dockerfile") if line.startswith("FROM ghcr.io/")
    )
    assert pipelines_uv in image
    assert pipelines_uv in _instructions(API / "tests" / "Dockerfile")
    assert [line for line in image if line.startswith(("COPY", "ADD"))] == [
        "COPY --from=uv /uv /bin/",
        "COPY pyproject.toml uv.lock .python-version ./",
        "COPY --from=packages /srv/api/.venv .venv",
        "COPY src src",
        "COPY model model",
    ]
    ignored = (API / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert [line for line in ignored if not line.startswith("#")] == [
        "*",
        *("!pyproject.toml", "!uv.lock", "!.python-version", "!src", "!model"),
        "**/__pycache__",
    ]


def test_the_image_is_built_by_these_commands_only() -> None:
    """Of the Dockerfiles, ADR-0030's test for downloads reads the pipeline's only. This one runs in
    CI and at the host, so a new command is to be reviewed here: none may download data. The test of
    the CI job does the same for the other one."""
    assert [line for line in _instructions(API / "Dockerfile") if line.startswith("RUN ")] == [
        "RUN apt-get update && apt-get install --yes --no-install-recommends libgomp1"
        " && rm -rf /var/lib/apt/lists/*",
        "RUN uv sync --no-dev",
        "RUN python -m compileall -q src",
        'RUN python -c "import goldenhour_api.main"',
    ]


def test_the_image_installs_the_lock_and_listens_to_the_outside() -> None:
    packages, service = (
        line.removeprefix("ENV ").split()
        for line in _instructions(API / "Dockerfile")
        if line.startswith("ENV ")
    )
    assert packages == [
        "UV_COMPILE_BYTECODE=1",
        "UV_FROZEN=1",
        "UV_LINK_MODE=copy",
        "UV_PYTHON_DOWNLOADS=never",
    ]
    assert service == [
        "PATH=/srv/api/.venv/bin:$PATH",
        "PYTHONPATH=/srv/api/src",
        "PYTHONUNBUFFERED=1",
        "UVICORN_HOST=0.0.0.0",
        "UVICORN_PORT=8080",
    ]


def test_the_image_starts_the_api_without_rights_and_only_if_it_can() -> None:
    image = _instructions(API / "Dockerfile")
    check = (API / "tests" / "check_image.py").read_text(encoding="utf-8")
    assert f"\nCOMMAND = {image[-1].removeprefix('CMD ')}\nPORT = 8080\n" in check
    assert image[-4:] == [
        "USER nobody",
        'RUN python -c "import goldenhour_api.main"',
        "EXPOSE 8080",
        'CMD ["uvicorn", "goldenhour_api.main:app"]',
    ]


def test_the_host_deploys_previews_only_and_stores_no_image() -> None:
    """The owner's choice 7: `main` is not deployed before M6. And nothing may cost money: storing
    images, `publishContainerImages`, has a price."""
    settings = json.loads((API / "vercel.json").read_text(encoding="utf-8"))
    assert settings == {
        "$schema": "https://openapi.vercel.sh/vercel.json",
        "framework": "container",
        "regions": ["lhr1"],
        "git": {"deploymentEnabled": {"main": False}},
    }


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
    (docker,) = (u for u in config["updates"] if u["package-ecosystem"] == "docker")
    assert {"/api", "/api/tests"} <= set(docker["directories"])
