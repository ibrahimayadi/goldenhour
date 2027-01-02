"""The website is a project of its own, in TypeScript (ADR-0036).

* CI checks it whenever it or the API changes, in a browser too, and audits its packages.
* Its packages have exact versions, none released less than 7 days ago, and none runs a script when
  it is installed.
* CI, the host and the dev container use the same Node.js, and the same pnpm.
* The host deploys previews of it, never `main`.
* On the website, only its server code can read the host's token or pass on a request with it.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB = REPO_ROOT / "web"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
WEEK_IN_MINUTES = 7 * 24 * 60


def _json(path: Path) -> dict[str, Any]:
    content: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return content


def _yaml(path: Path) -> dict[str, Any]:
    content: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return content


def _uses(job: dict[str, Any], action: str) -> list[dict[str, Any]]:
    """The settings of each step of a job that uses an action."""
    return [s["with"] for s in job["steps"] if str(s.get("uses", "")).startswith(f"{action}@")]


def test_ci_checks_the_website_whenever_it_or_the_api_changes() -> None:
    jobs = _yaml(WORKFLOWS / "ci.yml")["jobs"]
    (filters,) = (s["with"]["filters"] for s in jobs["changes"]["steps"] if s.get("id") == "filter")
    assert {"web/**", "api/**"} <= set(yaml.safe_load(filters)["web"])
    assert jobs["changes"]["outputs"]["web"] == "${{ steps.filter.outputs.web }}"
    install = "pnpm --dir web install --frozen-lockfile"
    expected = {
        "web": [
            install,
            "pnpm --dir web lint",
            "pnpm --dir web format:check",
            "pnpm --dir web types",
            "pnpm --dir web contract:check",
            "pnpm --dir web test",
        ],
        "web-browser": [
            install,
            "pnpm --dir web exec playwright install --with-deps --only-shell chromium",
            "pnpm --dir web e2e",
        ],
    }
    for name, commands in expected.items():
        job = jobs[name]
        assert job["if"] == "needs.changes.outputs.web == 'true'"
        # Nothing else may be set, such as `continue-on-error`, a step's `if`, or a variable.
        assert set(job) == {"name", "needs", "if", "runs-on", "timeout-minutes", "steps"}
        assert all(set(step) <= {"name", "run", "uses", "with"} for step in job["steps"])
        assert [step["run"] for step in job["steps"] if "run" in step] == commands
    assert set(expected) <= set(jobs["ci-ok"]["needs"]), "the required check waits for them"


def test_the_commands_that_ci_runs_are_strict() -> None:
    scripts = _json(WEB / "package.json")["scripts"]
    assert scripts["lint"] == "eslint --max-warnings 0 ."
    assert scripts["format:check"] == "prettier --check ."
    assert scripts["types"] == "next typegen && tsc"
    assert scripts["contract:check"].endswith(" --check")
    assert scripts["test"] == "vitest run --coverage"
    assert scripts["e2e"] == "playwright test"
    options = _json(WEB / "tsconfig.json")["compilerOptions"]
    assert options["strict"] is True
    assert options["noUncheckedIndexedAccess"] is True
    limits = re.search(
        r"thresholds: \{ ([^}]*) \}", (WEB / "vitest.config.ts").read_text(encoding="utf-8")
    )
    assert limits
    least = dict(re.findall(r"(\w+): (\d+)", limits.group(1)))
    assert set(least) == {"statements", "branches", "functions", "lines"}
    assert min(int(value) for value in least.values()) >= 85


def test_the_websites_packages_are_audited_and_its_code_is_scanned() -> None:
    jobs = _yaml(WORKFLOWS / "security.yml")["jobs"]
    assert "javascript-typescript" in jobs["codeql"]["strategy"]["matrix"]["language"]
    audit = jobs["pnpm-audit"]
    assert set(audit) == {"name", "runs-on", "timeout-minutes", "steps"}
    assert all(set(step) <= {"uses", "with", "run"} for step in audit["steps"])
    assert [s["run"] for s in audit["steps"] if "run" in s] == ["pnpm --dir web audit"]
    # No advisory is accepted. One would be listed here, and SECURITY.md would have to explain it.
    settings = _yaml(WEB / "pnpm-workspace.yaml")
    assert "auditConfig" not in settings
    assert "audit" not in _json(WEB / "package.json")["scripts"], "it would replace pnpm's own"


def test_packages_are_exact_not_too_young_and_run_nothing_when_installed() -> None:
    package = _json(WEB / "package.json")
    versions = {**package["dependencies"], **package["devDependencies"]}
    loose = {name: v for name, v in versions.items() if not re.fullmatch(r"\d+\.\d+\.\d+", v)}
    assert not loose
    settings = _yaml(WEB / "pnpm-workspace.yaml")
    assert settings == {
        "minimumReleaseAge": WEEK_IN_MINUTES,
        "trustPolicy": "no-downgrade",
        "saveExact": True,
        "strictDepBuilds": True,
    }, "an exception, such as allowBuilds or minimumReleaseAgeExclude, needs a reason in ADR-0036"
    config = _yaml(REPO_ROOT / ".github" / "dependabot.yml")
    (npm,) = (u for u in config["updates"] if u["package-ecosystem"] == "npm")
    assert npm["directory"] == "/web"
    assert npm["cooldown"]["default-days"] * 24 * 60 >= WEEK_IN_MINUTES


def test_the_lock_file_pins_pnpm_too_and_is_the_only_one_with_two_documents() -> None:
    lock = (WEB / "pnpm-lock.yaml").read_text(encoding="utf-8")
    tool, packages = yaml.safe_load_all(lock)
    pinned = tool["importers"]["."]["packageManagerDependencies"]["pnpm"]["version"]
    assert f"pnpm@{pinned}" == _json(WEB / "package.json")["packageManager"]
    for document in (tool, packages):
        assert all("integrity" in p["resolution"] for p in document["packages"].values())
    hooks = _yaml(REPO_ROOT / ".pre-commit-config.yaml")["repos"]
    (check,) = (h for repo in hooks for h in repo["hooks"] if h["id"] == "check-yaml")
    assert check == {"id": "check-yaml", "exclude": r"^web/pnpm-lock\.yaml$"}


def test_node_and_pnpm_are_the_same_everywhere() -> None:
    package = _json(WEB / "package.json")
    pnpm = package["packageManager"].removeprefix("pnpm@")
    assert re.fullmatch(r"\d+\.\d+\.\d+", pnpm)
    node = package["devDependencies"]["@types/node"].split(".")[0]
    # The host takes the newest version that `engines` allows.
    assert max(re.findall(r"\^(\d+)\.", package["engines"]["node"]), key=int) == node
    container = _json(REPO_ROOT / ".devcontainer" / "devcontainer.json")["features"]
    assert container["ghcr.io/devcontainers/features/node:1"] == {
        "version": node,
        "pnpmVersion": pnpm,
    }
    jobs = [
        job
        for workflow in WORKFLOWS.glob("*.y*ml")
        for job in _yaml(workflow)["jobs"].values()
        if any("pnpm" in str(step.get("run", "")) for step in job.get("steps", []))
    ]
    assert len(jobs) == 3
    for job in jobs:
        assert _uses(job, "pnpm/action-setup") == [{"package_json_file": "web/package.json"}]
        (setup_node,) = _uses(job, "actions/setup-node")
        assert setup_node["node-version"] == node


def test_the_host_deploys_previews_of_the_website_only() -> None:
    config = _json(WEB / "vercel.json")
    assert set(config) == {"$schema", "framework", "regions", "relatedProjects", "git"}
    assert config["git"] == {"deploymentEnabled": {"main": False}}
    assert config["regions"] == _json(REPO_ROOT / "api" / "vercel.json")["regions"]
    assert len(config["relatedProjects"]) == 1, "the API"


TOKEN_PLACES = re.compile(r"\b(?:process|headers|cookies|getVercel\w*)\b|@vercel/|x-vercel-|node:")
"""What code has to mention to read the host's token, from the environment or from a request."""

CALLS = re.compile(r"\bfetch\(|\bnew Request\(|[Rr]ewrite|\bhttps?\.request\b")
"""What can pass a visitor's whole request on to another address, with the token in its header."""

SETTINGS_THAT_LEAK = re.compile(r"[Rr]ewrite|\benv\s*:")
"""Next.js settings that pass requests on, or copy a variable into the browser's files."""


@pytest.mark.parametrize(
    "code",
    [
        'import { getVercelOidcToken } from "@vercel/oidc";',
        'import { headers } from "next/headers";',
        "export const GET = (request: Request) => Response.json([...request.headers]);",
        "const token = process.env.VERCEL_OIDC_TOKEN;",
        'const token = process["env"];',
        'import { env } from "node:process";',
        "return fetch(TILES, request);",
        "return fetch(new Request(TILES, request));",
        "const copy = new Request(TILES, request);",
        "return NextResponse.rewrite(TILES);",
    ],
)
def test_every_known_way_to_the_token_is_recognised(code: str) -> None:
    assert TOKEN_PLACES.search(code) or CALLS.search(code)


def test_only_the_websites_server_code_can_read_the_token_or_pass_it_on() -> None:
    """A token can come out only through code that reads it, or that forwards a whole request.

    Next.js also copies any variable whose name starts with NEXT_PUBLIC_ into the browser's files.
    """
    command = ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", "web"]
    listed = subprocess.run(  # noqa: S603
        command, check=True, capture_output=True, text=True, cwd=REPO_ROOT
    ).stdout.splitlines()
    code = [name for name in listed if re.search(r"\.(?:[cm]?[jt]sx?)$", name)]
    texts = {name: (REPO_ROOT / name).read_text(encoding="utf-8") for name in code}
    assert not [name for name, text in texts.items() if "NEXT_PUBLIC_" in text]
    server = {name for name in code if name.startswith("web/src/server/")}
    assert "web/src/server/call-api.ts" in server
    for name in server:
        # With this line, the build fails when a file for the browser imports the server's code.
        assert texts[name].startswith('import "server-only";'), name
    # The contract's types describe the API's headers, and hold no code.
    others = {n for n in code if n.startswith("web/src/")} - server - {"web/src/api/contract.ts"}
    assert len(others) > 15
    assert not {name for name in others if TOKEN_PLACES.search(texts[name])}
    # The browser's own calls. No visitor's request is at hand there.
    assert {name for name in others if CALLS.search(texts[name])} == {"web/src/api/client.ts"}
    assert "Request(" not in texts["web/src/api/client.ts"]
    assert not SETTINGS_THAT_LEAK.search(texts["web/next.config.ts"])
    # The settings do not run on the website, and only two of them read the environment.
    reading = {n for n in code if not n.startswith(("web/src/", "web/tests/"))}
    reading = {name for name in reading if "process" in texts[name]}
    assert reading == {"web/next.config.ts", "web/playwright.config.ts"}
