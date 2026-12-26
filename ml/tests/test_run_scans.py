"""No project code but the test run's own may reach the sealed test year (ADR-0028, issue #21).

The refusals of the download, reference and build stages are in their main functions. The helpers
below them take any year, so these scans fix who may use those helpers, who may use the network, and
who may name the year. They catch a mistake in review. They cannot stop code written to avoid them.
"""

import ast
import re
from pathlib import Path

import pytest
import yaml

from goldenhour.test_run.approval import STORE, git

REPO_ROOT = Path(__file__).parents[2]
PACKAGE = REPO_ROOT / "ml" / "src" / "goldenhour"
TEST_YEARS = yaml.safe_load((REPO_ROOT / "params.yaml").read_text(encoding="utf-8"))["splits"][
    "test_years"
]
# Each function that would fetch, read or build a year it is given, and the modules that may name
# it. Another module needs a reason in review.
HELPERS = {
    "load_sources": {"data/download.py", "data/reference.py", "data/reporting_systems.py"},
    "make_fetch": {"data/download.py", "data/reference.py", "data/reporting_systems.py"},
    "fetch_reference": {"data/reference.py"},
    "read_shard": {"data/build.py", "data/contracts.py"},
    "filter_rows_by_year": {"data/download.py"},
    "download_table": {"data/download.py"},
    "parse_reference": {"data/reference.py"},
    "build_year": {"data/build.py"},
    "read_rows": {"features/borderline.py"},
}
# Whatever could request a file, itself or through another program, and the modules that import it.
NETWORK = {
    *("aiohttp", "asyncio", "fsspec", "ftplib", "http", "httpx", "requests", "socket", "urllib"),
    *("urllib3", "subprocess"),
}
USE_THE_NETWORK_OR_A_PROGRAM = {
    "data/download.py": {"http", "urllib"},
    "models/registry.py": {"subprocess"},  # these three run git
    "release_assets.py": {"subprocess"},
    "reproduction.py": {"subprocess"},
}
# The modules with a text that mentions the year: what a report says, or DfT's name for its format.
MENTION_THE_YEAR = {
    "data/codebook.py",
    "evaluation/adjusted_labels.py",
    "evaluation/borderline_report.py",
    "evaluation/fatal_model.py",
    "evaluation/fatal_model_report.py",
    "evaluation/key_secondary_report.py",
    "evaluation/regime_variants_report.py",
    "evaluation/stability_report.py",
    "features/borderline.py",
    "features/table.py",
    "spatial/expected_risk.py",
}
# The modules that read the split's test years, each to refuse them: the definition of the
# splits, the download's second check, and the check on a release's files.
NAME_TEST_YEARS = {"params.py", "data/download.py", "release_assets.py"}


def _sources() -> dict[str, str]:
    """Every module of the package but the test run's, by its path in the package."""
    found = {
        path.relative_to(PACKAGE).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(PACKAGE.rglob("*.py"))
    }
    return {name: text for name, text in found.items() if not name.startswith("test_run/")}


def _using(pattern: str) -> set[str]:
    return {name for name, text in _sources().items() if re.search(pattern, text)}


@pytest.mark.parametrize("helper", HELPERS)
def test_only_the_guarded_stages_use_a_function_that_takes_any_year(helper: str) -> None:
    """By name, so that an alias, a partial or a string that names it is found as well."""
    assert _using(rf"\b{helper}\b") == HELPERS[helper]


def _of_the_test_run() -> dict[str, str]:
    """Every module of the test run, by its name."""
    return {p.stem: p.read_text(encoding="utf-8") for p in (PACKAGE / "test_run").glob("*.py")}


def test_the_test_run_uses_those_functions_only_where_it_needs_them() -> None:
    """The fetch and the preparation, whose own tests refuse every caller without a pass. Neither
    can open an address: the function that does is given to the fetch by the command."""
    found = {
        name: {h for h in HELPERS if re.search(rf"\b{h}\b", text)} | _imported(text) & NETWORK
        for name, text in _of_the_test_run().items()
    }
    assert {name: used for name, used in found.items() if used} == {
        # It gives the last two to the fetch. The first is for the name of an error.
        "__main__": {"http", "load_sources", "make_fetch"},
        "approval": {"subprocess"},  # it runs git
        "fetch": {"download_table", "fetch_reference", "parse_reference"},
        "launch": {"subprocess"},  # it starts this command again, in a clean process
        "prepare": {"build_year", "read_rows"},
    }


def test_the_command_takes_nothing_but_an_error_from_http() -> None:
    found = [
        ast.unparse(node)
        for node in ast.walk(ast.parse(_of_the_test_run()["__main__"]))
        if isinstance(node, ast.Import | ast.ImportFrom) and "http" in ast.unparse(node)
    ]
    assert found == ["from http.client import HTTPException"]


REACH_THE_TEST_YEAR = {
    r"open_seal": {"__main__", "seal"},
    r"make_fetch|load_sources": {"__main__"},
    r"load_models|score_year": {"rehearse", "score"},
    r"frozen_files\.load|load_frozen|\bpickle\b|\bjoblib\b": {"score"},
    r"variant_risk|calibrate\(|\.predict(_proba)?\(": {"score"},
    r"shifts\.shifted|def shifted": {"score", "shifts"},
    r"build_inputs": {"prepare", "rehearse"},
}
"""What opens the seal, asks DfT, opens a model, asks one, moves a date or builds a year's features,
and the modules of the test run that do. The measuring can be repeated, so it must not be one."""


@pytest.mark.parametrize("pattern", REACH_THE_TEST_YEAR)
def test_only_the_named_steps_reach_the_test_year(pattern: str) -> None:
    found = {name for name, text in _of_the_test_run().items() if re.search(pattern, text)}
    assert found == REACH_THE_TEST_YEAR[pattern]


def test_the_measuring_imports_no_step_that_reaches_the_test_year() -> None:
    """It takes the names of the files from those steps, and nothing they do."""
    texts = _of_the_test_run()
    functions = {
        node.name
        for step in ("fetch", "prepare", "score", "seal", "shifts", "rehearse")
        for node in ast.parse(texts[step]).body
        if isinstance(node, ast.FunctionDef)
    }
    used = {
        name: {
            alias.name
            for node in ast.walk(ast.parse(texts[name]))
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        for name in ("measure", "check", "report", "publish")
    }
    assert {name: found & functions for name, found in used.items()} == {
        "measure": set(),
        "check": {"column"},  # the name of an offset's columns
        "report": set(),
        "publish": set(),
    }
    steps = {"fetch", "prepare", "score", "seal", "rehearse"}
    assert not any(found & steps for found in used.values())


@pytest.mark.parametrize("name", ["fetched.json", "contract_failures.json", "raw/collision/a.csv"])
def test_git_ignores_everything_the_run_keeps_private(name: str) -> None:
    """In this repository. The invented ones of the other tests ignore all of ``data``."""
    path = f"{STORE}/{name}"
    assert git(REPO_ROOT, "check-ignore", path).strip() == path


def test_only_the_modules_that_refuse_the_test_years_read_them() -> None:
    assert _using(r"\btest_years\b") == NAME_TEST_YEARS


def _imported(text: str) -> set[str]:
    """The top-level name of every module that ``text`` imports."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_only_the_download_uses_the_network() -> None:
    found = {name: _imported(text) & NETWORK for name, text in _sources().items()}
    assert {name: used for name, used in found.items() if used} == USE_THE_NETWORK_OR_A_PROGRAM


def test_no_code_reads_a_file_by_its_address() -> None:
    """pandas opens a web address like a path."""
    assert _using(r"https?://") == {"data/download.py"}
    assert not [name for name, text in _of_the_test_run().items() if re.search("https?://", text)]


def _constants(text: str) -> list[ast.Constant]:
    """Every constant of a module but its docstrings and the texts that describe a constant."""
    tree = ast.parse(text)
    described = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
    return [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and id(n) not in described]


def test_no_code_holds_the_test_year_itself() -> None:
    """Not as a number, and not in a text that could be a date, a path or a condition."""
    numbers: list[str] = []
    texts: dict[str, list[str]] = {}
    for name, text in _sources().items():
        for node in _constants(text):
            if isinstance(node.value, str) and any(str(year) in node.value for year in TEST_YEARS):
                texts.setdefault(name, []).append(node.value)
            elif node.value in TEST_YEARS:
                numbers.append(f"{name}:{node.lineno}")
    assert numbers == []
    assert set(texts) == MENTION_THE_YEAR
    for year in TEST_YEARS:
        looks_like_code = re.compile(
            rf"""^{year}$|{year}[-/_]?\d|{year}\.\w|[=<>/_'"(\[]\s*{year}"""
        )
        assert [t for found in texts.values() for t in found if looks_like_code.search(t)] == []


def test_nothing_runs_the_test_run_but_a_person() -> None:
    """No other module, stage, workflow, make target, hook or container names its package."""
    names = [
        "dvc.yaml",
        "dvc.lock",
        "Makefile",
        "Dockerfile",
        "pyproject.toml",
        "ml/pyproject.toml",
        ".pre-commit-config.yaml",
        ".claude/settings.json",
    ]
    files = [REPO_ROOT / name for name in names]
    files += [p for p in (REPO_ROOT / ".github").rglob("*") if p.suffix in {".yml", ".yaml"}]
    files += [REPO_ROOT / ".claude" / "hooks" / "format_file.py"]
    texts = {path.relative_to(REPO_ROOT).as_posix(): path.read_text("utf-8") for path in files}
    texts |= _sources()
    assert "dvc.yaml" in texts
    assert any(name.startswith(".github/workflows/") for name in texts)
    assert [name for name, text in texts.items() if re.search(r"\btest_run\b", text)] == []
