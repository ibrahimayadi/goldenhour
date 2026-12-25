"""No project code but the test run's own may reach the sealed test year (ADR-0028, issue #21).

The refusals of the download, reference and build stages are in their main functions. The helpers
below them take any year, so these scans fix who may use the helpers and who may name the year.
"""

import ast
import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).parents[2]
PACKAGE = REPO_ROOT / "ml" / "src" / "goldenhour"
TEST_YEARS = yaml.safe_load((REPO_ROOT / "params.yaml").read_text(encoding="utf-8"))["splits"][
    "test_years"
]
# Each function that would fetch, read or build a year it is given, and the modules that may name
# it. Another module needs a reason in review.
HELPERS = {
    "filter_rows_by_year": {"data/download.py"},
    "download_table": {"data/download.py"},
    "parse_reference": {"data/reference.py"},
    "build_year": {"data/build.py"},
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


def test_only_the_modules_that_refuse_the_test_years_read_them() -> None:
    assert _using(r"\btest_years\b") == NAME_TEST_YEARS


def test_no_code_holds_the_test_year_itself() -> None:
    """Not as a number or a string that is the year; texts that mention it are not a year."""
    years = {*TEST_YEARS, *map(str, TEST_YEARS)}
    found = [
        f"{name}:{node.lineno}"
        for name, text in _sources().items()
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, int | str)
        and node.value in years
    ]
    assert found == []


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
