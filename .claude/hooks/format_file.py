"""Claude Code PostToolUse hook: format the file that was just written or edited.

Reads the hook event JSON from stdin, takes ``tool_input.file_path`` and runs the project's
formatter on it: ruff for Python files, Prettier (from ``web/node_modules``) for web files.
Only the standard library is used so that the hook runs with any Python 3 interpreter.

The hook only formats (plus import sorting, which never deletes code). It deliberately does
not run lint autofixes: between two edits a file is often temporarily incomplete, and a fix
such as removing an import that is not used *yet* would break the next edit. Linting is
enforced by pre-commit and CI instead.

A missing formatter is not an error: the hook exits 0 and CI still enforces formatting.
Exit code 2 shows stderr to Claude when a formatter fails (for example on a syntax error).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(os.environ.get("CLAUDE_PROJECT_DIR", Path(__file__).resolve().parents[2]))
PRETTIER_SUFFIXES = {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".css", ".json", ".md"}
TIMEOUT_SECONDS = 25


def _venv_tool(name: str) -> Path | None:
    for candidate in (
        PROJECT_DIR / ".venv" / "bin" / name,
        PROJECT_DIR / ".venv" / "Scripts" / f"{name}.exe",
    ):
        if candidate.is_file():
            return candidate
    return None


def _prettier() -> Path | None:
    bin_dir = PROJECT_DIR / "web" / "node_modules" / ".bin"
    for candidate in (bin_dir / "prettier", bin_dir / "prettier.cmd"):
        if candidate.is_file():
            return candidate
    return None


def _commands_for(path: Path) -> list[list[str]]:
    if path.suffix == ".py":
        ruff = _venv_tool("ruff")
        if ruff is None:
            return []
        return [
            [str(ruff), "check", "--select", "I", "--fix", "--quiet", str(path)],
            [str(ruff), "format", "--quiet", str(path)],
        ]
    in_web = PROJECT_DIR / "web" in path.parents
    if in_web and path.suffix in PRETTIER_SUFFIXES:
        prettier = _prettier()
        if prettier is not None:
            return [[str(prettier), "--write", "--log-level", "warn", str(path)]]
    return []


def main() -> int:
    """Run the formatter for the edited file and return the hook exit code."""
    try:
        event = json.load(sys.stdin)
        path = Path(event["tool_input"]["file_path"]).resolve()
    except (json.JSONDecodeError, KeyError, TypeError):
        return 0
    if not path.is_file() or PROJECT_DIR.resolve() not in path.parents:
        return 0

    failed = False
    for command in _commands_for(path):
        result = subprocess.run(  # noqa: S603 - fixed tool paths, no shell
            command, capture_output=True, text=True, timeout=TIMEOUT_SECONDS, check=False
        )
        if result.returncode != 0:
            failed = True
            sys.stderr.write(result.stdout + result.stderr)
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
