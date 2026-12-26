"""Start Python so that only this repository's committed code can run (ADR-0028).

Python keeps compiled copies of its modules, and reuses one if the source's size and time are the
same. So a stale copy could run instead of the code whose bytes were checked. The command therefore
starts itself again with a new, empty folder for these copies, and without whatever could add other
code: every ``PYTHON`` variable, the current folder and the user's own packages. The processes of
the bootstrap inherit all of it.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

MODULE = "goldenhour.test_run"
CACHE = "PYTHONPYCACHEPREFIX"
FOLDER = "goldenhour-test-run-"
"""How the name of the folder for the compiled copies begins."""
OPTIONS = ("-s", "-P")
"""Neither the user's packages nor the current folder. Python passes both options on to the
processes it starts, but not the folder of compiled copies, so that one is a variable."""


def clean_environment(environ: Mapping[str, str], cache: str) -> dict[str, str]:
    """``environ`` without the variables that change what Python runs, and with a new cache."""
    return {name: value for name, value in environ.items() if not _is_pythons(name)} | {
        CACHE: cache
    }


def _is_pythons(name: str) -> bool:
    return name.upper().startswith("PYTHON")


def is_clean() -> bool:
    """Whether this process was started by :func:`start`."""
    return (
        sys.flags.safe_path
        and bool(sys.flags.no_user_site)
        and Path(sys.pycache_prefix or "").name.startswith(FOLDER)
        and {name.upper() for name in os.environ if _is_pythons(name)} == {CACHE}
    )


def start(arguments: Sequence[str], variables: Mapping[str, str] | None = None) -> int:
    """Run the command in a clean process, with this one's terminal, and wait for it.

    Args:
        arguments: The command's own arguments.
        variables: What to add to its environment.

    Returns:
        The process's exit code.
    """
    with tempfile.TemporaryDirectory(prefix=FOLDER, ignore_cleanup_errors=True) as cache:
        # This Python and this package, with arguments that the command has checked.
        done = subprocess.run(  # noqa: S603
            [sys.executable, *OPTIONS, "-m", MODULE, *arguments],
            env=clean_environment(os.environ, cache) | dict(variables or {}),
            check=False,
        )
    return done.returncode
