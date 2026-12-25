"""An invented repository to try the test run's safeguards on (ADR-0028). No real data."""

import hashlib
import platform
import shutil
import socket
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import yaml

import goldenhour
from goldenhour.test_run import approval, seal

RUN_ID = "synthetic-run-1"
MODULE = "ml/src/goldenhour/__init__.py"
IGNORED = [name for name in approval.FILES if name.startswith(("models/", "data/"))]
"""The approved files that git does not hold. The invented repository ignores the manifest too."""
TRACKED = [name for name in approval.FILES if name not in IGNORED]
PACKAGES = approval.installed_packages()
"""What is installed, read once: reading it takes most of the time of a check."""


def refuse_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if anything tries to use the network."""

    def refuse(*args: object, **kwargs: object) -> None:
        pytest.fail("a test of the test run tried to use the network")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


def lock(packages: list[tuple[str, str]]) -> str:
    """A ``uv.lock`` of these packages. As in the real one, this project's has no version."""
    versions = {name: f'version = "{here}"\n' for name, here in packages if name != "goldenhour"}
    return "".join(f'[[package]]\nname = "{n}"\n{versions.get(n, "")}' for n, _ in packages)


class RunRepo:
    """A repository whose ``main`` was approved, with the files the approval lists."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @classmethod
    def make(cls, path: Path) -> "RunRepo":
        """The repository as it is when STOP 1 is asked for: complete, and not approved."""
        path.mkdir(parents=True)
        made = cls(path)
        made.git("init", "-q", "-b", "main", "--template=")
        made.git("config", "core.autocrlf", "false")  # whatever the machine's own setting
        made.write(".gitignore", "/data/\n/models/\n")
        made.write(MODULE, '"""Invented."""\n')
        for name in approval.FILES:
            made.write(name, f"invented {name}\n")
        made.write("uv.lock", lock(PACKAGES))
        made.commit("feat: everything frozen (#1)")
        return made

    def own(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> "RunRepo":
        """A copy for one test, whose package is the one that runs."""
        made = RunRepo(Path(shutil.copytree(self.path, tmp_path / self.path.parent.name)))
        monkeypatch.setattr(goldenhour, "__file__", str(made.path / MODULE))
        monkeypatch.setattr(approval, "installed_packages", lambda: PACKAGES)
        return made

    def git(self, *args: str) -> str:
        """Run git here, as an invented author."""
        who = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
        command = ["git", "-C", str(self.path), *who, "-c", "commit.gpgsign=false", *args]
        # A fixed git command, on the test's own temporary repository.
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout  # noqa: S603

    def write(self, name: str, text: str) -> None:
        """Write a file with git's line endings."""
        target = self.path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")

    def commit(self, subject: str, *, only: str | None = None, merged: bool = True) -> str:
        """Commit everything, or ``only`` one file; ``merged`` makes it GitHub's ``main`` too."""
        self.git("add", *([only] if only else ["-A"]))
        self.git("commit", "-q", "--allow-empty", "-m", subject)
        if merged:
            self.git("update-ref", approval.MAIN, "HEAD")
        return self.head()

    def head(self) -> str:
        """The last commit."""
        return self.git("rev-parse", "HEAD").strip()

    def content(self, **changes: Any) -> dict[str, Any]:
        """A complete approval of the last commit, with some fields changed."""
        files = {
            name: hashlib.sha256((self.path / name).read_bytes()).hexdigest()
            for name in approval.FILES
        }
        return {
            "run_id": RUN_ID,
            "approved_on": "2030-01-01",
            "statement": "Invented for a test.",
            "commit": self.head(),
            "files": files,
            "python": platform.python_version(),
            **changes,
        }

    def approve(self, *, merged: bool = True, **changes: Any) -> str:
        """Commit an approval of the last commit, and nothing else."""
        self.write(approval.APPROVAL_PATH, yaml.safe_dump(self.content(**changes)))
        return self.commit("docs: approve the run (#2)", only=approval.APPROVAL_PATH, merged=merged)

    def open(self, **changes: Any) -> seal.Pass:
        """Ask for the pass as the owner would, unless ``changes`` says otherwise."""
        answer = seal.sentence(RUN_ID)
        settings: dict[str, Any] = {
            "environ": {},
            "at_terminal": True,
            "ask": lambda prompt: answer,
            **changes,
        }
        return seal.open_seal(self.path, **settings)
