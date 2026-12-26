"""The list that the owner approves at STOP 1: the commit, Python and every frozen file's SHA-256.

The list is made from the files themselves, once each is shown to be the pipeline's: what DVC wrote
must have the MD5 that ``dvc.lock`` records, the data guide the SHA-256 of ``data/manifest.json``,
and everything else must be the last commit's. No model is opened, only hashed.
"""

from __future__ import annotations

import hashlib
import platform
from pathlib import Path

import yaml

from goldenhour.data.download import DATA_GUIDE_NAME, file_sha256, read_manifest
from goldenhour.test_run.approval import (
    FILES,
    NotApprovedError,
    check_main,
    check_packages,
    check_working_copy,
    git,
)
from goldenhour.test_run.fetch import TRAINING_MANIFEST
from goldenhour.test_run.prepare import GUIDE


def recorded(repo: Path) -> dict[str, str]:
    """The MD5 of every single file that ``dvc.lock`` records as a stage's output, by path."""
    lock = yaml.safe_load((repo / "dvc.lock").read_text(encoding="utf-8"))
    return {
        out["path"]: out["md5"]
        for stage in lock["stages"].values()
        for out in stage.get("outs", [])
        if not out["md5"].endswith(".dir")
    }


def pipeline_file(repo: Path, name: str) -> Path:
    """A file of the pipeline, once its bytes are the ones ``dvc.lock`` records.

    Raises:
        NotApprovedError: If they are not, or no stage writes the file.
    """
    expected, path = recorded(repo).get(name), repo / name
    if expected is None:
        raise NotApprovedError(f"dvc.lock does not record {name}")
    # MD5 because DVC records it. What the check trusts is the reviewed, committed dvc.lock.
    if not path.is_file() or _md5(path) != expected:
        raise NotApprovedError(f"{name} is not the file that the pipeline wrote")
    return path


def _md5(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()


def listing(repo: Path) -> str:
    """The commit, Python's version and the files' hashes, as the approval holds them.

    Args:
        repo: The repository, on ``main``'s last commit.

    Returns:
        YAML, to which the approval adds the run's identifier, the date and the owner's words.

    Raises:
        NotApprovedError: If the checkout is not ``main``'s last commit, a package is not the
            locked one, or a file is not the pipeline's.
    """
    commit = check_main(repo)
    check_working_copy(repo)
    check_packages(repo)
    written = recorded(repo)
    tracked = set(git(repo, "ls-files", "--", *FILES).splitlines())
    hashes = {}
    for name in FILES:
        if name in written:
            pipeline_file(repo, name)
        elif name == GUIDE:
            _check_guide(repo)
        elif name not in tracked:
            raise NotApprovedError(f"neither git nor DVC records {name}")
        hashes[name] = file_sha256(repo / name)
    content = {"commit": commit, "python": platform.python_version(), "files": hashes}
    return yaml.safe_dump(content, sort_keys=False)


def _check_guide(repo: Path) -> None:
    files = read_manifest(repo / TRAINING_MANIFEST).files
    (guide,) = [record for record in files if record.name == DATA_GUIDE_NAME]
    if not (repo / GUIDE).is_file() or file_sha256(repo / GUIDE) != guide.sha256:
        raise NotApprovedError(f"{GUIDE} is not the file that data/manifest.json records")
