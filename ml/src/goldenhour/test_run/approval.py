"""What the owner approved at STOP 1, and whether this checkout is exactly that (ADR-0028).

The approval is a file added to ``main`` after STOP 1, by a pull request that changes nothing else.
It names the approved commit, the SHA-256 of every file in :data:`FILES` and the versions of
:data:`PACKAGES`. The code needs no hash of its own: the approved commit fixes it.

Every check here is offline and reads no data of the test year.
"""

from __future__ import annotations

import platform
import subprocess
from collections.abc import Mapping
from datetime import date
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

import goldenhour
from goldenhour.data.download import file_sha256

APPROVAL_PATH = "docs/milestones/M3-stop1-approval.yaml"
"""The approval, relative to the repository. It exists only once STOP 1 is approved."""
RESULTS_DIR = "reports/test_run"
"""Everything the run publishes, relative to the repository."""
MAIN = "refs/remotes/origin/main"

FILES = (
    # The models, with their calibrators and LightGBM's thresholds, frozen from 2023.
    "models/baselines.pkl",
    "models/lightgbm_frozen.pkl",
    "models/lightgbm_borderline_frozen.pkl",
    "models/lightgbm_no_regime_frozen.pkl",
    "models/lightgbm_flag_months_frozen.pkl",
    # The baselines' thresholds, frozen from 2023.
    "reports/metrics/baselines_thresholds.json",
    # The rules and the settings.
    "docs/EVALUATION_PROTOCOL.md",
    "ml/configs/features_allowlist.yaml",
    "params.yaml",
    "dvc.lock",
    "uv.lock",
    # What the run reads besides the test year: the release's hashes, the data guide, DfT's
    # adoption dates, and the feature tables that hold the drift year.
    "data/manifest.json",
    "data/raw/data-guide.xlsx",
    "data/reference/reporting_systems.csv",
    "data/features/collisions.parquet",
    "data/features/borderline.parquet",
)
"""Every file the approval must list, and no other."""
PACKAGES = ("lightgbm", "numpy", "pandas", "pyarrow", "scikit-learn", "scipy")
"""The libraries that produce the run's numbers. Python's own version is checked too."""

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class NotApprovedError(RuntimeError):
    """The run is not approved, or this checkout is not what was approved."""


class Approval(BaseModel):
    """The owner's approval of one run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{7,39}$")]
    """Names the run in its log, and is part of the sentence the owner types."""
    approved_on: date
    statement: Annotated[str, Field(min_length=1)]
    """The owner's words at STOP 1."""
    commit: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    """The commit of ``main`` that was approved."""
    files: Mapping[str, Sha256]
    versions: Mapping[str, str]

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if set(self.files) != set(FILES):
            wrong = sorted(set(self.files) ^ set(FILES))
            raise ValueError(f"the approval must list exactly the run's files; check {wrong}")
        if set(self.versions) != {"python", *PACKAGES}:
            raise ValueError("the approval must give the version of Python and of every library")
        return self


def git(repo: Path, *args: str) -> str:
    """The output of a git command on ``repo``.

    Raises:
        NotApprovedError: If git fails, so a check that cannot be made is never passed.
    """
    # A fixed git command, on this repository.
    command = ["git", "-C", str(repo), *args]
    try:
        result = subprocess.run(  # noqa: S603
            command, check=True, capture_output=True, text=True, encoding="utf-8"
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise NotApprovedError(
            f"git {args[0]} failed, so the approval cannot be checked"
        ) from error
    return result.stdout


def installed_versions() -> dict[str, str]:
    """This environment's versions, in the form the approval lists them."""
    return {"python": platform.python_version(), **{name: version(name) for name in PACKAGES}}


def read_approval(repo: Path) -> Approval:
    """The approval in the last commit, never the one in the working copy.

    Raises:
        NotApprovedError: If the last commit has no approval, or not a complete one.
    """
    if not git(repo, "ls-tree", "--name-only", "HEAD", "--", APPROVAL_PATH).strip():
        raise NotApprovedError(f"no approval: {APPROVAL_PATH} is not in the last commit")
    try:
        return Approval.model_validate(yaml.safe_load(git(repo, "show", f"HEAD:{APPROVAL_PATH}")))
    except (ValidationError, yaml.YAMLError) as error:
        raise NotApprovedError(f"{APPROVAL_PATH} is not a complete approval: {error}") from error


def check_commit(repo: Path, approval: Approval) -> str:
    """Check that ``main`` holds the approved commit and the approval, and nothing else new.

    Returns:
        The commit that runs.

    Raises:
        NotApprovedError: If the clone is shallow, the last commit is not ``main``'s, or anything
            but the approval's own file differs from the approved commit.
    """
    shallow, head, main = git(repo, "rev-parse", "--is-shallow-repository", "HEAD", MAIN).split()
    if shallow != "false":
        raise NotApprovedError("a shallow clone cannot show whether a run was already committed")
    if head != main:
        raise NotApprovedError("the last commit is not the one GitHub's main had at the last fetch")
    git(repo, "merge-base", "--is-ancestor", approval.commit, head)
    changed = git(repo, "diff", "--name-only", "--no-renames", approval.commit, head).splitlines()
    if changed != [APPROVAL_PATH]:
        others = sorted(set(changed) - {APPROVAL_PATH})
        raise NotApprovedError(
            f"main changed after the approved commit: {others}"
            if others
            else "the approved commit already held an approval"
        )
    return head


def check_working_copy(repo: Path) -> None:
    """Check that no file differs from the last commit, and that this repository's code runs.

    New files under :data:`RESULTS_DIR` are accepted, because a run that continues has some. A new
    run has none: :func:`check_no_results` refuses them.

    Raises:
        NotApprovedError: If a tracked file is changed or hidden from git's checks, a new file is
            there, or the running package is not the one in ``repo``.
    """
    # Lower-case marks and S are files whose changes git was told not to report.
    marks = [line[0] for line in git(repo, "ls-files", "-v").splitlines()]
    if any(mark.islower() or mark == "S" for mark in marks):
        raise NotApprovedError("git was told to ignore changes to a tracked file")
    entries = git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all").split("\0")
    changed = [e for e in entries if e and not e.startswith(f"?? {RESULTS_DIR}/")]
    if changed:
        names = sorted(e[3:] for e in changed)
        raise NotApprovedError(f"the working copy is not the last commit: {names}")
    package = Path(goldenhour.__file__).resolve().parent
    if package != (repo / "ml" / "src" / "goldenhour").resolve():
        raise NotApprovedError(f"the code that runs is {package}, not this repository's")


def check_files(repo: Path, approval: Approval) -> None:
    """Check every approved file's SHA-256.

    Raises:
        NotApprovedError: Naming every file that is missing or differs.
    """
    wrong = []
    for name, expected in approval.files.items():
        path = repo / name
        if not path.is_file():
            wrong.append(f"{name} is missing")
        elif file_sha256(path) != expected:
            wrong.append(f"{name} differs")
    if wrong:
        raise NotApprovedError(f"not the approved files: {'; '.join(wrong)}")


def check_versions(approval: Approval) -> None:
    """Check the installed versions.

    Raises:
        NotApprovedError: Naming every version that is not the approved one.
    """
    here = installed_versions()
    wrong = [
        f"{name} {here[name]}, approved {expected}"
        for name, expected in approval.versions.items()
        if here[name] != expected
    ]
    if wrong:
        raise NotApprovedError(f"not the approved environment: {'; '.join(wrong)}")


def check_no_results(repo: Path) -> None:
    """Check that no result of a run exists, in the working copy or in any commit.

    Raises:
        NotApprovedError: If one does.
    """
    if (repo / RESULTS_DIR).exists():
        raise NotApprovedError(f"{RESULTS_DIR} exists: the test year may have been evaluated")
    if git(repo, "log", "--all", "--format=%H", "--", RESULTS_DIR).strip():
        raise NotApprovedError(f"a commit holds {RESULTS_DIR}: the test year was evaluated")
