"""What the owner approved at STOP 1, and whether this checkout is exactly that (ADR-0028).

The approval is a file added to ``main`` after STOP 1, by a pull request that changes nothing else.
It names the approved commit, the SHA-256 of every file in :data:`FILES` and Python's version. The
approved commit fixes the code, and ``uv.lock``, which is one of the files, fixes the libraries.

:func:`verify` makes every check. All are offline, and none reads data of the test year.
"""

from __future__ import annotations

import hashlib
import os
import platform
import re
import subprocess
import tomllib
from collections.abc import Mapping
from datetime import date
from importlib.metadata import distributions
from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

import goldenhour
from goldenhour.data.download import file_sha256
from goldenhour.test_run.store import PARTIAL

APPROVAL_PATH = "docs/milestones/M3-stop1-approval.yaml"
"""The approval, relative to the repository. It exists only once STOP 1 is approved."""
RESULTS_DIR = "reports/test_run"
"""Everything the run publishes, relative to the repository."""
PUBLIC_LOG = f"{RESULTS_DIR}/log.jsonl"
"""The published copy of the run's log: all that ``RESULTS_DIR`` may hold before scoring."""
METRICS = f"{RESULTS_DIR}/metrics.json"
"""Every number that the run publishes."""
TABLE = f"{RESULTS_DIR}/results.md"
"""The tables, made from ``METRICS`` alone."""
RESULTS = (PUBLIC_LOG, METRICS, TABLE)
STORE = "data/test_run"
"""Everything the run keeps private, relative to the repository: the test year's rows, its features
and outcomes, and every prediction. Git ignores it."""
CODE = ("ml/src/", "ml/configs/")
"""The code and its settings: what decides how the run behaves."""
MAIN = "refs/remotes/origin/main"

MODEL_STAGES = {
    "models/baselines.pkl": "validate_baselines",
    "models/lightgbm_frozen.pkl": "validate_lightgbm",
    "models/lightgbm_borderline_frozen.pkl": "borderline_lightgbm",
    "models/lightgbm_no_regime_frozen.pkl": "regime_variants_lightgbm",
    "models/lightgbm_flag_months_frozen.pkl": "regime_variants_lightgbm",
}
"""The models, with their calibrators and LightGBM's thresholds, frozen from 2023, and the pipeline
stage that wrote each one."""
FILES = (
    *MODEL_STAGES,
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
KEPT = (
    *MODEL_STAGES,
    "reports/metrics/baselines_thresholds.json",
    "ml/configs/features_allowlist.yaml",
    "params.yaml",
)
"""What a run that replaces another may not change: the test year may have been fetched by then."""

RunId = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{7,39}$")]
"""Names a run in its log, and is part of the sentence the owner types."""
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class NotApprovedError(RuntimeError):
    """The run is not approved, or this checkout is not what was approved."""


class Approval(BaseModel):
    """The owner's approval of one run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: RunId
    replaces: RunId | None = None
    """The earlier run that this one replaces, by the owner's decision. It is accepted only if no
    model had begun to score in that run."""
    approved_on: date
    statement: Annotated[str, Field(min_length=1)]
    """The owner's words at STOP 1."""
    commit: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    """The commit of ``main`` that was approved."""
    files: Mapping[str, Sha256]
    python: str

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if set(self.files) != set(FILES):
            wrong = sorted(set(self.files) ^ set(FILES))
            raise ValueError(f"the approval must list exactly the run's files; check {wrong}")
        if self.replaces == self.run_id:
            raise ValueError("a run that replaces another needs a new identifier")
        return self


def git(repo: Path, *args: str) -> str:
    """The output of a git command on ``repo``, whatever the ``GIT_`` variables point to.

    Raises:
        NotApprovedError: If git fails, so a check that cannot be made is never passed.
    """
    # A fixed git command, on this repository.
    command = ["git", "-C", str(repo), *args]
    environ = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    try:
        result = subprocess.run(  # noqa: S603
            command, check=True, capture_output=True, text=True, encoding="utf-8", env=environ
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise NotApprovedError(
            f"git {args[0]} failed, so the approval cannot be checked"
        ) from error
    return result.stdout


def _canonical(name: str) -> str:
    # One spelling per package, as packaging's rules give it.
    return re.sub(r"[-_.]+", "-", name).lower()


def installed_packages() -> list[tuple[str, str]]:
    """Every installed package's canonical name and version; twice if it is installed twice."""
    return sorted((_canonical(d.metadata["Name"]), d.version) for d in distributions())


def read_approval(repo: Path, *, at: str = "HEAD") -> Approval:
    """The approval in a commit, never the one in the working copy.

    Args:
        repo: The repository.
        at: The commit; the last one if omitted.

    Raises:
        NotApprovedError: If the commit has no approval, or not a complete one.
    """
    if not git(repo, "ls-tree", "--name-only", at, "--", APPROVAL_PATH).strip():
        where = "the last commit" if at == "HEAD" else at
        raise NotApprovedError(f"no approval: {APPROVAL_PATH} is not in {where}")
    try:
        return Approval.model_validate(yaml.safe_load(git(repo, "show", f"{at}:{APPROVAL_PATH}")))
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


def check_main(repo: Path) -> str:
    """Check that the last commit is ``main``'s, as GitHub had it at the last fetch.

    Returns:
        The commit.

    Raises:
        NotApprovedError: If it is not, so the code was not reviewed and merged.
    """
    head, main = git(repo, "rev-parse", "HEAD", MAIN).split()
    if head != main:
        raise NotApprovedError("the last commit is not the one GitHub's main had at the last fetch")
    return head


def check_working_copy(repo: Path, *, measuring: bool = False) -> None:
    """Check that no file differs from the last commit, and that this repository's code runs.

    The log's published copy is accepted as a new file: a run that continues has one.

    Args:
        repo: The repository.
        measuring: Whether the metrics are being computed. The run's own published files may then
            be new, half written, or other than the ones committed after an earlier computation.

    Raises:
        NotApprovedError: If a tracked file is changed or hidden from git's checks, a new file is
            there, git ignores a file among the code, a byte of the code differs, or the running
            package is not the one in ``repo``.
    """
    # Lower-case marks and S are files whose changes git was told not to report.
    marks = [line[0] for line in git(repo, "ls-files", "-v").splitlines()]
    if any(mark.islower() or mark == "S" for mark in marks):
        raise NotApprovedError("git was told to ignore changes to a tracked file")
    status = git(
        repo, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored=matching"
    )
    entries = [entry for entry in status.split("\0") if entry]
    accepted = {f"?? {PUBLIC_LOG}"}
    if measuring:
        accepted = {f"{mark} {name}" for mark in ("??", " M") for name in RESULTS}
        # What a power cut can leave beside them. The next publication replaces it.
        accepted |= {f"?? {name}{PARTIAL}" for name in RESULTS if name != PUBLIC_LOG}
    changed = [e[3:] for e in entries if not e.startswith("!! ") and e not in accepted]
    if changed:
        raise NotApprovedError(f"the working copy is not the last commit: {sorted(changed)}")
    ignored = [e[3:] for e in entries if e.startswith("!! ")]
    hidden = [e for e in ignored if e.startswith(CODE) and not e.endswith("/__pycache__/")]
    if hidden:
        raise NotApprovedError(f"git ignores files among the code: {sorted(hidden)}")
    # Git compares sizes and times first, so the code's bytes are compared here.
    for entry in git(repo, "ls-tree", "-r", "-z", "HEAD", "--", *CODE).split("\0")[:-1]:
        description, name = entry.split("\t", 1)
        if description.split()[2] != _blob((repo / name).read_bytes()):
            raise NotApprovedError(f"the working copy is not the last commit: {name}")
    package = Path(goldenhour.__file__).resolve().parent
    if package != (repo / "ml" / "src" / "goldenhour").resolve():
        raise NotApprovedError(f"the code that runs is {package}, not this repository's")


def _blob(content: bytes) -> str:
    # Git's own name for a file's content.
    return hashlib.sha1(b"blob %d\0" % len(content) + content, usedforsecurity=False).hexdigest()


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


def check_environment(repo: Path, approval: Approval) -> None:
    """Check Python's version, and every installed package's against ``uv.lock``.

    Raises:
        NotApprovedError: If Python has another version, or as :func:`check_packages`.
    """
    if platform.python_version() != approval.python:
        raise NotApprovedError(f"Python {platform.python_version()}, approved {approval.python}")
    check_packages(repo)


def check_packages(repo: Path) -> None:
    """Check every installed package's version against ``uv.lock``.

    Raises:
        NotApprovedError: Naming every package that is not in the lock, has another version, or
            is installed twice, since only one of the two would run.
    """
    lock = tomllib.loads((repo / "uv.lock").read_text(encoding="utf-8"))
    # This project's own package has no version there: the approved commit fixes it.
    locked = {_canonical(p["name"]): p.get("version") for p in lock["package"]}
    installed = installed_packages()
    names = [name for name, _ in installed]
    wrong = [
        f"{name} {here}, locked {locked.get(name, 'nowhere')}"
        for name, here in installed
        if locked.get(name, "") not in (here, None)
    ]
    wrong += [f"{name} is installed twice" for name in sorted(set(names)) if names.count(name) > 1]
    if wrong:
        raise NotApprovedError(f"not the approved environment: {'; '.join(wrong)}")


def check_no_results(repo: Path) -> None:
    """Check that no result of a run exists, in the working copy or in any commit git holds.

    Raises:
        NotApprovedError: If one does. A committed log counts: it is committed with the results.
    """
    results = repo / RESULTS_DIR
    found = {path.relative_to(repo).as_posix() for path in results.rglob("*") if path.is_file()}
    if found - {PUBLIC_LOG}:
        raise NotApprovedError(f"the test year may have been evaluated: {sorted(found)}")
    # Without the full history, git leaves out results that were committed and then removed.
    if git(repo, "log", "--all", "--full-history", "--format=%H", "--", RESULTS_DIR).strip():
        raise NotApprovedError(f"a commit holds {RESULTS_DIR}: the test year was evaluated")


def check_replacement(repo: Path, approval: Approval, replaced: str) -> None:
    """Check that a run keeps what was frozen for the run it replaces.

    Args:
        repo: The repository.
        approval: The new run's approval.
        replaced: The commit of the run that is replaced.

    Raises:
        NotApprovedError: Naming every file of :data:`KEPT` that changed.
    """
    # It was complete by the rules of its own commit, which may have listed other files.
    before = yaml.safe_load(git(repo, "show", f"{replaced}:{APPROVAL_PATH}"))["files"]
    changed = [name for name in KEPT if approval.files[name] != before.get(name)]
    if changed:
        raise NotApprovedError(f"a run that replaces another must keep {', '.join(changed)}")


def verify(repo: Path) -> tuple[Approval, str]:
    """Make every check of this module.

    Returns:
        The approval, and the commit that runs.

    Raises:
        NotApprovedError: If any check fails.
    """
    approval = read_approval(repo)
    commit = check_commit(repo, approval)
    check_no_results(repo)
    check_working_copy(repo)
    check_files(repo, approval)
    check_environment(repo, approval)
    return approval, commit
