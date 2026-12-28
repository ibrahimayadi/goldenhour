"""Decide whether the pipeline's run on ``main`` would repeat its pull request's (ADR-0029).

A pull request reruns the whole pipeline. Once it is merged, the push to ``main`` used to rerun it
on the same files. This module looks for proof that the rerun would repeat a passed one. Without
the whole proof, the pipeline runs.

A squash merge always makes a new commit, so the merged commit's SHA is never the one the pull
request tested. Three commits are therefore checked against each other:

* the merged commit, which the push to ``main`` names;
* the pull request's head, whose checks GitHub records;
* the tested commit, GitHub's own merge of that head into ``main``, which the pull request's run
  checked out. The run writes its SHA on its check when it passes, and only then.

A git commit's SHA covers its tree and its parents, and a tree's SHA covers the name, the mode and
the content of every file. The run is a repeat if the tested commit joins exactly the merged
commit's parent and the pull request's head, and if its tree is the merged commit's. The head's
required checks must also have passed.

Run by ``ml-pipeline.yml`` on a push to ``main``. It prints a Markdown report, and names the merged
commit in the job's outputs only if the proof is complete.

It is a tool of the repository's CI and stays out of the ``goldenhour`` package on purpose: it asks
GitHub, and the package may reach the network in one place only (``ml/tests/test_run_scans.py``).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, TypeAdapter

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_BRANCH = "main"
WORKFLOW = ".github/workflows/ml-pipeline.yml"
"""The workflow whose run on the pull request counts."""
PIPELINE_JOB = "Reproduce the pipeline"
"""The job of that workflow which reruns the pipeline and judges the outputs."""
NOTICE_TITLE = "Reproduced commit"
"""Title of the notice in which that job names the commit it checked out, once it has passed."""
REQUIRED_CHECKS = ("CI OK", "pip-audit")
"""The checks that ``main``'s ruleset requires (ADR-0004, ADR-0017)."""
GITHUB_ACTIONS_APP = 15368
"""The app that writes GitHub Actions' check runs. The ruleset names it too."""
OWN_FILES = (WORKFLOW, ".github/actions/reproduce/", ".github/scripts/repeat_run.py")
"""What runs the pipeline and decides whether it runs. The workflow does not do the same on a push
as on a pull request, so a change here always gets its run on ``main``."""
PAGE_SIZE = 100
TIMEOUT_SECONDS = 60
SHA = re.compile(r"[0-9a-f]{40}")

Fetch = Callable[[str], object]
"""Reads one path of GitHub's REST API and returns the decoded JSON."""


class UnprovenError(Exception):
    """A part of the proof is missing, so the pipeline runs."""


class _Reply(BaseModel):
    """What is used of a reply of GitHub's API; the other fields are ignored."""

    model_config = ConfigDict(frozen=True, extra="ignore")


class _Sha(_Reply):
    sha: str


class _Commit(_Reply):
    sha: str
    tree: _Sha
    parents: list[_Sha]


class _LinkedPull(_Reply):
    number: int


class _Repository(_Reply):
    full_name: str


class _Base(_Reply):
    ref: str


class _Head(_Reply):
    sha: str
    repo: _Repository | None  # None once a fork is deleted


class _Pull(_Reply):
    merged: bool
    merge_commit_sha: str | None
    base: _Base
    head: _Head


class _App(_Reply):
    id: int


class _Check(_Reply):
    """A check run, or a job of a workflow run."""

    id: int
    name: str
    status: str
    conclusion: str | None

    @property
    def passed(self) -> bool:
        """Whether it completed with success. GitHub's rules also accept a skipped check."""
        return self.status == "completed" and self.conclusion == "success"


class _CheckRun(_Check):
    head_sha: str
    app: _App


class _CheckRuns(_Reply):
    total_count: int
    check_runs: list[_CheckRun]


class _Run(_Reply):
    id: int
    path: str
    event: str
    head_sha: str
    status: str
    conclusion: str | None


class _Runs(_Reply):
    total_count: int
    workflow_runs: list[_Run]


class _Jobs(_Reply):
    total_count: int
    jobs: list[_Check]


class _Annotation(_Reply):
    title: str | None
    message: str | None


_LINKED_PULLS = TypeAdapter(list[_LinkedPull])
_ANNOTATIONS = TypeAdapter(list[_Annotation])


@dataclass(frozen=True)
class MergedCommit:
    """The commit pushed to ``main``, read from the checkout."""

    sha: str
    tree: str
    parents: tuple[str, ...]
    changed: tuple[str, ...]
    """The files that differ from its first parent."""


@dataclass(frozen=True)
class Proof:
    """The evidence that a run on ``main`` would repeat one that passed."""

    merged: MergedCommit
    pull: int
    head: str
    tested: str
    run: int


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise UnprovenError(reason)


def _git(*args: str) -> str:
    command = ["git", *args]
    done = subprocess.run(command, check=True, capture_output=True, cwd=REPO_ROOT)  # noqa: S603
    return done.stdout.decode("utf-8")


def read_merged_commit(sha: str) -> MergedCommit:
    """Read a commit from the checkout.

    Args:
        sha: Its full SHA. The checkout must hold its first parent too.

    Returns:
        The commit, its tree, its parents and the files it changed.
    """
    tree, parents = _git("show", "--no-patch", "--format=%T%n%P", sha).splitlines()[:2]
    changed = _git("diff", "--name-only", "--no-renames", "-z", f"{sha}^", sha)
    return MergedCommit(sha, tree, tuple(parents.split()), tuple(changed.split("\0")[:-1]))


def fetch_with_gh(path: str) -> object:  # pragma: no cover - needs GitHub
    """Read one path of GitHub's REST API with its command-line tool.

    The tool writes its errors to the log, where they explain a proof that could not be read.

    Args:
        path: The path, such as ``repos/OWNER/NAME/pulls/1``.

    Returns:
        The decoded JSON.
    """
    command = ["gh", "api", "--method", "GET", path]
    done = subprocess.run(  # noqa: S603
        command, check=True, stdout=subprocess.PIPE, timeout=TIMEOUT_SECONDS
    )
    reply: object = json.loads(done.stdout)
    return reply


def _merged_pull(merged: MergedCommit, repository: str, fetch: Fetch) -> tuple[int, str]:
    """The number and the head commit of the one pull request that made the merged commit."""
    linked = _LINKED_PULLS.validate_python(
        fetch(f"repos/{repository}/commits/{merged.sha}/pulls?per_page={PAGE_SIZE}")
    )
    _require(len(linked) == 1, f"GitHub links {len(linked)} pull requests to the commit, not one")
    number = linked[0].number
    pull = _Pull.model_validate(fetch(f"repos/{repository}/pulls/{number}"))
    _require(
        pull.merged and pull.base.ref == MAIN_BRANCH and pull.merge_commit_sha == merged.sha,
        f"#{number}'s merge into {MAIN_BRANCH} did not make this commit",
    )
    _require(
        pull.head.repo is not None and pull.head.repo.full_name == repository,
        f"#{number} comes from another repository",
    )
    return number, pull.head.sha


def _check_required(head: str, repository: str, fetch: Fetch) -> None:
    """Stop unless every required check passed on the pull request's head."""
    reply = _CheckRuns.model_validate(
        fetch(f"repos/{repository}/commits/{head}/check-runs?filter=latest&per_page={PAGE_SIZE}")
    )
    _require(reply.total_count == len(reply.check_runs), "the list of check runs is incomplete")
    for name in REQUIRED_CHECKS:
        runs = [
            check
            for check in reply.check_runs
            if check.name == name and check.app.id == GITHUB_ACTIONS_APP and check.head_sha == head
        ]
        _require(bool(runs), f"the required check '{name}' did not run on {head}")
        _require(all(run.passed for run in runs), f"the required check '{name}' did not pass")


def _tested_commit(head: str, repository: str, fetch: Fetch) -> tuple[int, str]:
    """The pipeline's run on the pull request's head, and the commit it says it reproduced."""
    workflow = WORKFLOW.rsplit("/", 1)[-1]
    query = f"event=pull_request&head_sha={head}&per_page={PAGE_SIZE}"
    reply = _Runs.model_validate(
        fetch(f"repos/{repository}/actions/workflows/{workflow}/runs?{query}")
    )
    runs = reply.workflow_runs
    _require(reply.total_count == len(runs), "the list of pipeline runs is incomplete")
    _require(bool(runs), f"the pipeline has no run on {head}")
    for run in runs:
        _require(
            (run.path, run.event, run.head_sha) == (WORKFLOW, "pull_request", head),
            f"run {run.id} is not the pull request's pipeline",
        )
        _require(
            run.status == "completed" and run.conclusion == "success",
            f"the pipeline's run {run.id} did not pass",
        )
    newest = max(run.id for run in runs)
    jobs = _Jobs.model_validate(
        fetch(f"repos/{repository}/actions/runs/{newest}/jobs?filter=latest&per_page={PAGE_SIZE}")
    )
    _require(jobs.total_count == len(jobs.jobs), "the list of the run's jobs is incomplete")
    found = [job for job in jobs.jobs if job.name == PIPELINE_JOB]
    _require(len(found) == 1, f"run {newest} has {len(found)} jobs named '{PIPELINE_JOB}', not one")
    job = found[0]
    _require(job.passed, f"'{PIPELINE_JOB}' ended as '{job.conclusion}' in run {newest}")
    # A job's ID is its check run's.
    notes = _ANNOTATIONS.validate_python(
        fetch(f"repos/{repository}/check-runs/{job.id}/annotations?per_page={PAGE_SIZE}")
    )
    named = [note.message or "" for note in notes if note.title == NOTICE_TITLE]
    _require(len(named) == 1, f"run {newest} names {len(named)} reproduced commits, not one")
    _require(SHA.fullmatch(named[0]) is not None, f"run {newest} names no full commit SHA")
    return newest, named[0]


def prove(
    merged: MergedCommit, repository: str, fetch: Fetch, *, raw_data_saved: bool = True
) -> Proof:
    """Prove that the pipeline already passed on a pull request, on exactly these files.

    Args:
        merged: The commit pushed to ``main``.
        repository: ``owner/name``.
        fetch: Reads GitHub's REST API.
        raw_data_saved: Whether the Actions cache holds the raw data in ``main``'s scope, where
            every pull request finds them (ADR-0015). Without them the run is not skipped: until
            STOP 2 it then stops and says so (ADR-0030).

    Returns:
        The evidence.

    Raises:
        UnprovenError: If any part of the proof is missing. The pipeline must then run.
    """
    _require(len(merged.parents) == 1, f"the commit has {len(merged.parents)} parents, not one")
    own = [path for path in merged.changed if path.startswith(OWN_FILES)]
    _require(not own, f"the commit changes how the pipeline is run: {', '.join(own)}")
    _require(raw_data_saved, f"the Actions cache holds no raw data for {MAIN_BRANCH}")
    number, head = _merged_pull(merged, repository, fetch)
    _check_required(head, repository, fetch)
    run, sha = _tested_commit(head, repository, fetch)
    tested = _Commit.model_validate(fetch(f"repos/{repository}/git/commits/{sha}"))
    _require(tested.sha == sha, f"GitHub returned another commit than {sha}")
    _require(
        [parent.sha for parent in tested.parents] == [merged.parents[0], head],
        f"the tested commit {sha} does not join {merged.parents[0]} and {head}",
    )
    _require(
        tested.tree.sha == merged.tree,
        f"the tested files (tree {tested.tree.sha}) are not the merged ones (tree {merged.tree})",
    )
    return Proof(merged, number, head, sha, run)


def describe(proof: Proof, repository: str) -> str:
    """The Markdown report of a repeat, with every commit it rests on.

    Args:
        proof: The evidence.
        repository: ``owner/name``.

    Returns:
        The report.
    """
    merged = proof.merged
    run = f"https://github.com/{repository}/actions/runs/{proof.run}"
    return "\n".join(
        [
            f"**Skipped: this run would repeat #{proof.pull}'s** ([run {proof.run}]({run})), which "
            "passed on exactly these files (ADR-0029).",
            "",
            "| Commit | SHA |",
            "|---|---|",
            f"| Merged, on `{MAIN_BRANCH}` | `{merged.sha}` |",
            f"| Its parent, `{MAIN_BRANCH}` before the merge | `{merged.parents[0]}` |",
            f"| #{proof.pull}'s head | `{proof.head}` |",
            f"| Tested by the run, the merge of these last two | `{proof.tested}` |",
            f"| Tree of the merged and of the tested commit | `{merged.tree}` |",
            "",
            f"Passed on the head: {', '.join((*REQUIRED_CHECKS, PIPELINE_JOB))}.",
        ]
    )


def main(argv: Sequence[str] | None = None, fetch: Fetch = fetch_with_gh) -> int:
    """Command-line entry point: decide, report, and name the commit if its run is a repeat.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).
        fetch: Reads GitHub's REST API.

    Returns:
        0: a missing proof is not an error, it makes the pipeline run.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--commit", required=True, help="the commit pushed to main")
    parser.add_argument("--repository", required=True, help="owner/name")
    parser.add_argument("--raw-data-saved", required=True, help="'true' if main's cache has them")
    parser.add_argument("--github-output", type=Path, required=True, help="the step's outputs")
    args = parser.parse_args(argv)
    try:
        proof = prove(
            read_merged_commit(args.commit),
            args.repository,
            fetch,
            raw_data_saved=args.raw_data_saved == "true",
        )
    except UnprovenError as reason:
        sys.stdout.write(f"**The pipeline runs:** {reason}.\n")
    except (subprocess.SubprocessError, OSError, ValueError) as error:
        # A reply that is late, refused or not as expected proves nothing.
        sys.stdout.write(f"**The pipeline runs:** no proof could be read ({error!r}).\n")
    else:
        sys.stdout.write(describe(proof, args.repository) + "\n")
        with args.github_output.open("a", encoding="utf-8") as outputs:
            outputs.write(f"commit={proof.merged.sha}\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
