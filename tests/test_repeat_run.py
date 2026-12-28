"""The proof that a pipeline run on main would repeat its pull request's (issue #172, ADR-0029)."""

from __future__ import annotations

import copy
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import repeat_run
from repeat_run import MergedCommit, UnprovenError, describe, main, prove

REPOSITORY = "ibrahimayadi/goldenhour"
# The commits of #169, as git and GitHub record them.
MERGED = "0c5ff5da9b7b549c8cf0edf87b083e8d05d4bcf3"
PARENT = "9a68b6fd066b80577769b1c458c2867632d5bb28"
HEAD = "5caaad1432004ddf9df87c00e6502c753de36a4f"
TESTED = "1adf3e3d784217abf8368502387cecfd28893bb6"
TREE = "cd6b69eb941cc426f7ecd0576b1b528dc2347299"
OTHER = "f" * 40
RUN, JOB = 52180381725, 161356203089

PULLS = f"repos/{REPOSITORY}/commits/{MERGED}/pulls?per_page=100"
PULL = f"repos/{REPOSITORY}/pulls/169"
CHECKS = f"repos/{REPOSITORY}/commits/{HEAD}/check-runs?filter=latest&per_page=100"
RUNS = (
    f"repos/{REPOSITORY}/actions/workflows/ml-pipeline.yml/runs"
    f"?event=pull_request&head_sha={HEAD}&per_page=100"
)
JOBS = f"repos/{REPOSITORY}/actions/runs/{RUN}/jobs?filter=latest&per_page=100"
NOTES = f"repos/{REPOSITORY}/check-runs/{JOB}/annotations?per_page=100"
COMMIT = f"repos/{REPOSITORY}/git/commits/{TESTED}"

Replies = dict[str, Any]


def merged(**changes: Any) -> MergedCommit:
    fields: dict[str, Any] = {
        "sha": MERGED,
        "tree": TREE,
        "parents": (PARENT,),
        "changed": ("ml/src/goldenhour/reproduction.py", ".python-version"),
    }
    return MergedCommit(**(fields | changes))


def check(name: str, **changes: Any) -> dict[str, Any]:
    passed = {"status": "completed", "conclusion": "success", "head_sha": HEAD}
    return {"id": 1, "name": name, **passed, "app": {"id": 15368}, **changes}


@pytest.fixture
def replies() -> Replies:
    """GitHub's replies for a pull request that proves everything."""
    checks = [check("CI OK"), check("pip-audit"), check("GitGuardian", app={"id": 46505})]
    run = {
        "id": RUN,
        "path": ".github/workflows/ml-pipeline.yml",
        "event": "pull_request",
        "head_sha": HEAD,
        "status": "completed",
        "conclusion": "success",
    }
    jobs = [
        check("Detect pipeline changes", id=7),
        check("Look for a passed run on the same files", id=8, conclusion="skipped"),
        check("Reproduce the pipeline", id=JOB),
    ]
    return {
        PULLS: [{"number": 169}],
        PULL: {
            "merged": True,
            "merge_commit_sha": MERGED,
            "base": {"ref": "main"},
            "head": {"sha": HEAD, "repo": {"full_name": REPOSITORY}},
        },
        CHECKS: {"total_count": 3, "check_runs": checks},
        RUNS: {"total_count": 1, "workflow_runs": [run]},
        JOBS: {"total_count": 3, "jobs": jobs},
        NOTES: [
            {"title": "", "message": "a warning of another step"},
            {"title": "Reproduced commit", "message": TESTED},
        ],
        COMMIT: {
            "sha": TESTED,
            "tree": {"sha": TREE},
            "parents": [{"sha": PARENT}, {"sha": HEAD}],
        },
    }


def test_a_run_on_the_same_files_is_a_repeat(replies: Replies) -> None:
    proof = prove(merged(), REPOSITORY, replies.__getitem__)
    assert (proof.pull, proof.head, proof.tested, proof.run) == (169, HEAD, TESTED, RUN)
    report = describe(proof, REPOSITORY)
    for sha in (MERGED, PARENT, HEAD, TESTED, TREE):
        assert sha in report
    assert f"/actions/runs/{RUN}" in report


def _set(path: str, *keys: Any, to: Any) -> Callable[[Replies], None]:
    def change(replies: Replies) -> None:
        target = replies[path]
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = to

    return change


def _append(path: str, key: str, item: dict[str, Any]) -> Callable[[Replies], None]:
    def change(replies: Replies) -> None:
        replies[path][key].append(item)
        replies[path]["total_count"] += 1

    return change


FIRST_RUN = (RUNS, "workflow_runs", 0)
PIPELINE = (JOBS, "jobs", 2)
BROKEN = {
    # The pull request.
    "no pull request": (_set(PULL, "merged", to=False), "did not make this commit"),
    "another merge commit": (_set(PULL, "merge_commit_sha", to=OTHER), "did not make this commit"),
    "merged elsewhere": (_set(PULL, "base", "ref", to="release"), "did not make this commit"),
    "a fork": (_set(PULL, "head", "repo", "full_name", to="x/y"), "another repository"),
    "a deleted fork": (_set(PULL, "head", "repo", to=None), "another repository"),
    # The required checks.
    "a required check failed": (
        _set(CHECKS, "check_runs", 0, "conclusion", to="failure"),
        "'CI OK' did not pass",
    ),
    "a required check was skipped": (
        _set(CHECKS, "check_runs", 1, "conclusion", to="skipped"),
        "'pip-audit' did not pass",
    ),
    "a required check is running": (
        _set(CHECKS, "check_runs", 1, "status", to="in_progress"),
        "'pip-audit' did not pass",
    ),
    "a required check is missing": (
        _set(CHECKS, "check_runs", 1, "name", to="pip-audit (copy)"),
        "'pip-audit' did not run",
    ),
    "another app's check": (
        _set(CHECKS, "check_runs", 0, "app", "id", to=1),
        "'CI OK' did not run",
    ),
    "another commit's check": (
        _set(CHECKS, "check_runs", 0, "head_sha", to=OTHER),
        "'CI OK' did not run",
    ),
    "one of two runs of a check failed": (
        _append(CHECKS, "check_runs", check("CI OK", conclusion="failure")),
        "'CI OK' did not pass",
    ),
    "a cut list of checks": (_set(CHECKS, "total_count", to=101), "check runs is incomplete"),
    # The pipeline's run.
    "no pipeline run": (lambda r: r.update({RUNS: {"total_count": 0, "workflow_runs": []}}), "no "),
    "the pipeline failed": (_set(*FIRST_RUN, "conclusion", to="failure"), "did not pass"),
    "the pipeline was cancelled": (_set(*FIRST_RUN, "conclusion", to="cancelled"), "did not pass"),
    "the pipeline is running": (_set(*FIRST_RUN, "status", to="in_progress"), "did not pass"),
    "another commit's run": (_set(*FIRST_RUN, "head_sha", to=OTHER), "not the pull request's"),
    "a manual run": (_set(*FIRST_RUN, "event", to="workflow_dispatch"), "not the pull request's"),
    "another workflow": (_set(*FIRST_RUN, "path", to="x.yml"), "not the pull request's"),
    "a cut list of runs": (_set(RUNS, "total_count", to=2), "pipeline runs is incomplete"),
    # The job. GitHub gives a run whose job was skipped a success.
    "the job was skipped": (_set(*PIPELINE, "conclusion", to="skipped"), "ended as 'skipped'"),
    "the job failed": (_set(*PIPELINE, "conclusion", to="failure"), "ended as 'failure'"),
    "the job is missing": (_set(*PIPELINE, "name", to="x"), "has 0 jobs"),
    "two such jobs": (_append(JOBS, "jobs", check("Reproduce the pipeline")), "has 2 jobs"),
    "a cut list of jobs": (_set(JOBS, "total_count", to=4), "jobs is incomplete"),
    # The commit it names.
    "no commit named": (_set(NOTES, 1, "title", to="x"), "names 0 reproduced commits"),
    "two commits named": (_set(NOTES, 0, "title", to="Reproduced commit"), "names 2 reproduced"),
    "a short SHA": (_set(NOTES, 1, "message", to=TESTED[:7]), "no full commit SHA"),
    "a path for a SHA": (_set(NOTES, 1, "message", to=f"../{TESTED}"), "no full commit SHA"),
    # The tested commit.
    "another commit returned": (_set(COMMIT, "sha", to=OTHER), "another commit"),
    "tested on an older main": (_set(COMMIT, "parents", 0, "sha", to=OTHER), "does not join"),
    "tested on another head": (_set(COMMIT, "parents", 1, "sha", to=OTHER), "does not join"),
    "the parents the other way round": (
        _set(COMMIT, "parents", to=[{"sha": HEAD}, {"sha": PARENT}]),
        "does not join",
    ),
    "not a merge": (_set(COMMIT, "parents", to=[{"sha": PARENT}]), "does not join"),
    "one file differs": (_set(COMMIT, "tree", "sha", to=OTHER), "are not the merged ones"),
}


@pytest.mark.parametrize("name", BROKEN)
def test_one_broken_link_runs_the_pipeline(name: str, replies: Replies) -> None:
    change, reason = BROKEN[name]
    before = copy.deepcopy(replies)
    change(replies)
    assert replies != before
    with pytest.raises(UnprovenError, match=reason):
        prove(merged(), REPOSITORY, replies.__getitem__)


@pytest.mark.parametrize("numbers", [[], [169, 170]])
def test_the_commit_has_exactly_one_pull_request(numbers: list[int], replies: Replies) -> None:
    replies[PULLS] = [{"number": number} for number in numbers]
    with pytest.raises(UnprovenError, match=f"links {len(numbers)} pull requests"):
        prove(merged(), REPOSITORY, replies.__getitem__)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"parents": ()}, "0 parents"),
        ({"parents": (PARENT, HEAD)}, "2 parents"),
        ({"parents": (OTHER,)}, "does not join"),
        ({"tree": OTHER}, "are not the merged ones"),
        ({"changed": (".github/workflows/ml-pipeline.yml",)}, "how the pipeline is run"),
        ({"changed": ("a", ".github/actions/reproduce/action.yml")}, "how the pipeline is run"),
        ({"changed": (".github/scripts/repeat_run.py",)}, "how the pipeline is run"),
    ],
)
def test_the_merged_commit_itself_can_refuse(
    changes: dict[str, Any], reason: str, replies: Replies
) -> None:
    with pytest.raises(UnprovenError, match=reason):
        prove(merged(**changes), REPOSITORY, replies.__getitem__)


def test_without_the_raw_data_the_run_on_main_must_save_them(replies: Replies) -> None:
    with pytest.raises(UnprovenError, match="no raw data"):
        prove(merged(), REPOSITORY, replies.__getitem__, raw_data_saved=False)


def test_two_passed_runs_are_judged_on_the_newest(replies: Replies) -> None:
    # Closing and reopening a pull request runs the pipeline again on the same head.
    older = {**replies[RUNS]["workflow_runs"][0], "id": RUN - 1}
    newest = replies[RUNS]["workflow_runs"]
    for runs in ([*newest, older], [older, *newest]):  # whatever their order
        replies[RUNS] = {"total_count": 2, "workflow_runs": runs}
        assert prove(merged(), REPOSITORY, replies.__getitem__).run == RUN
    older["conclusion"] = "failure"
    with pytest.raises(UnprovenError, match=f"run {RUN - 1} did not pass"):
        prove(merged(), REPOSITORY, replies.__getitem__)


def _run_main(tmp_path: Path, fetch: repeat_run.Fetch, saved: str = "true") -> str:
    """The step's outputs after the command, which starts from a file with another output."""
    outputs = tmp_path / "outputs"
    outputs.write_text("earlier=1\n", encoding="utf-8")
    arguments = ["--commit", MERGED, "--repository", REPOSITORY, "--raw-data-saved", saved]
    assert main([*arguments, "--github-output", str(outputs)], fetch) == 0
    return outputs.read_text(encoding="utf-8")


def test_only_a_whole_proof_names_the_commit(
    tmp_path: Path,
    replies: Replies,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(repeat_run, "read_merged_commit", lambda sha: merged(sha=sha))
    assert _run_main(tmp_path, replies.__getitem__) == f"earlier=1\ncommit={MERGED}\n"
    assert "would repeat #169's" in capsys.readouterr().out
    # The Actions cache's output is empty when it finds nothing.
    for saved in ("", "false"):
        assert _run_main(tmp_path, replies.__getitem__, saved) == "earlier=1\n"
        assert "The pipeline runs:** the Actions cache holds no" in capsys.readouterr().out


@pytest.mark.parametrize(
    "error",
    [
        subprocess.CalledProcessError(1, ["gh"]),
        subprocess.TimeoutExpired(["gh"], 60),
        FileNotFoundError("gh"),
        ValueError("not JSON"),
    ],
)
def test_an_unreadable_reply_runs_the_pipeline(
    error: Exception,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def refuse(path: str) -> object:
        raise error

    monkeypatch.setattr(repeat_run, "read_merged_commit", lambda sha: merged(sha=sha))
    assert _run_main(tmp_path, refuse) == "earlier=1\n"
    assert "no proof could be read" in capsys.readouterr().out


def test_a_reply_of_another_shape_runs_the_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(repeat_run, "read_merged_commit", lambda sha: merged(sha=sha))
    for reply in ({"message": "Not Found"}, [{"number": None}], None, "x"):
        assert _run_main(tmp_path, lambda path, reply=reply: reply) == "earlier=1\n"


def test_the_merged_commit_is_read_from_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def git(*args: str) -> str:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        safe = ["-c", "commit.gpgsign=false", "-c", "core.autocrlf=false"]
        command = ["git", *identity, *safe, *args]
        done = subprocess.run(command, check=True, capture_output=True, cwd=tmp_path)  # noqa: S603
        return done.stdout.decode().strip()

    git("init", "--quiet")
    (tmp_path / "old name.txt").write_text("a\n" * 9, encoding="utf-8")
    git("add", ".")
    git("commit", "--quiet", "-m", "first")
    (tmp_path / "old name.txt").rename(tmp_path / "é.txt")
    git("add", ".")
    git("commit", "--quiet", "-m", "second")
    monkeypatch.setattr(repeat_run, "REPO_ROOT", tmp_path)
    head = git("rev-parse", "HEAD")
    commit = repeat_run.read_merged_commit(head)
    assert commit.sha == head
    assert commit.tree == git("rev-parse", "HEAD^{tree}")
    assert commit.parents == (git("rev-parse", "HEAD^"),)
    # A moved file counts under both its names.
    assert set(commit.changed) == {"old name.txt", "é.txt"}
    # A commit without a parent cannot be proven either.
    with pytest.raises((subprocess.CalledProcessError, ValueError)):
        repeat_run.read_merged_commit(git("rev-parse", "HEAD^"))
