"""Attempts to reach the sealed test year without the owner's approval (ADR-0028, issue #21).

Everything here is invented. No test contacts a network: any attempt to do so fails it.
"""

import copy
import platform
import shutil
import socket
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightgbm
import pytest
import sklearn
import yaml

import goldenhour
from goldenhour.test_run import approval, run_log, seal
from goldenhour.test_run.approval import NotApprovedError
from goldenhour.test_run.run_log import Event, RunLog, RunLogError
from run_repo import IGNORED, MODULE, RUN_ID, TRACKED, RunRepo

REPO_ROOT = Path(__file__).parents[2]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        pytest.fail("a safeguard's test tried to use the network")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture(scope="module")
def frozen(tmp_path_factory: pytest.TempPathFactory) -> RunRepo:
    return RunRepo.make(tmp_path_factory.mktemp("frozen") / "repo")


@pytest.fixture(scope="module")
def merged(frozen: RunRepo, tmp_path_factory: pytest.TempPathFactory) -> RunRepo:
    made = RunRepo(Path(shutil.copytree(frozen.path, tmp_path_factory.mktemp("merged") / "repo")))
    made.approve()
    return made


def _own(template: RunRepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunRepo:
    """A copy for one test, whose package is the one that runs."""
    made = RunRepo(Path(shutil.copytree(template.path, tmp_path / "repo")))
    monkeypatch.setattr(goldenhour, "__file__", str(made.path / MODULE))
    return made


@pytest.fixture
def repo(frozen: RunRepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunRepo:
    """The invented repository before STOP 1."""
    return _own(frozen, tmp_path, monkeypatch)


@pytest.fixture
def approved(merged: RunRepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunRepo:
    """The invented repository once its approval is merged, and nothing has run."""
    return _own(merged, tmp_path, monkeypatch)


def refused(repo: RunRepo, match: str, **changes: Any) -> None:
    """The seal stays closed: no pass, no question to the owner, and nothing recorded."""

    def ask(prompt: str) -> str:
        pytest.fail("the owner was asked although a check fails")

    log = RunLog(repo.path / run_log.PUBLIC_LOG, repo.path / ".git" / run_log.PRIVATE_LOG)
    before = [path.read_bytes() if path.exists() else None for path in (log.public, log.private)]
    given = len(seal._issued)
    with pytest.raises((NotApprovedError, RunLogError), match=match):
        repo.open(**{"ask": ask, **changes})
    after = [path.read_bytes() if path.exists() else None for path in (log.public, log.private)]
    assert after == before
    assert len(seal._issued) == given


# The one way in.


def test_an_approved_run_records_its_start_and_gets_a_pass(repo: RunRepo) -> None:
    head = repo.approve()
    prompts: list[str] = []

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return seal.sentence(RUN_ID)

    given = repo.open(ask=ask)
    assert seal.require_pass(given) is given
    assert (given.approval.run_id, given.commit) == (RUN_ID, head)
    assert len(prompts) == 1
    assert RUN_ID in prompts[0]
    log = RunLog.of(repo.path)
    assert log.public.read_bytes() == log.private.read_bytes()
    (entry,) = log.entries()
    assert (entry.event, entry.run_id, entry.commit) == (Event.STARTED, RUN_ID, head)


# The approval.


def test_before_stop_1_there_is_no_approval(repo: RunRepo) -> None:
    refused(repo, "no approval")


def test_an_approval_in_the_working_copy_only_does_not_count(repo: RunRepo) -> None:
    repo.write(approval.APPROVAL_PATH, yaml.safe_dump(repo.content()))
    refused(repo, "no approval")


def test_an_approval_that_is_not_on_main_does_not_count(repo: RunRepo) -> None:
    repo.approve(merged=False)
    refused(repo, "not the one GitHub's main had")


def test_an_approval_edited_after_its_merge_does_not_count(approved: RunRepo) -> None:
    approved.write(approval.APPROVAL_PATH, yaml.safe_dump(approved.content(statement="More.")))
    refused(approved, "the working copy is not the last commit")


def test_a_new_approval_replaces_an_old_one(approved: RunRepo) -> None:
    """After a merge that made the first approval invalid, the owner may approve again."""
    approved.write("README.md", "Something else was merged.")
    approved.commit("docs: readme (#3)")
    refused(approved, "main changed after the approved commit")
    approved.approve(statement="Approved again.")
    assert approved.open().approval.statement == "Approved again."


def test_an_approval_of_its_own_commit_does_not_count(approved: RunRepo) -> None:
    held = approved.head()
    approved.git("update-ref", approval.MAIN, "HEAD")
    content = approval.read_approval(approved.path).model_copy(update={"commit": held})
    with pytest.raises(NotApprovedError, match="already held an approval"):
        approval.check_commit(approved.path, content)


@pytest.mark.parametrize(
    "change",
    [
        {"files": {}},
        {"files": {name: "0" * 64 for name in approval.FILES[1:]}},
        {"files": {name: "0" * 64 for name in (*approval.FILES, "README.md")}},
        {"files": {name: "0" * 63 for name in approval.FILES}},
        {"versions": {}},
        {"versions": {name: "1" for name in approval.PACKAGES}},
        {"commit": "main"},
        {"commit": "0" * 39},
        {"run_id": "short"},
        {"run_id": "Two Words Here"},
        {"approved_on": "soon"},
        {"statement": ""},
        {"approved": True},
    ],
)
def test_an_incomplete_approval_does_not_count(repo: RunRepo, change: dict[str, Any]) -> None:
    repo.approve(**change)
    refused(repo, "not a complete approval")


def test_an_approval_that_is_not_yaml_does_not_count(repo: RunRepo) -> None:
    repo.write(approval.APPROVAL_PATH, "run_id: [")
    repo.commit("docs: broken")
    refused(repo, "not a complete approval")


def test_an_approval_in_this_repository_would_be_complete() -> None:
    """None exists before STOP 1. Once merged, it must be one that the command accepts."""
    path = REPO_ROOT / approval.APPROVAL_PATH
    if path.exists():
        approval.Approval.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


# The files, the code and the environment.


@pytest.mark.parametrize("name", IGNORED)
def test_one_changed_byte_in_a_model_or_an_input_closes_the_seal(
    approved: RunRepo, name: str
) -> None:
    path = approved.path / name
    data = bytearray(path.read_bytes())
    data[0] ^= 1
    path.write_bytes(data)
    refused(approved, f"{name} differs")


@pytest.mark.parametrize("name", [IGNORED[0], IGNORED[-1]])
def test_a_missing_file_closes_the_seal(approved: RunRepo, name: str) -> None:
    (approved.path / name).unlink()
    refused(approved, f"{name} is missing")


@pytest.mark.parametrize("name", [*TRACKED, MODULE])
def test_one_changed_byte_in_a_rule_a_setting_or_the_code_closes_the_seal(
    approved: RunRepo, name: str
) -> None:
    with (approved.path / name).open("ab") as handle:
        handle.write(b"#")
    refused(approved, "the working copy is not the last commit")
    approved.commit("fix: one byte")  # merged after the approval, it is refused as well
    refused(approved, "main changed after the approved commit")


def test_a_wrong_hash_in_the_approval_closes_the_seal(repo: RunRepo) -> None:
    files = repo.content()["files"]
    name = TRACKED[0]
    repo.approve(files={**files, name: "0" * 64})
    refused(repo, f"{name} differs")


def test_a_new_file_closes_the_seal(approved: RunRepo) -> None:
    approved.write("ml/src/goldenhour/extra.py", "")
    refused(approved, "extra.py")


@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_a_change_hidden_from_git_closes_the_seal(approved: RunRepo, flag: str) -> None:
    approved.git("update-index", flag, MODULE)
    approved.write(MODULE, "changed = True\n")
    refused(approved, "told to ignore changes")


def test_code_from_elsewhere_closes_the_seal(
    approved: RunRepo, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(goldenhour, "__file__", str(tmp_path / "other" / "__init__.py"))
    refused(approved, "not this repository's")


@pytest.mark.parametrize("name", ["python", *approval.PACKAGES])
def test_another_version_closes_the_seal(
    approved: RunRepo, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    other = {**approval.installed_versions(), name: "0.0.1"}
    monkeypatch.setattr(approval, "installed_versions", lambda: other)
    refused(approved, f"{name} 0.0.1")


def test_the_versions_are_this_environments() -> None:
    here = approval.installed_versions()
    assert here["python"] == platform.python_version()
    assert here["lightgbm"] == lightgbm.__version__
    assert here["scikit-learn"] == sklearn.__version__


def test_an_approved_commit_from_another_history_closes_the_seal(repo: RunRepo) -> None:
    other = repo.git("commit-tree", "HEAD^{tree}", "-m", "feat: unrelated").strip()
    repo.approve(commit=other)
    refused(repo, "merge-base failed")


def test_a_shallow_clone_closes_the_seal(approved: RunRepo, tmp_path: Path) -> None:
    approved.git("clone", "-q", "--depth", "1", approved.path.as_uri(), str(tmp_path / "shallow"))
    refused(RunRepo(tmp_path / "shallow"), "shallow clone")


def test_a_check_that_git_cannot_make_is_not_passed(tmp_path: Path) -> None:
    with pytest.raises(NotApprovedError, match="git ls-tree failed"):
        RunRepo(tmp_path).open()


# The person.


@pytest.mark.parametrize("variable", seal.CI_VARIABLES)
def test_ci_never_opens_the_seal(approved: RunRepo, variable: str) -> None:
    refused(approved, "never evaluated in CI", environ={variable: "true"})


def test_nobody_at_a_terminal_closes_the_seal(approved: RunRepo) -> None:
    refused(approved, "at a terminal", at_terminal=False)


@pytest.mark.parametrize("typed", ["", "yes", RUN_ID, "Evaluate the test year once: " + RUN_ID])
def test_another_sentence_closes_the_seal(approved: RunRepo, typed: str) -> None:
    refused(approved, "not confirmed", ask=lambda prompt: typed)


def test_an_input_that_ends_closes_the_seal(approved: RunRepo) -> None:
    """On Windows, the null device counts as a terminal, and reading it ends at once."""

    def ask(prompt: str) -> str:
        raise EOFError

    refused(approved, "nobody confirmed", ask=ask)


# The pass.


def _copied(given: seal.Pass) -> object:
    return copy.copy(given)


def _built(given: seal.Pass) -> object:
    forged = object.__new__(seal.Pass)
    forged.approval, forged.commit, forged.log = given.approval, given.commit, given.log
    return forged


@pytest.mark.parametrize(
    "forge", [_copied, _built, lambda given: given.approval, lambda given: None, lambda given: True]
)
def test_a_forged_pass_is_refused(approved: RunRepo, forge: Callable[[seal.Pass], object]) -> None:
    given = approved.open()
    with pytest.raises(NotApprovedError, match="not a pass"):
        seal.require_pass(forge(given))


def test_a_pass_cannot_be_made_or_subclassed() -> None:
    with pytest.raises(NotApprovedError, match="only open_seal"):
        seal.Pass()
    with pytest.raises(TypeError, match="cannot be subclassed"):
        type("Mine", (seal.Pass,), {})


def test_no_pass_without_a_recorded_start(
    approved: RunRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(self: RunLog, *args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    given = len(seal._issued)
    monkeypatch.setattr(RunLog, "add", full)
    with pytest.raises(OSError, match="disk full"):
        approved.open()
    assert len(seal._issued) == given


# Once.

STEPS = [Event.STARTED, Event.FETCHED, Event.SCORING, Event.SCORED, Event.MEASURED]


def reach(approved: RunRepo, *events: Event) -> None:
    """Start the run and record ``events``, the first of which is the start itself."""
    given = approved.open()
    for event in events[1:]:
        given.record(event)


@pytest.mark.parametrize("steps", range(1, len(STEPS) + 1))
def test_a_run_that_started_never_starts_again(approved: RunRepo, steps: int) -> None:
    reach(approved, *STEPS[:steps])
    refused(approved, "already started")


@pytest.mark.parametrize("steps", [1, 2])
def test_an_interrupted_run_continues_until_a_model_scores(approved: RunRepo, steps: int) -> None:
    reach(approved, *STEPS[:steps])
    given = approved.open(continuing=True)
    assert given.log.last() is Event.CONTINUED
    seal.require_pass(approved.open(continuing=True))  # and again, if the connection drops again


@pytest.mark.parametrize("steps", [3, 4, 5])
def test_nothing_continues_once_a_model_has_scored(approved: RunRepo, steps: int) -> None:
    reach(approved, *STEPS[:steps])
    refused(approved, "no run to continue", continuing=True)


def test_a_run_that_a_check_stopped_waits_for_the_owner(approved: RunRepo) -> None:
    reach(approved, Event.STARTED, Event.STOPPED)
    refused(approved, "no run to continue", continuing=True)
    refused(approved, "already started")


def test_there_is_nothing_to_continue_before_a_start(approved: RunRepo) -> None:
    refused(approved, "no run to continue", continuing=True)


def test_a_run_continues_only_as_it_was_approved(repo: RunRepo) -> None:
    repo.approve()
    reach(repo, Event.STARTED)
    shutil.copytree(repo.path / approval.RESULTS_DIR, repo.path.parent / "aside")
    shutil.rmtree(repo.path / approval.RESULTS_DIR)
    repo.approve(statement="Approved again, after a change.")
    shutil.copytree(repo.path.parent / "aside", repo.path / approval.RESULTS_DIR)
    refused(repo, "not the approved one", continuing=True)


def test_a_continued_run_accepts_no_new_file_but_its_results(approved: RunRepo) -> None:
    reach(approved, Event.STARTED)
    approved.write("ml/src/goldenhour/extra.py", "")
    refused(approved, "extra.py", continuing=True)


def test_a_result_without_a_log_closes_the_seal(approved: RunRepo) -> None:
    approved.write(f"{approval.RESULTS_DIR}/metrics.json", "{}")
    refused(approved, "may have been evaluated")


def test_a_result_ever_committed_closes_the_seal(approved: RunRepo) -> None:
    """Even on a branch that was never merged, and deleted since from the working copy."""
    approved.git("switch", "-q", "-c", "results")
    approved.write(f"{approval.RESULTS_DIR}/metrics.json", "{}")
    approved.commit("docs: results", merged=False)
    approved.git("switch", "-q", "main")
    refused(approved, "the test year was evaluated")


def test_another_worktree_knows_of_the_run(approved: RunRepo, tmp_path: Path) -> None:
    reach(approved, Event.STARTED)
    other = tmp_path / "other"
    approved.git("worktree", "add", "-q", "--detach", str(other))
    assert RunLog.of(other).private.samefile(RunLog.of(approved.path).private)
    refused(RunRepo(other), "one copy of the run's log is missing")
    approved.git("clean", "-fdxq")  # the private copy is not in the working copy
    refused(approved, "one copy of the run's log is missing")
