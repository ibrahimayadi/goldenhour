"""Attempts to reach the sealed test year without the owner's approval (ADR-0028, issue #21).

Everything here is invented. No test contacts a network: any attempt to do so fails it.
"""

import copy
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightgbm
import numpy
import pytest
import sklearn
import yaml

import goldenhour
from goldenhour.params import load_params
from goldenhour.test_run import approval, run_log, seal
from goldenhour.test_run.approval import NotApprovedError
from goldenhour.test_run.run_log import Event, RunLog, RunLogError
from run_repo import IGNORED, MODULE, PACKAGES, RUN_ID, TRACKED, RunRepo, refuse_network

REPO_ROOT = Path(__file__).parents[2]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    refuse_network(monkeypatch)


@pytest.fixture(scope="module")
def frozen(tmp_path_factory: pytest.TempPathFactory) -> RunRepo:
    return RunRepo.make(tmp_path_factory.mktemp("frozen") / "repo")


@pytest.fixture(scope="module")
def merged(frozen: RunRepo, tmp_path_factory: pytest.TempPathFactory) -> RunRepo:
    made = RunRepo(Path(shutil.copytree(frozen.path, tmp_path_factory.mktemp("merged") / "repo")))
    made.approve()
    return made


@pytest.fixture
def repo(frozen: RunRepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunRepo:
    """The invented repository before STOP 1."""
    return frozen.own(tmp_path, monkeypatch)


@pytest.fixture
def approved(merged: RunRepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunRepo:
    """The invented repository once its approval is merged, and nothing has run."""
    return merged.own(tmp_path, monkeypatch)


def private(log: RunLog) -> bytes:
    """The private copy's steps, one after the other."""
    return b"".join(step.read_bytes() for step in sorted(log.private.glob("*")))


def written(log: RunLog) -> tuple[bytes | None, bytes]:
    """Both copies of the log."""
    return (log.public.read_bytes() if log.public.exists() else None, private(log))


def refused(repo: RunRepo, match: str, **changes: Any) -> None:
    """The seal stays closed: no pass, no question to the owner, and nothing recorded."""

    def ask(prompt: str) -> str:
        pytest.fail("the owner was asked although a check fails")

    log = RunLog(repo.path / approval.PUBLIC_LOG, repo.path / ".git" / run_log.PRIVATE_LOG)
    before = written(log)
    given = len(seal._issued)
    with pytest.raises((NotApprovedError, RunLogError), match=match):
        repo.open(**{"ask": ask, **changes})
    assert written(log) == before
    assert len(seal._issued) == given


# The one way in.


def test_an_approved_run_records_its_start_and_gets_a_pass(repo: RunRepo) -> None:
    head = repo.approve()
    prompts: list[str] = []

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return seal.sentence(RUN_ID)

    given = repo.open(ask=ask)
    assert seal.require_pass(given, at={Event.STARTED}) is given
    assert (given.approval.run_id, given.commit) == (RUN_ID, head)
    assert len(prompts) == 1
    assert RUN_ID in prompts[0]
    log = RunLog.of(repo.path)
    assert log.public.read_bytes() == private(log)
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
        {"python": None},
        {"versions": {}},
        {"replaces": "short"},
        {"replaces": RUN_ID},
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


def test_another_python_closes_the_seal(repo: RunRepo) -> None:
    repo.approve(python="3.0.1")
    refused(repo, "approved 3.0.1")


@pytest.mark.parametrize("name", ["lightgbm", "scikit-learn", "pandera", "not-in-the-lock"])
def test_a_package_that_is_not_the_locked_one_closes_the_seal(
    approved: RunRepo, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    other = [*((n, here) for n, here in PACKAGES if n != name), (name, "0.0.1")]
    monkeypatch.setattr(approval, "installed_packages", lambda: other)
    refused(approved, f"{name} 0.0.1")


def test_this_projects_environment_is_the_locked_one(frozen: RunRepo) -> None:
    """The real lock and the real environment: what the owner's machine is asked for."""
    here = dict(approval.installed_packages())
    assert here["lightgbm"] == lightgbm.__version__
    assert here["scikit-learn"] == sklearn.__version__
    approval.check_environment(REPO_ROOT, approval.Approval.model_validate(frozen.content()))


def test_a_package_installed_twice_closes_the_seal(
    frozen: RunRepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python imports the first one it finds, whichever version the other has."""
    info = tmp_path / f"numpy-{numpy.__version__}.dist-info"
    info.mkdir()
    text = f"Metadata-Version: 2.1\nName: numpy\nVersion: {numpy.__version__}\n"
    (info / "METADATA").write_text(text, encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(NotApprovedError, match="numpy is installed twice"):
        approval.check_environment(REPO_ROOT, approval.Approval.model_validate(frozen.content()))


def test_a_changed_byte_that_git_overlooks_closes_the_seal(approved: RunRepo) -> None:
    """Git trusts a file whose size and time are those it noted."""
    path = approved.path / MODULE
    long_ago = 1_000_000_000
    os.utime(path, (long_ago, long_ago))
    approved.git("update-index", "--refresh")
    path.write_bytes(path.read_bytes().replace(b"Invented", b"invented"))
    os.utime(path, (long_ago, long_ago))
    assert approved.git("status", "--porcelain") == ""  # git sees nothing
    refused(approved, f"the working copy is not the last commit: {re.escape(MODULE)}")


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("ml/src/goldenhour/data/build/__init__.py", ""),  # a package hides a module of its name
        ("ml/src/goldenhour/table.cp312-win_amd64.pyd", ""),  # and so does a compiled one
        ("ml/src/goldenhour/extra/.gitignore", "*\n"),
        ("ml/configs/borderline.csv", ""),
    ],
)
def test_a_file_that_git_ignores_among_the_code_closes_the_seal(
    approved: RunRepo, name: str, text: str
) -> None:
    exclude = approved.path / ".git" / "info" / "exclude"
    exclude.parent.mkdir(exist_ok=True)
    exclude.write_text("build/\n*.pyd\n*.csv\n__pycache__/\n", encoding="utf-8")
    approved.write("ml/src/goldenhour/__pycache__/eda.cpython-312.pyc", "")  # Python's own
    approved.write(name, text)
    refused(approved, "git ignores files among the code")


def test_bytecode_folders_are_accepted(approved: RunRepo) -> None:
    exclude = approved.path / ".git" / "info" / "exclude"
    exclude.parent.mkdir(exist_ok=True)
    exclude.write_text("__pycache__/\n", encoding="utf-8")
    approved.write("ml/src/goldenhour/__pycache__/eda.cpython-312.pyc", "")
    assert approved.open()


def test_a_file_renamed_into_the_approval_closes_the_seal(approved: RunRepo) -> None:
    """Git would show only the new name of a renamed file, and so hide that one was removed."""
    content = approved.content()
    old = approval.APPROVAL_PATH
    approved.git("rm", "-q", old)
    approved.write("docs/notes.yaml", yaml.safe_dump({**content, "commit": "0" * 40}))
    base = approved.commit("docs: notes")
    approved.git("rm", "-q", "docs/notes.yaml")
    approved.write(
        old, yaml.safe_dump({**approved.content(files=content["files"]), "commit": base})
    )
    approved.commit("docs: approve, and remove a file")
    assert "R" in approved.git("diff", "--name-status", "-M", base, "HEAD")
    refused(approved, r"main changed after the approved commit: \['docs/notes.yaml'\]")


def test_git_variables_do_not_redirect_the_checks(
    repo: RunRepo, approved: RunRepo, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    other = tmp_path / "other"
    shutil.copytree(repo.path, other)
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    assert RunLog.of(approved.path).private.parent == approved.path / ".git"


def test_an_approved_commit_from_another_history_closes_the_seal(repo: RunRepo) -> None:
    other = repo.git("commit-tree", "HEAD^{tree}", "-m", "feat: unrelated").strip()
    repo.approve(commit=other)
    refused(repo, "merge-base failed")


def test_a_shallow_clone_closes_the_seal(approved: RunRepo, tmp_path: Path) -> None:
    approved.git("clone", "-q", "--depth", "1", approved.path.as_uri(), str(tmp_path / "shallow"))
    refused(RunRepo(tmp_path / "shallow"), "shallow clone")


def test_a_check_that_git_cannot_make_is_not_passed(tmp_path: Path) -> None:
    with pytest.raises(NotApprovedError, match="git rev-parse failed"):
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


def _built(given: seal.Pass) -> object:
    forged = object.__new__(seal.Pass)
    for name in seal.Pass.__slots__:
        object.__setattr__(forged, name, getattr(given, name))
    return forged


@pytest.mark.parametrize(
    "forge", [_built, lambda given: given.approval, lambda given: None, lambda given: True]
)
def test_a_forged_pass_is_refused(approved: RunRepo, forge: Callable[[seal.Pass], object]) -> None:
    given = approved.open()
    with pytest.raises(NotApprovedError, match="not a pass"):
        seal.require_pass(forge(given), at=set(Event))


def test_a_pass_cannot_be_made_or_subclassed() -> None:
    with pytest.raises(NotApprovedError, match="only open_seal"):
        seal.Pass()
    with pytest.raises(TypeError, match="cannot be subclassed"):
        type("Mine", (seal.Pass,), {})


def test_a_pass_cannot_be_changed_or_copied(approved: RunRepo) -> None:
    given = approved.open()
    for copied in (copy.copy, copy.deepcopy):
        with pytest.raises(AttributeError, match="cannot be changed"):
            copied(given)
    for name in (*seal.Pass.__slots__, "other"):
        with pytest.raises(AttributeError, match="cannot be changed"):
            setattr(given, name, None)


def test_a_pass_is_good_for_one_step_only(approved: RunRepo) -> None:
    given = approved.open()
    seal.require_pass(given, at={Event.STARTED, Event.CONTINUED})
    for event in (Event.FETCHED, Event.SCORING, Event.PREDICTED, Event.SCORED):
        given.record(event)
        seal.require_pass(given, at={event})
        with pytest.raises(NotApprovedError, match=f"not at this step of the run: {event}"):
            seal.require_pass(given, at={Event.STARTED, Event.CONTINUED})


def test_a_pass_ends_when_another_run_replaces_its_own(approved: RunRepo) -> None:
    given = approved.open()
    approved.approve(run_id="synthetic-run-2", replaces=RUN_ID)
    approved.open(ask=lambda prompt: seal.sentence("synthetic-run-2"))
    with pytest.raises(NotApprovedError, match="not at this step"):
        seal.require_pass(given, at=set(Event))


@pytest.mark.parametrize("name", [IGNORED[0], "params.yaml", "ml/src/goldenhour/extra.py"])
def test_a_change_after_the_start_stops_the_scoring(approved: RunRepo, name: str) -> None:
    """The fetch takes about an hour, and so does a sentence left waiting."""

    def ask(prompt: str) -> str:
        approved.write(name, "changed while the prompt waited\n")
        return seal.sentence(RUN_ID)

    given = approved.open(ask=ask)
    given.record(Event.FETCHED)
    with pytest.raises(NotApprovedError, match=re.escape(name)):
        given.record(Event.SCORING)
    assert given.log.entries()[-1].event is Event.FETCHED


def test_a_new_approval_after_the_start_stops_the_scoring(approved: RunRepo) -> None:
    given = approved.open()
    given.record(Event.FETCHED)
    approved.git("reset", "-q", "--soft", "HEAD~1")
    approved.write(approval.APPROVAL_PATH, yaml.safe_dump(approved.content(statement="Other.")))
    approved.git("add", approval.APPROVAL_PATH)
    approved.git("commit", "-q", "-m", "docs: approve otherwise")
    approved.git("update-ref", approval.MAIN, "HEAD")
    with pytest.raises(NotApprovedError, match="the approval changed"):
        given.record(Event.SCORING)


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

STEPS = [
    Event.STARTED,
    Event.FETCHED,
    Event.SCORING,
    Event.PREDICTED,
    Event.SCORED,
    Event.MEASURED,
]
OTHER_RUN = "synthetic-run-2"


def reach(repo: RunRepo, *events: Event) -> None:
    """Start the run and record ``events``, the first of which is the start itself."""
    given = repo.open()
    for event in events[1:]:
        given.record(event)


def replace(repo: RunRepo, **changes: Any) -> seal.Pass:
    """Approve and start another run in place of the first."""
    repo.approve(run_id=OTHER_RUN, **{"replaces": RUN_ID, **changes})
    return repo.open(ask=lambda prompt: seal.sentence(OTHER_RUN))


@pytest.mark.parametrize("steps", range(1, len(STEPS) + 1))
def test_a_run_that_started_never_starts_again(approved: RunRepo, steps: int) -> None:
    reach(approved, *STEPS[:steps])
    refused(approved, "already started")


@pytest.mark.parametrize("steps", [1, 2])
def test_an_interrupted_run_continues_until_a_model_scores(approved: RunRepo, steps: int) -> None:
    reach(approved, *STEPS[:steps])
    given = approved.open(continuing=True)
    assert given.log.entries()[-1].event is Event.CONTINUED
    assert approved.open(continuing=True)  # and again, if the connection drops again


@pytest.mark.parametrize("steps", range(3, len(STEPS) + 1))
def test_nothing_continues_once_a_model_has_scored(approved: RunRepo, steps: int) -> None:
    reach(approved, *STEPS[:steps])
    refused(approved, "cannot continue", continuing=True)


def test_a_run_that_a_check_stopped_does_not_continue(approved: RunRepo) -> None:
    reach(approved, Event.STARTED, Event.STOPPED)
    refused(approved, "cannot continue", continuing=True)
    refused(approved, "already started")


def test_stored_rows_without_a_log_close_the_seal(approved: RunRepo) -> None:
    """Both copies of the log were deleted, but not what the run stored."""
    (approved.path / approval.STORE).mkdir(parents=True)
    refused(approved, "the owner decides")


def test_only_the_validation_year_is_open_without_a_pass(approved: RunRepo) -> None:
    splits = load_params().splits
    at = {Event.STARTED}
    for year in splits.validation_years:
        seal.allow(year, None, at=at)
    others = [*splits.train_years, *splits.test_years, *splits.drift_years, 2018, 2026]
    for year in others:
        with pytest.raises(NotApprovedError, match="sealed"):
            seal.allow(year, None, at=at)
    given = approved.open()
    for year in others:
        seal.allow(year, given, at=at)
        with pytest.raises(NotApprovedError, match="not at this step"):
            seal.allow(year, given, at={Event.SCORING})


def test_there_is_nothing_to_continue_before_a_start(approved: RunRepo) -> None:
    refused(approved, "no run was started", continuing=True)


def test_a_run_continues_only_as_it_was_approved(approved: RunRepo) -> None:
    reach(approved, Event.STARTED)
    approved.git("reset", "-q", "--soft", "HEAD~1")
    approved.write(approval.APPROVAL_PATH, yaml.safe_dump(approved.content(statement="Other.")))
    approved.git("add", approval.APPROVAL_PATH)
    approved.git("commit", "-q", "-m", "docs: approve otherwise")
    approved.git("update-ref", approval.MAIN, "HEAD")
    refused(approved, "not the approved one", continuing=True)


@pytest.mark.parametrize("name", ["ml/src/goldenhour/extra.py", "reports/other.json"])
def test_a_continued_run_accepts_no_new_file_but_its_log(approved: RunRepo, name: str) -> None:
    reach(approved, Event.STARTED)
    approved.write(name, "")
    refused(approved, name, continuing=True)


# A run that cannot go on, by the owner's decision.


@pytest.mark.parametrize("steps", [[], [Event.FETCHED], [Event.STOPPED]])
def test_a_new_approval_may_replace_a_run_in_which_nothing_scored(
    approved: RunRepo, steps: list[Event]
) -> None:
    reach(approved, Event.STARTED, *steps)
    given = replace(approved)
    last = given.log.entries()[-1]
    assert (last.event, last.run_id) == (Event.STARTED, OTHER_RUN)
    assert given.log.entries()[0].run_id == RUN_ID  # the first run stays in the log


@pytest.mark.parametrize("steps", range(3, len(STEPS) + 1))
def test_no_approval_replaces_a_run_in_which_a_model_scored(approved: RunRepo, steps: int) -> None:
    reach(approved, *STEPS[:steps])
    approved.approve(run_id=OTHER_RUN, replaces=RUN_ID)
    refused(approved, "already started")
    refused(approved, "cannot continue", continuing=True)


def test_a_new_approval_must_name_the_run_it_replaces(approved: RunRepo) -> None:
    reach(approved, Event.STARTED, Event.STOPPED)
    approved.approve(run_id=OTHER_RUN)
    refused(approved, "already started")
    approved.approve(run_id=OTHER_RUN, replaces="synthetic-run-9")
    refused(approved, "already started")


@pytest.mark.parametrize("name", approval.KEPT)
def test_a_run_that_replaces_another_keeps_its_models_and_settings(
    approved: RunRepo, name: str
) -> None:
    """The first run may have fetched the test year, and its checks may have been read."""
    reach(approved, Event.STARTED, Event.FETCHED, Event.STOPPED)
    approved.write(name, "chosen after the test year was fetched\n")
    if name in TRACKED:
        approved.commit("feat: another choice", only=name)
    approved.approve(run_id=OTHER_RUN, replaces=RUN_ID)
    refused(approved, f"must keep {re.escape(name)}")


def test_a_run_that_replaces_another_may_correct_the_rest(approved: RunRepo) -> None:
    reach(approved, Event.STARTED, Event.STOPPED)
    approved.write("ml/src/goldenhour/fetch.py", '"""Corrected."""\n')
    approved.commit("fix: the fetch", only="ml/src/goldenhour/fetch.py")
    for name in set(approval.FILES) - set(approval.KEPT) - {"uv.lock"}:
        approved.write(name, "corrected\n")
        if name in TRACKED:
            approved.commit("fix: a rule", only=name)
    assert replace(approved).log.entries()[-1].run_id == OTHER_RUN


def test_a_corrected_version_may_list_another_file(
    approved: RunRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    reach(approved, Event.STARTED, Event.STOPPED)
    monkeypatch.setattr(approval, "FILES", (*approval.FILES, "data/extra.csv"))
    approved.write("data/extra.csv", "a file the correction reads\n")
    assert replace(approved).log.entries()[-1].run_id == OTHER_RUN


def test_the_models_the_run_scores_are_kept() -> None:
    assert {name for name in approval.FILES if name.endswith(".pkl")} < set(approval.KEPT)
    assert set(approval.KEPT) < set(approval.FILES)


def test_an_approval_cannot_replace_a_run_that_never_started(repo: RunRepo) -> None:
    repo.approve(replaces="synthetic-run-0")
    refused(repo, "no run was started")


def test_an_identifier_is_used_once(approved: RunRepo) -> None:
    reach(approved, Event.STARTED, Event.STOPPED)
    replace(approved).record(Event.STOPPED)
    approved.approve(run_id=RUN_ID, replaces=OTHER_RUN)
    with pytest.raises(RunLogError, match="may not follow"):
        approved.open()


# Results that exist already.


@pytest.mark.parametrize("continuing", [False, True])
def test_a_result_in_the_working_copy_closes_the_seal(approved: RunRepo, continuing: bool) -> None:
    if continuing:
        reach(approved, Event.STARTED)
    approved.write(f"{approval.RESULTS_DIR}/metrics.json", "{}")
    refused(approved, "may have been evaluated", continuing=continuing)


@pytest.mark.parametrize("continuing", [False, True])
def test_a_result_that_another_clone_pushed_closes_the_seal(
    approved: RunRepo, tmp_path: Path, continuing: bool
) -> None:
    """The run was interrupted here, and finished there."""
    if continuing:
        reach(approved, Event.STARTED)
    other = RunRepo(tmp_path / "clone")
    approved.git("clone", "-q", approved.path.as_uri(), str(other.path))
    other.git("switch", "-q", "-c", "results")
    other.write(f"{approval.RESULTS_DIR}/metrics.json", "{}")
    other.commit("feat: results", merged=False)
    approved.git("fetch", "-q", other.path.as_uri(), "results:refs/remotes/origin/results")
    refused(approved, "the test year was evaluated", continuing=continuing)


def test_results_committed_and_removed_since_close_the_seal(repo: RunRepo) -> None:
    """A merge can hide them: git's plain log follows only the parent without them."""
    repo.git("switch", "-q", "-c", "results")
    repo.write(f"{approval.RESULTS_DIR}/metrics.json", "{}")
    repo.commit("feat: results", merged=False)
    repo.git("rm", "-rq", approval.RESULTS_DIR)
    repo.commit("revert: results", merged=False)
    repo.git("switch", "-q", "main")
    repo.git("merge", "-q", "--no-ff", "-m", "chore: merge", "results")
    repo.git("branch", "-q", "-D", "results")
    repo.git("update-ref", approval.MAIN, "HEAD")
    assert repo.git("log", "--all", "--format=%H", "--", approval.RESULTS_DIR) == ""
    repo.approve()
    refused(repo, "the test year was evaluated")


def test_another_worktree_knows_of_the_run(approved: RunRepo, tmp_path: Path) -> None:
    reach(approved, *STEPS[:3])
    other = RunRepo(tmp_path / "other")
    approved.git("worktree", "add", "-q", "--detach", str(other.path))
    assert RunLog.of(other.path).private.samefile(RunLog.of(approved.path).private)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(goldenhour, "__file__", str(other.path / MODULE))
        for name in IGNORED:
            other.write(name, (approved.path / name).read_text(encoding="utf-8"))
        refused(other, "already started")


def test_cleaning_the_working_copy_does_not_forget_the_run(approved: RunRepo) -> None:
    reach(approved, Event.STARTED)
    shutil.rmtree(approved.path / approval.RESULTS_DIR)
    refused(approved, "already started")
    given = approved.open(continuing=True)  # nothing scored, so it may still continue
    assert given.log.public.read_bytes() == private(given.log)
    given.record(Event.FETCHED)
    given.record(Event.SCORING)
    shutil.rmtree(approved.path / approval.RESULTS_DIR)
    refused(approved, "already started")
    refused(approved, "cannot continue", continuing=True)


# --- the checks that the measuring makes -------------------------------------------------------


def test_the_measuring_needs_main_s_last_commit(repo: RunRepo) -> None:
    assert approval.check_main(repo.path) == repo.head()
    repo.commit("feat: not merged", merged=False)
    with pytest.raises(NotApprovedError, match="not the one GitHub's main had"):
        approval.check_main(repo.path)


@pytest.mark.parametrize("name", approval.RESULTS)
def test_only_the_measuring_accepts_the_run_s_own_results(repo: RunRepo, name: str) -> None:
    """New at first, and changed when a correction computes them again."""
    repo.write(name, "first\n")
    approval.check_working_copy(repo.path, measuring=True)
    if name != approval.PUBLIC_LOG:
        with pytest.raises(NotApprovedError, match="not the last commit"):
            approval.check_working_copy(repo.path)
    repo.commit("docs: the results (#5)")
    repo.write(name, "second\n")
    approval.check_working_copy(repo.path, measuring=True)
    with pytest.raises(NotApprovedError, match="not the last commit"):
        approval.check_working_copy(repo.path)
    (repo.path / name).unlink()
    with pytest.raises(NotApprovedError, match="not the last commit"):
        approval.check_working_copy(repo.path, measuring=True)


def test_what_a_power_cut_leaves_does_not_stop_the_measuring(repo: RunRepo) -> None:
    left = f"{approval.METRICS}.partial"
    repo.write(left, "hal")
    approval.check_working_copy(repo.path, measuring=True)
    with pytest.raises(NotApprovedError, match="not the last commit"):
        approval.check_working_copy(repo.path)
    # Nothing writes the log's public copy that way.
    repo.write(f"{approval.PUBLIC_LOG}.partial", "hal")
    with pytest.raises(NotApprovedError, match="not the last commit"):
        approval.check_working_copy(repo.path, measuring=True)


@pytest.mark.parametrize("name", ["reports/test_run/more.json", "reports/metrics/new.json", MODULE])
def test_the_measuring_accepts_no_other_change(repo: RunRepo, name: str) -> None:
    repo.write(name, "changed\n")
    with pytest.raises(NotApprovedError, match="not the last commit"):
        approval.check_working_copy(repo.path, measuring=True)


def test_an_approval_is_read_at_the_commit_asked_for(approved: RunRepo) -> None:
    first = approved.head()
    approved.approve(run_id="another-run-2")
    assert approval.read_approval(approved.path).run_id == "another-run-2"
    assert approval.read_approval(approved.path, at=first).run_id == RUN_ID
    with pytest.raises(NotApprovedError, match="no approval"):
        approval.read_approval(approved.path, at=f"{first}~1")
