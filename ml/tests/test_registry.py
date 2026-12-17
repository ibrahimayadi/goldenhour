"""Tests for the model registry (ADR-0020), on temporary git repositories with synthetic files."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from goldenhour.models import registry
from goldenhour.models.registry import Registered, RegistryConfig, RegistryError

FIXED = {"objective": "binary", "seed_free": True}
CONFIG = RegistryConfig.model_validate(
    {
        "models": {
            "lightgbm": {
                "stage": "refit_lightgbm",
                "path": "models/lightgbm.pkl",
                "record": "reports/metrics/lightgbm.json",
                "status": "candidate",
            },
            "baselines": {
                "stage": "validate_baselines",
                "path": "models/baselines.pkl",
                "record": "reports/metrics/baselines.json",
                "status": "frozen",
            },
        }
    }
)
LIGHTGBM = CONFIG.models["lightgbm"]


def _lock(**models: str) -> str:
    stages: dict[str, Any] = {"features": {"outs": [{"path": registry.FEATURES, "md5": "f0"}]}}
    for name, md5 in models.items():
        registered = CONFIG.models[name]
        stages[registered.stage] = {
            "deps": [{"path": registry.FEATURES, "md5": f"data-{md5}"}],
            "outs": [
                {"path": registered.path, "md5": md5},
                {"path": registered.record, "md5": "r"},
            ],
        }
    return yaml.safe_dump({"schema": "2.0", "stages": stages})


def _lightgbm_record(pr_auc: float) -> str:
    record = {
        "params": {"learning_rate": 0.05, "num_leaves": 31},
        "seed": 0,
        "rounds": 100,
        "chosen": "unweighted",
        "pr_auc": {"unweighted": pr_auc, "weighted": pr_auc - 0.01},
    }
    return json.dumps(record)


def _baselines_record(pr_auc: float) -> str:
    estimate = {"estimate": pr_auc, "lower": pr_auc - 0.01, "upper": pr_auc + 0.01}
    return json.dumps({"models": {"logistic_regression": {"metrics": {"pr_auc": estimate}}}})


class Repo:
    """A git repository whose ``main`` takes squash-style commits."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.mkdir(parents=True)
        self.git("init", "-q", "-b", "main")
        self.write(registry.LIGHTGBM_CONFIG, yaml.safe_dump({"fixed": FIXED}))
        self.write(registry.PARAMS, yaml.safe_dump({"baselines": {"logistic_regression_c": 1.0}}))

    def git(self, *args: str) -> str:
        command = ["git", "-C", str(self.path), "-c", "commit.gpgsign=false", *args]
        # A fixed git command, on the test's own temporary repository.
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout  # noqa: S603

    def write(self, path: str, text: str) -> None:
        target = self.path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    def commit(self, subject: str, files: dict[str, str]) -> str:
        for path, text in files.items():
            self.write(path, text)
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", subject)
        return self.git("rev-parse", "HEAD").strip()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Repo:
    for variable in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{variable}_NAME", "Test")
        monkeypatch.setenv(f"GIT_{variable}_EMAIL", "test@example.invalid")
    made = Repo(tmp_path / "repo")
    made.commit("chore: start (#1)", {})
    return made


def _both(repo: Repo) -> tuple[str, str]:
    baselines = repo.commit(
        "feat: baselines (#2)",
        {
            registry.LOCK: _lock(baselines="b1"),
            "reports/metrics/baselines.json": _baselines_record(0.44),
        },
    )
    lightgbm = repo.commit(
        "feat: refit (#3)",
        {
            registry.LOCK: _lock(baselines="b1", lightgbm="m1"),
            "reports/metrics/lightgbm.json": _lightgbm_record(0.47),
        },
    )
    return baselines, lightgbm


def test_the_source_is_the_first_merged_commit_that_records_the_version(repo: Repo) -> None:
    baselines, lightgbm = _both(repo)
    # A later pull request that leaves the model alone does not move its source.
    repo.commit("docs: later (#4)", {registry.LOCK: _lock(baselines="b1", lightgbm="m1") + "\n"})

    assert registry.source(repo.path, LIGHTGBM, "m1", ref="main") == {
        "commit": lightgbm,
        "pull_request": 3,
    }
    found = registry.source(repo.path, CONFIG.models["baselines"], "b1", ref="main")
    assert found == {"commit": baselines, "pull_request": 2}


def test_a_version_not_merged_yet_is_refused(repo: Repo) -> None:
    _both(repo)
    repo.git("checkout", "-q", "-b", "feat/new")
    repo.commit("feat: new refit", {registry.LOCK: _lock(baselines="b1", lightgbm="m2")})

    with pytest.raises(RegistryError, match=re.escape("does not hold models/lightgbm.pkl m2 yet")):
        registry.source(repo.path, LIGHTGBM, "m2", ref="main")
    # The branch holds it, but its commit is not a pull request's squash commit.
    with pytest.raises(RegistryError, match="not a pull request's squash commit"):
        registry.source(repo.path, LIGHTGBM, "m2", ref="feat/new")


def test_versions_are_listed_oldest_first_at_their_first_commit(repo: Repo) -> None:
    _, first = _both(repo)
    second = repo.commit("feat: refit again (#5)", {registry.LOCK: _lock(lightgbm="m2")})

    found = registry.versions(repo.path, LIGHTGBM, ref="main")

    assert [(v.md5, v.commit) for v in found] == [("m1", first), ("m2", second)]


def test_an_entry_is_read_from_the_files_at_its_source(repo: Repo) -> None:
    _, lightgbm = _both(repo)
    # The record and the config change after the merge: the entry keeps the source's.
    repo.commit(
        "feat: rewrite the record (#4)",
        {
            "reports/metrics/lightgbm.json": _lightgbm_record(0.99),
            registry.LIGHTGBM_CONFIG: yaml.safe_dump({"fixed": {"objective": "other"}}),
        },
    )
    found = registry.source(repo.path, LIGHTGBM, "m1", ref="main")

    item = registry.entry("lightgbm", LIGHTGBM, registry.reader_at(repo.path, lightgbm), found)

    assert item == {
        "name": "lightgbm",
        "status": "candidate",
        "stage": "refit_lightgbm",
        "model": {"path": "models/lightgbm.pkl", "md5": "m1"},
        "data": {"path": registry.FEATURES, "md5": "data-m1"},
        "source": {"commit": lightgbm, "pull_request": 3},
        "params": {
            "fixed": FIXED,
            "hyperparameters": {"learning_rate": 0.05, "num_leaves": 31},
            "seed": 0,
            "rounds": 100,
            "class_weighting": "unweighted",
        },
        "metrics": {
            "record": "reports/metrics/lightgbm.json",
            "validation": {"pr_auc": 0.47, "calibrated": False},
            "test": None,
        },
    }


def test_the_baselines_entry_holds_their_params_and_each_pr_auc(repo: Repo) -> None:
    baselines, _ = _both(repo)
    found = {"commit": baselines, "pull_request": 2}

    item = registry.entry(
        "baselines", CONFIG.models["baselines"], registry.reader_at(repo.path, baselines), found
    )

    assert item["params"] == {"logistic_regression_c": 1.0}
    assert item["metrics"]["validation"] == {
        "logistic_regression": {"pr_auc": {"estimate": 0.44, "lower": 0.43, "upper": 0.45}}
    }


def test_a_model_without_a_description_is_refused(repo: Repo) -> None:
    other = Registered(stage="s", path="models/x.pkl", record="r.json", status="candidate")
    with pytest.raises(RegistryError, match="no description of other"):
        registry.entry("other", other, registry.reader_at(repo.path, "HEAD"), {})


def test_hashes_refuse_a_lock_without_the_stage_or_the_model() -> None:
    with pytest.raises(RegistryError, match="no stage refit_lightgbm"):
        registry.hashes(_lock(baselines="b1"), LIGHTGBM)
    moved = LIGHTGBM.model_copy(update={"path": "models/elsewhere.pkl"})
    with pytest.raises(RegistryError, match=re.escape("does not record models/elsewhere.pkl")):
        registry.hashes(_lock(lightgbm="m1"), moved)


def test_a_replaced_version_stays_listed_as_superseded(repo: Repo) -> None:
    _both(repo)
    before = registry.build(
        CONFIG, repo=repo.path, lock_text=_lock(baselines="b1", lightgbm="m1"), ref="main"
    )
    second = repo.commit(
        "feat: refit again (#5)", {registry.LOCK: _lock(baselines="b1", lightgbm="m2")}
    )

    after = registry.build(
        CONFIG,
        repo=repo.path,
        lock_text=_lock(baselines="b1", lightgbm="m2"),
        previous=before,
        ref="main",
    )

    assert [(item["name"], item["model"]["md5"], item["status"]) for item in after] == [
        ("lightgbm", "m1", "superseded"),
        ("lightgbm", "m2", "candidate"),
        ("baselines", "b1", "frozen"),
    ]
    assert after[1]["source"] == {"commit": second, "pull_request": 5}
    assert (
        registry.check(
            {"models": after},
            CONFIG,
            repo=repo.path,
            lock_text=_lock(baselines="b1", lightgbm="m2"),
            ref="main",
        )
        == []
    )


def test_the_status_comes_from_the_config(repo: Repo) -> None:
    _both(repo)
    frozen = CONFIG.model_copy(
        update={
            "models": {
                **CONFIG.models,
                "lightgbm": LIGHTGBM.model_copy(update={"status": "frozen"}),
            }
        }
    )

    built = registry.build(
        frozen, repo=repo.path, lock_text=_lock(baselines="b1", lightgbm="m1"), ref="main"
    )

    assert {item["name"]: item["status"] for item in built} == {
        "lightgbm": "frozen",
        "baselines": "frozen",
    }


def _registry(repo: Repo) -> dict[str, Any]:
    lock_text = _lock(baselines="b1", lightgbm="m1")
    return {"models": registry.build(CONFIG, repo=repo.path, lock_text=lock_text, ref="main")}


def test_a_correct_registry_has_no_problems(repo: Repo) -> None:
    _both(repo)
    lock_text = _lock(baselines="b1", lightgbm="m1")

    assert (
        registry.check(_registry(repo), CONFIG, repo=repo.path, lock_text=lock_text, ref="main")
        == []
    )


def test_check_finds_an_entry_that_differs_from_its_source(repo: Repo) -> None:
    _both(repo)
    tampered = _registry(repo)
    tampered["models"][0]["metrics"]["validation"]["pr_auc"] = 0.9
    lock_text = _lock(baselines="b1", lightgbm="m1")

    problems = registry.check(tampered, CONFIG, repo=repo.path, lock_text=lock_text, ref="main")

    assert len(problems) == 1
    assert problems[0].startswith("lightgbm m1: differs from what its source")


def test_check_finds_unknown_unmerged_and_misconfigured_entries(repo: Repo) -> None:
    _both(repo)
    wrong = _registry(repo)
    unknown = {**wrong["models"][0], "name": "other"}
    unmerged = {**wrong["models"][0], "model": {"path": "models/lightgbm.pkl", "md5": "m9"}}
    unmerged["status"] = "superseded"
    wrong["models"][1]["status"] = "candidate"
    wrong["models"].extend([unknown, unmerged])
    lock_text = _lock(baselines="b1", lightgbm="m1")

    problems = registry.check(wrong, CONFIG, repo=repo.path, lock_text=lock_text, ref="main")

    assert problems == [
        "other m1: not a model in the registry's config",
        "lightgbm m9: main does not hold models/lightgbm.pkl m9 yet: "
        "register a model version after its pull request is merged",
        "baselines: status candidate, the config says frozen",
    ]


def test_check_wants_one_current_entry_per_model_with_the_configs_paths(repo: Repo) -> None:
    _both(repo)
    built = _registry(repo)
    built["models"][0]["status"] = "superseded"
    moved = CONFIG.model_copy(
        update={
            "models": {
                **CONFIG.models,
                "baselines": CONFIG.models["baselines"].model_copy(
                    update={"record": "reports/metrics/elsewhere.json"}
                ),
            }
        }
    )
    lock_text = _lock(baselines="b1", lightgbm="m1")

    problems = registry.check(built, moved, repo=repo.path, lock_text=lock_text, ref="main")

    assert "lightgbm: 0 current entries, not one" in problems
    assert "baselines: its stage, path or record differs from the config's" in problems


def test_the_registry_may_trail_the_newest_version_by_one_only(repo: Repo) -> None:
    _both(repo)
    built = _registry(repo)
    repo.commit("feat: refit again (#5)", {registry.LOCK: _lock(baselines="b1", lightgbm="m2")})
    stale = "lightgbm: the registry trails the newest version by more than one"

    # m2 is merged and not registered yet: one behind, allowed.
    trailing = registry.check(
        built, CONFIG, repo=repo.path, lock_text=_lock(baselines="b1", lightgbm="m2"), ref="main"
    )
    # A pull request then refits again: two behind.
    behind = registry.check(
        built, CONFIG, repo=repo.path, lock_text=_lock(baselines="b1", lightgbm="m3"), ref="main"
    )

    assert trailing == []
    assert len(behind) == 1
    assert behind[0].startswith(stale)


def test_run_writes_the_registry_and_keeps_what_it_held(repo: Repo, tmp_path: Path) -> None:
    _both(repo)
    repo.write(registry.LOCK, _lock(baselines="b1", lightgbm="m1"))
    config_path = tmp_path / "registry.yaml"
    config_path.write_text(yaml.safe_dump(CONFIG.model_dump()), encoding="utf-8")
    registry_path = tmp_path / "models" / "registry.json"

    first = registry.run(
        repo=repo.path, config_path=config_path, registry_path=registry_path, ref="main"
    )
    written = registry_path.read_bytes()
    again = registry.run(
        repo=repo.path, config_path=config_path, registry_path=registry_path, ref="main"
    )

    assert json.loads(written) == first == again
    assert registry_path.read_bytes() == written
    assert written.endswith(b"}\n")


def test_main_writes_the_registry_for_the_given_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(registry, "run", lambda *, ref: calls.append(ref) or {})

    assert registry.main(["--ref", "main"]) == 0
    assert registry.main([]) == 0
    assert calls == ["main", registry.MAIN]


def test_the_committed_config_registers_the_pipelines_models() -> None:
    config = registry.load_config()
    stages = yaml.safe_load((registry.REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]

    for name, registered in config.models.items():
        assert name in registry._DESCRIBE
        stage = stages[registered.stage]
        assert registered.path in stage["outs"], name
        assert {registered.record: {"cache": False}} in stage["metrics"], name
