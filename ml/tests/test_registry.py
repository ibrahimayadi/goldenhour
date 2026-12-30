"""Tests for the model registry (ADR-0020), on temporary git repositories with synthetic files."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from goldenhour.evaluation import regime_variants
from goldenhour.models import registry
from goldenhour.models.registry import Registered, RegistryConfig, RegistryError
from goldenhour.test_run import approval, measure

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
FROZEN = Registered(
    stage="validate_lightgbm",
    path="models/lightgbm_frozen.pkl",
    record="reports/metrics/lightgbm_validation.json",
    status="frozen",
)
BORDERLINE = Registered(
    stage="borderline_lightgbm",
    path="models/lightgbm_borderline_frozen.pkl",
    record="reports/metrics/lightgbm_borderline.json",
    status="frozen",
)
THRESHOLDS = {
    "10": {"score": 0.47, "tied_fraction": 0.8, "collisions_at_cutoff": 1},
    "20": {"score": 0.38, "tied_fraction": 0.6, "collisions_at_cutoff": 1},
}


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
        "trial": 7,
        "rounds": 100,
        "chosen": "unweighted",
        "pr_auc": {"unweighted": pr_auc, "weighted": pr_auc - 0.01},
    }
    return json.dumps(record)


def _thresholds(seed: int) -> dict[str, Any]:
    return THRESHOLDS if seed == 0 else {"10": {"score": seed / 10.0}}


def _frozen_record(refit: dict[str, Any] | None = None) -> str:
    """The validation stage's record of five seeds, the first one primary."""
    methods = ["platt", "isotonic", "platt", "platt", "isotonic"]
    # Out of order, so the first seed is found by its number, not its position.
    by_seed = [
        {"seed": seed, "calibration": {"method": methods[seed]}, "thresholds": _thresholds(seed)}
        for seed in [1, 0, 2, 3, 4]
    ]
    record = {
        "refit": refit or {"rounds": 100, "trial": 7, "weighting": "unweighted"},
        "seeds": [0, 1, 2, 3, 4],
        "primary": {"seed": 0, "metrics": {"pr_auc": {"estimate": 0.47, "lower": 0.46}}},
        "by_seed": by_seed,
        "across_seeds": {"metrics": {"pr_auc": {"mean": 0.47, "sd": 0.001}}},
        "priority_levels": {"P1": "10", "P2": "20"},
    }
    return json.dumps(record)


def _frozen_lock() -> str:
    stage = {
        "deps": [{"path": registry.FEATURES, "md5": "data-z1"}],
        "outs": [{"path": FROZEN.path, "md5": "z1"}, {"path": FROZEN.record, "md5": "r"}],
    }
    return yaml.safe_dump({"stages": {FROZEN.stage: stage}})


def _frozen(repo: Repo, record: str) -> str:
    return repo.commit(
        "feat: five seeds (#5)",
        {
            registry.LOCK: _frozen_lock(),
            registry.REFIT_RECORD: _lightgbm_record(0.47),
            FROZEN.record: record,
        },
    )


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


def _register(repo: Repo, lightgbm: str, previous: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lock_text = _lock(baselines="b1", lightgbm=lightgbm)
    return registry.build(
        CONFIG, repo=repo.path, lock_text=lock_text, previous=previous, ref="main"
    )


def _check(repo: Repo, entries: list[dict[str, Any]], lightgbm: str) -> list[str]:
    lock_text = _lock(baselines="b1", lightgbm=lightgbm)
    return registry.check(
        {"models": entries}, CONFIG, repo=repo.path, lock_text=lock_text, ref="main"
    )


def _merge_registry(repo: Repo, entries: list[dict[str, Any]], number: int) -> None:
    repo.commit(
        f"chore: register (#{number})", {registry.REGISTRY: json.dumps({"models": entries})}
    )


def _summary(entries: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    return [(item["name"], item["model"]["md5"], item["status"]) for item in entries]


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


def test_versions_are_listed_in_the_order_they_became_current(repo: Repo) -> None:
    _, first = _both(repo)
    second = repo.commit("feat: refit again (#5)", {registry.LOCK: _lock(lightgbm="m2")})
    repo.commit('Revert "feat: refit again (#5)" (#6)', {registry.LOCK: _lock(lightgbm="m1")})

    found = registry.versions(repo.path, LIGHTGBM, ref="main")

    # m1 is current again: it moves to the end and keeps its first commit as its source.
    assert [(v.md5, v.commit) for v in found] == [("m2", second), ("m1", first)]


def test_subjects_are_read_as_utf8(repo: Repo) -> None:
    _both(repo)
    subject = "feat: refit \u2010 caf\u00e9 \U0001f41b (#5)"
    repo.commit(subject, {registry.LOCK: _lock(lightgbm="m2")})

    assert registry.versions(repo.path, LIGHTGBM, ref="main")[-1].subject == subject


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
            "validation": {"pr_auc": 0.47, "calibrated": False, "chosen_on_this_year": True},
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


def test_the_frozen_entry_holds_its_seeds_calibrators_thresholds_and_pr_auc(repo: Repo) -> None:
    commit = _frozen(repo, _frozen_record())
    # Another trial is refit after the merge: the entry keeps the source's refit record.
    later = {**json.loads(_lightgbm_record(0.5)), "params": {"learning_rate": 0.9}, "trial": 8}
    repo.commit("feat: another refit (#6)", {registry.REFIT_RECORD: json.dumps(later)})
    config = RegistryConfig(models={"lightgbm_frozen": FROZEN})

    [item] = registry.build(config, repo=repo.path, lock_text=_frozen_lock(), ref="main")

    assert item["source"] == {"commit": commit, "pull_request": 5}
    assert item["status"] == "frozen"
    assert item["model"] == {"path": FROZEN.path, "md5": "z1"}
    assert item["data"] == {"path": registry.FEATURES, "md5": "data-z1"}
    assert item["params"] == {
        "fixed": FIXED,
        "hyperparameters": {"learning_rate": 0.05, "num_leaves": 31},
        "rounds": 100,
        "class_weighting": "unweighted",
        "seeds": [0, 1, 2, 3, 4],
        "primary_seed": 0,
        "calibrators": {"0": "platt", "1": "isotonic", "2": "platt", "3": "platt", "4": "isotonic"},
        "thresholds": {str(seed): _thresholds(seed) for seed in range(5)},
        "priority_levels": {"P1": "10", "P2": "20"},
    }
    assert item["metrics"] == {
        "record": FROZEN.record,
        "validation": {
            "pr_auc": {"estimate": 0.47, "lower": 0.46},
            "pr_auc_across_seeds": {"mean": 0.47, "sd": 0.001},
            "calibrated": False,
            "chosen_on_this_year": True,
        },
        "test": None,
    }


@pytest.mark.parametrize(
    "refit",
    [
        {"rounds": 100, "trial": 8, "weighting": "unweighted"},
        {"rounds": 101, "trial": 7, "weighting": "unweighted"},
        {"rounds": 100, "trial": 7, "weighting": "weighted"},
    ],
)
def test_a_frozen_model_of_another_trial_than_the_refits_is_refused(
    repo: Repo, refit: dict[str, Any]
) -> None:
    commit = _frozen(repo, _frozen_record(refit))
    with pytest.raises(RegistryError, match="not the frozen model's trial, rounds and weighting"):
        registry.entry(
            "lightgbm_frozen", FROZEN, registry.reader_at(repo.path, commit), {"commit": commit}
        )


def _borderline_record(configuration: dict[str, Any] | None = None) -> str:
    """The borderline stage's record: the primary's metrics beside the model's own."""
    model = {
        "metrics": {"pr_auc": {"estimate": 0.51, "lower": 0.5}, "roc_auc": {"estimate": 0.72}},
        "minus_primary": {"pr_auc": {"estimate": 0.04}},
        "calibration": {"method": "isotonic", "platt_log_loss": 0.53, "isotonic_log_loss": 0.52},
        "thresholds": THRESHOLDS,
    }
    record = {
        "configuration": configuration
        or {"trial": 7, "rounds": 100, "weighting": "unweighted", "seed": 3},
        "features": {"primary": 26, "added": ["number_of_casualties", "vehicle_manoeuvres"]},
        "primary": {"metrics": {"pr_auc": {"estimate": 0.47, "lower": 0.46}}},
        "borderline": model,
        "priority_levels": {"P1": "10", "P2": "20"},
    }
    return json.dumps(record)


def _borderline_lock(table: str | None = "table-b1") -> str:
    deps = [{"path": registry.FEATURES, "md5": "data-b1"}]
    if table is not None:
        deps.insert(0, {"path": registry.BORDERLINE, "md5": table})
    outs = [{"path": BORDERLINE.path, "md5": "b1"}, {"path": BORDERLINE.record, "md5": "r"}]
    return yaml.safe_dump({"stages": {BORDERLINE.stage: {"deps": deps, "outs": outs}}})


def _borderline(repo: Repo, record: str, lock: str) -> str:
    return repo.commit(
        "feat: the borderline model (#7)",
        {
            registry.LOCK: lock,
            registry.REFIT_RECORD: _lightgbm_record(0.47),
            BORDERLINE.record: record,
        },
    )


def test_the_borderline_entry_holds_its_tier_calibrator_thresholds_and_pr_auc(repo: Repo) -> None:
    commit = _borderline(repo, _borderline_record(), _borderline_lock())
    # After the merge another trial is refit and the borderline table changes: the entry keeps
    # what the source's files say.
    later = {**json.loads(_lightgbm_record(0.5)), "params": {"learning_rate": 0.9}, "trial": 8}
    current = _borderline_lock("table-b2")
    repo.commit(
        "feat: another refit (#8)",
        {registry.REFIT_RECORD: json.dumps(later), registry.LOCK: current},
    )
    config = RegistryConfig(models={"lightgbm_borderline_frozen": BORDERLINE})

    [item] = registry.build(config, repo=repo.path, lock_text=current, ref="main")

    assert item["source"] == {"commit": commit, "pull_request": 7}
    assert item["status"] == "frozen"
    assert item["model"] == {"path": BORDERLINE.path, "md5": "b1"}
    assert item["data"] == {"path": registry.FEATURES, "md5": "data-b1"}
    assert item["params"] == {
        "role": "sensitivity",
        "fixed": FIXED,
        "hyperparameters": {"learning_rate": 0.05, "num_leaves": 31},
        "seed": 3,
        "rounds": 100,
        "class_weighting": "unweighted",
        "include_borderline": True,
        "borderline_features": ["number_of_casualties", "vehicle_manoeuvres"],
        "borderline_table": {"path": registry.BORDERLINE, "md5": "table-b1"},
        "calibrator": "isotonic",
        "thresholds": THRESHOLDS,
        "priority_levels": {"P1": "10", "P2": "20"},
    }
    assert item["metrics"] == {
        "record": BORDERLINE.record,
        "validation": {
            "pr_auc": {"estimate": 0.51, "lower": 0.5},
            "calibrated": False,
            "chosen_on_this_year": True,
        },
        "test": None,
    }


@pytest.mark.parametrize("changed", [{"trial": 8}, {"rounds": 101}, {"weighting": "weighted"}])
def test_a_borderline_model_of_another_trial_than_the_refits_is_refused(
    repo: Repo, changed: dict[str, Any]
) -> None:
    configuration = {"trial": 7, "rounds": 100, "weighting": "unweighted", "seed": 0, **changed}
    commit = _borderline(repo, _borderline_record(configuration), _borderline_lock())
    read = registry.reader_at(repo.path, commit)
    with pytest.raises(RegistryError, match="not the frozen model's trial, rounds and weighting"):
        registry.entry("lightgbm_borderline_frozen", BORDERLINE, read, {"commit": commit})


def test_a_borderline_model_without_its_table_in_the_lock_is_refused(repo: Repo) -> None:
    commit = _borderline(repo, _borderline_record(), _borderline_lock(table=None))
    read = registry.reader_at(repo.path, commit)
    with pytest.raises(RegistryError, match=r"does not record data/features/borderline\.parquet"):
        registry.entry("lightgbm_borderline_frozen", BORDERLINE, read, {"commit": commit})


REGIME_RECORD = "reports/metrics/lightgbm_regime_variants.json"
REGIME = {
    name: Registered(
        stage="regime_variants_lightgbm",
        path=f"models/{name}.pkl",
        record=REGIME_RECORD,
        status="frozen",
    )
    for name in ("lightgbm_no_regime_frozen", "lightgbm_flag_months_frozen")
}


def _regime_record(configuration: dict[str, Any] | None = None) -> str:
    """S3 and S4a's record: the primary's metrics beside each model's own."""
    without, months = (
        {
            "dropped_groups": dropped,
            "metrics": {"pr_auc": {"estimate": pr_auc, "lower": pr_auc - 0.01}},
            "minus_primary": {"pr_auc": {"estimate": -0.002}},
            "calibration": {"method": method},
            "thresholds": {**THRESHOLDS, "10": {"score": pr_auc}},
        }
        for dropped, pr_auc, method in ((["reporting"], 0.46, "platt"), ([], 0.48, "isotonic"))
    )
    record = {
        "configuration": configuration
        or {"trial": 7, "rounds": 100, "weighting": "unweighted", "seed": 3},
        "primary": {"metrics": {"pr_auc": {"estimate": 0.47, "lower": 0.46}}},
        "variants": {"without_regime": without, "flag_switch_months": months},
        "flag_switch_months": {
            "Sussex": {"dft_month": "2019-04", "flag_switch_month": "2019-06"},
            "Police Scotland": {"dft_month": "2019-06", "flag_switch_month": "2019-07"},
        },
        "priority_levels": {"P1": "10", "P2": "20"},
    }
    return json.dumps(record)


def _regime_lock(systems: str | None = "systems-1") -> str:
    deps = [{"path": registry.FEATURES, "md5": "data-r1"}]
    if systems is not None:
        deps.append({"path": registry.REPORTING_SYSTEMS, "md5": systems})
    outs = [{"path": item.path, "md5": f"md5-{name}"} for name, item in REGIME.items()]
    outs.append({"path": REGIME_RECORD, "md5": "r"})
    return yaml.safe_dump({"stages": {registry.REGIME_STAGE: {"deps": deps, "outs": outs}}})


def _regime(repo: Repo, record: str, lock: str) -> str:
    return repo.commit(
        "exp: S3 and S4a (#9)",
        {
            registry.LOCK: lock,
            registry.REFIT_RECORD: _lightgbm_record(0.47),
            REGIME_RECORD: record,
        },
    )


def test_each_regime_model_s_entry_holds_its_own_change_calibrator_and_thresholds(
    repo: Repo,
) -> None:
    commit = _regime(repo, _regime_record(), _regime_lock())
    # After the merge the reporting systems change: the entry keeps what its source says.
    current = _regime_lock("systems-2")
    repo.commit("feat: other dates (#10)", {registry.LOCK: current})

    items = registry.build(
        RegistryConfig(models=REGIME), repo=repo.path, lock_text=current, ref="main"
    )

    shared = {
        "role": "sensitivity",
        "fixed": FIXED,
        "hyperparameters": {"learning_rate": 0.05, "num_leaves": 31},
        "seed": 3,
        "rounds": 100,
        "class_weighting": "unweighted",
        "priority_levels": {"P1": "10", "P2": "20"},
    }
    changes = {
        "lightgbm_no_regime_frozen": {"dropped_groups": ["reporting"], "calibrator": "platt"},
        "lightgbm_flag_months_frozen": {
            "flag_switch_months": {"Sussex": "2019-06", "Police Scotland": "2019-07"},
            "reporting_systems": {"path": registry.REPORTING_SYSTEMS, "md5": "systems-1"},
            "calibrator": "isotonic",
        },
    }
    assert [item["name"] for item in items] == list(REGIME)
    for item, pr_auc in zip(items, (0.46, 0.48), strict=True):
        name = item["name"]
        assert item["source"] == {"commit": commit, "pull_request": 9}
        assert (item["status"], item["stage"]) == ("frozen", registry.REGIME_STAGE)
        assert item["model"] == {"path": REGIME[name].path, "md5": f"md5-{name}"}
        assert item["data"] == {"path": registry.FEATURES, "md5": "data-r1"}
        thresholds = {**THRESHOLDS, "10": {"score": pr_auc}}
        assert item["params"] == {**shared, **changes[name], "thresholds": thresholds}
        assert item["metrics"] == {
            "record": REGIME_RECORD,
            "validation": {
                "pr_auc": {"estimate": pr_auc, "lower": pr_auc - 0.01},
                "calibrated": False,
                "chosen_on_this_year": True,
            },
            "test": None,
        }


@pytest.mark.parametrize("name", REGIME)
@pytest.mark.parametrize("changed", [{"trial": 8}, {"rounds": 101}, {"weighting": "weighted"}])
def test_a_regime_model_of_another_trial_than_the_refits_is_refused(
    repo: Repo, name: str, changed: dict[str, Any]
) -> None:
    configuration = {"trial": 7, "rounds": 100, "weighting": "unweighted", "seed": 0, **changed}
    commit = _regime(repo, _regime_record(configuration), _regime_lock())
    read = registry.reader_at(repo.path, commit)
    with pytest.raises(RegistryError, match="not the frozen model's trial, rounds and weighting"):
        registry.entry(name, REGIME[name], read, {"commit": commit})


def test_s4a_without_its_reporting_systems_in_the_lock_is_refused(repo: Repo) -> None:
    commit = _regime(repo, _regime_record(), _regime_lock(systems=None))
    read = registry.reader_at(repo.path, commit)
    name = "lightgbm_flag_months_frozen"
    with pytest.raises(RegistryError, match=r"does not record data/reference/reporting_systems"):
        registry.entry(name, REGIME[name], read, {"commit": commit})


def test_a_model_without_a_description_is_refused(repo: Repo) -> None:
    other = Registered(stage="s", path="models/x.pkl", record="r.json", status="candidate")
    head = repo.git("rev-parse", "HEAD").strip()
    with pytest.raises(RegistryError, match="no description of other"):
        registry.entry("other", other, registry.reader_at(repo.path, head), {})


@pytest.mark.parametrize("commit", ["HEAD", "--output=x", "a" * 39, "A" * 40])
def test_the_reader_takes_only_a_full_commit(repo: Repo, commit: str) -> None:
    with pytest.raises(RegistryError, match="not a commit"):
        registry.reader_at(repo.path, commit)


def test_hashes_refuse_a_lock_without_the_stage_or_the_model() -> None:
    with pytest.raises(RegistryError, match="no stage refit_lightgbm"):
        registry.hashes(_lock(baselines="b1"), LIGHTGBM)
    moved = LIGHTGBM.model_copy(update={"path": "models/elsewhere.pkl"})
    with pytest.raises(RegistryError, match=re.escape("does not record models/elsewhere.pkl")):
        registry.hashes(_lock(lightgbm="m1"), moved)


def test_a_replaced_version_stays_listed_as_superseded(repo: Repo) -> None:
    _both(repo)
    before = _register(repo, "m1", [])
    second = repo.commit(
        "feat: refit again (#5)", {registry.LOCK: _lock(baselines="b1", lightgbm="m2")}
    )

    after = _register(repo, "m2", before)

    assert _summary(after) == [
        ("lightgbm", "m1", "superseded"),
        ("lightgbm", "m2", "candidate"),
        ("baselines", "b1", "frozen"),
    ]
    assert after[1]["source"] == {"commit": second, "pull_request": 5}
    assert _check(repo, after, "m2") == []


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


def test_registry_at_reads_the_branchs_registry(repo: Repo) -> None:
    _both(repo)
    assert registry.registry_at(repo.path, "main") == []
    entries = _register(repo, "m1", [])
    _merge_registry(repo, entries, 4)

    assert registry.registry_at(repo.path, "main") == entries


def test_a_correct_registry_has_no_problems(repo: Repo) -> None:
    _both(repo)

    assert _check(repo, _register(repo, "m1", []), "m1") == []


def test_check_finds_an_entry_that_differs_from_its_source(repo: Repo) -> None:
    _both(repo)
    tampered = _register(repo, "m1", [])
    tampered[0]["metrics"]["validation"]["pr_auc"] = 0.9

    problems = _check(repo, tampered, "m1")

    assert len(problems) == 1
    assert problems[0].startswith("lightgbm m1: differs from what its source")


def test_check_finds_unknown_unmerged_and_misconfigured_entries(repo: Repo) -> None:
    _both(repo)
    wrong = _register(repo, "m1", [])
    unknown = {**wrong[0], "name": "other"}
    unmerged = {**wrong[0], "model": {"path": "models/lightgbm.pkl", "md5": "m9"}}
    unmerged["status"] = "superseded"
    wrong[1]["status"] = "candidate"
    wrong = [unmerged, *wrong, unknown]

    assert _check(repo, wrong, "m1") == [
        "lightgbm m9: main does not hold models/lightgbm.pkl m9 yet: register a model version "
        "after its pull request is merged, with main fetched",
        "other m1: not a model in the registry's config",
        "baselines: status candidate, the config says frozen",
    ]


def test_check_wants_one_current_entry_last_with_the_configs_paths(repo: Repo) -> None:
    _both(repo)
    built = _register(repo, "m1", [])
    built[0]["status"] = "superseded"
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

    problems = registry.check(
        {"models": built}, moved, repo=repo.path, lock_text=lock_text, ref="main"
    )
    without = _check(repo, [item for item in built if item["name"] != "baselines"], "m1")

    assert (
        "lightgbm: its last entry must be its only current one, the others superseded" in problems
    )
    assert "baselines: its stage, path or record differs from the config's" in problems
    assert "baselines: no entry" in without


def test_the_registry_may_trail_the_newest_version_by_one_only(repo: Repo) -> None:
    _both(repo)
    built = _register(repo, "m1", [])
    repo.commit("feat: refit again (#5)", {registry.LOCK: _lock(baselines="b1", lightgbm="m2")})
    stale = "lightgbm: the registry trails the newest version by more than one"

    # m2 is merged and not registered yet: one behind, allowed.
    trailing = _check(repo, built, "m2")
    # A pull request then refits again: two behind.
    behind = _check(repo, built, "m3")

    assert trailing == []
    assert len(behind) == 1
    assert behind[0].startswith(stale)


@pytest.mark.parametrize(
    "history",
    [["m1", "m2", "m1"], ["m1", "m2", "m3", "m1"]],
    ids=["a-b-a", "a-b-c-a"],
)
def test_a_version_that_returns_is_registered_again_and_refits_go_on(
    repo: Repo, history: list[str]
) -> None:
    _, first = _both(repo)
    entries = _register(repo, "m1", [])
    _merge_registry(repo, entries, 4)
    number = 5
    for md5 in history[1:]:
        repo.commit(
            f"feat: refit to {md5} (#{number})",
            {registry.LOCK: _lock(baselines="b1", lightgbm=md5)},
        )
        # Merged, not registered yet: one behind.
        assert _check(repo, entries, md5) == []
        entries = _register(repo, md5, entries)
        assert _check(repo, entries, md5) == []
        _merge_registry(repo, entries, number + 1)
        number += 2

    # The returning version is current again, with its first source; a refit goes on.
    current = [item for item in entries if item["name"] == "lightgbm"][-1]
    assert current["source"] == {"commit": first, "pull_request": 3}
    assert [md5 for name, md5, _ in _summary(entries) if name == "lightgbm"] == [
        *history[1:-1],
        "m1",
    ]
    assert _check(repo, entries, "m9") == []


def test_entries_on_main_stay_unchanged_but_for_their_status(repo: Repo) -> None:
    _both(repo)
    _merge_registry(repo, _register(repo, "m1", []), 4)
    repo.commit("feat: refit again (#5)", {registry.LOCK: _lock(baselines="b1", lightgbm="m2")})
    entries = _register(repo, "m2", registry.registry_at(repo.path, "main"))
    dropped = [item for item in entries if item["model"]["md5"] != "m1"]
    changed = json.loads(json.dumps(entries))
    changed[0]["params"]["seed"] = 1
    kept = (
        "lightgbm m1: main's registry holds it, so it stays, unchanged but for its status and the "
        "published test metrics"
    )

    # m1 became superseded: a status change, allowed.
    assert _check(repo, entries, "m2") == []
    assert kept in _check(repo, dropped, "m2")
    assert kept in _check(repo, changed, "m2")


@pytest.mark.parametrize("order", [["m1", "m3"], ["m2", "m1", "m3"]], ids=["gap", "out-of-order"])
def test_entries_follow_the_merged_versions_in_order(repo: Repo, order: list[str]) -> None:
    _both(repo)
    entries = _register(repo, "m1", [])
    for number, md5 in ((5, "m2"), (6, "m3")):
        repo.commit(
            f"feat: refit (#{number})", {registry.LOCK: _lock(baselines="b1", lightgbm=md5)}
        )
        entries = _register(repo, md5, entries)
    by_md5 = {item["model"]["md5"]: item for item in entries if item["name"] == "lightgbm"}
    wrong = [by_md5[md5] for md5 in order] + [
        item for item in entries if item["name"] == "baselines"
    ]

    assert _check(repo, wrong, "m3") == [
        "lightgbm: its entries are not its merged versions in order, from the first registered "
        "one to the current one"
    ]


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


def test_the_borderline_entry_names_the_stage_and_table_the_pipeline_uses() -> None:
    registered = registry.load_config().models["lightgbm_borderline_frozen"]
    stages = yaml.safe_load((registry.REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]

    assert registered.stage == registry.BORDERLINE_STAGE
    assert registry.BORDERLINE in stages[registered.stage]["deps"]


def test_the_regime_entries_name_the_stage_record_and_inputs_the_pipeline_uses() -> None:
    """Their names in the record are the stage's own, so neither entry can hold the other's."""
    models = registry.load_config().models
    stages = yaml.safe_load((registry.REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    variants = {
        registry.WITHOUT_REGIME: "lightgbm_no_regime_frozen",
        registry.FLAG_SWITCH_MONTHS: "lightgbm_flag_months_frozen",
    }
    assert set(variants) == set(regime_variants.DEFAULT_MODEL_PATHS)
    for variant, name in variants.items():
        path = regime_variants.DEFAULT_MODEL_PATHS[variant]
        assert models[name].path == path.relative_to(registry.REPO_ROOT).as_posix()
        assert models[name].stage == registry.REGIME_STAGE
        record = regime_variants.DEFAULT_METRICS_PATH.relative_to(registry.REPO_ROOT)
        assert models[name].record == record.as_posix()
    assert registry.REPORTING_SYSTEMS in stages[registry.REGIME_STAGE]["deps"]


MODELS = {
    "lightgbm_frozen": FROZEN,
    "lightgbm_borderline_frozen": BORDERLINE,
    **REGIME,
    "baselines": CONFIG.models["baselines"],
    "lightgbm": LIGHTGBM,
}
"""Every model of the real registry, on the invented files."""
SCORED = [name for name in MODELS if name != "lightgbm"]
TEST_RECORD = "reports/published.json"


def _all_locked(baselines: str = "b1") -> str:
    """A lock with every model."""
    stages: dict[str, Any] = {}
    for text in (
        _lock(baselines=baselines, lightgbm="m1"),
        _frozen_lock(),
        _borderline_lock(),
        _regime_lock(),
    ):
        stages |= yaml.safe_load(text)["stages"]
    return yaml.safe_dump({"stages": stages})


def _pr_auc(estimate: float) -> dict[str, Any]:
    return {"metrics": {"pr_auc": {"estimate": estimate}, "roc_auc": {"estimate": 0.9}}}


def _evaluation(commit: str, lock_text: str, files: list[str]) -> dict[str, Any]:
    """The published record of a run at ``commit``, with another value for every model and year."""
    year = {
        "role": "test",
        "models": {
            "prior_rate": _pr_auc(0.28),
            "heuristic": _pr_auc(0.36),
            "logistic_regression": _pr_auc(0.42),
            "lightgbm": _pr_auc(0.46),
        },
        "across_seeds": {"pr_auc": {"mean": 0.461, "sd": 0.002}, "roc_auc": {"mean": 0.9}},
        "variants": {
            "borderline": _pr_auc(0.51),
            "without_regime": _pr_auc(0.45),
            "flag_switch_months": _pr_auc(0.47),
        },
    }
    drift = {**year, "role": "drift", "models": {"lightgbm": _pr_auc(0.1)}, "variants": {}}
    approved = {
        **{path: "a" * 64 for path in files},
        registry.LOCK: hashlib.sha256(lock_text.encode("utf-8")).hexdigest(),
    }
    run = {"id": "run-2", "commit": commit, "approved_files": approved}
    return {"run": run, "years": {"2031": drift, "2030": year}}


def _merge_every_model(repo: Repo) -> str:
    """One commit on main with every model; returns its lock."""
    lock_text = _all_locked()
    repo.commit(
        "feat: every model (#20)",
        {
            registry.LOCK: lock_text,
            registry.REFIT_RECORD: _lightgbm_record(0.47),
            CONFIG.models["baselines"].record: _baselines_record(0.44),
            FROZEN.record: _frozen_record(),
            BORDERLINE.record: _borderline_record(),
            REGIME_RECORD: _regime_record(),
        },
    )
    return lock_text


def _config(status: str, record: str | None = TEST_RECORD) -> RegistryConfig:
    """Every model, those that a run scores with ``status``, and the published record."""
    models = {
        name: model.model_copy(update={"status": status}) if name in SCORED else model
        for name, model in MODELS.items()
    }
    return RegistryConfig(models=models, test_record=record)


def _publish(repo: Repo, lock_text: str) -> str:
    """Publish the record of a run at main's head; returns the run's commit."""
    commit = repo.git("rev-parse", "HEAD").strip()
    record = _evaluation(commit, lock_text, [MODELS[name].path for name in SCORED])
    repo.commit("docs: results (#22)", {TEST_RECORD: json.dumps(record)})
    return commit


def _evaluated(repo: Repo) -> tuple[str, str]:
    """Merge every model, register them, then publish the test run; returns its lock and commit."""
    lock_text = _merge_every_model(repo)
    config = _config("frozen", None)
    before = registry.build(config, repo=repo.path, lock_text=lock_text, ref="main")
    assert {item["metrics"]["test"] for item in before} == {None}
    _merge_registry(repo, before, 21)
    return lock_text, _publish(repo, lock_text)


EVALUATED = _config("evaluated")


def _build(
    repo: Repo, lock_text: str, config: RegistryConfig = EVALUATED
) -> dict[str, dict[str, Any]]:
    built = registry.build(config, repo=repo.path, lock_text=lock_text, ref="main")
    return {item["name"]: item for item in built}


def _problems(
    repo: Repo,
    entries: dict[str, dict[str, Any]],
    lock_text: str,
    config: RegistryConfig = EVALUATED,
) -> list[str]:
    models = {"models": list(entries.values())}
    return registry.check(models, config, repo=repo.path, lock_text=lock_text, ref="main")


def test_the_scored_models_get_their_own_test_metrics(repo: Repo) -> None:
    lock_text, commit = _evaluated(repo)

    built = _build(repo, lock_text)

    on_the_test_year = {"calibrated": True, "chosen_on_this_year": False}
    results = {
        "lightgbm_frozen": {
            "pr_auc": {"estimate": 0.46},
            "pr_auc_across_seeds": {"mean": 0.461, "sd": 0.002},
            **on_the_test_year,
        },
        "lightgbm_borderline_frozen": {"pr_auc": {"estimate": 0.51}, **on_the_test_year},
        "lightgbm_no_regime_frozen": {"pr_auc": {"estimate": 0.45}, **on_the_test_year},
        "lightgbm_flag_months_frozen": {"pr_auc": {"estimate": 0.47}, **on_the_test_year},
        "baselines": {
            "prior_rate": {"pr_auc": {"estimate": 0.28}, "calibrated": True},
            "heuristic": {"pr_auc": {"estimate": 0.36}, "calibrated": False},
            "logistic_regression": {"pr_auc": {"estimate": 0.42}, "calibrated": True},
        },
    }
    run = {"record": TEST_RECORD, "run": "run-2", "commit": commit, "year": 2030}
    for name, expected in results.items():
        assert built[name]["metrics"]["test"] == {**run, "results": expected}, name
        assert built[name]["status"] == "evaluated", name
    # The run never opened the candidate's file.
    assert built["lightgbm"]["metrics"]["test"] is None
    assert built["lightgbm"]["status"] == "candidate"
    assert _problems(repo, built, lock_text) == []


def test_test_metrics_are_filled_once_with_what_the_record_gives(repo: Repo) -> None:
    """The only change that an entry on main may take besides its status."""
    lock_text, _ = _evaluated(repo)
    built = _build(repo, lock_text)
    name = "lightgbm_frozen"
    label = f"{name} z1: main's registry holds it, so it stays, unchanged but for its status and"

    wrong = json.loads(json.dumps(built))
    wrong[name]["metrics"]["test"]["results"]["pr_auc"]["estimate"] = 0.99
    empty = json.loads(json.dumps(built))
    empty[name]["metrics"]["test"] = None
    invented = json.loads(json.dumps(built))
    invented["lightgbm"]["metrics"]["test"] = built[name]["metrics"]["test"]
    # The right test metrics do not let anything else change with them.
    more = json.loads(json.dumps(built))
    more[name]["metrics"]["validation"]["pr_auc"] = {"estimate": 0.99}

    assert _problems(repo, wrong, lock_text)[0].startswith(label)
    assert _problems(repo, empty, lock_text)[0].startswith(label)
    assert _problems(repo, more, lock_text)[0].startswith(label)
    assert _problems(repo, invented, lock_text)[0].startswith("lightgbm m1: main's registry holds")


def test_filled_test_metrics_never_change_again(repo: Repo) -> None:
    lock_text, _ = _evaluated(repo)
    built = _build(repo, lock_text)
    _merge_registry(repo, list(built.values()), 23)
    kept = "lightgbm_frozen z1: main's registry holds it, so it stays, unchanged but for its status"
    # Someone empties them, with the status that the version had before.
    frozen = _config("frozen")
    emptied = json.loads(json.dumps(built))
    emptied["lightgbm_frozen"]["metrics"]["test"] = None
    emptied["lightgbm_frozen"]["status"] = "frozen"
    assert kept in _problems(repo, emptied, lock_text, frozen)
    # Someone edits the published record, and rebuilds the registry from it.
    record = json.loads((repo.path / TEST_RECORD).read_text(encoding="utf-8"))
    record["years"]["2030"]["models"]["lightgbm"] = _pr_auc(0.99)
    repo.write(TEST_RECORD, json.dumps(record))

    changed = _build(repo, lock_text)

    assert changed["lightgbm_frozen"]["metrics"]["test"]["results"]["pr_auc"]["estimate"] == 0.99
    # Neither the new values nor the old ones pass: the registry and its record never part unseen.
    parted = (
        "lightgbm_frozen z1: the published record does not give the test metrics that main's "
        "registry holds"
    )
    assert _problems(repo, changed, lock_text) == [kept, parted]
    assert _problems(repo, built, lock_text) == [parted]


def test_evaluated_is_for_the_versions_that_the_run_scored_only(repo: Repo) -> None:
    lock_text = _merge_every_model(repo)
    message = "evaluated is for the versions that the test run scored, only"

    too_early = _config("evaluated", None)
    unscored = _problems(repo, _build(repo, lock_text, too_early), lock_text, too_early)
    _publish(repo, lock_text)
    frozen = _config("frozen")
    still_frozen = _problems(repo, _build(repo, lock_text, frozen), lock_text, frozen)

    assert unscored == still_frozen == [f"{name}: {message}" for name in SCORED]


def test_a_version_after_the_run_has_no_test_metrics(repo: Repo) -> None:
    lock_text, _ = _evaluated(repo)
    _merge_registry(repo, list(_build(repo, lock_text).values()), 23)
    refitted = _all_locked(baselines="b2")
    repo.commit("feat: other baselines (#24)", {registry.LOCK: refitted})

    built = registry.build(
        EVALUATED,
        repo=repo.path,
        lock_text=refitted,
        previous=registry.registry_at(repo.path, "main"),
        ref="main",
    )

    old, new = (item for item in built if item["name"] == "baselines")
    assert (old["status"], new["model"]["md5"]) == ("superseded", "b2")
    # The scored version keeps its metrics, and the new one claims none.
    assert old["metrics"]["test"]["results"]["heuristic"]["pr_auc"] == {"estimate": 0.36}
    assert new["metrics"]["test"] is None
    # So it cannot be called evaluated either.
    problems = registry.check(
        {"models": built}, EVALUATED, repo=repo.path, lock_text=refitted, ref="main"
    )
    assert problems == ["baselines: evaluated is for the versions that the test run scored, only"]


def test_a_record_whose_lock_was_not_the_approved_one_is_refused(repo: Repo) -> None:
    lock_text, commit = _evaluated(repo)
    record = _evaluation(commit, lock_text + "\n", [FROZEN.path])
    repo.write(TEST_RECORD, json.dumps(record))

    with pytest.raises(RegistryError, match="is not the one that run-2 was approved with"):
        registry.evaluation(repo.path, TEST_RECORD)


def test_a_record_that_the_config_names_must_exist(repo: Repo) -> None:
    """Else a lost record would empty the test metrics without a word."""
    with pytest.raises(FileNotFoundError):
        registry.evaluation(repo.path, TEST_RECORD)


def test_a_scored_model_without_a_description_is_refused(repo: Repo) -> None:
    lock_text, commit = _evaluated(repo)
    record = _evaluation(commit, lock_text, [LIGHTGBM.path])
    repo.write(TEST_RECORD, json.dumps(record))

    with pytest.raises(RegistryError, match="no description of lightgbm's test metrics"):
        _build(repo, lock_text)


def test_the_registry_knows_the_test_runs_files_and_names() -> None:
    """The names in the published record are the test run's own."""
    config = registry.load_config()
    models = config.models
    assert config.test_record == approval.METRICS
    assert {models[name].path: models[name].stage for name in registry._TESTED} == dict(
        approval.MODEL_STAGES
    )
    assert (registry.WITH_BORDERLINE, registry.WITHOUT_REGIME, registry.FLAG_SWITCH_MONTHS) == (
        measure.VARIANTS
    )
    ranked_by_risk = {name for name, calibrated in registry._TESTED_BASELINES.items() if calibrated}
    assert ranked_by_risk == set(measure.CALIBRATED_BASELINES)
    assert set(registry._TESTED_BASELINES) - ranked_by_risk == {measure.HEURISTIC}
