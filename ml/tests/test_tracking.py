"""Tests for the local MLflow logging of the registry (ADR-0020), on a temporary SQLite store."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from mlflow import MlflowClient

from goldenhour import tracking
from goldenhour.tracking import TrackingError

MODEL_BYTES = b"a synthetic model file"
CURRENT = hashlib.md5(MODEL_BYTES, usedforsecurity=False).hexdigest()
OLD = "f" * 32
COMMIT = "c" * 40
RECORDS = {
    "reports/metrics/lightgbm.json": '{\n  "chosen": "unweighted"\n}\n',
    "reports/metrics/lightgbm_tuning.json": '{"trials": 100}',
    "reports/metrics/baselines.json": '{"models": {}}',
}
# Every variable MLflow 3.18 reads to decide it runs in CI or under pytest, which turns its
# telemetry off by itself (mlflow/telemetry/utils.py).
CI_VARIABLES = (
    "PYTEST_CURRENT_TEST",
    "GITHUB_ACTIONS",
    "CI",
    "CIRCLECI",
    "GITLAB_CI",
    "JENKINS_URL",
    "TRAVIS",
    "TF_BUILD",
    "BITBUCKET_BUILD_NUMBER",
    "CODEBUILD_BUILD_ARN",
    "BUILDKITE",
    "TEAMCITY_VERSION",
    "CLOUD_RUN_EXECUTION",
    "RUNBOT_HOST_URL",
    "RUNBOT_BUILD_NAME",
    "RUNBOT_WORKER_ID",
)


def _item(name: str, md5: str, status: str, record: str) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "stage": f"stage_{name}",
        "model": {"path": f"models/{name}.pkl", "md5": md5},
        "data": {"path": "data/features/collisions.parquet", "md5": "d0"},
        "source": {"commit": COMMIT, "pull_request": 7},
        "params": {"fixed": {"objective": "binary"}, "seed": 0},
        "metrics": {
            "record": record,
            "validation": {"pr_auc": 0.47, "calibrated": False},
            "test": None,
        },
    }


@pytest.fixture(scope="session")
def template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A store whose database MLflow has already created, copied by each test."""
    store = tmp_path_factory.mktemp("template")
    MlflowClient(tracking.tracking_uri(store)).search_experiments()
    return store / "mlflow.db"


@pytest.fixture
def store(tmp_path: Path, template: Path) -> Path:
    path = tmp_path / "mlruns"
    path.mkdir()
    shutil.copyfile(template, path / "mlflow.db")
    return path


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    (root / "models").mkdir(parents=True)
    (root / "models" / "lightgbm.pkl").write_bytes(MODEL_BYTES)

    def reader_at(repo: Path, commit: str) -> Callable[[str], str]:
        assert (repo, commit) == (root, COMMIT)
        return lambda path: RECORDS[path]

    monkeypatch.setattr(tracking, "reader_at", reader_at)
    return root


def _registry() -> dict[str, Any]:
    return {
        "models": [
            # An earlier version whose file the workspace no longer holds.
            _item("lightgbm", OLD, "superseded", "reports/metrics/lightgbm.json"),
            _item("lightgbm", CURRENT, "candidate", "reports/metrics/lightgbm.json"),
        ]
    }


def _runs(store: Path) -> list[Any]:
    client = MlflowClient(tracking.tracking_uri(store))
    experiment = client.get_experiment_by_name(tracking.EXPERIMENT)
    assert experiment is not None
    return list(
        client.search_runs([experiment.experiment_id], order_by=["tags.model_md5", "start_time"])
    )


def _telemetry_client(tmp_path: Path, script: str) -> str:
    """Run ``script`` outside CI, with a throwaway profile and no way out to the network."""
    env = {key: value for key, value in os.environ.items() if key not in CI_VARIABLES}
    for key in ("MLFLOW_DISABLE_TELEMETRY", "DO_NOT_TRACK", "NO_PROXY", "no_proxy"):
        env.pop(key, None)
    dead = "http://127.0.0.1:9"
    profile = str(tmp_path / "profile")
    env.update(
        HTTP_PROXY=dead,
        HTTPS_PROXY=dead,
        http_proxy=dead,
        https_proxy=dead,
        APPDATA=profile,
        XDG_CONFIG_HOME=profile,
        HOME=profile,
        MLFLOW_DISABLE_AGENT_HINT="1",
    )
    script += "\nfrom mlflow.telemetry import get_telemetry_client\n"
    script += "print(type(get_telemetry_client()).__name__)\n"
    # A fixed interpreter and script, written by this test.
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    return result.stdout.strip().splitlines()[-1]


def test_importing_tracking_starts_no_telemetry_client(tmp_path: Path) -> None:
    assert _telemetry_client(tmp_path, "import goldenhour.tracking") == "NoneType"
    # The control: the same process, importing MLflow first, does start one, so the
    # assertion above can fail.
    assert _telemetry_client(tmp_path, "import mlflow") == "TelemetryClient"


def test_each_version_is_logged_once_with_its_registry_fields(repo: Path, store: Path) -> None:
    registry = _registry()

    first = tracking.log_registry(registry, repo=repo, store=store)
    again = tracking.log_registry(registry, repo=repo, store=store)

    assert len(first) == 2
    assert again == []
    current, old = _runs(store)
    assert current.data.tags["model_md5"] == CURRENT
    assert current.data.params == {"fixed.objective": "binary", "seed": "0"}
    # Booleans are not metrics.
    assert current.data.metrics == {"pr_auc": 0.47}
    expected_tags = {
        "name": "lightgbm",
        "status": "candidate",
        "stage": "stage_lightgbm",
        "model_path": "models/lightgbm.pkl",
        "data_md5": "d0",
        "source_commit": COMMIT,
        "pull_request": "7",
        "model_file": "logged",
    }
    assert expected_tags.items() <= current.data.tags.items()
    assert old.data.tags["model_file"] == "absent"
    assert old.data.tags["status"] == "superseded"


def test_a_run_holds_the_model_and_its_records_as_git_holds_them(repo: Path, store: Path) -> None:
    tracking.log_registry(_registry(), repo=repo, store=store)
    client = MlflowClient(tracking.tracking_uri(store))
    current, old = _runs(store)

    def listed(run_id: str, path: str) -> list[str]:
        return [artifact.path for artifact in client.list_artifacts(run_id, path)]

    records = ["records/lightgbm.json", "records/lightgbm_tuning.json"]
    assert listed(current.info.run_id, "model") == ["model/lightgbm.pkl"]
    assert listed(current.info.run_id, "records") == records
    assert listed(old.info.run_id, "model") == []
    downloaded = Path(client.download_artifacts(current.info.run_id, "model/lightgbm.pkl"))
    assert downloaded.read_bytes() == MODEL_BYTES
    record = client.download_artifacts(current.info.run_id, "records/lightgbm.json")
    # Byte for byte, LF line endings included, on every system.
    assert Path(record).read_bytes() == RECORDS["reports/metrics/lightgbm.json"].encode()
    assert (store / "mlflow.db").is_file()


def test_a_promotion_updates_the_status_without_a_new_run(repo: Path, store: Path) -> None:
    registry = _registry()
    tracking.log_registry(registry, repo=repo, store=store)
    registry["models"][1]["status"] = "frozen"

    assert tracking.log_registry(registry, repo=repo, store=store) == []
    current, _ = _runs(store)
    assert current.data.tags["status"] == "frozen"


def test_another_file_for_a_current_version_is_refused(repo: Path, store: Path) -> None:
    (repo / "models" / "lightgbm.pkl").write_bytes(b"another version")

    with pytest.raises(TrackingError, match="is not the registered version"):
        tracking.log_registry(_registry(), repo=repo, store=store)
    # The superseded version, first in the registry, was logged; the refused one was not.
    assert [run.data.tags["model_md5"] for run in _runs(store)] == [OLD]


def test_a_missing_record_starts_no_run(repo: Path, store: Path) -> None:
    item = _item("lightgbm", CURRENT, "candidate", "reports/metrics/missing.json")

    with pytest.raises(KeyError, match="missing"):
        tracking.log_registry({"models": [item]}, repo=repo, store=store)
    assert _runs(store) == []


def test_a_failed_run_is_marked_and_logged_again(
    repo: Path, store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = {"models": [_registry()["models"][1]]}

    def broken(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(MlflowClient, "log_artifact", broken)
        with pytest.raises(OSError, match="disk full"):
            tracking.log_registry(registry, repo=repo, store=store)
    logged = tracking.log_registry(registry, repo=repo, store=store)

    failed, finished = _runs(store)
    assert failed.info.status == "FAILED"
    assert finished.info.status == "FINISHED"
    assert logged == [finished.info.run_id]


@pytest.mark.parametrize(
    ("name", "md5"), [("light' OR 1=1", CURRENT), ("lightgbm", "m1"), ("lightgbm", "F" * 32)]
)
def test_an_entry_unlike_the_registrys_is_refused(
    repo: Path, store: Path, name: str, md5: str
) -> None:
    item = _item(name, md5, "candidate", "reports/metrics/lightgbm.json")

    with pytest.raises(TrackingError, match="not a registered version"):
        tracking.log_registry({"models": [item]}, repo=repo, store=store)


def test_a_record_without_extras_is_logged_alone(repo: Path, store: Path) -> None:
    item = _item("baselines", "b" * 32, "superseded", "reports/metrics/baselines.json")
    tracking.log_registry({"models": [item]}, repo=repo, store=store)
    client = MlflowClient(tracking.tracking_uri(store))
    (run,) = _runs(store)

    assert [a.path for a in client.list_artifacts(run.info.run_id, "records")] == [
        "records/baselines.json"
    ]


def test_flatten_keys_nested_leaves_by_their_path() -> None:
    nested = {"a": {"b": 1, "c": {"d": "x"}}, "e": None}

    assert tracking.flatten(nested) == {"a.b": 1, "a.c.d": "x", "e": None}


def test_file_md5_is_dvcs_hash_of_the_file(tmp_path: Path) -> None:
    path = tmp_path / "file.bin"
    path.write_bytes(MODEL_BYTES * 100_000)

    expected = hashlib.md5(MODEL_BYTES * 100_000, usedforsecurity=False).hexdigest()
    assert tracking.file_md5(path) == expected


def test_main_logs_the_committed_registry_to_the_given_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"models": []}), encoding="utf-8")
    calls: list[tuple[Any, Path, Path]] = []
    monkeypatch.setattr(tracking, "DEFAULT_REGISTRY_PATH", path)

    def log_registry(registry: Any, *, repo: Path, store: Path) -> list[str]:
        calls.append((registry, repo, store))
        return []

    monkeypatch.setattr(tracking, "log_registry", log_registry)

    assert tracking.main(["--store", str(tmp_path / "store")]) == 0
    assert calls == [({"models": []}, tracking.REPO_ROOT, tmp_path / "store")]
