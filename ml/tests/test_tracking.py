"""Tests for the local MLflow logging of the registry (ADR-0020), on a temporary SQLite store."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from mlflow import MlflowClient
from mlflow.telemetry.utils import is_telemetry_disabled

from goldenhour import tracking
from goldenhour.tracking import TrackingError

MODEL_BYTES = b"a synthetic model file"
RECORDS = {
    "reports/metrics/lightgbm.json": '{"chosen": "unweighted"}',
    "reports/metrics/lightgbm_tuning.json": '{"trials": 100}',
    "reports/metrics/baselines.json": '{"models": {}}',
}


def _item(name: str, md5: str, status: str, record: str) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "stage": f"stage_{name}",
        "model": {"path": f"models/{name}.pkl", "md5": md5},
        "data": {"path": "data/features/collisions.parquet", "md5": "d0"},
        "source": {"commit": f"commit-{md5}", "pull_request": 7},
        "params": {"fixed": {"objective": "binary"}, "seed": 0},
        "metrics": {
            "record": record,
            "validation": {"pr_auc": 0.47, "calibrated": False},
            "test": None,
        },
    }


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    (root / "models").mkdir(parents=True)
    (root / "models" / "lightgbm.pkl").write_bytes(MODEL_BYTES)

    def reader_at(repo: Path, commit: str) -> Callable[[str], str]:
        assert repo == root
        return lambda path: RECORDS[path]

    monkeypatch.setattr(tracking, "reader_at", reader_at)
    return root


def _registry() -> dict[str, Any]:
    md5 = hashlib.md5(MODEL_BYTES, usedforsecurity=False).hexdigest()
    return {
        "models": [
            # An earlier version whose file the workspace no longer holds.
            _item("lightgbm", "old", "superseded", "reports/metrics/lightgbm.json"),
            _item("lightgbm", md5, "candidate", "reports/metrics/lightgbm.json"),
        ]
    }


def _runs(store: Path) -> list[Any]:
    client = MlflowClient(tracking.tracking_uri(store))
    experiment = client.get_experiment_by_name(tracking.EXPERIMENT)
    assert experiment is not None
    return list(client.search_runs([experiment.experiment_id], order_by=["tags.model_md5"]))


def test_mlflow_telemetry_is_switched_off() -> None:
    assert os.environ["MLFLOW_DISABLE_TELEMETRY"] == "true"
    assert is_telemetry_disabled()


def test_each_version_is_logged_once_with_its_registry_fields(repo: Path, tmp_path: Path) -> None:
    store = tmp_path / "mlruns"
    registry = _registry()

    first = tracking.log_registry(registry, repo=repo, store=store)
    again = tracking.log_registry(registry, repo=repo, store=store)

    assert len(first) == 2
    assert again == []
    current, old = _runs(store)
    assert current.data.tags["model_md5"] == registry["models"][1]["model"]["md5"]
    assert current.data.params == {"fixed.objective": "binary", "seed": "0"}
    # Booleans are not metrics.
    assert current.data.metrics == {"pr_auc": 0.47}
    expected_tags = {
        "name": "lightgbm",
        "status": "candidate",
        "stage": "stage_lightgbm",
        "model_path": "models/lightgbm.pkl",
        "data_md5": "d0",
        "pull_request": "7",
        "model_file": "logged",
    }
    assert expected_tags.items() <= current.data.tags.items()
    assert current.data.tags["source_commit"].startswith("commit-")
    assert old.data.tags["model_file"] == "absent"
    assert old.data.tags["status"] == "superseded"


def test_a_run_holds_the_model_and_its_records(repo: Path, tmp_path: Path) -> None:
    store = tmp_path / "mlruns"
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
    tuning = client.download_artifacts(current.info.run_id, "records/lightgbm_tuning.json")
    assert json.loads(Path(tuning).read_text(encoding="utf-8")) == {"trials": 100}
    assert (store / "mlflow.db").is_file()


def test_a_promotion_updates_the_status_without_a_new_run(repo: Path, tmp_path: Path) -> None:
    store = tmp_path / "mlruns"
    registry = _registry()
    tracking.log_registry(registry, repo=repo, store=store)
    registry["models"][1]["status"] = "frozen"

    assert tracking.log_registry(registry, repo=repo, store=store) == []
    current, _ = _runs(store)
    assert current.data.tags["status"] == "frozen"


def test_another_file_for_a_current_version_is_refused(repo: Path, tmp_path: Path) -> None:
    store = tmp_path / "mlruns"
    (repo / "models" / "lightgbm.pkl").write_bytes(b"another version")

    with pytest.raises(TrackingError, match="is not the registered version"):
        tracking.log_registry(_registry(), repo=repo, store=store)
    # The superseded version, first in the registry, was logged; the refused one was not.
    assert [run.data.tags["model_md5"] for run in _runs(store)] == ["old"]


def test_a_record_without_extras_is_logged_alone(repo: Path, tmp_path: Path) -> None:
    store = tmp_path / "mlruns"
    item = _item("baselines", "b1", "superseded", "reports/metrics/baselines.json")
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
