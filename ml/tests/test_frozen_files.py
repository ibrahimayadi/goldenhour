"""Tests of the frozen models' loader: only the pipeline's own bytes are unpickled (ADR-0024)."""

from __future__ import annotations

import hashlib
import os
import pickle
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest
import yaml

from goldenhour.models import frozen_files
from goldenhour.models.frozen_files import FrozenFileError

STAGE = "validate_lightgbm"


@dataclass(frozen=True)
class Model:
    """Stands for a frozen model: it records the versions it was fitted with."""

    name: str
    lightgbm_version: str = version("lightgbm")
    sklearn_version: str = version("scikit-learn")


@dataclass(frozen=True)
class Other(Model):
    """Another kind of frozen model."""


class Bomb:
    """Unpickling it makes a directory, so a test can see whether the file was unpickled."""

    def __init__(self, trace: Path) -> None:
        self.trace = trace

    def __reduce__(self) -> tuple[Any, ...]:
        return os.mkdir, (str(self.trace),)


def _write(directory: Path, content: object) -> Path:
    path = directory / "models" / "model.pkl"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(pickle.dumps(content))
    return path


def _vouch(path: Path, *, stage: str = STAGE) -> Path:
    """A ``dvc.lock`` that records the file, as DVC writes it after the stage."""
    md5 = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
    outs = [
        {"path": "reports/other.json", "md5": "0" * 32},
        {"path": "models/model.pkl", "md5": md5},
    ]
    lock = path.parent.parent / "dvc.lock"
    lock.write_text(yaml.safe_dump({"stages": {stage: {"outs": outs}}}), encoding="utf-8")
    return lock


def _load(path: Path, lock: Path, kind: type[Any] = Model) -> Any:
    return frozen_files.load(path, lock_path=lock, stage=STAGE, kind=kind)


def test_the_pipelines_own_file_is_loaded(tmp_path: Path) -> None:
    path = _write(tmp_path, Model("frozen"))
    assert _load(path, _vouch(path)) == Model("frozen")


def test_a_file_with_another_hash_is_not_unpickled(tmp_path: Path) -> None:
    lock = _vouch(_write(tmp_path, Model("frozen")))
    trace = tmp_path / "unpickled"
    path = _write(tmp_path, Bomb(trace))
    with pytest.raises(FrozenFileError, match="not the file the pipeline wrote"):
        _load(path, lock)
    assert not trace.exists()
    # The same file does run code once the lock vouches for it: the check is what stops it.
    with pytest.raises(FrozenFileError, match="does not hold a Model"):
        _load(path, _vouch(path))
    assert trace.is_dir()


def test_a_file_recorded_for_another_stage_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path, Model("frozen"))
    with pytest.raises(FrozenFileError, match=f"no outputs for the stage {STAGE}"):
        _load(path, _vouch(path, stage="refit_lightgbm"))


@pytest.mark.parametrize(
    "outs",
    [
        [],
        [{"path": "models/other.pkl", "md5": "0" * 32}],
        [{"path": "models/model.pkl", "md5": None}],
        [{"path": "models/model.pkl", "md5": "0" * 32}] * 2,
    ],
)
def test_a_lock_without_one_md5_for_the_file_is_refused(
    tmp_path: Path, outs: list[dict[str, Any]]
) -> None:
    path = _write(tmp_path, Model("frozen"))
    lock = tmp_path / "dvc.lock"
    lock.write_text(yaml.safe_dump({"stages": {STAGE: {"outs": outs}}}), encoding="utf-8")
    with pytest.raises(FrozenFileError, match="does not record one MD5"):
        _load(path, lock)


@pytest.mark.parametrize("content", ["", "stages: {}", "stages: {validate_lightgbm: {}}"])
def test_a_lock_without_the_stages_outputs_is_refused(tmp_path: Path, content: str) -> None:
    path = _write(tmp_path, Model("frozen"))
    lock = tmp_path / "dvc.lock"
    lock.write_text(content, encoding="utf-8")
    with pytest.raises(FrozenFileError, match="records no outputs"):
        _load(path, lock)


def test_a_file_outside_the_pipeline_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path, Model("frozen"))
    lock = _vouch(path)
    elsewhere = tmp_path / "repo" / "dvc.lock"
    elsewhere.parent.mkdir()
    lock.rename(elsewhere)
    with pytest.raises(FrozenFileError, match="is not a pipeline output"):
        _load(path, elsewhere)


def test_another_kind_of_model_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path, Model("frozen"))
    with pytest.raises(FrozenFileError, match="does not hold a Other"):
        _load(path, _vouch(path), Other)


@pytest.mark.parametrize("package", ["lightgbm_version", "sklearn_version"])
def test_a_model_of_another_library_version_is_refused(tmp_path: Path, package: str) -> None:
    path = _write(tmp_path, Model("frozen", **{package: "0.0.1"}))
    with pytest.raises(FrozenFileError, match="was frozen with"):
        _load(path, _vouch(path))
