"""Tests of the copy into ``api/model/`` and of its checks (#22, ADR-0032), on invented files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from goldenhour import export
from goldenhour.export import CHECKSUMS, RECORD, STAGE, ExportError
from goldenhour.models.bundle import FILES, METADATA
from goldenhour.models.frozen_files import FrozenFileError

SOURCE = {"path": "models/lightgbm_frozen.pkl", "md5": "0" * 32}
ENTRY = {"name": "lightgbm_frozen", "model": SOURCE, "metrics": {"pr_auc": 0.5}}
OLDER = {"name": "lightgbm_frozen", "model": {**SOURCE, "md5": "1" * 32}, "status": "superseded"}
COPIED = {*FILES, RECORD, CHECKSUMS}


class Repo:
    """An invented repository with the stage's outputs, their lock and a registry."""

    def __init__(self, root: Path) -> None:
        self.source = root / "models" / "export"
        self.lock = root / "dvc.lock"
        self.registry = root / "models" / "registry.json"
        self.api = root / "api" / "model"
        self.source.mkdir(parents=True)
        for name in FILES:
            (self.source / name).write_bytes(f"the text of {name}\n".encode())
        metadata = {"model": {"source": {"stage": "validate_lightgbm", **SOURCE}}}
        (self.source / METADATA).write_text(json.dumps(metadata), encoding="utf-8")
        self.record_hashes()
        self.register([OLDER, ENTRY])

    def record_hashes(self) -> None:
        outs = [
            {
                "path": f"models/export/{name}",
                "md5": hashlib.md5(
                    (self.source / name).read_bytes(), usedforsecurity=False
                ).hexdigest(),
            }
            for name in FILES
        ]
        text = yaml.safe_dump({"stages": {STAGE: {"outs": outs}}})
        self.lock.write_text(text, encoding="utf-8")

    def register(self, entries: list[Any]) -> None:
        self.registry.write_text(json.dumps({"models": entries}), encoding="utf-8")

    def paths(self) -> dict[str, Path]:
        return {
            "source": self.source,
            "lock_path": self.lock,
            "registry_path": self.registry,
            "destination": self.api,
        }

    def export(self) -> None:
        export.export(**self.paths())

    def check(self) -> None:
        export.check(**self.paths())


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    return Repo(tmp_path)


def test_the_copy_has_the_same_bytes_and_their_checksums(repo: Repo) -> None:
    repo.export()
    assert {path.name for path in repo.api.iterdir()} == COPIED
    for name in FILES:
        assert (repo.api / name).read_bytes() == (repo.source / name).read_bytes()
    assert json.loads((repo.api / RECORD).read_text(encoding="utf-8")) == ENTRY
    checksums = json.loads((repo.api / CHECKSUMS).read_text(encoding="utf-8"))["sha256"]
    assert checksums == {
        name: hashlib.sha256((repo.api / name).read_bytes()).hexdigest()
        for name in COPIED - {CHECKSUMS}
    }
    repo.check()


def test_a_clone_without_the_stages_outputs_can_check_the_copy(repo: Repo) -> None:
    repo.export()
    for name in FILES:
        (repo.source / name).unlink()
    repo.source.rmdir()
    repo.check()


@pytest.mark.parametrize("name", FILES)
def test_a_file_the_stage_did_not_write_is_not_copied(repo: Repo, name: str) -> None:
    (repo.source / name).write_bytes((repo.source / name).read_bytes() + b" ")
    with pytest.raises(ExportError, match=r"has MD5 \w{32}, not the \w{32} that dvc\.lock records"):
        repo.export()
    assert not repo.api.exists()


def test_a_missing_file_stops_the_copy(repo: Repo) -> None:
    (repo.source / FILES[0]).unlink()
    with pytest.raises(ExportError, match="is missing: run the export_model stage first"):
        repo.export()
    assert not repo.api.exists()


def test_a_lock_without_the_stage_stops_the_copy(repo: Repo) -> None:
    repo.lock.write_text("stages: {}\n", encoding="utf-8")
    with pytest.raises(FrozenFileError, match="records no outputs"):
        repo.export()
    assert not repo.api.exists()


@pytest.mark.parametrize("entries", [[], [OLDER], [ENTRY, ENTRY]])
def test_the_registry_must_have_one_entry_for_the_model(repo: Repo, entries: list[Any]) -> None:
    repo.register(entries)
    with pytest.raises(ExportError, match="registry entries have the MD5"):
        repo.export()
    assert not repo.api.exists()


def test_a_stranger_in_the_folder_stops_the_copy(repo: Repo) -> None:
    repo.api.mkdir(parents=True)
    (repo.api / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(ExportError, match=r"files that no export wrote: \['notes\.txt'\]"):
        repo.export()
    assert [path.name for path in repo.api.iterdir()] == ["notes.txt"]


def test_a_new_export_replaces_the_old_copy(repo: Repo) -> None:
    repo.export()
    (repo.source / FILES[0]).write_bytes(b"another model\n")
    repo.record_hashes()
    with pytest.raises(ExportError, match="is not the file the export_model stage wrote"):
        repo.check()
    repo.export()
    assert (repo.api / FILES[0]).read_bytes() == b"another model\n"
    repo.check()


def test_a_copy_that_was_not_written_whole_is_noticed(
    repo: Repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    write = Path.write_bytes
    monkeypatch.setattr(Path, "write_bytes", lambda path, data: write(path, data[:-1]))
    with pytest.raises(ExportError, match="is not the exported file"):
        repo.export()


@pytest.mark.parametrize("name", sorted(COPIED))
def test_the_check_notices_a_changed_or_missing_file(repo: Repo, name: str) -> None:
    repo.export()
    path = repo.api / name
    data = path.read_bytes()
    path.write_bytes(data.replace(b"e", b"E", 1))
    with pytest.raises(ExportError, match="run `make export`"):
        repo.check()
    path.unlink()
    with pytest.raises(ExportError, match="run `make export`"):
        repo.check()
    path.write_bytes(data)
    repo.check()


def test_the_check_notices_a_file_changed_with_its_checksum(repo: Repo) -> None:
    """The checksums alone would not: whoever changes a file can change them too."""
    repo.export()
    (repo.api / FILES[0]).write_bytes(b"another model\n")
    complete = {name: (repo.api / name).read_bytes() for name in COPIED - {CHECKSUMS}}
    (repo.api / CHECKSUMS).write_bytes(export.checksums_of(complete))
    with pytest.raises(ExportError, match="is not the file the export_model stage wrote"):
        repo.check()


def test_the_check_notices_a_stranger_and_a_new_record(repo: Repo) -> None:
    repo.export()
    (repo.api / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(ExportError, match=r"notes\.txt does not belong here"):
        repo.check()
    (repo.api / "notes.txt").unlink()
    repo.register([{**ENTRY, "metrics": {"pr_auc": 0.6}}])
    with pytest.raises(ExportError, match=r"record\.json is not the exported file: run"):
        repo.check()


def test_the_command_line(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[str] = []
    monkeypatch.setattr(export, "export", lambda: called.append("export"))
    monkeypatch.setattr(export, "check", lambda: called.append("check"))
    assert export.main([]) == export.main(["--check"]) == 0
    assert called == ["export", "check"]
