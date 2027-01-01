"""Only the approved model files are used (M4's condition 4, ADR-0033)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from goldenhour_api.app import create_app
from goldenhour_api.model_files import CHECKSUMS, MODEL_FOLDER, ModelFilesError, read_approved
from goldenhour_api.settings import ALLOWED_ORIGINS, Settings

API = MODEL_FOLDER.parent
NAMES = ["calibration.json", "metadata.json", "model.txt", "record.json", "thresholds.json"]


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    return Path(shutil.copytree(MODEL_FOLDER, tmp_path / "model"))


def _change_one_character(path: Path) -> None:
    content = bytearray(path.read_bytes())
    content[len(content) // 2] ^= 1
    path.write_bytes(content)


def test_the_committed_files_are_the_approved_ones() -> None:
    files = read_approved(MODEL_FOLDER)
    assert sorted(files) == NAMES
    for name, content in files.items():
        assert content == (MODEL_FOLDER / name).read_bytes()


@pytest.mark.parametrize("name", [CHECKSUMS, *NAMES])
def test_one_changed_character_means_no_api(folder: Path, name: str) -> None:
    _change_one_character(folder / name)
    with pytest.raises(ModelFilesError, match=f"{name} is not the approved file"):
        create_app(Settings(), folder)


@pytest.mark.parametrize("name", [CHECKSUMS, *NAMES])
def test_a_missing_file_means_no_api(folder: Path, name: str) -> None:
    (folder / name).unlink()
    with pytest.raises(ModelFilesError, match=f"{name} cannot be read"):
        create_app(Settings(), folder)


def test_a_changed_model_with_a_matching_checksum_is_still_refused(folder: Path) -> None:
    """The approved hash is in the code: changing everything in the folder is not enough."""
    _change_one_character(folder / "model.txt")
    checksums = json.loads((folder / CHECKSUMS).read_text(encoding="utf-8"))
    changed = hashlib.sha256((folder / "model.txt").read_bytes()).hexdigest()
    checksums["sha256"]["model.txt"] = changed
    (folder / CHECKSUMS).write_text(json.dumps(checksums, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ModelFilesError, match=f"{CHECKSUMS} is not the approved file"):
        read_approved(folder)


def test_each_file_is_read_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Otherwise a file could change between its check and its use."""
    read: list[str] = []
    original = Path.read_bytes

    def counted(path: Path) -> bytes:
        read.append(path.name)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", counted)
    create_app(Settings())
    assert sorted(read) == sorted([CHECKSUMS, *NAMES])


def _start(api: Path, **settings: str) -> subprocess.CompletedProcess[str]:
    """Import what the server runs, from a copy of the API's folder, in a new process."""
    code = "import sys, goldenhour_api.main; print(*sorted(sys.modules), file=sys.stderr)"
    return subprocess.run(  # noqa: S603 - this Python, on fixed code
        [sys.executable, "-c", code],
        cwd=api / "src",
        env=os.environ | settings,
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_server_stops_and_says_why(folder: Path) -> None:
    shutil.copytree(API / "src", folder.parent / "src")
    _change_one_character(folder / "model.txt")
    run = _start(folder.parent)
    assert run.returncode != 0
    (line,) = run.stdout.splitlines()
    log = json.loads(line)
    assert log["level"] == "CRITICAL"
    assert log["message"].startswith("the API does not start: model.txt is not the approved file")


def test_a_loose_setting_stops_the_server_too() -> None:
    run = _start(API, **{ALLOWED_ORIGINS: "*"})
    assert run.returncode != 0
    (line,) = run.stdout.splitlines()
    assert json.loads(line)["level"] == "CRITICAL"
    assert ALLOWED_ORIGINS in json.loads(line)["message"]


def test_the_server_starts_without_the_pipelines_packages() -> None:
    """Pandas, scikit-learn, SHAP and the project's own pipeline are not needed (spec section 5)."""
    run = _start(API)
    assert run.returncode == 0, run.stderr
    loaded = {module.partition(".")[0] for module in run.stderr.split()}
    assert "fastapi" in loaded
    assert not loaded & {"pandas", "sklearn", "shap", "goldenhour"}
