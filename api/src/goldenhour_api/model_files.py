"""The model's files: checked against an approved hash before anything reads them (ADR-0033).

The approved hash is in this file, and not beside the model: a change in the model's folder alone
is refused. It is the hash of ``checksums.json``, which holds the hash of every other file. The
check shows that the files are the reviewed ones. It does not show that the model is right, nor
that its text is safe to parse, and it does not stop someone who can change this code too.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

MODEL_FOLDER = Path(__file__).resolve().parents[2] / "model"
CHECKSUMS = "checksums.json"
# Changed by hand, in the reviewed pull request that changes the model's files. `make export` never
# writes it.
APPROVED_CHECKSUMS_SHA256 = "3345be5dc09f9b5f7629b659f1dfe1c7b7de9e9ad65decae0957f5dced64e555"


class ModelFilesError(RuntimeError):
    """A model file is missing, or is not the approved one."""


def read_approved(folder: Path) -> dict[str, bytes]:
    """Read every file of the model, and return them only if all are the approved ones.

    Each file is read once, and what is returned is the very content that was checked. A file that
    changes on disk afterwards changes nothing.

    Args:
        folder: The folder that `make export` wrote.

    Returns:
        Each file's content by its name, without ``checksums.json``.

    Raises:
        ModelFilesError: If a file is missing or differs.
    """
    checksums = _read(folder / CHECKSUMS, APPROVED_CHECKSUMS_SHA256)
    expected: dict[str, str] = json.loads(checksums)["sha256"]
    return {name: _read(folder / name, sha256) for name, sha256 in expected.items()}


def _read(path: Path, sha256: str) -> bytes:
    try:
        content = path.read_bytes()
    except OSError as error:
        raise ModelFilesError(f"{path.name} cannot be read") from error
    found = hashlib.sha256(content).hexdigest()
    if found != sha256:
        raise ModelFilesError(f"{path.name} is not the approved file: its SHA-256 is {found}")
    return content
