"""Load the project's own frozen LightGBM models, only if the file is the pipeline's (ADR-0024).

Unpickling a file can run any code, and LightGBM's parser trusts the model it reads (SECURITY.md,
CVE-2026-92786). So :func:`load` reads the file once, compares its MD5 with the one ``dvc.lock``
records for the stage that wrote it, and only then unpickles those same bytes. It also refuses a
model frozen with another version of LightGBM or scikit-learn than this environment's.
"""

from __future__ import annotations

import hashlib
import pickle
from importlib.metadata import version
from pathlib import Path
from typing import Protocol

import yaml


class FrozenFileError(RuntimeError):
    """The file is not the frozen model the pipeline wrote, or cannot be used here."""


class Versioned(Protocol):
    """A frozen model that records the library versions it was fitted with."""

    @property
    def lightgbm_version(self) -> str:
        """LightGBM's version when the model was fitted."""

    @property
    def sklearn_version(self) -> str:
        """scikit-learn's version when the calibrator was fitted."""


def recorded_md5(lock_path: Path, stage: str, output: str) -> str:
    """The MD5 that ``dvc.lock`` records for ``output`` of ``stage``.

    Args:
        lock_path: The pipeline's ``dvc.lock``.
        stage: The stage that writes the output.
        output: The output's path as the lock gives it, relative to the lock's directory.

    Raises:
        FrozenFileError: If the lock does not record exactly one such output with an MD5.
    """
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    try:
        found = [out["md5"] for out in lock["stages"][stage]["outs"] if out["path"] == output]
    except (KeyError, TypeError) as error:
        raise FrozenFileError(f"{lock_path} records no outputs for the stage {stage}") from error
    if len(found) != 1 or not isinstance(found[0], str):
        raise FrozenFileError(f"{lock_path} does not record one MD5 for {output} in {stage}")
    return found[0]


def load[FrozenT: Versioned](
    path: Path, *, lock_path: Path, stage: str, kind: type[FrozenT]
) -> FrozenT:
    """The frozen model in ``path``, loaded only if ``dvc.lock`` records those bytes.

    Args:
        path: The pickled model.
        lock_path: The pipeline's ``dvc.lock``, in a directory that contains ``path``.
        stage: The stage that writes the model.
        kind: The class the file must hold.

    Raises:
        FrozenFileError: If the file is not under the lock's directory, its MD5 is not the
            recorded one (checked before it is unpickled), it holds anything but a ``kind``, or it
            was frozen with another library version.
    """
    # Only the directory is resolved: a link to DVC's cache would not be the lock's path.
    located = path.parent.resolve() / path.name
    try:
        output = located.relative_to(lock_path.parent.resolve()).as_posix()
    except ValueError as error:
        raise FrozenFileError(f"{path} is not a pipeline output of {lock_path}") from error
    expected = recorded_md5(lock_path, stage, output)
    data = path.read_bytes()
    # MD5 because DVC records it. What the check trusts is the reviewed, committed dvc.lock.
    actual = hashlib.md5(data, usedforsecurity=False).hexdigest()
    if actual != expected:
        raise FrozenFileError(
            f"{path} has MD5 {actual}, not the {expected} that {lock_path} records: it is not the "
            "file the pipeline wrote, so it is not loaded"
        )
    frozen = pickle.loads(data)  # noqa: S301 - these bytes have the MD5 dvc.lock records
    if not isinstance(frozen, kind):
        raise FrozenFileError(f"{path} does not hold a {kind.__name__}")
    fitted = {"lightgbm": frozen.lightgbm_version, "scikit-learn": frozen.sklearn_version}
    here = {package: version(package) for package in fitted}
    if fitted != here:
        raise FrozenFileError(f"{path} was frozen with {fitted}, not this environment's {here}")
    return frozen
