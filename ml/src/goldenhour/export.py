"""Copy the exported model into ``api/model/``, with every checksum verified (#22, ADR-0032).

The API is deployed from git, which does not hold DVC's outputs. So the four files that the
``export_model`` stage wrote (:mod:`goldenhour.models.bundle`) are committed where the API reads
them. This command makes the copy, in this order, and writes nothing if one of its first two checks
fails:

1. each file is read once, and its MD5 must be the one ``dvc.lock`` records;
2. the model's published record is taken from ``models/registry.json``, whose MD5 must be that of
   the frozen model the files came from;
3. the files are written with ``checksums.json``, the SHA-256 of each, and then read back.

``--check`` compares the committed copy with ``dvc.lock``, the registry and its own checksums, and
writes nothing. The tests run it, so a copy that is stale or changed by hand fails in CI.

**What a checksum does not prove.** It shows that a file is the one that was reviewed. It does not
show that the model is right, or safe to parse, and whoever can change the files can also change
``checksums.json``. What protects that file is the pull request's review.

Run with ``python -m goldenhour.export``. It is not a DVC stage: no stage may read the registry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

from goldenhour.models.bundle import DEFAULT_DIRECTORY, FILES, METADATA
from goldenhour.models.frozen_files import recorded_md5
from goldenhour.params import DEFAULT_PARAMS_PATH

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_LOCK_PATH = REPO_ROOT / "dvc.lock"
DEFAULT_REGISTRY_PATH = REPO_ROOT / "models" / "registry.json"
DEFAULT_API_DIRECTORY = REPO_ROOT / "api" / "model"
STAGE = "export_model"
RECORD = "record.json"
"""The model's entry in the registry: its source, parameters and published metrics."""
CHECKSUMS = "checksums.json"


class ExportError(RuntimeError):
    """A file is not the one the pipeline wrote, or the committed copy is not the export."""


def _md5(data: bytes) -> str:
    # MD5 because DVC records it. The copy's own checksums are SHA-256.
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def _json(payload: Mapping[str, object]) -> bytes:
    return (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")


def verified(directory: Path, lock_path: Path) -> dict[str, bytes]:
    """The bytes of each exported file, once they have the MD5 that ``dvc.lock`` records.

    Args:
        directory: The stage's output directory, under the lock's own.
        lock_path: The pipeline's ``dvc.lock``.

    Raises:
        ExportError: If a file is missing or is not the one the stage wrote.
    """
    found = {}
    for name in FILES:
        path = directory / name
        if not path.is_file():
            raise ExportError(f"{path} is missing: run the {STAGE} stage first")
        data = path.read_bytes()
        output = (directory.resolve() / name).relative_to(lock_path.parent.resolve()).as_posix()
        if (actual := _md5(data)) != (expected := recorded_md5(lock_path, STAGE, output)):
            raise ExportError(f"{path} has MD5 {actual}, not the {expected} that dvc.lock records")
        found[name] = data
    return found


def record_of(metadata: bytes, registry_path: Path) -> bytes:
    """The registry's entry for the frozen model that the files came from, unchanged.

    Raises:
        ExportError: If the registry does not hold exactly one entry with that model's MD5.
    """
    source = json.loads(metadata)["model"]["source"]
    models = json.loads(registry_path.read_text(encoding="utf-8"))["models"]
    entries = [
        entry
        for entry in models
        if entry["model"] == {"path": source["path"], "md5": source["md5"]}
    ]
    if len(entries) != 1:
        raise ExportError(f"{len(entries)} registry entries have the MD5 {source['md5']}, not one")
    return _json(entries[0])


def checksums_of(files: Mapping[str, bytes]) -> bytes:
    """``checksums.json``: the SHA-256 of each file."""
    return _json(
        {
            "description": "SHA-256 of each file here, written by `make export` (ADR-0032).",
            "sha256": {name: hashlib.sha256(files[name]).hexdigest() for name in sorted(files)},
        }
    )


def differences(directory: Path, expected: Mapping[str, bytes]) -> list[str]:
    """What is missing from ``directory``, does not belong in it, or has other bytes."""
    found = {path.name for path in directory.iterdir()} if directory.is_dir() else set()
    problems = [f"{name} is missing" for name in sorted(set(expected) - found)]
    problems += [f"{name} does not belong here" for name in sorted(found - set(expected))]
    for name in sorted(found & set(expected)):
        if (directory / name).read_bytes() != expected[name]:
            problems.append(f"{name} is not the exported file")
    return problems


def _complete(files: Mapping[str, bytes], registry_path: Path) -> dict[str, bytes]:
    """The exported files, with the model's record and the checksums of them all."""
    complete = {**files, RECORD: record_of(files[METADATA], registry_path)}
    return {**complete, CHECKSUMS: checksums_of(complete)}


def export(
    *,
    source: Path = DEFAULT_DIRECTORY,
    lock_path: Path = DEFAULT_LOCK_PATH,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    destination: Path = DEFAULT_API_DIRECTORY,
) -> None:
    """Copy the exported files to the API, once verified, and verify the copy.

    Raises:
        ExportError: If a file is not the one the stage wrote, the destination holds something
            else (nothing is written then), or the copy does not have the same bytes.
    """
    files = _complete(verified(source, lock_path), registry_path)
    destination.mkdir(parents=True, exist_ok=True)
    if strangers := {path.name for path in destination.iterdir()} - set(files):
        raise ExportError(f"{destination} holds files that no export wrote: {sorted(strangers)}")
    for name, data in files.items():
        (destination / name).write_bytes(data)
    if problems := differences(destination, files):
        raise ExportError(f"{destination}: {'; '.join(problems)}")
    logger.info("%d files copied to %s and verified", len(files), destination)


def check(
    *,
    lock_path: Path = DEFAULT_LOCK_PATH,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    source: Path = DEFAULT_DIRECTORY,
    destination: Path = DEFAULT_API_DIRECTORY,
) -> None:
    """Check the committed copy without the stage's outputs, which a fresh clone does not have.

    Raises:
        ExportError: If the copy is not what :func:`export` would write.
    """
    output = source.resolve().relative_to(lock_path.parent.resolve()).as_posix()
    copied = {}
    for name in FILES:
        path = destination / name
        copied[name] = path.read_bytes() if path.is_file() else b""
        if _md5(copied[name]) != recorded_md5(lock_path, STAGE, f"{output}/{name}"):
            raise ExportError(f"{path} is not the file the {STAGE} stage wrote: run `make export`")
    if problems := differences(destination, _complete(copied, registry_path)):
        raise ExportError(f"{destination}: {'; '.join(problems)}: run `make export`")
    logger.info("%s is the export that dvc.lock and the registry record", destination)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (``make export``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only check the committed copy")
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if arguments.check:
        check()
    else:
        export()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
