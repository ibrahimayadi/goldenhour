"""Judge whether a pipeline rerun reproduces the committed outputs (issue #13, ADR-0015).

The ML pipeline workflow reruns ``dvc repro`` on Linux, while the committed outputs are usually
made on Windows. Identical bytes are the wrong test across platforms: floating-point results
differ in their last bits (different BLAS kernels and summation orders), and PNG encoders compress
the same pixels differently. So each output the rerun changed or created is judged by what it
publishes:

* JSON: the same structure and values. Two floats may differ by the tolerance of
  ``ml/configs/reproduction.yaml``; every other value (integers, strings, booleans, null) must be
  equal.
* Notebooks: the same cells and outputs, embedded PNG images compared by their pixels. The
  kernel's Python patch version (``metadata.language_info.version``) is ignored: it describes the
  machine, not the analysis, and ``.python-version`` pins only the minor version.
* PNG figures: identical pixels.
* ``dvc.lock``: listed, not judged. Its hashes of binary outputs change with the platform, and
  the repository's policy tests already check it against ``dvc.yaml``, ``params.yaml`` and git.
* Any other file, the results tables included: identical bytes.
* A committed output the rerun deleted, or a new file it created outside git's ignore rules:
  not reproduced.

Run after ``dvc repro`` with ``python -m goldenhour.reproduction``. It prints a Markdown report
for the pull-request comment and exits with status 1 if an output is not reproduced.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import yaml
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from goldenhour.params import DEFAULT_PARAMS_PATH

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "reproduction.yaml"
NOT_JUDGED = frozenset({"dvc.lock"})
"""Repository paths listed but not judged; see the module docstring."""
SHOWN_DIFFERENCES = 5
"""Differences listed per file in the report; the count gives the rest."""
PNG = "image/png"


class Tolerance(BaseModel):
    """How far a rerun's float may be from the committed one (``math.isclose``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    relative: float = Field(ge=0)
    absolute: float = Field(ge=0)


class ReproductionConfig(BaseModel):
    """``ml/configs/reproduction.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    numbers: Tolerance


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> ReproductionConfig:
    """Load and validate the reproduction settings.

    Args:
        path: The YAML file.

    Returns:
        The validated settings.
    """
    with path.open(encoding="utf-8") as handle:
        return ReproductionConfig.model_validate(yaml.safe_load(handle))


@dataclass(frozen=True)
class Verdict:
    """The judgement of one output."""

    path: str
    outcome: Literal["reproduced", "differs", "not judged"]
    detail: str


def json_differences(
    committed: Any, rerun: Any, tolerance: Tolerance, where: str = "$"
) -> tuple[list[str], float]:
    """Compare two parsed JSON documents.

    Args:
        committed: The committed document.
        rerun: The rerun's document.
        tolerance: Allowed distance between two floats.
        where: Location of these values in the document, for the messages.

    Returns:
        Every difference, as ``location: committed -> rerun``, and the largest absolute gap
        between two floats found within the tolerance.
    """
    if isinstance(committed, float) and isinstance(rerun, float):
        if committed == rerun or (math.isnan(committed) and math.isnan(rerun)):
            return [], 0.0
        if math.isclose(committed, rerun, rel_tol=tolerance.relative, abs_tol=tolerance.absolute):
            return [], abs(committed - rerun)
        return [f"{where}: {committed!r} -> {rerun!r}"], 0.0
    if isinstance(committed, dict) and isinstance(rerun, dict):
        if committed.keys() != rerun.keys():
            keys = sorted(committed.keys() ^ rerun.keys())
            return [f"{where}: keys differ: {', '.join(map(str, keys))}"], 0.0
        children = [
            json_differences(committed[key], rerun[key], tolerance, f"{where}.{key}")
            for key in committed
        ]
    elif isinstance(committed, list) and isinstance(rerun, list):
        if len(committed) != len(rerun):
            return [f"{where}: {len(committed)} items -> {len(rerun)}"], 0.0
        children = [
            json_differences(a, b, tolerance, f"{where}[{index}]")
            for index, (a, b) in enumerate(zip(committed, rerun, strict=True))
        ]
    else:
        same = type(committed) is type(rerun) and committed == rerun
        return ([] if same else [f"{where}: {committed!r} -> {rerun!r}"]), 0.0
    differences = [message for found, _ in children for message in found]
    return differences, max((gap for _, gap in children), default=0.0)


def same_pixels(committed: bytes, rerun: bytes) -> bool:
    """Whether two images decode to the same size, mode and pixels.

    Args:
        committed: The committed image file.
        rerun: The rerun's image file.

    Returns:
        True if every pixel is equal.
    """
    with Image.open(io.BytesIO(committed)) as a, Image.open(io.BytesIO(rerun)) as b:
        return a.size == b.size and a.mode == b.mode and a.tobytes() == b.tobytes()


def _notebook_parts(raw: bytes) -> tuple[Any, list[bytes]]:
    """A notebook without its kernel's patch version, and the PNG images taken out of it."""
    notebook = json.loads(raw)
    notebook.get("metadata", {}).get("language_info", {}).pop("version", None)
    images = [
        base64.b64decode("".join(output["data"].pop(PNG)))
        for cell in notebook.get("cells", [])
        for output in cell.get("outputs", [])
        if PNG in output.get("data", {})
    ]
    return notebook, images


def _verdict(path: str, found: list[str], same: str) -> Verdict:
    if found:
        shown = "; ".join(found[:SHOWN_DIFFERENCES])
        return Verdict(path, "differs", f"{len(found)} values differ: {shown}")
    return Verdict(path, "reproduced", same)


def judge(path: str, committed: bytes, rerun: bytes, tolerance: Tolerance) -> Verdict:
    """Judge one committed output against the rerun's version.

    Args:
        path: The file's repository path (POSIX).
        committed: The committed bytes.
        rerun: The rerun's bytes.
        tolerance: Allowed distance between two floats.

    Returns:
        The verdict, with a one-line detail for the report.
    """
    suffix = PurePosixPath(path).suffix
    if path in NOT_JUDGED:
        return Verdict(path, "not judged", "changed bytes")
    if suffix == ".json":
        found, gap = json_differences(json.loads(committed), json.loads(rerun), tolerance)
        return _verdict(path, found, f"floats within tolerance (largest gap {gap:.1e})")
    if suffix == ".ipynb":
        notebook_a, images_a = _notebook_parts(committed)
        notebook_b, images_b = _notebook_parts(rerun)
        found, _ = json_differences(notebook_a, notebook_b, tolerance)
        if len(images_a) != len(images_b):
            found.append(f"{len(images_a)} images -> {len(images_b)}")
        else:
            found += [
                f"image {index + 1}: different pixels"
                for index, (a, b) in enumerate(zip(images_a, images_b, strict=True))
                if not same_pixels(a, b)
            ]
        return _verdict(path, found, "same cells and outputs, images with the same pixels")
    if suffix == ".png":
        if same_pixels(committed, rerun):
            return Verdict(path, "reproduced", "same pixels, different PNG encoding")
        return Verdict(path, "differs", "different pixels")
    if committed == rerun:
        return Verdict(path, "reproduced", "same bytes")
    return Verdict(path, "differs", "different bytes")


def _git(*args: str) -> bytes:
    # A fixed git command, run in the repository, on paths that git itself listed.
    command = ["git", *args]
    return subprocess.run(command, check=True, capture_output=True, cwd=REPO_ROOT).stdout  # noqa: S603


def _listing(*args: str) -> list[str]:
    return [name for name in _git(*args).decode("utf-8").split("\0") if name]


def judge_workspace(tolerance: Tolerance) -> list[Verdict]:
    """Judge every output the rerun changed, deleted or created, against ``HEAD``.

    Args:
        tolerance: Allowed distance between two floats.

    Returns:
        One verdict per file, tracked files first.
    """
    verdicts = []
    for path in _listing("diff", "--name-only", "-z", "HEAD"):
        file = REPO_ROOT / path
        if file.is_file():
            verdicts.append(judge(path, _git("show", f"HEAD:{path}"), file.read_bytes(), tolerance))
        else:
            verdicts.append(Verdict(path, "differs", "deleted by the rerun"))
    for path in _listing("ls-files", "-z", "--others", "--exclude-standard"):
        verdicts.append(Verdict(path, "differs", "created by the rerun, not committed"))
    return verdicts


def report(verdicts: Sequence[Verdict]) -> str:
    """The Markdown report for the pull-request comment.

    Args:
        verdicts: Every judged file.

    Returns:
        The report: the outcome first, then one line per file.
    """
    if not verdicts:
        return "**Reproduced:** `dvc repro` on CI left every committed output unchanged."
    judged = [v for v in verdicts if v.outcome != "not judged"]
    failed = [v for v in judged if v.outcome == "differs"]
    if failed:
        lines = ["**Not reproduced:** the rerun on CI disagrees with these committed outputs:"]
        lines += [f"- `{v.path}`: {v.detail}" for v in failed]
    else:
        lines = [
            "**Reproduced:** the rerun on CI changed committed files, but not what they publish "
            "(`goldenhour.reproduction`, ADR-0015):"
        ]
    lines += [f"- `{v.path}`: {v.detail}" for v in judged if v.outcome == "reproduced"]
    unjudged = [f"`{v.path}`" for v in verdicts if v.outcome == "not judged"]
    if unjudged:
        lines.append(f"- Changed, not judged: {', '.join(unjudged)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: judge the workspace and print the report.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).

    Returns:
        1 if an output is not reproduced, else 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args(argv)
    verdicts = judge_workspace(load_config(args.config).numbers)
    sys.stdout.write(report(verdicts) + "\n")
    return 1 if any(v.outcome == "differs" for v in verdicts) else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
