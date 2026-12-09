"""Judge whether a pipeline rerun reproduces the committed outputs (issue #13).

The ML pipeline workflow reruns ``dvc repro`` on Linux, while the committed outputs are usually
made on Windows. Identical bytes are the wrong test across platforms: floating-point results
differ in their last bits (different BLAS kernels and summation orders), and PNG encoders compress
the same pixels differently. So each committed file that the rerun changed is judged by what it
publishes:

* JSON files: the same structure and the same values, numbers within the tolerance of
  ``ml/configs/reproduction.yaml``;
* Markdown files (the results tables, rounded for publication): identical;
* PNG figures: identical pixels;
* anything else is listed but not judged: ``dvc.lock``, whose hashes of binary outputs change
  with the platform, and the notebook, which embeds the figures' PNG bytes and records the
  kernel's Python patch version.

Run after ``dvc repro`` with ``python -m goldenhour.reproduction``. It prints a Markdown report
for the pull-request comment and exits with status 1 if a judged file is not reproduced.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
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

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("ml/configs/reproduction.yaml")
NOT_JUDGED = frozenset({".ipynb", ".lock"})
"""Suffixes listed but not judged; see the module docstring."""
SHOWN_DIFFERENCES = 5
"""Differences listed per file in the report; the count gives the rest."""


class Tolerance(BaseModel):
    """How far a rerun's number may be from the committed one (``math.isclose``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    relative: float = Field(ge=0)
    absolute: float = Field(ge=0)


class ReproductionConfig(BaseModel):
    """``ml/configs/reproduction.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    numbers: Tolerance


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> ReproductionConfig:
    """Load and validate the reproduction settings."""
    with path.open(encoding="utf-8") as handle:
        return ReproductionConfig.model_validate(yaml.safe_load(handle))


@dataclass(frozen=True)
class Verdict:
    """The judgement of one changed file."""

    path: str
    outcome: Literal["reproduced", "differs", "not judged"]
    detail: str


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def json_differences(
    committed: Any, rerun: Any, tolerance: Tolerance, where: str = "$"
) -> tuple[list[str], float]:
    """Compare two parsed JSON documents.

    Args:
        committed: The committed document.
        rerun: The rerun's document.
        tolerance: Allowed distance between two numbers.
        where: Location of these values in the document, for the messages.

    Returns:
        Every difference beyond the tolerance, as ``location: committed -> rerun``, and the
        largest absolute difference between two numbers within it.
    """
    if _is_number(committed) and _is_number(rerun):
        if math.isnan(committed) and math.isnan(rerun):
            return [], 0.0
        gap = abs(float(committed) - float(rerun))
        if math.isclose(committed, rerun, rel_tol=tolerance.relative, abs_tol=tolerance.absolute):
            return [], gap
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
    """Whether two images decode to the same size, mode and pixels."""
    with Image.open(io.BytesIO(committed)) as a, Image.open(io.BytesIO(rerun)) as b:
        return a.size == b.size and a.mode == b.mode and a.tobytes() == b.tobytes()


def judge(path: str, committed: bytes, rerun: bytes, tolerance: Tolerance) -> Verdict:
    """Judge one committed file against the rerun's version, by its suffix.

    Args:
        path: The file's repository path (POSIX).
        committed: The committed bytes.
        rerun: The rerun's bytes.
        tolerance: Allowed distance between two numbers in JSON files.

    Returns:
        The verdict, with a one-line detail for the report.
    """
    suffix = PurePosixPath(path).suffix
    if suffix in NOT_JUDGED:
        return Verdict(path, "not judged", "changed bytes")
    if suffix == ".json":
        found, gap = json_differences(json.loads(committed), json.loads(rerun), tolerance)
        if found:
            shown = "; ".join(found[:SHOWN_DIFFERENCES])
            return Verdict(path, "differs", f"{len(found)} values differ: {shown}")
        return Verdict(path, "reproduced", f"numbers within tolerance (largest gap {gap:.1e})")
    if suffix == ".png":
        if same_pixels(committed, rerun):
            return Verdict(path, "reproduced", "same pixels, different PNG encoding")
        return Verdict(path, "differs", "different pixels")
    if committed == rerun:
        return Verdict(path, "reproduced", "same bytes")
    return Verdict(path, "differs", "different text" if suffix == ".md" else "different bytes")


def _git(*args: str) -> bytes:
    # A fixed git command on paths that git itself listed.
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout  # noqa: S603, S607


def changed_files() -> list[str]:
    """Tracked files whose working-tree content differs from ``HEAD``."""
    listing = _git("diff", "--name-only", "-z", "HEAD").decode("utf-8")
    return [name for name in listing.split("\0") if name]


def report(verdicts: Sequence[Verdict]) -> str:
    """The Markdown report for the pull-request comment."""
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
            "(`goldenhour.reproduction`):"
        ]
    lines += [f"- `{v.path}`: {v.detail}" for v in judged if v.outcome == "reproduced"]
    unjudged = [f"`{v.path}`" for v in verdicts if v.outcome == "not judged"]
    if unjudged:
        lines.append(f"- Changed, not judged: {', '.join(unjudged)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: judge every changed committed file and print the report.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).

    Returns:
        1 if a judged file is not reproduced, else 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tolerance = load_config(args.config).numbers
    verdicts = [
        judge(path, _git("show", f"HEAD:{path}"), Path(path).read_bytes(), tolerance)
        if Path(path).is_file()
        else Verdict(path, "differs", "deleted by the rerun")
        for path in changed_files()
    ]
    sys.stdout.write(report(verdicts) + "\n")
    return 1 if any(v.outcome == "differs" for v in verdicts) else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
