"""Execute a notebook reproducibly, for the DVC ``eda`` stage.

``jupyter nbconvert --execute`` records per-cell execution timestamps and, on Windows, writes CRLF
line endings, so every run changes the file and ``dvc.lock``. This runs the notebook in its own
folder, without timing metadata, and writes it back with LF line endings: the same inputs give
the same bytes.

Run with ``python -m goldenhour.notebooks notebooks/01_eda.ipynb``.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import nbformat
from nbclient import NotebookClient

logger = logging.getLogger(__name__)
NOTEBOOK_VERSION = 4


def execute(path: Path) -> None:
    """Execute every cell of the notebook at ``path`` and save it in place.

    Args:
        path: The notebook. Its cells run with the notebook's folder as working directory.

    Raises:
        nbclient.exceptions.CellExecutionError: If a cell fails; the file is left unchanged.
    """
    # nbformat ships no type hints.
    notebook = nbformat.read(path, as_version=NOTEBOOK_VERSION)  # type: ignore[no-untyped-call]
    client = NotebookClient(
        notebook,
        record_timing=False,
        resources={"metadata": {"path": str(path.parent)}},
    )
    client.execute()
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        nbformat.write(notebook, handle)  # type: ignore[no-untyped-call]
    logger.info("Executed %s", path)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    execute(args.notebook)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
