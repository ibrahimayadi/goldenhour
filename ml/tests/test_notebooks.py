"""Tests for the reproducible notebook runner (goldenhour.notebooks)."""

from __future__ import annotations

from pathlib import Path

import nbformat

from goldenhour import notebooks


def _notebook(path: Path) -> Path:
    notebook = nbformat.v4.new_notebook()
    notebook.cells = [
        nbformat.v4.new_code_cell("from pathlib import Path\nprint(Path.cwd().name, 6 * 7)")
    ]
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
    path.write_text(nbformat.writes(notebook), encoding="utf-8")
    return path


def test_execute_runs_in_the_notebook_folder_and_is_reproducible(tmp_path: Path) -> None:
    folder = tmp_path / "notebooks"
    folder.mkdir()
    path = _notebook(folder / "n.ipynb")
    notebooks.execute(path)
    first = path.read_bytes()
    executed = nbformat.reads(first.decode("utf-8"), as_version=4)
    assert executed.cells[0].outputs[0]["text"] == "notebooks 42\n"
    assert "execution" not in executed.cells[0].metadata, "no timing metadata"
    assert b"\r\n" not in first, "LF line endings on every platform"
    notebooks.main([str(path)])
    assert path.read_bytes() == first, "the same inputs give the same bytes"
