"""Tests for judging a pipeline rerun against the committed outputs (goldenhour.reproduction)."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from PIL import Image

from goldenhour import reproduction
from goldenhour.reproduction import Tolerance, Verdict

TOLERANCE = Tolerance(relative=1e-9, absolute=1e-12)

JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=5),
    lambda inner: (
        st.lists(inner, max_size=4) | st.dictionaries(st.text(max_size=5), inner, max_size=4)
    ),
    max_leaves=20,
)


def _png(pixels: bytes, compress_level: int, size: tuple[int, int] = (2, 2)) -> bytes:
    buffer = io.BytesIO()
    Image.frombytes("RGB", size, pixels).save(buffer, format="PNG", compress_level=compress_level)
    return buffer.getvalue()


PIXELS = bytes(range(12))


@given(JSON)
def test_a_document_reproduces_itself(document: Any) -> None:
    assert reproduction.json_differences(document, document, TOLERANCE) == ([], 0.0)


def test_numbers_within_the_tolerance_reproduce_and_report_the_largest_gap() -> None:
    committed = {"a": 0.25, "b": [1.0, 2]}
    rerun = {"a": 0.25 + 1e-15, "b": [1.0, 2.0]}
    found, gap = reproduction.json_differences(committed, rerun, TOLERANCE)
    assert found == []
    assert gap == pytest.approx(1e-15, rel=0.1)


@pytest.mark.parametrize(
    ("committed", "rerun", "message"),
    [
        ({"m": {"auc": 0.5}}, {"m": {"auc": 0.5001}}, "$.m.auc: 0.5 -> 0.5001"),
        ({"a": 1, "b": 2}, {"a": 1, "c": 2}, "$: keys differ: b, c"),
        ([1, 2], [1, 2, 3], "$: 2 items -> 3"),
        ([1, "x"], [1, "y"], "$[1]: 'x' -> 'y'"),
        ({"flag": True}, {"flag": 1}, "$.flag: True -> 1"),
        ({"v": None}, {"v": 0.0}, "$.v: None -> 0.0"),
    ],
)
def test_differences_name_their_location(committed: Any, rerun: Any, message: str) -> None:
    assert reproduction.json_differences(committed, rerun, TOLERANCE)[0] == [message]


def test_the_absolute_tolerance_covers_numbers_near_zero() -> None:
    assert reproduction.json_differences(0.0, 1e-13, TOLERANCE)[0] == []
    assert reproduction.json_differences(0.0, 1e-11, TOLERANCE)[0] == ["$: 0.0 -> 1e-11"]


def test_undefined_values_reproduce_only_as_undefined() -> None:
    nan = float("nan")
    assert reproduction.json_differences({"slope": nan}, {"slope": nan}, TOLERANCE) == ([], 0.0)
    assert reproduction.json_differences(nan, 1.0, TOLERANCE)[0] == ["$: nan -> 1.0"]


def test_pixels_are_compared_not_the_encoding() -> None:
    small, large = _png(PIXELS, 9), _png(PIXELS, 0)
    assert small != large
    assert reproduction.same_pixels(small, large)
    assert not reproduction.same_pixels(small, _png(bytes(12), 9))
    assert not reproduction.same_pixels(small, _png(bytes(24), 9, size=(4, 2)))


def test_each_file_is_judged_by_what_it_publishes() -> None:
    def judge(path: str, committed: bytes, rerun: bytes) -> tuple[str, str]:
        verdict = reproduction.judge(path, committed, rerun, TOLERANCE)
        assert verdict.path == path
        return verdict.outcome, verdict.detail

    assert judge("dvc.lock", b"a", b"b") == ("not judged", "changed bytes")
    assert judge("notebooks/01.ipynb", b"{}", b"[]") == ("not judged", "changed bytes")
    near = (json.dumps({"x": 0.1}).encode(), json.dumps({"x": 0.1 + 1e-16}).encode())
    assert judge("reports/metrics/m.json", *near)[0] == "reproduced"
    far = judge("reports/metrics/m.json", b'{"x": 0.1}', b'{"x": 0.2}')
    assert far == ("differs", "1 values differ: $.x: 0.1 -> 0.2")
    assert judge("reports/figures/f.png", _png(PIXELS, 9), _png(PIXELS, 1)) == (
        "reproduced",
        "same pixels, different PNG encoding",
    )
    assert judge("reports/figures/f.png", _png(PIXELS, 9), _png(bytes(12), 9)) == (
        "differs",
        "different pixels",
    )
    assert judge("reports/tables/t.md", b"| 0.441 |", b"| 0.442 |") == ("differs", "different text")
    assert judge("reports/tables/t.md", b"same", b"same") == ("reproduced", "same bytes")
    assert judge("other.bin", b"a", b"b") == ("differs", "different bytes")


def test_a_json_report_lists_only_the_first_differences() -> None:
    committed = json.dumps(list(range(8))).encode()
    rerun = json.dumps([value + 1 for value in range(8)]).encode()
    verdict = reproduction.judge("r.json", committed, rerun, TOLERANCE)
    assert verdict.detail.startswith("8 values differ: $[0]: 0 -> 1; ")
    assert verdict.detail.count("->") == reproduction.SHOWN_DIFFERENCES


def test_the_report_states_the_outcome_first() -> None:
    assert reproduction.report([]).startswith("**Reproduced:** `dvc repro` on CI left every")
    passed = [
        Verdict("a.png", "reproduced", "same pixels, different PNG encoding"),
        Verdict("dvc.lock", "not judged", "changed bytes"),
    ]
    text = reproduction.report(passed)
    assert text.startswith("**Reproduced:** the rerun on CI changed committed files")
    assert "- `a.png`: same pixels, different PNG encoding" in text
    assert text.endswith("- Changed, not judged: `dvc.lock`")
    failed = reproduction.report([*passed, Verdict("m.json", "differs", "1 values differ")])
    assert failed.startswith("**Not reproduced:**")
    assert "- `m.json`: 1 values differ" in failed


def _git(repo: Path, *args: str) -> None:
    # A fixed git command on a temporary repository.
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)  # noqa: S603, S607


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.invalid")
    _git(tmp_path, "config", "user.name", "Test")
    _git(tmp_path, "config", "core.autocrlf", "false")
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "m.json").write_text('{"auc": 0.5}', encoding="utf-8")
    (tmp_path / "dvc.lock").write_text("a", encoding="utf-8")
    (tmp_path / "tolerance.yaml").write_text(
        "numbers:\n  relative: 1.0e-9\n  absolute: 1.0e-12\n", encoding="utf-8"
    )
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "outputs")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_main_passes_a_rerun_that_changes_only_noise(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert reproduction.main(["--config", "tolerance.yaml"]) == 0
    assert "left every committed output unchanged" in capsys.readouterr().out
    (repo / "reports" / "m.json").write_text('{"auc": 0.5000000000000001}', encoding="utf-8")
    (repo / "dvc.lock").write_text("b", encoding="utf-8")
    assert reproduction.main(["--config", "tolerance.yaml"]) == 0
    out = capsys.readouterr().out
    assert "`reports/m.json`: numbers within tolerance" in out
    assert "Changed, not judged: `dvc.lock`" in out


def test_main_fails_a_rerun_that_changes_a_number(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (repo / "reports" / "m.json").write_text('{"auc": 0.6}', encoding="utf-8")
    assert reproduction.main(["--config", "tolerance.yaml"]) == 1
    assert "`reports/m.json`: 1 values differ: $.auc: 0.5 -> 0.6" in capsys.readouterr().out


def test_main_fails_a_rerun_that_deletes_a_committed_output(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (repo / "reports" / "m.json").unlink()
    assert reproduction.main(["--config", "tolerance.yaml"]) == 1
    assert "`reports/m.json`: deleted by the rerun" in capsys.readouterr().out


def test_the_repository_tolerance_is_valid() -> None:
    config = reproduction.load_config(Path(__file__).parents[2] / "ml/configs/reproduction.yaml")
    assert config.numbers.relative >= 0
    assert config.numbers.absolute >= 0
