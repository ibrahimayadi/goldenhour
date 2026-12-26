"""The list that STOP 1 approves is made from the files themselves (issue #21)."""

from __future__ import annotations

import hashlib
import platform
from pathlib import Path

import pytest
import yaml

from goldenhour.test_run import approval, files, rehearse, score
from goldenhour.test_run.approval import FILES, MODEL_STAGES, NotApprovedError
from goldenhour.test_run.prepare import GUIDE
from run_repo import MODULE, RUN_ID
from run_world import World, write_lock


@pytest.fixture
def here(world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return world.own(tmp_path, monkeypatch)


def test_the_list_is_what_the_approval_holds(here: World) -> None:
    """With the owner's own words added, it is an approval that starts the run."""
    listed = yaml.safe_load(files.listing(here.path))
    assert listed == {
        "commit": here.repo.head(),
        "python": platform.python_version(),
        "files": {
            name: hashlib.sha256((here.path / name).read_bytes()).hexdigest() for name in FILES
        },
    }
    words = {"run_id": RUN_ID, "approved_on": "2030-01-01", "statement": "Invented."}
    here.repo.write(approval.APPROVAL_PATH, yaml.safe_dump(words | listed))
    here.repo.commit("docs: approve the run (#2)")
    assert here.repo.open().approval.run_id == RUN_ID


@pytest.mark.parametrize("name", MODEL_STAGES)
def test_a_model_that_the_pipeline_did_not_write_is_not_listed(here: World, name: str) -> None:
    path = here.path / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(NotApprovedError, match="not the file that the pipeline wrote"):
        files.listing(here.path)
    path.unlink()
    with pytest.raises(NotApprovedError, match="not the file that the pipeline wrote"):
        files.listing(here.path)


def test_a_model_that_no_stage_records_is_not_listed(here: World) -> None:
    kept = {name: stage for name, stage in MODEL_STAGES.items() if "borderline" not in name}
    write_lock(here.path, kept)
    here.repo.commit("exp: a stage less (#8)")
    with pytest.raises(NotApprovedError, match="neither git nor DVC records"):
        files.listing(here.path)
    with pytest.raises(NotApprovedError, match=r"dvc\.lock does not record"):
        files.pipeline_file(here.path, "models/lightgbm_borderline_frozen.pkl")


def test_the_guide_must_be_the_recorded_one(here: World) -> None:
    path = here.path / GUIDE
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(NotApprovedError, match=r"data/manifest\.json records"):
        files.listing(here.path)


def test_only_main_s_code_makes_the_list(here: World, monkeypatch: pytest.MonkeyPatch) -> None:
    here.repo.write(MODULE, '"""Changed."""\n')
    with pytest.raises(NotApprovedError, match="not the last commit"):
        files.listing(here.path)
    here.repo.commit("feat: not merged", merged=False)
    with pytest.raises(NotApprovedError, match="not the one GitHub's main had"):
        files.listing(here.path)
    here.repo.git("update-ref", approval.MAIN, "HEAD")
    monkeypatch.setattr(approval, "installed_packages", lambda: [("numpy", "0")])
    with pytest.raises(NotApprovedError, match="environment"):
        files.listing(here.path)


def test_the_real_lock_records_every_model_and_every_file_of_the_rehearsal() -> None:
    """The names here and in ``dvc.yaml`` cannot drift apart. No model or table is read."""
    found = files.recorded(Path(__file__).resolve().parents[2])
    tables = (score.DRIFT_FEATURES, score.DRIFT_BORDERLINE, rehearse.TOTALS, *rehearse.SAVED)
    published = tuple(path for path, _ in rehearse.PUBLISHED.values())
    assert {*MODEL_STAGES, *tables, *published} <= set(found)
