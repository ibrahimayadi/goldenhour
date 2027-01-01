"""The model committed for the API is the frozen one, and gives its answers (#22, ADR-0032).

``make export`` writes ``api/model/``. These tests need only what git holds, so they run on every
pull request. They read the files as the API will: without pandas, scikit-learn or project code.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import pytest
import yaml

from goldenhour import export
from goldenhour.features import allowlist
from goldenhour.reproduction import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL = REPO_ROOT / "api" / "model"
ANSWERS = REPO_ROOT / "reports" / "metrics" / "lightgbm_export.json"
# The model the owner approved for publication (ADR-0032). Another model needs a new approval,
# so this value is changed by hand, and never by `make export`.
APPROVED_SHA256 = "50202351f29d24af3aef47b153a774345cf438582f8669181255799b2461b797"
# The frozen model it was exported from, in dvc.lock and the registry (ADR-0021).
FROZEN_MD5 = "a1137f3855897fd723dbf45e70cc2b79"


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _approved_text() -> str:
    """The model's text, only if it is the approved one: LightGBM's parser trusts what it reads."""
    data = (MODEL / "model.txt").read_bytes()
    assert hashlib.sha256(data).hexdigest() == APPROVED_SHA256
    return data.decode("ascii")


def test_the_copy_is_what_the_pipeline_exported() -> None:
    export.check()


def test_the_model_is_the_one_approved_for_publication() -> None:
    assert _approved_text().startswith("tree\n")
    assert _json(MODEL / "metadata.json")["model"]["source"]["md5"] == FROZEN_MD5


def test_the_models_inputs_are_the_allowed_features() -> None:
    """The API refuses any other input, so what this test allows is all that can reach the model."""
    names = [feature["name"] for feature in _json(MODEL / "metadata.json")["features"]]
    allowed = allowlist.load_allowlist()
    assert list(allowlist.enforce(names, allowed)) == names
    assert set(names) == set(allowed.permitted())


def test_the_api_takes_the_places_that_the_pipeline_takes() -> None:
    """The API cannot read the pipeline's contracts, so its limits are a copy."""
    path = REPO_ROOT / "ml" / "configs" / "contracts.yaml"
    ranges = yaml.safe_load(path.read_text(encoding="utf-8"))["float_ranges"]["collision"]
    tree = ast.parse((MODEL.parent / "src" / "goldenhour_api" / "call.py").read_text("utf-8"))
    constants = {
        ast.unparse(node.targets[0]): node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
    }
    for name, axis in (("LATITUDES", "latitude"), ("LONGITUDES", "longitude")):
        limits = ast.literal_eval(constants[name])
        assert limits == (ranges[axis]["min"], ranges[axis]["max"])


def test_the_thresholds_and_the_calibration_are_the_registered_ones() -> None:
    params = _json(MODEL / "record.json")["params"]
    seed = str(params["primary_seed"])
    assert params["calibrators"][seed] == _json(MODEL / "calibration.json")["method"]
    assert _json(MODEL / "thresholds.json")["levels"] == [
        {
            "level": level,
            "at_or_above": params["thresholds"][seed][budget]["score"],
            "alert_budget": int(budget),
        }
        for level, budget in params["priority_levels"].items()
    ]


def test_the_committed_files_give_the_frozen_models_answers() -> None:
    """The answers come from the frozen model itself, through the gate (the export_model stage)."""
    payload = _json(ANSWERS)
    features = _json(MODEL / "metadata.json")["features"]
    columns = []
    for feature in features:
        values = payload["inputs"][feature["name"]]
        if feature["kind"] == "categorical":
            values = [feature["codes"].index(value) for value in values]
        columns.append([np.nan if value is None else float(value) for value in values])
    matrix = np.array(columns, dtype=np.float64).T
    booster = lightgbm.Booster(model_str=_approved_text())
    before = np.asarray(booster.predict(matrix))
    contributions = np.asarray(booster.predict(matrix, pred_contrib=True))
    platt = _json(MODEL / "calibration.json")
    clipped = np.clip(before, platt["epsilon"], 1 - platt["epsilon"])
    risk = 1 / (1 + np.exp(-platt["intercept"] - platt["slope"] * np.log(clipped / (1 - clipped))))
    rule = _json(MODEL / "thresholds.json")
    levels = [
        next((x["level"] for x in rule["levels"] if r >= x["at_or_above"]), rule["otherwise"])
        for r in risk
    ]

    answers = payload["answers"]
    tolerance = load_config().numbers
    close = {"rel": tolerance.relative, "abs": tolerance.absolute}
    assert before == pytest.approx(answers["risk_before_calibration"], **close)
    assert risk == pytest.approx(answers["risk"], **close)
    assert levels == answers["level"]
    assert contributions[:, -1] == pytest.approx(answers["base"], **close)
    for place, feature in enumerate(features):
        expected = answers["contributions"][feature["name"]]
        assert contributions[:, place] == pytest.approx(expected, **close), feature["name"]


def test_the_metadatas_dates_give_the_invented_calls_reporting_system() -> None:
    """By the rule that the metadata itself states for the API."""
    metadata = _json(MODEL / "metadata.json")
    inputs = _json(ANSWERS)["inputs"]
    (year,) = metadata["years"]["calibration_and_thresholds"]
    count = len(_json(REPO_ROOT / "reports" / "metrics" / "lightgbm_calls.json")["calls"])
    for place in range(count):
        start = metadata["injury_based_reporting_from"][inputs["police_force"][place]]
        first_day = f"{year}-{int(inputs['month'][place]):02d}-01"
        expected = start is not None and first_day >= start
        assert inputs["reporting_regime"][place] is expected


def test_the_invented_calls_have_their_published_answers() -> None:
    """The export's answers and the published explanations (ADR-0024) come from two stages."""
    published = _json(REPO_ROOT / "reports" / "metrics" / "lightgbm_calls.json")["calls"]
    payload = _json(ANSWERS)
    for place, (name, call) in enumerate(published.items()):
        assert payload["calls"][place] == name
        assert payload["answers"]["risk"][place] == pytest.approx(call["risk"], rel=1e-9)
        assert payload["answers"]["level"][place] == call["level"]


def test_the_model_is_the_only_large_file_git_accepts() -> None:
    config = yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    hooks = {hook["id"]: hook for repo in config["repos"] for hook in repo["hooks"]}
    large = hooks["check-added-large-files"]
    assert large["args"] == ["--maxkb=500"]
    assert large["exclude"] == r"^api/model/model\.txt$"


def test_the_model_holds_no_path_address_or_secret() -> None:
    """The privacy check of ADR-0032: numbers, the inputs' names and their public codes."""
    text = _approved_text()
    for word in ("\\", "@", "http", "Users", "home", ".csv", ".parquet", "token", "password"):
        assert word not in text, word
    header, _, rest = text.partition("\nTree=0\n")
    trees, _, _ = rest.partition("\nend of trees\n")
    for line in trees.splitlines():
        _, _, values = line.partition("=")
        assert not set(values) - set("0123456789+-.e infa"), line[:80]
    assert "data" not in header
