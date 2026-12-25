"""Tests for the fatal-only model's search (issue #19, ADR-0026), on synthetic data only."""

from __future__ import annotations

import ast
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from goldenhour.evaluation.validation import LABEL
from goldenhour.features.allowlist import load_allowlist
from goldenhour.models import baselines, fatal_tuning, tuning
from goldenhour.models.boosting import load_config
from goldenhour.params import load_params

ROOT = Path(__file__).resolve().parents[2]
MODULE = "ml/src/goldenhour/models/fatal_tuning.py"
STAGE = "tune_fatal_lightgbm"

BASE = load_params()
TRIALS = 3
# A patience short enough to end these fits before their last round, so that it matters.
PATIENCE = 5
PARAMS = BASE.model_copy(
    update={
        "tuning": BASE.tuning.model_copy(
            update={"optuna_trials": TRIALS, "early_stopping_rounds": PATIENCE}
        )
    }
)
CONFIG = load_config().model_copy(update={"max_rounds": 40})
ALLOWLIST = load_allowlist()
SMALL = ALLOWLIST.model_copy(
    update={
        "features": tuple(
            feature
            for feature in ALLOWLIST.features
            if feature.name in baselines.HEURISTIC_FEATURES
        )
    }
)
SPLITS = BASE.splits
INNER = [*SPLITS.inner_train_years, *SPLITS.inner_validation_years]
# Every year of the project, the validation, test and drift years included: the stage must read
# only the inner split's.
ALL_YEARS = sorted({*INNER, *SPLITS.validation_years, *SPLITS.test_years, *SPLITS.drift_years})
ROWS_PER_YEAR = 600


def _table() -> pd.DataFrame:
    """KSI collisions follow pedestrians, and the fatal ones among them follow speed, so a search
    on the wrong label finds other scores."""
    generator = np.random.default_rng(0)
    frames = []
    for year in ALL_YEARS:
        pedestrian = generator.random(ROWS_PER_YEAR) < 0.3
        speed = generator.choice([20.0, 30.0, 60.0, 70.0, np.nan], ROWS_PER_YEAR)
        ksi = generator.random(ROWS_PER_YEAR) < np.where(pedestrian, 0.6, 0.2)
        fatal = ksi & (generator.random(ROWS_PER_YEAR) < np.where(speed >= 60.0, 0.4, 0.05))
        frames.append(
            pd.DataFrame(
                {
                    "collision_index": [f"{year}{n:09d}" for n in range(ROWS_PER_YEAR)],
                    "collision_year": year,
                    "ksi": ksi,
                    "fatal": fatal,
                    "ksi_adjusted": np.where(fatal, 1.0, 0.3),
                    "pedestrian_casualty": pedestrian,
                    "motorcycle_involved": generator.random(ROWS_PER_YEAR) < 0.1,
                    "speed_limit": speed,
                    "light_conditions": pd.Series(
                        generator.choice(["1", "4", "6", "-1"], ROWS_PER_YEAR), dtype="string"
                    ),
                }
            )
        )
    return pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=0)


TABLE = _table()


def _run(directory: Path) -> tuple[dict[str, Any], Path]:
    features = directory / "features.parquet"
    TABLE.to_parquet(features, index=False)
    path = directory / "fatal_tuning.json"
    payload = fatal_tuning.run(
        features, params=PARAMS, allowlist=SMALL, config=CONFIG, tuning_path=path
    )
    return payload, path


@pytest.fixture(scope="module")
def stage(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    return _run(tmp_path_factory.mktemp("fatal"))


# The label


def test_the_rows_carry_fatal_in_the_label_column_and_no_other_label() -> None:
    before = TABLE.copy(deep=True)
    rows = fatal_tuning.fatal_rows(TABLE)
    pd.testing.assert_series_equal(rows[LABEL], TABLE["fatal"], check_names=False)
    assert not rows[LABEL].equals(TABLE["ksi"])
    assert set(TABLE.columns) - set(rows.columns) == {"fatal", "ksi_adjusted"}
    others = [name for name in TABLE.columns if name not in {"ksi", "fatal", "ksi_adjusted"}]
    pd.testing.assert_frame_equal(rows[others], TABLE[others])
    pd.testing.assert_frame_equal(TABLE, before)


@pytest.mark.parametrize("label", ["ksi", "fatal"])
@pytest.mark.parametrize(
    "change", [lambda s: s.astype("boolean"), lambda s: s.astype(float), lambda s: s.astype(object)]
)
def test_a_label_that_is_not_true_or_false_is_refused(
    label: str, change: Callable[[pd.Series], pd.Series]
) -> None:
    with pytest.raises(ValueError, match=f"{label} must be true or false"):
        fatal_tuning.fatal_rows(TABLE.assign(**{label: change(TABLE[label])}))


def test_a_fatal_collision_that_is_not_ksi_is_refused() -> None:
    first = TABLE.index[TABLE["fatal"]][0]
    broken = TABLE.copy()
    broken.loc[first, "ksi"] = False
    with pytest.raises(ValueError, match="not a KSI collision"):
        fatal_tuning.fatal_rows(broken)


# The search


def test_it_is_the_primary_search_on_the_fatal_label(
    stage: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    """The primary's own stage, run on a table whose KSI label is the fatal one, finds the same
    trials. On the table's real KSI label it does not."""
    payload, _ = stage
    found = {}
    for name, table in {
        "fatal": TABLE.assign(ksi=TABLE["fatal"]),
        "ksi": TABLE,
    }.items():
        features = tmp_path / f"{name}.parquet"
        table.to_parquet(features, index=False)
        found[name] = tuning.run(
            features,
            params=PARAMS,
            allowlist=SMALL,
            config=CONFIG,
            tuning_path=tmp_path / f"{name}.json",
        )
    same = ("years", "collisions", "seed", "early_stopping_rounds", "sampler", "config")
    for key in (*same, "versions", "trials", "best"):
        assert payload[key] == found["fatal"][key], key
    assert payload["trials"] != found["ksi"]["trials"]


def test_the_stage_reads_only_the_inner_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    original = pd.read_parquet

    def spy(source: Path, **kwargs: Any) -> pd.DataFrame:
        calls.append(kwargs)
        return original(source, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    payload, _ = _run(tmp_path)
    assert calls == [{"filters": [("collision_year", "in", INNER)]}]
    assert payload["years"] == {
        "train": list(SPLITS.inner_train_years),
        "validation": list(SPLITS.inner_validation_years),
    }


def test_the_record_holds_the_target_its_counts_and_every_trial(
    stage: tuple[dict[str, Any], Path],
) -> None:
    payload, path = stage
    assert json.loads(path.read_text(encoding="utf-8")) == payload
    assert payload["target"] == "fatal"
    for part, years in {
        "train": SPLITS.inner_train_years,
        "validation": SPLITS.inner_validation_years,
    }.items():
        rows = TABLE[TABLE["collision_year"].isin(years)]
        assert payload["collisions"][part] == len(rows)
        assert payload["fatal"][part] == int(rows["fatal"].sum())
        assert payload["fatal"][part] != int(rows["ksi"].sum())
    assert [trial["number"] for trial in payload["trials"]] == list(range(TRIALS))
    assert payload["best"] == tuning.best_trial(payload["trials"])


def test_two_runs_write_the_same_bytes(stage: tuple[dict[str, Any], Path], tmp_path: Path) -> None:
    _, again = _run(tmp_path)
    assert again.read_bytes() == stage[1].read_bytes()


def test_the_inner_split_needs_one_validation_year(tmp_path: Path) -> None:
    splits = SPLITS.model_copy(update={"inner_validation_years": (2021, 2022)})
    with pytest.raises(ValueError, match="exactly one validation year"):
        fatal_tuning.run(
            tmp_path / "unused.parquet",
            params=PARAMS.model_copy(update={"splits": splits}),
            allowlist=SMALL,
            config=CONFIG,
            tuning_path=tmp_path / "fatal_tuning.json",
        )


def test_the_command_runs_the_primary_search_s_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []

    def fake(features_path: Path, **kwargs: Any) -> dict[str, Any]:
        seen.append({**kwargs, "features": features_path})
        return {}

    monkeypatch.setattr(fatal_tuning, "run", fake)
    assert fatal_tuning.main([]) == 0
    assert fatal_tuning.main(["--features", "table.parquet", "--tuning", "record.json"]) == 0
    shared = {"params": BASE, "allowlist": ALLOWLIST, "config": load_config()}
    assert seen == [
        {
            **shared,
            "features": fatal_tuning.DEFAULT_FEATURES_PATH,
            "tuning_path": fatal_tuning.DEFAULT_TUNING_PATH,
        },
        {**shared, "features": Path("table.parquet"), "tuning_path": Path("record.json")},
    ]


# The pipeline


def _stages() -> dict[str, dict[str, Any]]:
    stages: dict[str, dict[str, Any]] = yaml.safe_load(
        (ROOT / "dvc.yaml").read_text(encoding="utf-8")
    )["stages"]
    return stages


def _imports(path: Path) -> set[str]:
    """Every module of the package that ``path`` imports, as a path from the repository's root."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found |= {node.module, *(f"{node.module}.{alias.name}" for alias in node.names)}
    files = {f"ml/src/{name.replace('.', '/')}.py" for name in found}
    return {file for file in files if (ROOT / file).is_file()}


def test_the_stage_is_the_primary_search_s_plus_its_own_module() -> None:
    stages = _stages()
    ours, primary = stages[STAGE], stages["tune_lightgbm"]
    assert set(ours["deps"]) == {*primary["deps"], MODULE}
    assert _imports(ROOT / MODULE) <= set(ours["deps"])
    assert ours["params"] == primary["params"]
    assert ours["cmd"] == "python -m goldenhour.models.fatal_tuning"
    output = fatal_tuning.DEFAULT_TUNING_PATH.relative_to(ROOT).as_posix()
    assert ours["outs"] == [{output: {"cache": False}}]


def test_only_the_fatal_only_evaluation_reads_the_search_s_record() -> None:
    """The primary model's development never may (ADR-0026)."""
    output = fatal_tuning.DEFAULT_TUNING_PATH
    readers = {
        name
        for name, stage in _stages().items()
        if output.relative_to(ROOT).as_posix() in stage["deps"]
    }
    assert readers == {"validate_fatal_lightgbm"}
    sources = sorted((ROOT / "ml" / "src").rglob("*.py"))
    named = {path.name for path in sources if output.stem in path.read_text(encoding="utf-8")}
    assert named == {"fatal_tuning.py", "fatal_model.py"}
    assert [path.name for path in sources if MODULE in _imports(path)] == ["fatal_model.py"]


def test_the_committed_record_is_the_committed_search() -> None:
    record = json.loads(fatal_tuning.DEFAULT_TUNING_PATH.read_text(encoding="utf-8"))
    primary = json.loads(tuning.DEFAULT_TUNING_PATH.read_text(encoding="utf-8"))
    for key in ("years", "collisions", "seed", "early_stopping_rounds", "sampler", "config"):
        assert record[key] == primary[key], key
    assert record["target"] == "fatal"
    assert [trial["number"] for trial in record["trials"]] == list(range(BASE.tuning.optuna_trials))
    assert record["best"] == tuning.best_trial(record["trials"])
    eda = json.loads((ROOT / "reports" / "metrics" / "eda.json").read_text(encoding="utf-8"))
    counts = {
        rates["collision_year"]: round(rates["fatal_rate"] * rates["collisions"])
        for rates in eda["population_rates_per_year"]
    }
    for part, years in record["years"].items():
        assert record["fatal"][part] == sum(counts[year] for year in years), part
