"""Leakage-control tests for the feature allowlist (CLAUDE.md rule 3: never weaken these)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from goldenhour.features.allowlist import (
    JUSTIFICATION_PREFIX,
    Allowlist,
    LeakageError,
    enforce,
    load_allowlist,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_COLUMNS = REPO_ROOT / "ml" / "configs" / "raw_columns.yaml"

# Outcome, label-measurement and post-investigation columns. None may ever feed a feature, whatever
# the allowlist says. Extend this list; never shorten it.
NEVER_FEATURES = (
    "collision.collision_severity",
    "collision.enhanced_severity_collision",
    "collision.collision_adjusted_severity_serious",
    "collision.collision_adjusted_severity_slight",
    "collision.collision_injury_based",
    "collision.did_police_officer_attend_scene_of_accident",
    "casualty.casualty_severity",
    "casualty.enhanced_casualty_severity",
    "casualty.casualty_adjusted_severity_serious",
    "casualty.casualty_adjusted_severity_slight",
    "casualty.casualty_injury_based",
)
NEVER_FEATURE_PATTERN = re.compile(r"severity|adjusted|injury_based|attend")


@pytest.fixture(scope="module")
def allowlist() -> Allowlist:
    return load_allowlist()


def _raw_columns() -> set[str]:
    tables: dict[str, list[str]] = yaml.safe_load(RAW_COLUMNS.read_text(encoding="utf-8"))
    return {f"{table}.{column}" for table, columns in tables.items() for column in columns}


def test_every_raw_column_is_classified_exactly_once(allowlist: Allowlist) -> None:
    """No column is silently assumed to be available (or unavailable) at first report."""
    raw = _raw_columns()
    excluded = {exclusion.source for exclusion in allowlist.excluded}
    assert sorted(raw - allowlist.sources() - excluded) == [], "unclassified raw columns"
    assert sorted((allowlist.sources() | excluded) - raw) == [], (
        "classified columns that do not exist"
    )


def test_no_outcome_or_post_investigation_column_feeds_a_feature(allowlist: Allowlist) -> None:
    sources = allowlist.sources()
    assert not sources & set(NEVER_FEATURES)
    assert not [s for s in sources if NEVER_FEATURE_PATTERN.search(s)]
    assert not [f.name for f in allowlist.features if NEVER_FEATURE_PATTERN.search(f.name)]
    assert set(NEVER_FEATURES) <= {e.source for e in allowlist.excluded}


def test_every_feature_is_justified_for_first_report(allowlist: Allowlist) -> None:
    for feature in allowlist.features:
        assert feature.justification.startswith(JUSTIFICATION_PREFIX), feature.name
    borderline = {f.name for f in allowlist.features if f.status == "borderline"}
    assert "number_of_casualties" in borderline, "spec §4 names it as borderline"


def test_enforce_accepts_permitted_subsets(allowlist: Allowlist) -> None:
    assert enforce(["hour_of_day", "speed_limit"], allowlist) == ("hour_of_day", "speed_limit")
    assert enforce([], allowlist) == ()


@pytest.mark.parametrize(
    "column",
    [
        "collision_severity",
        "casualty_severity",
        "collision_adjusted_severity_serious",
        "police_attended",
        "ksi",
    ],
)
def test_enforce_rejects_any_non_allowlisted_column(allowlist: Allowlist, column: str) -> None:
    with pytest.raises(LeakageError, match=column):
        enforce(["hour_of_day", column], allowlist)


def test_borderline_features_need_the_sensitivity_flag(allowlist: Allowlist) -> None:
    with pytest.raises(LeakageError, match="number_of_casualties"):
        enforce(["number_of_casualties"], allowlist)
    assert enforce(["number_of_casualties"], allowlist, include_borderline=True) == (
        "number_of_casualties",
    )


def test_dropped_groups_are_rejected(allowlist: Allowlist) -> None:
    """The RQ4 expected-risk model must not see where the collision happened."""
    with pytest.raises(LeakageError, match="latitude"):
        enforce(["latitude"], allowlist, drop_groups=["location"])
    permitted = allowlist.permitted(include_borderline=True, drop_groups=["location"])
    assert not {"latitude", "longitude", "police_force", "local_authority"} & set(permitted)


def test_repeated_columns_are_rejected(allowlist: Allowlist) -> None:
    with pytest.raises(LeakageError, match="repeated"):
        enforce(["hour_of_day", "hour_of_day"], allowlist)


@given(
    st.lists(
        st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=12),
        max_size=8,
        unique=True,
    )
)
def test_enforce_raises_exactly_when_a_column_is_not_permitted(extra: list[str]) -> None:
    allowlist = load_allowlist()
    permitted = set(allowlist.permitted())
    columns = ["hour_of_day", *extra] if "hour_of_day" not in extra else extra
    if set(columns) <= permitted:
        assert enforce(columns, allowlist) == tuple(columns)
    else:
        with pytest.raises(LeakageError):
            enforce(columns, allowlist)


def _minimal(**overrides: Any) -> dict[str, Any]:
    feature = {
        "name": "hour_of_day",
        "group": "temporal",
        "status": "allowed",
        "sources": ["collision.time"],
        "justification": "Known at first report because the call is made then.",
    }
    data: dict[str, Any] = {"version": 1, "features": [feature], "excluded": []}
    data.update(overrides)
    return data


def test_validation_rejects_an_unjustified_feature() -> None:
    data = _minimal()
    data["features"][0]["justification"] = "Useful predictor."
    with pytest.raises(ValidationError, match=JUSTIFICATION_PREFIX):
        Allowlist.model_validate(data)


def test_validation_rejects_duplicates_and_contradictions() -> None:
    data = _minimal()
    data["features"].append(dict(data["features"][0]))
    with pytest.raises(ValidationError, match="duplicate feature names"):
        Allowlist.model_validate(data)
    data = _minimal(excluded=[{"source": "collision.time", "reason": "x"}])
    with pytest.raises(ValidationError, match="both used by a feature and excluded"):
        Allowlist.model_validate(data)
    data = _minimal(
        excluded=[
            {"source": "collision.date", "reason": "x"},
            {"source": "collision.date", "reason": "y"},
        ]
    )
    with pytest.raises(ValidationError, match="excluded twice"):
        Allowlist.model_validate(data)
