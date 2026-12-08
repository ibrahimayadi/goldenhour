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
NEVER_FEATURE_PATTERN = re.compile(
    r"severity|adjusted|injury_based|attend|ksi|fatal|serious|slight|killed"
)

# Exactly the raw columns that feed ALLOWED features. Promoting a borderline or excluded column to
# the primary model must be a visible edit here, reviewed against ADR-0007.
ALLOWED_SOURCES = frozenset(
    {
        "casualty.casualty_class",
        "collision.date",
        "collision.day_of_week",
        "collision.first_road_class",
        "collision.junction_control",
        "collision.junction_detail",
        "collision.junction_detail_historic",
        "collision.latitude",
        "collision.light_conditions",
        "collision.local_authority_highway_current",
        "collision.location_easting_osgr",
        "collision.location_northing_osgr",
        "collision.longitude",
        "collision.number_of_vehicles",
        "collision.pedestrian_crossing",
        "collision.pedestrian_crossing_human_control_historic",
        "collision.pedestrian_crossing_physical_facilities_historic",
        "collision.police_force",
        "collision.road_surface_conditions",
        "collision.road_type",
        "collision.second_road_class",
        "collision.speed_limit",
        "collision.time",
        "collision.trunk_road_flag",
        "collision.urban_or_rural_area",
        "collision.weather_conditions",
        "vehicle.vehicle_type",
    }
)
BORDERLINE = frozenset(
    {
        "carriageway_hazards",
        "number_of_casualties",
        "vehicle_manoeuvres",
        "vehicle_impact_circumstances",
        "child_or_older_casualty",
    }
)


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


def test_the_primary_model_sources_and_the_borderline_tier_are_pinned(allowlist: Allowlist) -> None:
    allowed = {s for f in allowlist.features if f.status == "allowed" for s in f.sources}
    assert allowed == ALLOWED_SOURCES
    assert {f.name for f in allowlist.features if f.status == "borderline"} == BORDERLINE


def test_the_regime_is_alone_in_its_group_and_survives_dropping_location(
    allowlist: Allowlist,
) -> None:
    """RQ4 drops ``location`` but keeps the regime (ADR-0007 amendment, protocol §9)."""
    assert {f.name for f in allowlist.features if f.group == "reporting"} == {"reporting_regime"}
    kept = allowlist.permitted(drop_groups=["location"])
    assert "reporting_regime" in kept
    assert "police_force" not in kept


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


_LOADED = load_allowlist()
_NAMES = sorted({f.name for f in _LOADED.features} | {c.split(".", 1)[1] for c in _raw_columns()})


@given(
    columns=st.lists(
        st.one_of(
            st.sampled_from(_NAMES),
            st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=12),
        ),
        max_size=10,
        unique=True,
    ),
    include_borderline=st.booleans(),
)
def test_enforce_raises_exactly_when_a_column_is_not_permitted(
    columns: list[str], include_borderline: bool
) -> None:
    permitted = set(_LOADED.permitted(include_borderline=include_borderline))
    if set(columns) <= permitted:
        assert enforce(columns, _LOADED, include_borderline=include_borderline) == tuple(columns)
    else:
        with pytest.raises(LeakageError):
            enforce(columns, _LOADED, include_borderline=include_borderline)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"drop_groups": "location"}, TypeError),
        ({"drop_groups": ["locations"]}, ValueError),
        ({"drop_groups": ["Location"]}, ValueError),
        ({"include_borderline": "false"}, TypeError),
        ({"include_borderline": 1}, TypeError),
    ],
)
def test_run_settings_cannot_silently_widen_the_gate(
    allowlist: Allowlist, kwargs: dict[str, Any], error: type[Exception]
) -> None:
    """Regression: a string group or flag (e.g. read from YAML) used to be accepted."""
    with pytest.raises(error):
        enforce(["latitude", "number_of_casualties"], allowlist, **kwargs)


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


def test_validation_rejects_a_feature_shadowing_an_excluded_column() -> None:
    data = _minimal(excluded=[{"source": "vehicle.age_of_driver", "reason": "x"}])
    data["features"][0]["name"] = "age_of_driver"
    with pytest.raises(ValidationError, match="equal to excluded raw columns"):
        Allowlist.model_validate(data)


def test_validation_rejects_malformed_sources() -> None:
    data = _minimal()
    data["features"][0]["sources"] = ["time"]
    with pytest.raises(ValidationError):
        Allowlist.model_validate(data)
