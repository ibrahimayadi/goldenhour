from __future__ import annotations

import ast
import hashlib
import json
import re
import warnings
from collections.abc import Callable, Mapping
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import yaml
from hypothesis import given
from hypothesis import strategies as st
from sklearn.exceptions import ConvergenceWarning

from goldenhour import eda
from goldenhour.data import reporting_systems as rs
from goldenhour.data.build import load_involvement
from goldenhour.data.codebook import DEFAULT_GUIDE_PATH, read_codebook
from goldenhour.data.contracts import load_raw_columns
from goldenhour.features import table as features
from goldenhour.features.allowlist import LeakageError, load_allowlist
from goldenhour.models import baselines, gate
from stats19_fixtures import write_guide

ALLOWLIST = load_allowlist()
REPORTS = Path(__file__).resolve().parents[2] / "reports"

# Fixture forces: Alpha adopted injury-based reporting in November 2015, Beta in March 2021, and
# Gamma has not; "Old Alpha" (91) is a former force now part of Alpha.
FORCE_LABELS = {1: "Alpha", 2: "Beta", 3: "Gamma", 91: "Old Alpha"}
MERGED = {"Old Alpha": "Alpha"}
SYSTEMS = pd.DataFrame(
    {"force": ["Alpha", "Beta"], "system": ["CRASH", "Other"], "adopted": ["2015-11", "2021-03"]}
)
FORCES = features.Forces(
    codes={"1": "1", "2": "2", "3": "3", "91": "1"},
    adoption={
        "1": ("Alpha", date(2015, 11, 1)),
        "2": ("Beta", date(2021, 3, 1)),
        "3": ("Gamma", None),
        "91": ("Alpha", date(2015, 11, 1)),
    },
)
SPECS = features.feature_specs(FORCES)
DEFAULTS: Mapping[str, object] = {
    "collision_index": "2023000000001",
    "collision_year": 2023,
    "ksi": False,
    "fatal": False,
    "ksi_adjusted": 0.0,
    "in_population": True,
    "time": "14:05",
    "date": "16/05/2023",
    "day_of_week": "3",
    "latitude": "51.536216",
    "longitude": "-0.138686",
    "police_force": "1",
    "local_authority_highway_current": "E09000007",
    "urban_or_rural_area": "1",
    "first_road_class": "3",
    "road_type": "6",
    "speed_limit": "30",
    "junction_detail": "0",
    "junction_detail_historic": "0",
    "junction_control": "-1",
    "second_road_class": "-1",
    "pedestrian_crossing": "0",
    "pedestrian_crossing_physical_facilities_historic": "0",
    "pedestrian_crossing_human_control_historic": "0",
    "trunk_road_flag": "2",
    "light_conditions": "1",
    "weather_conditions": "1",
    "road_surface_conditions": "1",
    "number_of_vehicles": "2",
    "pedestrian_casualty": False,
    "cyclist_involved": False,
    "motorcycle_involved": True,
    "hgv_involved": False,
    "bus_or_coach_involved": False,
}


def _processed(*overrides: Mapping[str, object]) -> pd.DataFrame:
    rows = []
    for number, override in enumerate(overrides or ({},)):
        row = dict(DEFAULTS, collision_index=f"2023{number:09d}")
        row.update(override)
        rows.append(row)
    return pd.DataFrame(rows)


class StubModel:
    """Records what it was fitted on; predicts a constant risk."""

    def __init__(self) -> None:
        self.fitted_on: list[str] | None = None

    def fit(self, frame: pd.DataFrame, target: pd.Series, /) -> StubModel:
        self.fitted_on = list(frame.columns)
        return self

    def predict_proba(self, frame: pd.DataFrame, /) -> npt.NDArray[np.float64]:
        return np.tile([0.75, 0.25], (len(frame), 1))


def test_the_builder_makes_every_allowed_feature_and_no_unlisted_one() -> None:
    names = {feature.name for feature in ALLOWLIST.features}
    assert set(SPECS) <= names
    assert set(ALLOWLIST.permitted()) <= set(SPECS)


def test_every_column_a_feature_reads_comes_from_its_allowlisted_sources() -> None:
    raw_columns = load_raw_columns()
    involvement = load_involvement()
    sources = {feature.name: set(feature.sources) for feature in ALLOWLIST.features}
    for name, spec in SPECS.items():
        read = set().union(
            *(features.processed_sources(c, raw_columns, involvement) for c in spec.reads)
        )
        assert read <= sources[name], name


def test_a_feature_sees_only_the_columns_it_declares() -> None:
    """Declared reads are what the source test checks, so they must be all a feature can use."""
    sneaky = {"ksi_copy": features.Spec("binary", ("time",), lambda frame: frame["ksi"])}
    with pytest.raises(KeyError, match="ksi"):
        features.build_table(_processed(), {}, sneaky)
    with pytest.raises(ValueError, match="at least one"):
        features.Spec("binary", (), lambda frame: frame["ksi"])


def test_a_flag_that_is_not_boolean_is_refused() -> None:
    processed = _processed({"hgv_involved": None})
    with pytest.raises(features.FeatureBuildError, match="must be boolean"):
        features.build_table(processed, {}, SPECS)


# The only model calls outside the gate, each exactly as written. ADR-0007 has a note for each.
# Another call, another copy or a missing one fails the test below.
GATE_EXEMPTIONS: dict[str, list[str]] = {
    # LightGBM's own, inside the model whose fit, predictions and contributions only the gate
    # reaches (notes of 2026-12-16 and 2026-12-23).
    "ml/src/goldenhour/models/boosting.py": [
        "lightgbm.train(",
        "self.booster_.predict(",  # Boosting.predict_proba
        "self.booster_.predict(",  # Boosting.predict_contributions, TreeSHAP (ADR-0024)
    ],
    # S2 alone, against DfT's soft labels (ADR-0025, note of 2026-12-24 in ADR-0007).
    "ml/src/goldenhour/evaluation/soft_labels.py": [
        "lightgbm.train(",  # SoftBoosting.fit
        "regression.fit(",  # fit_soft_isotonic, on a Risk and S2's label
    ],
    # The API's answers with the exported model (ADR-0034, note of 2027-01-01 in ADR-0007).
    "api/src/goldenhour_api/frozen_model.py": [
        "self._booster.predict(",  # FrozenModel.answer, the risk
        "self._booster.predict(",  # FrozenModel.answer, TreeSHAP
    ],
}


def _package_sources() -> dict[str, str]:
    """Every Python file of the package and the API but the gate, by its path in the repo."""
    package = Path(features.__file__).parents[1]
    gate = package / "models" / "gate.py"
    repo = package.parents[2]
    roots = [package, *(root for root in [repo / "api"] if root.is_dir())]
    return {
        path.relative_to(repo).as_posix(): path.read_text(encoding="utf-8")
        for root in roots
        for path in sorted(root.rglob("*.py"))
        if path != gate
    }


def test_no_model_is_fitted_or_asked_for_predictions_outside_the_gate() -> None:
    """Every model call goes through goldenhour.models.gate. An exemption needs the owner's
    approval and a note in ADR-0007."""
    call = re.compile(
        r"[\w.]*\.(?:fit|predict|predict_proba|predict_contributions|train|cv|refit)\("
    )
    found = {name: sorted(call.findall(text)) for name, text in _package_sources().items()}
    allowed = {name: sorted(calls) for name, calls in GATE_EXEMPTIONS.items()}
    offenders = {name: calls for name, calls in found.items() if calls != allowed.get(name, [])}
    assert offenders == {}
    assert set(GATE_EXEMPTIONS) <= set(found)


@pytest.mark.parametrize(
    ("name", "places"),
    [
        (
            "ml/src/goldenhour/models/boosting.py",
            [
                ("lightgbm.train", "Boosting.fit"),
                ("self.booster_.predict", "Boosting.predict_contributions"),
                ("self.booster_.predict", "Boosting.predict_proba"),
            ],
        ),
        (
            "ml/src/goldenhour/evaluation/soft_labels.py",
            [("lightgbm.train", "SoftBoosting.fit"), ("regression.fit", "fit_soft_isotonic")],
        ),
        (
            "api/src/goldenhour_api/frozen_model.py",
            [
                ("self._booster.predict", "FrozenModel.answer"),
                ("self._booster.predict", "FrozenModel.answer"),
            ],
        ),
    ],
)
def test_the_exempt_calls_sit_in_their_approved_places(
    name: str, places: list[tuple[str, str]]
) -> None:
    """Each exempt call is inside the method the gate calls (a model's fit, predict_proba or
    predict_contributions), not in a helper another module could call. There are two exceptions.
    S2's isotonic calibration is a function that takes only a Risk, as the gate's own does. The
    API has no gate: FrozenModel.answer refuses inputs that are not exactly the model's."""
    exempt = {call.removesuffix("(") for call in GATE_EXEMPTIONS[name]}
    found: list[tuple[str, str]] = []

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                visit(child, (*scope, child.name))
                continue
            if isinstance(child, ast.Call) and ast.unparse(child.func) in exempt:
                found.append((ast.unparse(child.func), ".".join(scope)))
            visit(child, scope)

    visit(ast.parse(_package_sources()[name]), ())
    assert sorted(found) == places


def test_every_exempt_module_has_its_calls_places_checked() -> None:
    marks = test_the_exempt_calls_sit_in_their_approved_places.pytestmark  # type: ignore[attr-defined]
    (cases,) = [mark.args[1] for mark in marks if mark.name == "parametrize"]
    assert {name for name, _ in cases} == set(GATE_EXEMPTIONS)


def test_only_the_exempt_modules_import_a_boosting_library() -> None:
    """LightGBM is imported whole, in the main model's module, S2's and the API's only, so the scan
    above sees every call to it: ``from lightgbm import train`` would hide one."""
    library = re.compile(r"^\s*(?:import|from)\s+(?:lightgbm|xgboost|catboost)\b.*$", re.MULTILINE)
    found = {
        name: [line.strip() for line in library.findall(text)]
        for name, text in _package_sources().items()
        if library.search(text)
    }
    assert found == {name: ["import lightgbm"] for name in GATE_EXEMPTIONS}


def test_only_the_gate_makes_a_risk() -> None:
    """A calibrator takes only a Risk, so no other module may make one from an array or a
    column: the gate makes it from a model whose input columns it has checked (ADR-0007)."""
    package = Path(features.__file__).parents[1]
    gate = package / "models" / "gate.py"
    repo = package.parents[2]
    roots = [package, *(root for root in [repo / "api"] if root.is_dir())]
    construct = re.compile(r"\bRisk\(")
    offenders = [
        str(path.relative_to(repo))
        for root in roots
        for path in sorted(root.rglob("*.py"))
        if path != gate and construct.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_police_force_maps_former_forces_to_their_successor() -> None:
    table = features.build_table(_processed({"police_force": "91"}, {}), {}, SPECS)
    assert table["police_force"].tolist() == ["1", "1"]
    with pytest.raises(features.FeatureBuildError, match="not in the data guide"):
        features.build_table(_processed({"police_force": "7"}), {}, SPECS)


def test_the_regime_follows_dfts_adoption_month() -> None:
    """The whole adoption month counts; a force that Table 2 does not list never switches."""
    rows = [
        {"police_force": "2", "date": "28/02/2021"},
        {"police_force": "2", "date": "01/03/2021"},
        {"police_force": "1", "date": "01/01/2019"},
        {"police_force": "91", "date": "01/01/2019"},
        {"police_force": "3", "date": "31/12/2025"},
    ]
    regime = features.build_table(_processed(*rows), {}, SPECS)["reporting_regime"]
    assert regime.dtype == bool
    assert regime.tolist() == [False, True, True, True, False]


def test_the_regime_agrees_with_the_eda_s_own_year_and_month_logic() -> None:
    """On the same collisions, the feature agrees with the EDA's separate classification.

    The EDA classifies force-years with ``year_regime`` (dates compared with 1 January) and the
    months of a switch year with ``switch_months`` (whole-month offsets from the adoption month).
    Every month of 2019-2025 is checked, on its first and 28th day, for each fixture force.
    """
    rows = [
        {"police_force": code, "date": f"{day:02d}/{month:02d}/{year}"}
        for code in FORCES.adoption
        for year in range(2019, 2026)
        for month in range(1, 13)
        for day in (1, 28)
    ]
    processed = _processed(*rows)
    regime = features.build_table(processed, {}, SPECS)["reporting_regime"]
    population = processed.assign(
        force=[FORCES.adoption[code][0] for code in processed["police_force"]], injury_based=False
    )
    months = eda.switch_months(population, FORCES.adoption, range(2019, 2026), eda.load_config())
    assert not months.empty, "the fixture must include a switch"
    for row, built in zip(population.itertuples(), regime, strict=True):
        by_year = eda.year_regime(FORCES.adoption[row.police_force][1], int(row.date[6:]))
        month = f"{row.date[6:]}-{row.date[3:5]}"
        expected = (
            months.loc[(row.force, month), "regime"] if by_year == eda.SWITCH_YEAR else by_year
        )
        assert built == (expected == eda.INJURY_BASED), (row.police_force, row.date)


def test_the_regime_checks_its_own_inputs() -> None:
    """It does not rely on the other features to reject a bad date or an unknown force."""
    only = {"reporting_regime": SPECS["reporting_regime"]}
    with pytest.raises(features.FeatureBuildError, match="date"):
        features.build_table(_processed({"date": None}), {}, only)
    with pytest.raises(features.FeatureBuildError, match="without a regime"):
        features.build_table(_processed({"police_force": "7"}), {}, only)
    with pytest.raises(features.FeatureBuildError, match="police_force is missing"):
        features.build_table(_processed({"police_force": None}, {"police_force": "7"}), {}, only)
    with pytest.raises(features.FeatureBuildError, match="reporting_regime"):
        features.build_table(_processed({"date": "31/02/2021"}), {}, only)


def test_the_committed_reports_count_the_same_injury_based_collisions() -> None:
    """``features.json`` and ``eda.json`` agree in every development year.

    This checks the two committed artifacts against each other (both use
    ``injury_based_period`` with the pinned table); the code is checked against the EDA's
    separate logic above.
    """
    eda = json.loads((REPORTS / "metrics" / "eda.json").read_text(encoding="utf-8"))
    report = json.loads((REPORTS / "data_quality" / "features.json").read_text(encoding="utf-8"))
    for year in eda["development_years"]:
        counts = {
            row["regime"]: row["collisions"]
            for row in eda["rates_by_regime"]
            if row["collision_year"] == year
        }
        built = report["years"][str(year)]
        assert built["rows"] == sum(counts.values()), year
        assert built["flag_rows"]["reporting_regime"] == counts["injury-based"], year


@pytest.mark.skipif(
    not (DEFAULT_GUIDE_PATH.is_file() and rs.DEFAULT_TABLE_PATH.is_file()),
    reason="needs the data guide and the reporting_systems stage",
)
def test_the_regime_reproduces_the_eda_switch_months_and_the_met() -> None:
    forces = features.load_forces(read_codebook(), rs.DEFAULT_CONFIG_PATH, rs.DEFAULT_TABLE_PATH)
    code_of = {
        force: code for code, (force, _) in forces.adoption.items() if forces.codes[code] == code
    }
    months = json.loads((REPORTS / "metrics" / "eda.json").read_text(encoding="utf-8"))[
        "switch_months"
    ]
    rows = [
        {"police_force": code_of[row["force"]], "date": f"01/{row['month'][5:]}/{row['month'][:4]}"}
        for row in months
    ]
    rows.append({"police_force": code_of["Metropolitan Police"], "date": "01/01/2019"})
    table = features.build_table(_processed(*rows), {}, features.feature_specs(forces))
    expected = [row["regime"] == "injury-based" for row in months]
    assert table["reporting_regime"].tolist() == [*expected, True]
    assert {forces.codes[str(code)] for code in range(91, 99)} == {code_of["Police Scotland"]}


def test_processed_sources_refuses_a_column_it_cannot_trace() -> None:
    with pytest.raises(KeyError, match="not a raw collision column"):
        features.processed_sources("ksi", load_raw_columns(), load_involvement())


def test_the_builder_keeps_only_the_population() -> None:
    processed = _processed({}, {"in_population": False}, {"speed_limit": "60"})
    table = features.build_table(processed, {}, SPECS)
    assert table["collision_index"].tolist() == ["2023000000000", "2023000000002"]
    assert table["speed_limit"].tolist() == [30.0, 60.0]


def test_the_builder_refuses_a_population_flag_that_is_not_boolean() -> None:
    processed = _processed().astype({"in_population": "string"})
    with pytest.raises(features.FeatureBuildError, match="must be boolean"):
        features.build_table(processed, {}, SPECS)


def test_no_self_reported_code_reaches_a_model_input() -> None:
    """Defence in depth: the build removes these collisions; the builder refuses them too."""
    processed = _processed({"junction_detail": "99"}, {"light_conditions": "9"})
    codes = {"collision.junction_detail": {"99"}, "collision.light_conditions": {"9"}}
    with pytest.raises(features.FeatureBuildError, match="self-reported code"):
        features.build_table(processed, codes, SPECS)
    outside = _processed({"light_conditions": "9", "in_population": False})
    assert features.build_table(outside, codes, SPECS).empty


def test_a_recoded_feature_uses_the_2024_column_and_refuses_a_conversion_gap() -> None:
    table = features.build_table(_processed({"junction_detail": "13"}), {}, SPECS)
    assert table["junction_detail"].tolist() == ["13"]
    both_missing = {"junction_detail": "-1", "junction_detail_historic": "-1"}
    assert features.build_table(_processed(both_missing), {}, SPECS)[
        "junction_detail"
    ].tolist() == ["-1"]
    gap = {"pedestrian_crossing": "-1", "pedestrian_crossing_human_control_historic": "1"}
    with pytest.raises(features.FeatureBuildError, match="historic code but no 2024-format"):
        features.build_table(_processed(gap), {}, SPECS)


def test_numeric_features_read_blank_and_minus_one_as_missing() -> None:
    table = features.build_table(_processed({"latitude": ""}, {"speed_limit": "-1"}), {}, SPECS)
    assert np.isnan(table.loc[0, "latitude"])
    assert np.isnan(table.loc[1, "speed_limit"])
    with pytest.raises(features.FeatureBuildError, match="not numbers"):
        features.build_table(_processed({"number_of_vehicles": "two"}), {}, SPECS)


@pytest.mark.parametrize(
    ("column", "value"), [("time", "24:00"), ("time", ""), ("date", "2023-05-16")]
)
def test_time_and_date_in_another_format_are_refused(column: str, value: str) -> None:
    with pytest.raises(features.FeatureBuildError, match="expected format"):
        features.build_table(_processed({column: value}), {}, SPECS)


@given(hour=st.integers(0, 23), minute=st.integers(0, 59))
def test_hour_of_day_is_the_hour_of_the_reported_time(hour: int, minute: int) -> None:
    only = {"hour_of_day": SPECS["hour_of_day"]}  # one feature keeps each example fast
    table = features.build_table(_processed({"time": f"{hour:02d}:{minute:02d}"}), {}, only)
    assert table["hour_of_day"].tolist() == [str(hour)]


@given(day=st.integers(1, 28), month=st.integers(1, 12), year=st.integers(2019, 2025))
def test_month_is_the_month_of_the_date(day: int, month: int, year: int) -> None:
    only = {"month": SPECS["month"]}
    table = features.build_table(_processed({"date": f"{day:02d}/{month:02d}/{year}"}), {}, only)
    assert table["month"].tolist() == [str(month)]


def test_select_builds_the_model_input_through_the_gate() -> None:
    table = features.build_table(_processed({}, {"ksi": True}), {}, SPECS)
    table["collision_severity"] = ["3", "2"]
    model_input = features.select(table, ALLOWLIST)
    assert tuple(model_input.columns) == ALLOWLIST.permitted()
    assert not {"ksi", "fatal", "ksi_adjusted", "collision_severity"} & set(model_input.columns)
    without_location = features.select(table, ALLOWLIST, drop_groups=["location"])
    assert not {"latitude", "police_force"} & set(without_location.columns)
    assert "reporting_regime" in without_location.columns


def test_select_refuses_a_run_whose_features_are_not_built() -> None:
    table = features.build_table(_processed(), {}, SPECS)
    with pytest.raises(features.FeatureBuildError, match="missing from the table"):
        features.select(table, ALLOWLIST, include_borderline=True)


def test_a_model_fitted_on_a_frame_with_the_label_raises_before_it_sees_it() -> None:
    table = features.build_table(_processed({}, {"ksi": True}), {}, SPECS)
    leaky = features.select(table, ALLOWLIST).assign(collision_severity=["3", "2"])
    model = StubModel()
    with pytest.raises(LeakageError, match="collision_severity"):
        gate.fit(model, leaky, table["ksi"], ALLOWLIST)
    assert model.fitted_on is None
    with pytest.raises(LeakageError, match="collision_severity"):
        gate.predict_risk(model, leaky, ALLOWLIST)


def test_the_gate_fits_and_predicts_on_the_permitted_features() -> None:
    table = features.build_table(_processed({}, {"ksi": True}), {}, SPECS)
    model_input = features.select(table, ALLOWLIST)
    model = gate.fit(StubModel(), model_input, table["ksi"], ALLOWLIST)
    assert model.fitted_on == list(ALLOWLIST.permitted())
    assert gate.predict_risk(model, model_input, ALLOWLIST).values.tolist() == [0.25, 0.25]


class ExplainedModel(StubModel):
    """A constant risk of 0.25, split as told: each row's contributions, then the base value."""

    def __init__(self, matrix: npt.NDArray[np.float64]) -> None:
        super().__init__()
        self.matrix = matrix
        self.explained = False

    def predict_contributions(self, frame: pd.DataFrame, /) -> npt.NDArray[np.float64]:
        self.explained = True
        return self.matrix


def _split(rows: int, columns: int) -> npt.NDArray[np.float64]:
    """Contributions of zero and a base value of logit(0.25): they add up to ExplainedModel's."""
    matrix = np.zeros((rows, columns + 1))
    matrix[:, -1] = np.log(0.25 / 0.75)
    return matrix


def test_the_gate_explains_a_risk_by_the_permitted_features() -> None:
    table = features.build_table(_processed({}, {"ksi": True}), {}, SPECS)
    model_input = features.select(table, ALLOWLIST)
    matrix = _split(2, model_input.shape[1])
    # Two features that cancel out in the second collision.
    matrix[1, 0], matrix[1, 2] = 0.5, -0.5
    explained = gate.explain_risk(ExplainedModel(matrix), model_input, ALLOWLIST)
    assert explained.risk.values.tolist() == [0.25, 0.25]
    assert explained.base == np.log(0.25 / 0.75)
    assert tuple(explained.contributions.columns) == ALLOWLIST.permitted()
    assert explained.contributions.to_numpy().tolist() == matrix[:, :-1].tolist()


def test_a_leaky_frame_is_refused_before_the_model_explains_it() -> None:
    table = features.build_table(_processed({}, {"ksi": True}), {}, SPECS)
    leaky = features.select(table, ALLOWLIST).assign(collision_severity=["3", "2"])
    model = ExplainedModel(_split(2, leaky.shape[1]))
    with pytest.raises(LeakageError, match="collision_severity"):
        gate.explain_risk(model, leaky, ALLOWLIST)
    assert not model.explained


def test_an_explanation_checks_the_run_s_own_features() -> None:
    """The run settings reach the check: borderline features only in the borderline run, and
    none of a dropped group."""
    table = features.build_table(_processed({}, {"ksi": True}), {}, SPECS)
    model_input = features.select(table, ALLOWLIST)
    borderline = model_input.assign(number_of_casualties=1.0)
    model = ExplainedModel(_split(2, borderline.shape[1]))
    with pytest.raises(LeakageError, match="number_of_casualties"):
        gate.explain_risk(model, borderline, ALLOWLIST)
    explained = gate.explain_risk(model, borderline, ALLOWLIST, include_borderline=True)
    assert "number_of_casualties" in explained.contributions.columns
    with pytest.raises(LeakageError, match="latitude"):
        gate.explain_risk(
            ExplainedModel(_split(2, model_input.shape[1])),
            model_input,
            ALLOWLIST,
            drop_groups=["location"],
        )


def _without_base(matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return matrix[:, 1:]


def _uneven_base(matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The second row still adds up, with a part of its base value moved to a feature."""
    matrix[1, 0], matrix[1, -1] = -0.5, matrix[1, -1] + 0.5
    return matrix


def _off_by(gap: float) -> Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]:
    def change(matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        matrix[1, 0] = gap
        return matrix

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_without_base, "one contribution per feature"),
        (_uneven_base, "same for every collision"),
        (_off_by(1e-6), "do not add up"),
        (_off_by(float("nan")), "do not add up"),
    ],
)
def test_contributions_that_do_not_explain_the_risk_are_refused(
    change: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]], message: str
) -> None:
    table = features.build_table(_processed({}, {"ksi": True}), {}, SPECS)
    model_input = features.select(table, ALLOWLIST)
    model = ExplainedModel(change(_split(2, model_input.shape[1])))
    with pytest.raises(ValueError, match=message):
        gate.explain_risk(model, model_input, ALLOWLIST)


class UnconvergedModel(StubModel):
    """Warns, as scikit-learn's solvers do, that its fit did not converge."""

    def fit(self, frame: pd.DataFrame, target: pd.Series, /) -> UnconvergedModel:
        warnings.warn("lbfgs failed to converge", ConvergenceWarning, stacklevel=2)
        return self


def test_the_gate_refuses_a_fit_that_does_not_converge() -> None:
    table = features.build_table(_processed({}, {"ksi": True}), {}, SPECS)
    with pytest.raises(ConvergenceWarning, match="converge"):
        gate.fit(UnconvergedModel(), features.select(table, ALLOWLIST), table["ksi"], ALLOWLIST)


class NotingModel(StubModel):
    """Warns of something that is not a convergence failure."""

    def fit(self, frame: pd.DataFrame, target: pd.Series, /) -> NotingModel:
        warnings.warn("a note, not a failure", UserWarning, stacklevel=2)
        return self


def test_the_gate_turns_only_convergence_warnings_into_errors() -> None:
    table = features.build_table(_processed({}, {"ksi": True}), {}, SPECS)
    with pytest.warns(UserWarning, match="a note"):
        gate.fit(NotingModel(), features.select(table, ALLOWLIST), table["ksi"], ALLOWLIST)


def test_the_baselines_read_each_feature_kind_from_the_table() -> None:
    table = features.build_table(_processed(), {}, SPECS)
    kinds = baselines.feature_kinds(features.select(table, ALLOWLIST))
    assert kinds == {name: SPECS[name].kind for name in ALLOWLIST.permitted()}


def test_read_processed_reads_only_what_the_features_need(tmp_path: Path) -> None:
    path = tmp_path / "collisions.parquet"
    _processed().assign(
        collision_severity="3", did_police_officer_attend_scene_of_accident="1"
    ).to_parquet(path, index=False)
    read = features.read_processed(path, SPECS)
    assert set(read.columns) == set(DEFAULTS)


def _systems(directory: Path, saved: pd.DataFrame) -> list[str]:
    """A config pinning ``SYSTEMS`` and a saved adoption table (``saved``), as stage arguments."""
    table = directory / "reporting_systems.csv"
    table.write_bytes(rs.canonical_csv(saved))
    config = directory / "reporting_systems.yaml"
    values = {
        "url": "https://example.test/guide",
        "verified_on": "2026-12-03",
        "header": ["Police Force", "System Used", "Adoption Date"],
        "sha256": hashlib.sha256(rs.canonical_csv(SYSTEMS)).hexdigest(),
        "merged_forces": MERGED,
        "not_adopted": ["Gamma"],
    }
    config.write_text(yaml.safe_dump(values), encoding="utf-8")
    return ["--systems-config", str(config), "--systems-table", str(table)]


def _stage(
    tmp_path: Path, *rows: Mapping[str, object], saved: pd.DataFrame = SYSTEMS
) -> tuple[list[str], Path, Path]:
    processed = tmp_path / "collisions.parquet"
    _processed(*rows).to_parquet(processed, index=False)
    labels = {("collision", "police_force"): FORCE_LABELS}
    guide = write_guide(tmp_path / "data-guide.xlsx", labels)
    output = tmp_path / "features" / "collisions.parquet"
    report = tmp_path / "features.json"
    args = ["--processed", str(processed), "--guide", str(guide), *_systems(tmp_path, saved)]
    return [*args, "--output", str(output), "--report", str(report)], output, report


def test_the_stage_writes_the_table_and_its_report(tmp_path: Path) -> None:
    args, output, report = _stage(
        tmp_path,
        {"collision_year": 2019},
        {"collision_year": 2023, "road_type": "3"},
        {"collision_year": 2025, "latitude": ""},
    )
    assert features.main(args) == 0
    written = pd.read_parquet(output)
    assert list(written.columns) == [*features.KEYS, *features.LABELS, *SPECS]
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["shift_reference_years"] == [2019, 2020, 2021, 2022]
    years = payload["years"]
    assert years["2023"]["rows"] == 1
    assert years["2025"]["missing_share"]["latitude"] == 1.0
    assert years["2019"]["category_shift"]["road_type"] == 0.0
    assert years["2023"]["category_shift"]["road_type"] == 1.0
    assert "latitude" not in years["2023"]["category_shift"]
    assert years["2019"]["flag_rows"] == {
        "pedestrian_casualty": 0,
        "cyclist_involved": 0,
        "motorcycle_involved": 1,
        "hgv_involved": 0,
        "bus_or_coach_involved": 0,
        "reporting_regime": 1,
    }
    assert [p.name for p in output.parent.iterdir()] == ["collisions.parquet"]


def test_every_switch_date_comes_from_the_table_the_stage_reads(tmp_path: Path) -> None:
    """Through the stage, each force switches on the first day of its month in the saved table.

    The table is the fixture's, pinned by the fixture config; a former force (91) takes its
    successor's date.
    """
    rows, expected = [], []
    for code, label in FORCE_LABELS.items():
        for adopted in SYSTEMS.loc[SYSTEMS["force"] == MERGED.get(label, label), "adopted"]:
            start = date.fromisoformat(f"{adopted}-01")
            for day, injury_based in ((start - timedelta(days=1), False), (start, True)):
                rows.append(
                    {
                        "collision_year": day.year,
                        "police_force": str(code),
                        "date": day.strftime("%d/%m/%Y"),
                    }
                )
                expected.append(injury_based)
    args, output, _ = _stage(tmp_path, *rows)
    assert features.main(args) == 0
    assert pd.read_parquet(output)["reporting_regime"].tolist() == expected


def test_a_saved_table_that_is_not_the_pinned_one_stops_the_stage(tmp_path: Path) -> None:
    """A date cannot be overridden by editing the saved table: the pin would have to change."""
    edited = SYSTEMS.assign(adopted=["2015-11", "2021-02"])
    args, output, report = _stage(tmp_path, {"collision_year": 2019}, saved=edited)
    with pytest.raises(rs.ReportingSystemsError, match="pinned table"):
        features.main(args)
    assert not output.exists()
    assert not report.exists()


def test_the_stage_refuses_a_self_reported_code_with_the_guide_s_labels(tmp_path: Path) -> None:
    """The fixture guide labels light_conditions 9 as self-reported, as DfT's guide does."""
    args, output, _ = _stage(tmp_path, {"collision_year": 2019, "light_conditions": "9"})
    with pytest.raises(features.FeatureBuildError, match="light_conditions"):
        features.main(args)
    assert not output.exists()


def test_the_stage_needs_rows_in_the_reference_years(tmp_path: Path) -> None:
    args, output, report = _stage(tmp_path, {"collision_year": 2023})
    with pytest.raises(features.FeatureBuildError, match="reference years"):
        features.main(args)
    assert not output.exists()
    assert not report.exists()


def test_a_failed_write_leaves_no_partial_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(features.os, "replace", fail)
    args, output, _ = _stage(tmp_path, {"collision_year": 2019})
    with pytest.raises(OSError, match="disk full"):
        features.main(args)
    assert list(output.parent.iterdir()) == []
