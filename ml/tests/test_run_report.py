"""The run's tables say what the metrics file says, and what the protocol asks (issue #21)."""

from __future__ import annotations

import copy
import json
import re
from typing import Any

import pytest

from goldenhour.test_run import report
from run_world import DRIFT_YEAR, TEST_YEAR


@pytest.fixture
def payload(metrics_file: bytes) -> dict[str, Any]:
    found: dict[str, Any] = json.loads(metrics_file)
    return found


@pytest.fixture
def test_year(payload: dict[str, Any]) -> dict[str, Any]:
    found: dict[str, Any] = payload["years"][str(TEST_YEAR)]
    return found


def section(text: str, title: str) -> str:
    """The part of the first year under a heading."""
    after = text.split(f"### {title}\n", 1)[1]
    return re.split(r"\n#{1,3} ", after)[0]


def rows(text: str) -> dict[str, list[str]]:
    """A section's table rows, by their first cell. A later table does not replace a row."""
    found: dict[str, list[str]] = {}
    for line in text.splitlines():
        if line.startswith("| "):
            name, *cells = (cell.strip() for cell in line.strip("|").split("|"))
            found.setdefault(name, cells)
    return found


def shown(value: dict[str, float], decimals: int = 3) -> str:
    low, middle, high = (
        f"{round(value[key], decimals) + 0.0:.{decimals}f}"
        for key in ("lower", "estimate", "upper")
    )
    return f"{middle} ({low} to {high})"


def test_the_tables_hold_the_metrics_file_s_numbers(
    payload: dict[str, Any], test_year: dict[str, Any]
) -> None:
    text = report.table_of(payload)
    headline = rows(section(text, "Every model"))
    models = test_year["models"]
    assert headline["PR-AUC"][:4] == [shown(m["metrics"]["pr_auc"]) for m in models.values()]
    assert headline["Brier score"][1] == "not a probability"
    assert headline["Calibration slope"][0] == "undefined"
    fixed = rows(section(text, "At the thresholds frozen on the validation year"))
    rate = models["lightgbm"]["metrics"]["alert_rate_at_fixed_20"]
    assert fixed["Alert rate, fixed 20% threshold"][3] == shown(rate)
    differences = section(text, "Differences")
    less = test_year["comparisons"]["lightgbm_minus_heuristic"]["pr_auc"]
    assert f"| LightGBM minus rule heuristic | PR-AUC | {shown(less, 4)} |" in differences

    groups = rows(section(text, "Subgroups of LightGBM"))
    night = test_year["subgroups"]["light"]["groups"]["night"]
    assert groups["Light: Darkness"][0] == f"{night['collisions']:,}"
    assert groups["Light: Darkness"][2] == shown(night["metrics"]["pr_auc"])
    assert "Recording system: Listed by DfT as Other" in groups
    title = "Key secondary analysis: collisions under injury-based reporting only"
    secondary = test_year["key_secondary"]
    assert shown(secondary["lightgbm_minus_heuristic"], 4) in section(text, title)

    variants = rows(section(text, "Sensitivity models"))
    s4a = test_year["variants"]["flag_switch_months"]
    assert variants["S4a, flag-derived switch months"][0] == shown(s4a["metrics"]["pr_auc"])
    assert shown(s4a["minus_primary"]["pr_auc"], 4) in section(text, "Sensitivity models")
    curve = rows(section(text, "Decision curve"))
    assert list(curve)[1:] == [f"{t}%" for t in range(5, 55, 5)]
    assert curve["20%"][0] == f"{models['lightgbm']['net_benefit'][15]:.4f}"


def test_s4b_shows_every_offset_beside_dft_s_dates(
    payload: dict[str, Any], test_year: dict[str, Any]
) -> None:
    text = report.table_of(payload)
    title = f"### S4b: other adoption dates for the forces that switch in {TEST_YEAR}"
    whole, alone = text.split(title)[1].split("\n## ")[0].split("#### ")[1:]
    labels = ["1 month earlier", "1 month later", *(f"{n} months later" for n in range(2, 12))]
    for part, name in ((whole, "whole_year"), (alone, "switchers")):
        found, group = rows(part), test_year["shifted_dates"]["groups"][name]
        assert [label for label in found if "month" in label] == labels
        assert found["DfT's dates"][1] == shown(group["dft_dates"]["metrics"]["pr_auc"])
        assert found["3 months later"][1] == shown(group["offsets"]["3"]["metrics"]["pr_auc"])
        assert shown(group["offsets"]["3"]["minus_primary"]["pr_auc"], 4) in part
        change = group["offsets"]["-1"]["change"]["ece"]
        assert f"({round(change, 4) + 0.0:.4f})" in found["ECE"][1]
    assert whole.startswith(f"All of {TEST_YEAR}\n")
    assert "are these collisions' own" in alone
    assert text.count("S4b: other adoption dates") == 1


@pytest.mark.parametrize("beats", [True, False])
def test_the_decision_is_the_file_s(payload: dict[str, Any], *, beats: bool) -> None:
    year = payload["years"][str(TEST_YEAR)]
    year["primary_comparison"]["model_beats_heuristic"] = beats
    opening = report.table_of(payload).split("## ", 1)[0]
    assert ("**the model beats the heuristic**" in opening) is beats
    assert ("**the model is not shown to beat the heuristic**" in opening) is not beats
    assert "Every other comparison below is descriptive." in opening


def test_what_the_protocol_asks_to_say_is_said(payload: dict[str, Any]) -> None:
    text = " ".join(report.table_of(payload).split())
    for wording in (
        # §3: what the outcome is, and S4a's name and limits.
        "Recorded KSI reflects both how severe a collision was and how its police force records",
        "is not automatically a better identification of severe injuries",
        "flag-derived switch months",
        "never verified adoption dates",
        "The resolution is one month",
        "The majority threshold, 0.5, is a convention",
        "does not remove recording practice",
        # ADR-0014, ADR-0011 and ADR-0025.
        "are biased upward, most of all in a small group, and the interval can exclude 0 even",
        f"{DRIFT_YEAR} was recorded under the new specification, and {TEST_YEAR} probably was",
        "The resamples are of these collisions too",
        # The budgets are the file's.
        "when each model flags its own top 10, 20 or 30%",
        "Alert rate at the year's 20% cut-off",
        # §7 and §10.
        "likely too narrow",
        "Any later analysis of the test year is post hoc",
        f"{DRIFT_YEAR} is a robustness check",
        "No model was calibrated again",
    ):
        assert wording in text, wording
    # S4a is the test year's: its notes must not appear where it has no numbers.
    drift = text.split(f"## {DRIFT_YEAR}, the drift year")[1].split("## How to read")[0]
    assert "S4a" not in drift
    assert "S4b" not in drift


def test_a_small_group_or_curve_has_no_number(payload: dict[str, Any]) -> None:
    year = payload["years"][str(TEST_YEAR)]
    year["subgroups"]["country"]["groups"]["wales"] = {"label": "Wales", "reported": False}
    year["models"]["lightgbm"]["calibration_curve"] = None
    year["shifted_dates"]["groups"]["switchers"] = {"reported": False}
    text = report.table_of(payload)
    assert set(rows(section(text, "Subgroups of LightGBM"))["Country: Wales"]) == {"too small"}
    curve = rows(section(text, "Calibration curve"))
    assert curve["1"][0] == "too small"
    assert re.fullmatch(r"0\.\d{3} / 0\.\d{3}", curve["1"][1])
    assert "This group is too small." in text


def test_a_curve_with_fewer_bins_leaves_the_others_empty(payload: dict[str, Any]) -> None:
    curve = payload["years"][str(TEST_YEAR)]["models"]["lightgbm"]["calibration_curve"]
    for values in curve.values():
        del values[-1]
    cells = rows(section(report.table_of(payload), "Calibration curve"))["10"]
    assert cells[0] == "none"


def test_the_tables_use_nothing_but_the_file(payload: dict[str, Any]) -> None:
    before = copy.deepcopy(payload)
    assert report.table_of(payload) == report.table_of(before)
    assert payload == before


def test_a_number_that_rounds_to_zero_has_no_sign() -> None:
    assert report._cell(-0.00001) == "0.000"
    assert report._difference({"estimate": -1e-9, "lower": -0.2, "upper": 0.1}) == (
        "0.0000 (-0.2000 to 0.1000)"
    )
    assert report._cell(None) == "undefined"
