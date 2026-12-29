"""Tests for the excess by place, its table and its figure (issue #20, ADR-0027).

Synthetic data only, but for the tests of the committed outputs."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import yaml

from goldenhour.evaluation import figures
from goldenhour.features.table import DEFAULT_FEATURES_PATH
from goldenhour.params import load_params
from goldenhour.spatial import (
    authority_report,
    excess,
    expected_risk,
    hexagon_report,
    hexagons,
)
from goldenhour.spatial.authority_report import (
    BELOW,
    MORE,
    OTHER,
    conclusion,
    result_of,
    table_of,
)
from goldenhour.spatial.excess import analyse, between_variance, totals, two_sided
from goldenhour.spatial.grid import H3Grid

ROOT = Path(__file__).resolve().parents[2]
PARAMS = load_params()
SPATIAL = expected_risk.load_spatial_config()
LEVEL = PARAMS.evaluation.confidence_level
EPSILON = PARAMS.evaluation.calibration.probability_epsilon
YEARS = [*PARAMS.splits.train_years, *PARAMS.splits.validation_years]
STAGES = {
    "expected_risk_lightgbm",
    "excess_by_authority",
    "report_excess_by_authority",
    "excess_by_hexagon",
    "report_excess_by_hexagon",
}
RISK_METRICS = {
    "train_years": [2019, 2020, 2021, 2022],
    "folds": [{"authorities": 41, "collisions": 1000, "ksi": 224, "expected_ksi": 250.0}],
    "years": {
        "2019": {
            "collisions": 1000,
            "ksi": 224,
            "ksi_rate": 0.224,
            "mean_risk_before_matching": 0.25,
            "shift": -0.1234,
            "calibration_slope": 1.0456,
            "roc_auc": 0.6789,
        }
    },
}


def _collisions(sizes: dict[str, int], true_excess: dict[str, float], seed: int) -> pd.DataFrame:
    """Collisions with known expected risks, and outcomes that add each place's excess."""
    rng = np.random.default_rng(seed)
    frames = []
    for code, size in sizes.items():
        expected = rng.uniform(0.15, 0.35, size)
        frames.append(
            pd.DataFrame(
                {
                    "local_authority": code,
                    "collision_year": rng.choice(YEARS, size),
                    "ksi": rng.random(size) < expected + true_excess.get(code, 0.0),
                    "reporting_regime": rng.random(size) < 0.6,
                    "expected": expected,
                }
            )
        )
    return pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=0)


def _analysed(frame: pd.DataFrame) -> dict[str, Any]:
    return analyse(totals(frame, frame["local_authority"]), SPATIAL, confidence=LEVEL)


def _codes(count: int) -> list[str]:
    return [f"E{number:08d}" for number in range(count)]


# --- the counts ---------------------------------------------------------------------------------


def test_totals_count_each_place() -> None:
    frame = pd.DataFrame(
        {
            "ksi": [True, False, True, False],
            "expected": [0.5, 0.2, 0.3, 0.1],
            "reporting_regime": [True, False, True, True],
        },
        index=[7, 3, 5, 1],
    )
    found = totals(frame, pd.Series(["B", "B", "A", "B"], index=frame.index))
    assert list(found.index) == ["A", "B"]
    assert found.loc["B", ["collisions", "observed", "injury_based"]].tolist() == [3, 1, 2]
    assert found.loc["B", "expected"] == pytest.approx(0.8)
    assert found.loc["B", "variance"] == pytest.approx(0.25 + 0.16 + 0.09)


# --- the between-place variance -----------------------------------------------------------------


def test_between_variance_with_equal_sampling_variances_has_a_closed_form() -> None:
    excess_values = np.array([0.1, -0.2, 0.05, 0.12])
    within = np.full(4, 0.004)
    expected = float(np.mean(excess_values**2)) - 0.004
    assert between_variance(excess_values, within) == pytest.approx(expected, rel=1e-12)


def test_between_variance_solves_its_equation_with_unequal_sampling_variances() -> None:
    rng = np.random.default_rng(3)
    within = rng.uniform(1e-5, 4e-3, 150)
    values = rng.normal(0.0, np.sqrt(within + 0.03**2))
    found = between_variance(values, within)
    assert found > 0.0
    assert np.mean(values**2 / (within + found)) == pytest.approx(1.0, rel=1e-10)


def test_between_variance_is_zero_when_chance_explains_the_spread() -> None:
    assert between_variance([0.01, -0.01], [0.01, 0.01]) == 0.0
    # The mean is exactly 1 at 0.
    assert between_variance([0.1, -0.1], [0.1**2, 0.1**2]) == 0.0


@pytest.mark.parametrize(
    ("values", "within"), [([], []), ([0.1], [0.0]), ([0.1], [-1.0]), ([0.1, 0.2], [0.1])]
)
def test_between_variance_refuses_bad_inputs(values: list[float], within: list[float]) -> None:
    with pytest.raises(ValueError, match="sampling variance"):
        between_variance(values, within)


# --- the analysis -------------------------------------------------------------------------------


def test_the_analysis_agrees_with_a_direct_calculation() -> None:
    sizes = {"C": 400, "A": 900, "B": 60}
    frame = _collisions(sizes, {"A": 0.12, "C": -0.08}, seed=4)
    found = _analysed(frame)
    assert list(found["places"]) == ["A", "B", "C"]
    between = found["between_sd"] ** 2
    everyone = frame["expected"] * (1.0 - frame["expected"])
    assert found["mean_variance"] == pytest.approx(everyone.sum() / len(frame))
    checked = []
    for code, place in found["places"].items():
        rows = frame[frame["local_authority"] == code]
        p, n = rows["expected"], len(rows)
        difference = rows["ksi"].mean() - p.mean()
        sampling = (p * (1.0 - p)).sum() / n**2
        kept = between / (between + sampling)
        half = 1.959963984540054 * (kept * sampling) ** 0.5
        assert place["collisions"] == n
        assert place["observed"] == rows["ksi"].sum()
        assert place["expected"] == pytest.approx(p.sum())
        assert place["observed_rate"] == pytest.approx(rows["ksi"].mean())
        assert place["expected_rate"] == pytest.approx(p.mean())
        assert place["injury_based_share"] == pytest.approx(rows["reporting_regime"].mean())
        assert place["excess"] == pytest.approx(difference)
        assert place["standard_error"] == pytest.approx(sampling**0.5)
        assert place["z"] == pytest.approx(difference / sampling**0.5)
        assert place["shrunk"]["estimate"] == pytest.approx(kept * difference)
        assert place["shrunk"]["lower"] == pytest.approx(kept * difference - half)
        assert place["shrunk"]["upper"] == pytest.approx(kept * difference + half)
        assert place["more_severe"] is bool(kept * difference - half > 0.0)
        checked.append(difference**2 / (sampling + between))
    assert np.mean(checked) == pytest.approx(1.0)
    assert found["places"]["A"]["more_severe"]


def test_one_funnel_curve_is_exact_for_every_place() -> None:
    frame = _collisions({"A": 900, "B": 60, "C": 400}, {}, seed=5)
    # B's collisions are riskier, so its variance per collision is larger.
    frame.loc[frame["local_authority"] == "B", "expected"] = 0.5
    found = _analysed(frame)
    for place in found["places"].values():
        curve = (found["mean_variance"] / place["effective_collisions"]) ** 0.5
        assert curve == pytest.approx(place["standard_error"])
    assert found["places"]["B"]["effective_collisions"] < 60


def test_the_funnel_gives_the_widest_limit_crossed() -> None:
    assert two_sided(0.95) == pytest.approx(1.959964, abs=1e-6)
    assert two_sided(0.998) == pytest.approx(3.090232, abs=1e-6)
    levels = SPATIAL.funnel_levels
    assert [excess._beyond(z, levels) for z in (0.0, 1.95, -1.95)] == [None] * 3
    assert [excess._beyond(z, levels) for z in (1.97, -1.97, 3.08)] == [0.95] * 3
    assert [excess._beyond(z, levels) for z in (3.1, -9.0)] == [0.998] * 2


def test_a_small_place_is_listed_without_a_rate_and_leaves_the_others_unchanged() -> None:
    sizes = {"A": 500, "B": 300, "C": SPATIAL.min_collisions}
    frame = _collisions(sizes, {"A": 0.1}, seed=6)
    without = _analysed(frame)
    small = _collisions({"D": SPATIAL.min_collisions - 1}, {"D": 0.65}, seed=7)
    found = _analysed(pd.concat([frame, small]))
    assert found["too_small"] == {"D": SPATIAL.min_collisions - 1}
    assert found["counts"].pop("places") == 4
    assert found["counts"].pop("too_small") == 1
    assert (without["counts"].pop("places"), without["counts"].pop("too_small")) == (3, 0)
    assert found | {"too_small": {}} == without


def test_shrinkage_pulls_a_small_place_further_than_a_large_one() -> None:
    sizes = {code: 800 for code in _codes(30)} | {"SMALL": 40, "LARGE": 8000}
    truth = {code: 0.05 * (-1) ** i for i, code in enumerate(_codes(30))}
    found = _analysed(_collisions(sizes, truth | {"SMALL": 0.15, "LARGE": 0.05}, seed=8))
    small, large = found["places"]["SMALL"], found["places"]["LARGE"]
    kept = {
        name: place["shrunk"]["estimate"] / place["excess"]
        for name, place in (("small", small), ("large", large))
    }
    assert 0.0 < kept["small"] < 0.6 < 0.9 < kept["large"] < 1.0


def test_a_known_excess_is_recovered() -> None:
    """Many places with a true spread of 4 points: the spread, and the intervals' coverage."""
    rng = np.random.default_rng(9)
    codes = _codes(400)
    truth = dict(zip(codes, rng.normal(0.0, 0.04, len(codes)), strict=True))
    sizes = dict(zip(codes, rng.integers(60, 2500, len(codes)).tolist(), strict=True))
    found = _analysed(_collisions(sizes, truth, seed=10))
    assert found["between_sd"] == pytest.approx(0.04, abs=0.006)
    covered = [
        place["shrunk"]["lower"] <= truth[code] <= place["shrunk"]["upper"]
        for code, place in found["places"].items()
    ]
    assert np.mean(covered) == pytest.approx(0.95, abs=0.03)
    # Where the rule finds an excess, there is one, but for a few chance findings.
    flagged = [code for code, place in found["places"].items() if place["more_severe"]]
    assert len(flagged) > 50
    assert np.mean([truth[code] > 0.0 for code in flagged]) > 0.97


def test_no_excess_gives_almost_no_flagged_place() -> None:
    codes = _codes(400)
    rng = np.random.default_rng(11)
    sizes = dict(zip(codes, rng.integers(60, 2500, len(codes)).tolist(), strict=True))
    found = _analysed(_collisions(sizes, {}, seed=12))
    assert found["between_sd"] < 0.006
    assert found["counts"]["more_severe"] <= 4
    # The funnel does not shrink: chance alone puts about 5% of the places outside its limits.
    outside = found["counts"]["outside_funnel"]
    assert outside["0.95"] == pytest.approx(20, abs=12)
    assert outside["0.998"] <= 4
    assert found["counts"]["outside_funnel_by_chance"]["0.95"] == pytest.approx(20.0)


def test_without_between_variance_every_shrunk_excess_is_zero() -> None:
    expected = np.full(400, 0.25)
    frame = pd.DataFrame(
        {
            "local_authority": np.repeat(["A", "B"], 200),
            "ksi": np.tile([True, False, False, False], 100),
            "reporting_regime": True,
            "expected": expected,
        }
    )
    found = _analysed(frame)
    assert found["between_sd"] == 0.0
    for place in found["places"].values():
        assert place["shrunk"] == {"estimate": 0.0, "lower": 0.0, "upper": 0.0}
        assert result_of(place) == OTHER
    assert found["counts"]["more_severe"] == found["counts"]["entirely_below_0"] == 0


def test_the_counts_follow_the_places() -> None:
    sizes = {code: 900 for code in _codes(40)}
    truth = {code: (0.1, 0.0, -0.1)[i % 3] for i, code in enumerate(_codes(40))}
    found = _analysed(_collisions(sizes, truth, seed=13))
    places, counts = found["places"].values(), found["counts"]
    assert counts["more_severe"] == sum(result_of(place) == MORE for place in places) > 5
    assert counts["entirely_below_0"] == sum(result_of(place) == BELOW for place in places) > 5
    for level in ("0.95", "0.998"):
        reached = [p["beyond"] is not None and p["beyond"] >= float(level) for p in places]
        assert counts["outside_funnel"][level] == sum(reached)


# --- the stage ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def predictions(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("excess") / "expected_risk.parquet"
    sizes = {code: 700 for code in _codes(20)} | {"E99999999": 12, "-1": 50}
    truth = {code: 0.12 * (-1) ** i for i, code in enumerate(_codes(20))}
    frame = _collisions(sizes, truth | {"-1": 0.5}, seed=14).reset_index(drop=True)
    for _, rows in frame.groupby("collision_year"):
        frame.loc[rows.index, "expected"], _ = expected_risk.matched(
            rows["ksi"].astype(float), rows["expected"], EPSILON
        )
    frame.to_parquet(path, index=False)
    return path


@pytest.fixture(scope="module")
def payload(predictions: Path) -> dict[str, Any]:
    return excess.run(
        predictions,
        params=PARAMS,
        spatial=SPATIAL,
        metrics_path=predictions.parent / "new" / "excess.json",
    )


def test_the_stage_maps_every_collision_with_an_authority(
    predictions: Path, payload: dict[str, Any]
) -> None:
    frame = pd.read_parquet(predictions)
    assert payload["years"] == YEARS
    assert payload["collisions"] == len(frame)
    assert payload["ksi"] == frame["ksi"].sum()
    assert payload["without_authority"] == 50
    assert "-1" not in payload["places"]
    assert payload["too_small"] == {"E99999999": 12}
    assert sum(p["collisions"] for p in payload["places"].values()) == 700 * 20
    assert list(payload["places"]) == sorted(payload["places"])
    assert payload["min_collisions"] == 30
    assert (payload["confidence"], payload["funnel_levels"]) == (0.95, [0.95, 0.998])


def test_the_regimes_total_every_collision(predictions: Path, payload: dict[str, Any]) -> None:
    frame = pd.read_parquet(predictions)
    for name, value in (("injury_based", True), ("severity_based", False)):
        rows, entry = frame[frame["reporting_regime"] == value], payload["by_regime"][name]
        assert entry["collisions"] == len(rows)
        assert entry["observed_rate"] == pytest.approx(rows["ksi"].mean())
        assert entry["expected_rate"] == pytest.approx(rows["expected"].mean())
        assert entry["excess"] == pytest.approx(rows["ksi"].mean() - rows["expected"].mean())


@pytest.mark.parametrize("change", ["extra", "missing"])
def test_the_stage_refuses_other_years(predictions: Path, tmp_path: Path, change: str) -> None:
    frame = pd.read_parquet(predictions)
    if change == "extra":
        frame.loc[frame.index[0], "collision_year"] = PARAMS.splits.test_years[0]
    else:
        frame = frame[frame["collision_year"] != YEARS[0]]
    frame.to_parquet(tmp_path / "p.parquet", index=False)
    with pytest.raises(RuntimeError, match="expected the years"):
        excess.run(
            tmp_path / "p.parquet",
            params=PARAMS,
            spatial=SPATIAL,
            metrics_path=tmp_path / "out.json",
        )
    assert not (tmp_path / "out.json").exists()


def test_the_stage_refuses_unmatched_risks(predictions: Path, tmp_path: Path) -> None:
    frame = pd.read_parquet(predictions)
    one_year = frame["collision_year"] == YEARS[2]
    frame.loc[one_year, "expected"] *= 1.001
    frame.to_parquet(tmp_path / "p.parquet", index=False)
    with pytest.raises(RuntimeError, match="not its recorded KSI"):
        excess.run(
            tmp_path / "p.parquet",
            params=PARAMS,
            spatial=SPATIAL,
            metrics_path=tmp_path / "out.json",
        )


# --- the table and the figure -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lower", "upper", "result"),
    [
        (0.001, 0.02, MORE),
        (0.0, 0.02, OTHER),
        (-0.01, 0.02, OTHER),
        (-0.02, 0.0, OTHER),
        (-0.02, -0.001, BELOW),
    ],
)
def test_the_rule_needs_the_whole_interval_on_one_side(
    lower: float, upper: float, result: str
) -> None:
    assert result_of({"shrunk": {"lower": lower, "upper": upper}}) == result


def test_the_conclusion_uses_the_wording_fixed_in_advance(payload: dict[str, Any]) -> None:
    text = conclusion(payload)
    assert "**10 of the 20 authorities with at least 30 collisions are more severe" in text
    assert "than expected**" in text
    assert "recorded collisions of 2019 to 2023 were more severe than expected given their" in text
    assert "The other 10 are not shown to be more severe than expected; 10 of these" in text
    assert f"{100 * payload['between_sd']:.1f} percentage points" in text
    # A difference is not blamed on the places alone, whichever its sign.
    assert "In either direction, a difference can come from how severity is recorded" in text
    none = deepcopy(payload)
    none["counts"] |= {"more_severe": 0, "entirely_below_0": 0}
    assert "**0 of the 20 authorities" in conclusion(none)
    assert "The other 20 are not shown" in conclusion(none)


def test_without_a_spread_the_conclusion_does_not_sound_certain(payload: dict[str, Any]) -> None:
    text = conclusion(payload | {"between_sd": 0.0})
    assert "every shrunk excess is 0 and its interval has no width" in text
    assert "does not show that the authorities are alike" in text
    assert "standard deviation" not in text


def test_the_table_shows_every_authority_once_in_code_order(payload: dict[str, Any]) -> None:
    text = authority_report.table_of(payload, RISK_METRICS)
    rows = [line.split(" | ") for line in text.splitlines() if line.startswith("| E")]
    assert [row[0].removeprefix("| ") for row in rows] == sorted(payload["places"])
    for row, place in zip(rows, payload["places"].values(), strict=True):
        assert row[1] == f"{place['collisions']:,}"
        assert row[2] == f"{100 * place['injury_based_share']:.0f}%"
        assert row[3] == f"{100 * place['observed_rate']:.1f}%"
        assert row[4] == f"{100 * place['expected_rate']:.1f}%"
        assert float(row[5]) == pytest.approx(100 * place["excess"], abs=0.051)
        shown = row[6].replace("(", "").replace(")", "").replace(" to ", " ").split()
        values = [100 * place["shrunk"][key] for key in ("estimate", "lower", "upper")]
        assert [float(value) for value in shown] == pytest.approx(values, abs=0.051)
        assert row[8].removesuffix(" |") == result_of(place)
        if place["beyond"] is None:
            assert row[7] == "inside"
        else:
            side = "above" if place["excess"] > 0 else "below"
            assert row[7] == f"{side} {100 * place['beyond']:g}%"
    assert "E99999999 (12)" in text
    assert "not shown: 50 of 14,062 collisions" in text
    assert "It is not a ranking" in text
    assert "An excess is not a cause" in text
    assert "It is not a collision risk" in text


def test_the_table_reports_the_funnel_the_regimes_and_the_checks(payload: dict[str, Any]) -> None:
    text = authority_report.table_of(payload, RISK_METRICS)
    counts = payload["counts"]
    assert (
        f"of the 20 authorities, {counts['outside_funnel']['0.95']} are outside the 95% limits, "
        "where chance alone would put about 1.0"
    ) in text
    assert (
        f"{counts['outside_funnel']['0.998']} are outside the 99.8% limits, where chance alone "
        "would put about 0.0"
    ) in text
    regime = payload["by_regime"]["severity_based"]
    assert (
        f"| No injury-based system | {regime['collisions']:,} | "
        f"{100 * regime['observed_rate']:.1f}% | {100 * regime['expected_rate']:.1f}% | "
        f"{100 * regime['excess']:+.2f} |"
    ) in text
    # ADR-0011: the write-up says what the regime absorbs, and draws no conclusion from its excess.
    assert "can come from the recording or from the places that use it" in text
    assert "no conclusion is drawn from it" in text
    assert "absorbs any genuine place effect that the forces without an" in text
    assert "| 2019 | 1,000 | 22.4% | 25.0% | -0.123 | 1.046 | 0.679 |" in text
    assert "| 1 | 41 | 1,000 | 22.4% | 25.0% |" in text
    assert "trained on 2019 to 2022, without the authorities it scores" in text
    words = " ".join(text.split())
    assert "No authority is scored by a model that saw its outcomes" in words
    assert "without its location and without the trunk road flag" in words
    assert "can look more severe partly for that reason" in words
    assert "Too small" in text


def test_a_table_without_small_places_says_none(payload: dict[str, Any]) -> None:
    text = authority_report.table_of(payload | {"too_small": {}}, RISK_METRICS)
    assert "(collisions in brackets): none." in text


def test_rounding_never_hides_which_side_of_zero_a_bound_is() -> None:
    show = authority_report._shrunk
    assert show({"estimate": 0.02, "lower": 0.0002, "upper": 0.04}) == "+2.00 (+0.02 to +4.00)"
    assert show({"estimate": -0.02, "lower": -0.04, "upper": -0.0002}) == "-2.00 (-4.00 to -0.02)"
    assert show({"estimate": 0.0123, "lower": -0.0346, "upper": 0.0567}) == "+1.2 (-3.5 to +5.7)"
    # A bound of 0, or of floating-point noise, is shown as 0.
    assert show({"estimate": 0.0, "lower": 0.0, "upper": 0.0}) == "0.0 (0.0 to 0.0)"
    assert show({"estimate": 0.01, "lower": 1e-17, "upper": 0.02}) == "+1.0 (0.0 to +2.0)"


def test_the_funnel_plot_draws_every_authority_and_exact_limits(payload: dict[str, Any]) -> None:
    figure = authority_report.figure_of(payload)
    (axis,) = figure.axes
    lines = {str(line.get_label()): line for line in axis.lines}
    points = {
        name: lines[f"{name} ({count})"] for name, count in ((OTHER, 0), (BELOW, 10), (MORE, 10))
    }
    assert len(points[MORE].get_xdata()) == len(points[BELOW].get_xdata()) == 10
    drawn = sorted(
        (float(x), float(y))
        for line in points.values()
        for x, y in zip(line.get_xdata(), line.get_ydata(), strict=True)
    )
    places = payload["places"].values()
    assert drawn == sorted((p["effective_collisions"], 100 * p["excess"]) for p in places)
    for level in payload["funnel_levels"]:
        limit = lines[f"{100 * level:g}% limits"]
        found = np.interp(700.0, limit.get_xdata(), limit.get_ydata())
        expected = 100 * two_sided(level) * (payload["mean_variance"] / 700.0) ** 0.5
        assert found == pytest.approx(expected, rel=1e-3)
    assert axis.get_xscale() == "log"
    # The legend is below the plot, where it covers no authority.
    figure.canvas.draw()
    legend = axis.get_legend()
    assert legend is not None
    assert legend.get_window_extent().y1 <= axis.get_window_extent().y0
    colours = {style["color"] for style in authority_report.STYLES.values()}
    markers = {style["marker"] for style in authority_report.STYLES.values()}
    assert len(colours) == len(markers) == 3
    plt.close(figure)


def test_the_report_stage_writes_the_same_files_twice(
    payload: dict[str, Any], tmp_path: Path
) -> None:
    metrics_path, risk_path = tmp_path / "excess.json", tmp_path / "risk.json"
    metrics_path.write_text(json.dumps(payload), encoding="utf-8")
    risk_path.write_text(json.dumps(RISK_METRICS), encoding="utf-8")
    written = []
    for name in ("one", "two"):
        paths = authority_report.run(
            config=figures.load_config(),
            metrics_path=metrics_path,
            risk_metrics_path=risk_path,
            figure_path=tmp_path / name / "f.png",
            table_path=tmp_path / name / "t.md",
        )
        written.append([path.read_bytes() for path in paths])
    assert written[0] == written[1]
    assert written[0][1].decode("utf-8") == authority_report.table_of(payload, RISK_METRICS)


# --- the commands -------------------------------------------------------------------------------


def test_the_commands_run_the_project_s_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(excess, "run", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(authority_report, "run", lambda **kwargs: calls.append(kwargs))
    assert excess.main([]) == 0
    assert authority_report.main([]) == 0
    assert calls == [
        {"params": PARAMS, "spatial": SPATIAL},
        {"config": figures.load_config()},
    ]


def test_the_hexagons_commands_run_the_project_s_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []

    def record(*paths: Path, **kwargs: Any) -> None:
        calls.append((paths, kwargs))

    names = SimpleNamespace(field=lambda *field: SimpleNamespace(codes={"1": ".".join(field)}))
    monkeypatch.setattr(hexagons, "read_codebook", lambda: names)
    monkeypatch.setattr(hexagons, "run", record)
    monkeypatch.setattr(hexagon_report, "run", record)
    assert hexagons.main([]) == 0
    assert hexagon_report.main([]) == 0
    config = hexagons.load_hexagon_config()
    grids = [kwargs.pop("grid") for _, kwargs in calls]
    assert all(isinstance(grid, H3Grid) and grid.resolution == config.resolution for grid in grids)
    assert calls == [
        (
            (expected_risk.DEFAULT_PREDICTIONS_PATH, DEFAULT_FEATURES_PATH),
            {
                "force_names": {"1": "collision.police_force"},
                "params": PARAMS,
                "spatial": SPATIAL,
                "hexagons": config,
            },
        ),
        ((), {"maps_dpi": config.maps_dpi, "config": figures.load_config()}),
    ]


def test_the_default_paths_are_the_ones_dvc_tracks() -> None:
    """A stage that wrote elsewhere would fail only after its single real run."""
    stages = _stages()

    def tracked(*paths: Path) -> set[str]:
        return {path.relative_to(ROOT).as_posix() for path in paths}

    assert _outputs(stages["expected_risk_lightgbm"]) == tracked(
        expected_risk.DEFAULT_PREDICTIONS_PATH, expected_risk.DEFAULT_METRICS_PATH
    )
    assert _outputs(stages["excess_by_authority"]) == tracked(excess.DEFAULT_METRICS_PATH)
    assert _outputs(stages["report_excess_by_authority"]) == tracked(
        authority_report.DEFAULT_FIGURE_PATH, authority_report.DEFAULT_TABLE_PATH
    )
    assert tracked(excess.DEFAULT_PREDICTIONS_PATH) <= set(stages["excess_by_authority"]["deps"])
    assert tracked(excess.DEFAULT_METRICS_PATH, authority_report.RISK_METRICS_PATH) <= set(
        stages["report_excess_by_authority"]["deps"]
    )
    assert _outputs(stages["excess_by_hexagon"]) == tracked(hexagons.DEFAULT_METRICS_PATH)
    assert _outputs(stages["report_excess_by_hexagon"]) == tracked(
        hexagon_report.DEFAULT_MAPS_PATH,
        hexagon_report.DEFAULT_FUNNEL_PATH,
        hexagon_report.DEFAULT_TABLE_PATH,
    )
    assert tracked(
        expected_risk.DEFAULT_PREDICTIONS_PATH,
        DEFAULT_FEATURES_PATH,
        hexagons.AUTHORITIES_PATH,
        hexagons.DEFAULT_CONFIG_PATH,
    ) <= set(stages["excess_by_hexagon"]["deps"])
    assert tracked(hexagons.DEFAULT_METRICS_PATH, hexagons.DEFAULT_CONFIG_PATH) <= set(
        stages["report_excess_by_hexagon"]["deps"]
    )
    for name, module in (
        ("expected_risk_lightgbm", expected_risk),
        ("excess_by_authority", excess),
        ("report_excess_by_authority", authority_report),
        ("excess_by_hexagon", hexagons),
        ("report_excess_by_hexagon", hexagon_report),
    ):
        assert stages[name]["cmd"] == f"python -m {module.__name__}"


def test_the_hexagons_stages_declare_what_they_use() -> None:
    """Without one of these, DVC would keep old maps after a change, and give no warning."""
    stages, source = _stages(), "ml/src/goldenhour/"
    shared = {
        "ml/configs/hexagons.yaml",
        *(f"{source}spatial/{name}.py" for name in ("hexagons", "grid", "excess", "expected_risk")),
        "uv.lock",
    }
    assert set(stages["excess_by_hexagon"]["deps"]) == shared | {
        "data/predictions/expected_risk.parquet",
        "data/features/collisions.parquet",
        "data/raw/data-guide.xlsx",
        "reports/metrics/excess_by_authority.json",
        f"{source}evaluation/validation.py",
        f"{source}features/table.py",
        f"{source}data/codebook.py",
        f"{source}params.py",
        "ml/configs/spatial.yaml",
        "ml/configs/codebook.yaml",
    }
    assert set(stages["excess_by_hexagon"]["params"]) == {
        "splits.train_years",
        "splits.validation_years",
        "evaluation.confidence_level",
    }
    assert set(stages["report_excess_by_hexagon"]["deps"]) == shared | {
        "reports/metrics/excess_by_hexagon.json",
        f"{source}spatial/hexagon_report.py",
        f"{source}spatial/authority_report.py",
        f"{source}evaluation/figures.py",
        "ml/configs/figures.yaml",
    }


def test_the_risk_per_collision_is_never_pushed() -> None:
    (out,) = _stages()["expected_risk_lightgbm"]["outs"]
    assert out == {"data/predictions/expected_risk.parquet": {"push": False}}


def test_the_values_by_authority_stay_out_of_the_metrics_comparison() -> None:
    """Their comparison is about 2 MB, and GitHub drops a run summary above 1 MiB."""
    stage = _stages()["excess_by_authority"]
    assert stage["outs"] == [{"reports/metrics/excess_by_authority.json": {"cache": False}}]
    assert "metrics" not in stage
    stage = _stages()["excess_by_hexagon"]
    assert stage["outs"] == [{"reports/metrics/excess_by_hexagon.json": {"cache": False}}]
    assert "metrics" not in stage


# --- the pipeline -------------------------------------------------------------------------------


def _stages() -> dict[str, dict[str, Any]]:
    stages: dict[str, dict[str, Any]] = yaml.safe_load(
        (ROOT / "dvc.yaml").read_text(encoding="utf-8")
    )["stages"]
    return stages


def _outputs(stage: dict[str, Any]) -> set[str]:
    listed = [*stage.get("outs", []), *stage.get("metrics", [])]
    return {out if isinstance(out, str) else next(iter(out)) for out in listed}


def test_nothing_outside_the_layer_depends_on_its_outputs() -> None:
    """ADR-0027: the layer changes nothing in the KSI model."""
    stages = _stages()
    assert set(stages) >= STAGES
    outputs = set().union(*(_outputs(stages[name]) for name in STAGES))
    assert len(outputs) == 9
    readers = {name for name, stage in stages.items() if outputs & set(stage["deps"])}
    assert readers == STAGES - {"expected_risk_lightgbm"}


def test_nothing_outside_the_layer_imports_it() -> None:
    source = ROOT / "ml" / "src" / "goldenhour"
    importers = {
        path.relative_to(source).parts[0]
        for path in source.rglob("*.py")
        if "goldenhour.spatial" in path.read_text(encoding="utf-8")
    }
    assert importers == {"spatial"}


# --- the committed outputs ----------------------------------------------------------------------


def _committed(name: str) -> dict[str, Any]:
    text = (ROOT / "reports" / "metrics" / name).read_text(encoding="utf-8")
    content: dict[str, Any] = json.loads(text)
    return content


def test_the_committed_table_is_the_committed_metrics() -> None:
    payload = _committed("excess_by_authority.json")
    risk = _committed("lightgbm_expected_risk.json")
    table = (ROOT / "reports" / "tables" / "excess_by_authority.md").read_text(encoding="utf-8")
    assert table == table_of(payload, risk)
    assert conclusion(payload) in table


def test_the_committed_results_follow_the_rules_fixed_in_advance() -> None:
    payload = _committed("excess_by_authority.json")
    risk = _committed("lightgbm_expected_risk.json")
    assert payload["years"] == YEARS
    assert [int(year) for year in risk["years"]] == YEARS
    assert payload["min_collisions"] == SPATIAL.min_collisions
    assert payload["funnel_levels"] == list(SPATIAL.funnel_levels)
    assert payload["confidence"] == LEVEL
    assert list(payload["places"]) == sorted(payload["places"])
    for place in payload["places"].values():
        assert place["collisions"] >= SPATIAL.min_collisions
        assert place["more_severe"] == (place["shrunk"]["lower"] > 0)
    assert all(count < SPATIAL.min_collisions for count in payload["too_small"].values())
    counted = [place["collisions"] for place in payload["places"].values()]
    total = sum(counted) + sum(payload["too_small"].values()) + payload["without_authority"]
    assert total == payload["collisions"] == sum(fold["collisions"] for fold in risk["folds"])
    # Matching makes the expected KSI equal the recorded KSI, over every fold together.
    assert payload["ksi"] == sum(fold["ksi"] for fold in risk["folds"])
    assert payload["ksi"] == pytest.approx(sum(fold["expected_ksi"] for fold in risk["folds"]))


def test_the_committed_model_is_the_primary_s_configuration_without_the_place() -> None:
    risk = _committed("lightgbm_expected_risk.json")
    search = _committed("lightgbm_tuning.json")["best"]
    assert risk["configuration"]["trial"] == search["number"]
    assert risk["configuration"]["rounds"] == search["rounds"]
    assert risk["configuration"]["weighting"] == _committed("lightgbm.json")["chosen"]
    assert risk["configuration"]["seed"] == PARAMS.seeds[0]
    assert risk["train_years"] == list(PARAMS.splits.train_years)
    place = {"latitude", "longitude", "police_force", "local_authority", "trunk_road_flag"}
    assert not set(risk["features"]) & place
    assert "reporting_regime" in risk["features"]
