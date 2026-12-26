"""A second opinion on the run's numbers, without the project's functions for them (ADR-0028).

CI cannot repeat the evaluation, so this module computes the published numbers again. It uses numpy
and pandas, and none of the project's functions for metrics, bins, budgets, groups or
resampling: a mistake in one of those would show as a difference.

It covers every estimate and every size: each model's, the differences', the seeds' spread, the
curves', the subgroups', S4b's and the key secondary analysis's. It also applies protocol §8's
minimum again, to every group and curve. Of the intervals, it covers the primary comparison's, which
decides whether the model beats the heuristic (protocol §7).

It takes from the first computation what :func:`goldenhour.test_run.measure.load` read: the
outcomes, the predictions, the frozen thresholds, and which collisions fall under a system that DfT
lists as Other. A mistake there would not show here.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from goldenhour.models.baselines import DECISION_RULE_MIN_SCORE
from goldenhour.test_run.measure import (
    HEURISTIC,
    PRIMARY,
    SWITCHERS,
    TEST,
    WHOLE_YEAR,
    Cutoffs,
    Saved,
    Year,
)
from goldenhour.test_run.score import SWITCHER
from goldenhour.test_run.shifts import column

TOLERANCE = 1e-6
"""How far two values may be apart. The two ways of finding a calibration slope or intercept stop at
slightly different points; everything else agrees far more closely."""
ROOT_BOUND = 50.0
ROOT_WIDTH = 1e-12
"""Where the searches for the calibration intercept and slope begin and stop."""

Array = npt.NDArray[np.float64]
Found = Iterator[tuple[str, float | None, float | None]]
"""What a value is, the published one, and the one computed here."""


class CheckError(RuntimeError):
    """The second computation does not agree with the first."""


def ranked(y: Array, score: Array) -> pd.DataFrame:
    """One row per distinct score, the highest first: how many collisions, and how many KSI."""
    table = pd.DataFrame({"score": score, "ksi": y}).groupby("score")["ksi"].agg(["size", "sum"])
    return table.sort_index(ascending=False)


def average_precision(y: Array, score: Array) -> float:
    """The mean precision over KSI collisions, for ties in random order (ADR-0014)."""
    table = ranked(y, score)
    seen, hits = (table[name].cumsum() - table[name] for name in ("size", "sum"))
    alone = table["size"] == 1
    total = float((table["sum"] * (hits + 1) / (seen + 1))[alone].sum())
    for size, ksi, above, hit in zip(
        table["size"][~alone], table["sum"][~alone], seen[~alone], hits[~alone], strict=True
    ):
        place = np.arange(size)
        before = place * (ksi - 1) / (size - 1)
        total += float(np.sum(ksi / size * (hit + 1 + before) / (above + place + 1)))
    return total / float(y.sum())


def area_under_roc(y: Array, score: Array) -> float:
    """The probability that a KSI collision has the higher score, a tie counting one half."""
    ranks = pd.Series(score).rank(method="average").to_numpy()
    ksi = float(y.sum())
    return (float(ranks[y == 1].sum()) - ksi * (ksi + 1) / 2) / (ksi * (y.size - ksi))


def flagged(y: Array, score: Array, budget: float) -> tuple[float, float]:
    """KSI recall and precision when the top ``budget`` is flagged, ties sharing what is left."""
    table, wanted = ranked(y, score), budget * y.size
    above = table["size"].cumsum() - table["size"]
    share = ((wanted - above) / table["size"]).clip(0.0, 1.0)
    hits = float((share * table["sum"]).sum())
    return hits / float(y.sum()), hits / wanted


def at_threshold(y: Array, score: Array, cut: float, tied: float) -> dict[str, float | None]:
    """What a frozen cut-off gives."""
    above, at = score > cut, score == cut
    alerts = int(above.sum()) + tied * int(at.sum())
    hits = float(y[above].sum()) + tied * float(y[at].sum())
    return {
        "recall": hits / float(y.sum()),
        "precision": hits / alerts if alerts else None,
        "alert_rate": alerts / y.size,
    }


def _logit(risk: Array, epsilon: float) -> Array:
    p = np.minimum(np.maximum(risk, epsilon), 1 - epsilon)
    return np.asarray(np.log(p / (1 - p)), dtype=np.float64)


def _root(too_low: Callable[[float], bool]) -> float:
    """The value at which ``too_low`` stops being true, by halving."""
    low, high = -ROOT_BOUND, ROOT_BOUND
    while high - low > ROOT_WIDTH:
        middle = (low + high) / 2
        low, high = (middle, high) if too_low(middle) else (low, middle)
    return (low + high) / 2


def _expected(odds: Array) -> Array:
    return np.asarray((1 + np.tanh(odds / 2)) / 2, dtype=np.float64)


def _shift(y: Array, odds: Array) -> float:
    """What to add to the log-odds for as many KSI collisions to be expected as there were."""
    observed = float(y.sum())
    return _root(lambda shift: float(_expected(odds + shift).sum()) < observed)


def intercept(y: Array, risk: Array, epsilon: float) -> float:
    """Calibration in the large: the shift of the risk's log-odds."""
    return _shift(y, _logit(risk, epsilon))


def slope(y: Array, risk: Array, epsilon: float) -> float:
    """The factor of the log-odds that has the greatest likelihood, with its best shift.

    There, the expected KSI collisions have the observed ones' mean log-odds too. The first
    computation climbs the likelihood by Newton's method instead.
    """
    odds = _logit(risk, epsilon)
    width = float(odds.std())
    scaled = np.asarray((odds - odds.mean()) / width, dtype=np.float64)
    observed = float(y @ scaled)

    def too_low(factor: float) -> bool:
        turned = factor * scaled
        return float(_expected(turned + _shift(y, turned)) @ scaled) < observed

    return _root(too_low) / width


def bins_of(risk: Array, bins: int) -> pd.Series[int]:
    """Each collision's bin, with as many collisions in each bin as ties allow.

    The shares are ``linspace``'s, as in the first computation. ``k / bins`` differs from them in
    the last digit for some ``k``. Where a quantile falls on a collision, that is enough to put it
    in the next bin, and both ways are right.
    """
    inner = np.unique(np.quantile(risk, np.linspace(0, 1, bins + 1)[1:-1]))
    return pd.cut(pd.Series(risk), bins=[-np.inf, *inner, np.inf], right=False, labels=False)


def calibration_gap(y: Array, risk: Array, bins: int, among: npt.NDArray[np.bool_]) -> float:
    """ECE of the collisions ``among``, in the bins of the whole ``risk``."""
    table = pd.DataFrame({"bin": bins_of(risk, bins), "gap": risk - y}).loc[among]
    return float(table.groupby("bin")["gap"].sum().abs().sum()) / int(among.sum())


def benefit(y: Array, treated: npt.NDArray[np.bool_], threshold: float) -> float:
    """Net benefit: true alerts, less false ones at the threshold's odds, per collision."""
    true = float(y[treated].sum())
    false = int(treated.sum()) - true
    return (true - false * threshold / (1 - threshold)) / y.size


class _Settings:
    """What the published file says it was computed with."""

    def __init__(self, payload: Mapping[str, Any], epsilon: float) -> None:
        self.epsilon = epsilon
        self.bins: int = payload["calibration_bins"]
        self.budgets = {f"{round(100 * budget)}": budget for budget in payload["budgets"]}
        self.primary: float = payload["primary_alert_budget"]
        self.grid: list[float] = payload["decision_thresholds"]
        self.bootstrap: Mapping[str, Any] = payload["bootstrap"]
        self.collisions: int = payload["minimum"]["collisions"]
        self.ksi: int = payload["minimum"]["ksi"]

    def large(self, collisions: npt.ArrayLike, ksi: npt.ArrayLike) -> bool:
        """Whether every one of these groups may be shown (protocol §8)."""
        enough = np.asarray(collisions) >= self.collisions
        return bool(np.all(enough & (np.asarray(ksi) >= self.ksi)))


def _values(
    y: Array, score: Array, cutoffs: Cutoffs, settings: _Settings, *, probability: bool
) -> dict[str, float | None]:
    """Every number of protocol §6 for one model on one set of collisions."""
    values: dict[str, float | None] = {
        "pr_auc": average_precision(y, score),
        "roc_auc": area_under_roc(y, score),
    }
    for name, budget in settings.budgets.items():
        recall, precision = flagged(y, score, budget)
        values |= {f"recall_at_{name}": recall, f"precision_at_{name}": precision}
    for name, cut in cutoffs.items():
        found = at_threshold(y, score, cut.score, cut.tied_fraction)
        values |= {f"{field}_at_fixed_{name}": value for field, value in found.items()}
    if probability:
        p = np.minimum(np.maximum(score, settings.epsilon), 1 - settings.epsilon)
        constant = p.min() == p.max()
        everyone = np.ones(y.size, dtype=np.bool_)
        values |= {
            "brier": float(((score - y) ** 2).sum()) / y.size,
            "log_loss": -float(np.where(y == 1, np.log(p), np.log(1 - p)).sum()) / y.size,
            "calibration_intercept": intercept(y, score, settings.epsilon),
            "calibration_slope": None if constant else slope(y, score, settings.epsilon),
            "ece": None if constant else calibration_gap(y, score, settings.bins, everyone),
        }
    return values


def _compared(what: str, published: Mapping[str, Any], here: Mapping[str, float | None]) -> Found:
    """Every published value of a model beside the one computed here, with none left out."""
    if set(published) != set(here):
        raise CheckError(f"{what}: the published metrics are {sorted(published)}")
    for name, value in published.items():
        shown = value["estimate"] if isinstance(value, Mapping) else value
        yield f"{what}, {name}", shown, here[name]


def _sizes(what: str, published: Mapping[str, Any], y: Array) -> Found:
    """How many collisions a set has, and how many KSI."""
    here = {"collisions": float(y.size), "ksi": float(y.sum()), "ksi_rate": float(y.mean())}
    yield from _compared(what, {name: published[name] for name in here}, here)


def _shown(what: str, published: Mapping[str, Any], y: Array, settings: _Settings) -> bool:
    """Whether a group has numbers, which must be what its size asks for (protocol §8)."""
    large = settings.large(y.size, float(y.sum()))
    if published["reported"] != large:
        raise CheckError(f"{what}: with its size, 'reported' must be {large}")
    if not large and not set(published) <= {"label", "reported"}:
        raise CheckError(f"{what}: a group that is too small has numbers")
    return large


def _curves(
    what: str, published: Mapping[str, Any], y: Array, risk: Array, settings: _Settings
) -> Found:
    """The net benefits, and the calibration curve's bins."""
    for threshold, value in zip(settings.grid, published["net_benefit"], strict=True):
        yield f"{what}, net benefit at {threshold}", value, benefit(y, risk >= threshold, threshold)
    curve = published["calibration_curve"]
    rows = pd.DataFrame({"predicted": risk, "observed": y}).groupby(bins_of(risk, settings.bins))
    count = rows.size()
    here = {
        "count": count,
        "predicted": rows["predicted"].mean(),
        "observed": rows["observed"].mean(),
    }
    shown = settings.large(count, rows["observed"].sum())
    if (curve is not None) is not shown:
        asked = "shown" if shown else "withheld"
        raise CheckError(f"{what}: with its bins' sizes, the calibration curve must be {asked}")
    if curve is None:
        return
    for name, values in here.items():
        if len(curve[name]) != len(values):
            raise CheckError(f"{what}: the calibration curve has {len(curve[name])} bins")
        for index, (value, own) in enumerate(zip(curve[name], values, strict=True), start=1):
            yield f"{what}, {name} in calibration bin {index}", value, float(own)


def _variants(
    what: str,
    published: Mapping[str, Any],
    y: Array,
    risks: Mapping[str, Array],
    reference: Array,
    cutoffs: Mapping[str, Cutoffs],
    settings: _Settings,
) -> Found:
    """Each sensitivity model's estimates, and its differences from the primary model."""
    before = _values(y, reference, cutoffs[PRIMARY], settings, probability=True)
    if set(published) != set(risks):
        raise CheckError(f"{what}: the published models are {sorted(published)}")
    for name, risk in risks.items():
        entry, here = published[name], _values(y, risk, cutoffs[name], settings, probability=True)
        yield from _compared(f"{what}, {name}", entry["estimates"], here)
        five = {metric: here[metric] for metric in entry["metrics"]}
        yield from _compared(f"{what}, {name}", entry["metrics"], five)
        less = {metric: _less(here[metric], before[metric]) for metric in entry["minus_primary"]}
        yield from _compared(f"{what}, {name} minus the primary", entry["minus_primary"], less)
        if "change" in entry:
            change = {metric: _less(here[metric], before[metric]) for metric in here}
            yield from _compared(f"{what}, change of {name}", entry["change"], change)
        yield from _curves(f"{what}, {name}", entry, y, risk, settings)


def _rules(what: str, published: Mapping[str, Any], y: Array, heuristic: Array, grid: Any) -> Found:
    """The net benefit of the heuristic's rule and of treating everyone."""
    treated = {
        HEURISTIC: heuristic >= DECISION_RULE_MIN_SCORE,
        "treat_all": np.ones(y.size, dtype=np.bool_),
    }
    for name, values in published.items():
        for threshold, value in zip(grid, values, strict=True):
            here = benefit(y, treated[name], threshold)
            yield f"{what}, {name}, net benefit at {threshold}", value, here


def _made_from(
    what: str,
    published: Mapping[str, Any],
    models: Mapping[str, Mapping[str, float | None]],
    seeds: Sequence[Mapping[str, float | None]],
) -> Found:
    """What is made from the models' own numbers: the differences and the seeds' spread."""
    for name, entry in published["comparisons"].items():
        other = models[name.removeprefix(f"{PRIMARY}_minus_")]
        less = {metric: _less(models[PRIMARY][metric], other[metric]) for metric in entry}
        yield from _compared(f"{what}, {name}", entry, less)
    for metric, entry in published["across_seeds"].items():
        values = [value for seed in seeds if (value := seed[metric]) is not None]
        yield f"{what}, mean {metric} of the seeds", entry["mean"], statistics.fmean(values)
        yield f"{what}, spread of {metric}", entry["sd"], statistics.stdev(values)


def _less(value: float | None, before: float | None) -> float | None:
    return None if value is None or before is None else value - before


def _groups(year: Year, published: Mapping[str, Any], settings: _Settings, risk: Array) -> Found:
    """The subgroups' estimates. The cut-off and the bins are the whole year's (ADR-0024)."""
    order = np.sort(risk)[::-1]
    cut = order[math.ceil(round(settings.primary * risk.size, 6)) - 1]
    tied = (settings.primary * risk.size - int((risk > cut).sum())) / int((risk == cut).sum())
    masks = _members(year)
    listed = {(d, name) for d, found in published["subgroups"].items() for name in found["groups"]}
    if missing := {key for key, among in masks.items() if among.any()} - listed:
        raise CheckError(f"{year.number}: no line for the groups {sorted(missing)}")
    for dimension, found in published["subgroups"].items():
        for name, group in found["groups"].items():
            among, what = masks[dimension, name], f"{year.number}, {dimension}, {name}"
            y, own = year.y[among], risk[among]
            if not _shown(what, group, y, settings):
                continue
            here: dict[str, float | None] = {
                "pr_auc": average_precision(y, own),
                "roc_auc": area_under_roc(y, own),
                "alert_rate": at_threshold(y, own, cut, tied)["alert_rate"],
                "calibration_intercept": intercept(y, own, settings.epsilon),
                "calibration_slope": slope(y, own, settings.epsilon),
                "ece": calibration_gap(year.y, risk, settings.bins, among),
            }
            yield from _compared(what, group["metrics"], here)
            yield from _sizes(what, group, y)


NIGHT = ("4", "5", "6", "7")
ENGLAND, WALES, SCOTLAND = range(1, 60), range(60, 64), (99,)
"""STATS19's force codes, by country."""


def _members(year: Year) -> dict[tuple[str, str], npt.NDArray[np.bool_]]:
    """Protocol §8's groups, written out again from STATS19's codes."""
    table = year.features
    force = table["police_force"].astype(int)
    light, area = table["light_conditions"], table["urban_or_rural_area"]
    injury = table["reporting_regime"].astype(bool)
    users = {
        "pedestrian": table["pedestrian_casualty"].astype(bool),
        "cyclist": table["cyclist_involved"].astype(bool),
        "motorcycle": table["motorcycle_involved"].astype(bool),
    }
    nobody = ~(users["pedestrian"] | users["cyclist"] | users["motorcycle"])
    groups = {
        ("country", "england"): force.isin(ENGLAND),
        ("country", "wales"): force.isin(WALES),
        ("country", "scotland"): force.isin(SCOTLAND),
        ("country", "other"): ~force.isin([*ENGLAND, *WALES, *SCOTLAND]),
        ("reporting_regime", "injury_based"): injury,
        ("reporting_regime", "severity_based"): ~injury,
        ("area", "urban"): area == "1",
        ("area", "rural"): area == "2",
        ("area", "other"): ~area.isin(["1", "2"]),
        ("light", "day"): light == "1",
        ("light", "night"): light.isin(NIGHT),
        ("light", "other"): ~light.isin(["1", *NIGHT]),
        ("road_users", "none"): nobody,
        ("other_system", "other_system"): pd.Series(year.other_system),
    } | {("road_users", name): involved for name, involved in users.items()}
    return {key: mask.to_numpy(dtype=np.bool_) for key, mask in groups.items()}


def _risk(year: Year, model: str) -> Array:
    """The calibrated risk, which ranks a later year's collisions (ADR-0014)."""
    return year.predictions[f"{model}_calibrated"].to_numpy(dtype=np.float64)


def _year(
    year: Year, published: Mapping[str, Any], saved: Saved, settings: _Settings, first: str
) -> Found:
    """Every estimate of one year."""
    y, number, risk = year.y, year.number, _risk(year, first)
    heuristic = year.predictions["heuristic_score"].to_numpy(dtype=np.float64)
    yield from _sizes(f"{number}", published, y)
    cutoffs = {**saved.thresholds, PRIMARY: saved.thresholds[first]}
    models, seeds = {}, []
    for name, entry in published["models"].items():
        if name == HEURISTIC:
            models[name] = _values(y, heuristic, cutoffs[name], settings, probability=False)
        else:
            own = risk if name == PRIMARY else _risk(year, name)
            models[name] = _values(y, own, cutoffs[name], settings, probability=True)
            yield from _curves(f"{number}, {name}", entry, y, own, settings)
        yield from _compared(f"{number}, {name}", entry["metrics"], models[name])
    for entry in published["by_seed"]:
        name = f"seed_{entry['seed']}"
        seeds.append(_values(y, _risk(year, name), cutoffs[name], settings, probability=True))
        yield from _compared(f"{number}, {name}", entry["estimates"], seeds[-1])
    yield from _made_from(f"{number}", published, models, seeds)
    yield from _rules(f"{number}", published["rules"], y, heuristic, settings.grid)
    risks = {name: _risk(year, name) for name in published["variants"]}
    yield from _variants(f"{number}", published["variants"], y, risks, risk, cutoffs, settings)
    yield from _groups(year, published, settings, risk)

    among = year.features["reporting_regime"].to_numpy(dtype=np.bool_)
    secondary = published["key_secondary"]
    yield from _sizes(f"{number}, key secondary", secondary, y[among])
    ours = flagged(y[among], risk[among], settings.primary)[0]
    rule = flagged(y[among], heuristic[among], settings.primary)[0]
    wanted = {PRIMARY: ours, HEURISTIC: rule, f"{PRIMARY}_minus_{HEURISTIC}": ours - rule}
    for name, value in wanted.items():
        yield f"{number}, key secondary, {name}", secondary[name]["estimate"], value
    if year.role == TEST:
        yield from _shifted(year, published["shifted_dates"], cutoffs, settings, (risk, heuristic))
        scores = (risk, heuristic)
        yield from _primary_comparison(y, published["primary_comparison"], settings, scores)


def _shifted(
    year: Year,
    published: Mapping[str, Any],
    cutoffs: Mapping[str, Cutoffs],
    settings: _Settings,
    scores: tuple[Array, Array],
) -> Found:
    """S4b's estimates on both sets of collisions, beside the primary model's and the rule's."""
    table = year.shifted
    if table is None:
        raise CheckError("S4b's predictions are missing")
    regime = year.features["reporting_regime"]
    for offset, changed in published["collisions_changed"].items():
        moved = int((table[f"{column(int(offset))}_regime"] != regime).sum())
        yield f"collisions that offset {offset} changes", changed, float(moved)
    everyone = pd.Series(np.ones(year.y.size, dtype=np.bool_))
    for name, rows in ((WHOLE_YEAR, everyone), (SWITCHERS, table[SWITCHER])):
        group, what = published["groups"][name], f"S4b, {name}"
        mask = rows.to_numpy(dtype=np.bool_)
        y, (own, heuristic) = year.y[mask], (score[mask] for score in scores)
        if not _shown(what, group, y, settings):
            continue
        risks = {
            offset: table[f"{column(int(offset))}_calibrated"].to_numpy(dtype=np.float64)[mask]
            for offset in published["collisions_changed"]
        }
        frozen = {**cutoffs, **dict.fromkeys(risks, cutoffs[PRIMARY])}
        yield from _sizes(what, group, y)
        dft = group["dft_dates"]
        here = _values(y, own, cutoffs[PRIMARY], settings, probability=True)
        yield from _compared(f"{what}, DfT's dates", dft["estimates"], here)
        five = {metric: here[metric] for metric in dft["metrics"]}
        yield from _compared(f"{what}, DfT's dates", dft["metrics"], five)
        yield from _curves(f"{what}, DfT's dates", dft, y, own, settings)
        yield from _rules(what, dft["rules"], y, heuristic, settings.grid)
        yield from _variants(what, group["offsets"], y, risks, own, frozen, settings)


def _primary_comparison(
    y: Array, published: Mapping[str, Any], settings: _Settings, scores: tuple[Array, Array]
) -> Found:
    """The difference and the interval that decides, by a loop of its own over the resamples."""

    def gap(rows: npt.NDArray[np.int64]) -> float:
        ours, rule = (flagged(y[rows], score[rows], settings.primary)[0] for score in scores)
        return ours - rule

    size, generator = y.size, np.random.default_rng(settings.bootstrap["seed"])
    gaps = [
        gap(generator.integers(0, size, size=size)) for _ in range(settings.bootstrap["resamples"])
    ]
    tail = 50 * (1 - settings.bootstrap["confidence"])
    lower, upper = np.percentile(gaps, [tail, 100 - tail])
    difference = published["difference"]
    yield "the primary comparison, estimate", difference["estimate"], gap(np.arange(size))
    yield "the primary comparison, lower bound", difference["lower"], float(lower)
    yield "the primary comparison, upper bound", difference["upper"], float(upper)
    if published["model_beats_heuristic"] != bool(lower > 0):
        raise CheckError("the primary comparison's conclusion does not follow from its interval")


def check(payload: Mapping[str, Any], saved: Saved, *, epsilon: float) -> int:
    """Compute the published numbers again, and compare.

    Args:
        payload: What :func:`goldenhour.test_run.measure.compute` returned.
        saved: The saved predictions.
        epsilon: How far probabilities are kept from 0 and 1 before a logarithm.

    Returns:
        How many numbers were compared.

    Raises:
        CheckError: Naming every number that differs.
    """
    settings, compared, wrong = _Settings(payload, epsilon), 0, []
    first = f"seed_{payload['seeds'][0]}"
    for year in saved.years:
        published = payload["years"][str(year.number)]
        for what, value, here in _year(year, published, saved, settings, first):
            compared += 1
            if (value is None) != (here is None) or (
                value is not None and here is not None and not abs(value - here) <= TOLERANCE
            ):
                wrong.append(f"{what}: published {value}, computed again {here}")
    if wrong:
        raise CheckError(f"{len(wrong)} of {compared} numbers differ: {'; '.join(wrong)}")
    return compared
