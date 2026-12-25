"""Observed, expected and excess KSI by place: the ``excess_by_authority`` stage (issue #20).

Protocol §9, ADR-0027, which fixed every rule here before any excess, and any severity by authority,
was computed. For a place with n collisions, O recorded KSI and matched expected risks p:

* the excess d is O/n minus the mean of p, and its sampling variance s² is Σp(1 - p)/n², the
  variance if the expected risks were right (:func:`totals`);
* **the funnel:** z = d/s, against normal limits. On the axis of the effective number of
  collisions, one curve is exact for every place;
* **the shrinkage:** the true excess of the places shown is taken as normal around 0, the national
  level, with variance τ² (:func:`between_variance`). The shrunk excess is B·d with
  B = τ²/(τ² + s²), and its interval is B·d ± z·√(B·s²);
* **the rule:** a place is more severe than expected if that interval is entirely above 0.

A place with fewer collisions than the minimum is listed as too small, without a rate, and does not
enter τ². No place is ranked: the output is ordered by code.

The functions work for any division into places; the hexagons will use them too.

Output: ``reports/metrics/excess_by_authority.json``. No collision is listed. Nothing in the KSI
model's development reads it.

Run with ``python -m goldenhour.spatial.excess``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from goldenhour.evaluation.validation import LABEL
from goldenhour.features.table import MISSING_CODE
from goldenhour.params import Params, load_params
from goldenhour.spatial.expected_risk import (
    AUTHORITY,
    DEFAULT_PREDICTIONS_PATH,
    REGIME,
    REPO_ROOT,
    SpatialConfig,
    load_spatial_config,
)

logger = logging.getLogger(__name__)

DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "metrics" / "excess_by_authority.json"
REGIMES = {True: "injury_based", False: "severity_based"}

MATCHED = 1e-6
"""The largest relative gap between a year's expected and recorded KSI: rounding only."""

type Array = npt.NDArray[np.float64]


def two_sided(level: float) -> float:
    """The normal quantile of a two-sided interval: 1.96 for 0.95."""
    return NormalDist().inv_cdf(0.5 + level / 2.0)


def totals(frame: pd.DataFrame, place: pd.Series) -> pd.DataFrame:
    """Each place's counts, ordered by code.

    Args:
        frame: One row per collision: the label, the matched ``expected`` risk and the regime.
        place: Each collision's place code, in ``frame``'s order.

    Returns:
        Per place: ``collisions``, ``observed`` and ``expected`` KSI, ``variance`` (Σp(1 - p)) and
        ``injury_based``, the number of collisions under injury-based reporting.
    """
    expected = frame["expected"].to_numpy(dtype=np.float64)
    rows = pd.DataFrame(
        {
            "collisions": 1,
            "observed": frame[LABEL].to_numpy(dtype=bool).astype(np.int64),
            "expected": expected,
            "variance": expected * (1.0 - expected),
            "injury_based": frame[REGIME].to_numpy(dtype=bool).astype(np.int64),
        }
    )
    return rows.groupby(place.astype(str).to_numpy()).sum().sort_index()


def between_variance(excess: npt.ArrayLike, sampling_variance: npt.ArrayLike) -> float:
    """τ²: the variance of the places' true excess around 0 (Paule and Mandel, 1982).

    The value at which the mean of d²/(s² + τ²) is 1, or 0 if no positive value does it. The mean
    falls as τ² grows, so bisection finds the only solution.

    Args:
        excess: Each place's excess d.
        sampling_variance: Each place's s², above 0.

    Returns:
        The variance, not negative.

    Raises:
        ValueError: If there is no place, or a sampling variance is not above 0.
    """
    squared = np.asarray(excess, dtype=np.float64) ** 2
    within = np.asarray(sampling_variance, dtype=np.float64)
    if squared.size == 0 or squared.shape != within.shape:
        raise ValueError("one sampling variance per place is needed, for at least one place")
    if not np.all(within > 0.0):
        raise ValueError("every sampling variance must be above 0")

    def mean_square(variance: float) -> float:
        return float(np.mean(squared / (within + variance)))

    if mean_square(0.0) <= 1.0:
        return 0.0
    # At the largest squared excess, every term is below 1.
    low, high = 0.0, float(squared.max())
    while low < (middle := (low + high) / 2.0) < high:
        if mean_square(middle) > 1.0:
            low = middle
        else:
            high = middle
    return high


def _beyond(z: float, levels: Sequence[float]) -> float | None:
    """The widest funnel limit that ``z`` is outside, or ``None`` if it is inside them all."""
    crossed = [level for level in levels if abs(z) > two_sided(level)]
    return max(crossed) if crossed else None


def analyse(places: pd.DataFrame, config: SpatialConfig, *, confidence: float) -> dict[str, Any]:
    """The excess, the funnel and the shrinkage of every place with enough collisions.

    Args:
        places: The output of :func:`totals`.
        config: The minimum number of collisions and the funnel's levels.
        confidence: The level of the shrunk excess's interval.

    Returns:
        ``between_sd`` (τ), ``mean_variance`` (the average variance per collision, for the funnel's
        curves), ``counts``, ``places`` by code, and ``too_small``: code to number of collisions.
    """
    small = places["collisions"] < config.min_collisions
    shown = places.loc[~small]
    count = shown["collisions"].to_numpy(dtype=np.float64)
    observed_rate = shown["observed"].to_numpy(dtype=np.float64) / count
    expected_rate = shown["expected"].to_numpy(dtype=np.float64) / count
    variance = shown["variance"].to_numpy(dtype=np.float64)
    excess = observed_rate - expected_rate
    sampling = variance / count**2
    error = np.sqrt(sampling)
    between = between_variance(excess, sampling)
    mean_variance = float(variance.sum() / count.sum())
    kept = between / (between + sampling)
    shrunk = kept * excess
    half = two_sided(confidence) * np.sqrt(kept * sampling)
    entries: dict[str, dict[str, Any]] = {}
    for i, (code, row) in enumerate(shown.iterrows()):
        z = float(excess[i] / error[i])
        lower, upper = float(shrunk[i] - half[i]), float(shrunk[i] + half[i])
        entries[str(code)] = {
            "collisions": int(row["collisions"]),
            "injury_based_share": float(row["injury_based"] / row["collisions"]),
            "observed": int(row["observed"]),
            "expected": float(row["expected"]),
            "observed_rate": float(observed_rate[i]),
            "expected_rate": float(expected_rate[i]),
            "excess": float(excess[i]),
            "standard_error": float(error[i]),
            "z": z,
            "effective_collisions": float(mean_variance / sampling[i]),
            "beyond": _beyond(z, config.funnel_levels),
            "shrunk": {"estimate": float(shrunk[i]), "lower": lower, "upper": upper},
            "more_severe": lower > 0.0,
        }
    return {
        "between_sd": float(np.sqrt(between)),
        "mean_variance": mean_variance,
        "counts": {
            "places": len(places),
            "shown": len(shown),
            "too_small": int(small.sum()),
            "more_severe": sum(entry["more_severe"] for entry in entries.values()),
            "entirely_below_0": sum(entry["shrunk"]["upper"] < 0.0 for entry in entries.values()),
            "outside_funnel": {
                str(level): sum(abs(entry["z"]) > two_sided(level) for entry in entries.values())
                for level in config.funnel_levels
            },
            "outside_funnel_by_chance": {
                str(level): len(shown) * (1.0 - level) for level in config.funnel_levels
            },
        },
        "places": entries,
        "too_small": {
            str(code): int(number) for code, number in places.loc[small, "collisions"].items()
        },
    }


def _by_regime(frame: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Both regimes' totals, shown without a conclusion: recording and places are confounded."""
    counts = totals(frame, frame[REGIME].astype(bool).map(REGIMES))
    return {
        str(name): {
            "collisions": int(row["collisions"]),
            "observed_rate": float(row["observed"] / row["collisions"]),
            "expected_rate": float(row["expected"] / row["collisions"]),
            "excess": float((row["observed"] - row["expected"]) / row["collisions"]),
        }
        for name, row in counts.iterrows()
    }


def run(
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    *,
    params: Params,
    spatial: SpatialConfig,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> dict[str, Any]:
    """Aggregate the expected risks by local authority and write ``metrics_path``.

    Args:
        predictions_path: The ``expected_risk_lightgbm`` stage's output.
        params: The pipeline's parameters: the years and the confidence level.
        spatial: The minimum number of collisions and the funnel's levels.
        metrics_path: Where to write the output.

    Returns:
        The output written.

    Raises:
        RuntimeError: If the predictions are not of exactly the training and validation years, or
            a year's expected KSI is not its recorded KSI.
    """
    years = sorted([*params.splits.train_years, *params.splits.validation_years])
    frame = pd.read_parquet(predictions_path)
    found = sorted(frame["collision_year"].unique().tolist())
    if found != years:
        raise RuntimeError(f"expected the years {years}, read {found}")
    per_year = frame.assign(ksi=frame[LABEL].astype(float)).groupby("collision_year")
    sums = per_year[["ksi", "expected"]].sum()
    if not np.allclose(sums["ksi"], sums["expected"], rtol=MATCHED, atol=0.0):
        raise RuntimeError(
            "a year's expected KSI is not its recorded KSI: rerun the expected risks"
        )
    mapped = (frame[AUTHORITY].astype(str) != MISSING_CODE).to_numpy()
    located = frame.loc[mapped].reset_index(drop=True)
    confidence = params.evaluation.confidence_level
    payload = {
        "description": (
            "Observed, expected and excess KSI by local highway authority (issue #20, ADR-0027, "
            "protocol section 9). The excess is the observed minus the expected KSI rate. The "
            "shrunk excess is the empirical-Bayes estimate. More severe than expected means that "
            "its interval is entirely above 0. Ordered by area code, not ranked. It measures "
            "recorded severity once a collision has happened, not how likely one is."
        ),
        "years": years,
        "collisions": len(frame),
        "ksi": int(frame[LABEL].astype(bool).sum()),
        "without_authority": int((~mapped).sum()),
        "min_collisions": spatial.min_collisions,
        "confidence": confidence,
        "funnel_levels": list(spatial.funnel_levels),
        "by_regime": _by_regime(frame),
        **analyse(totals(located, located[AUTHORITY]), spatial, confidence=confidence),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    # A NaN would be written as invalid JSON; refuse it instead.
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    metrics_path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Wrote %s", metrics_path)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (the DVC ``excess_by_authority`` stage)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(params=load_params(), spatial=load_spatial_config())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
