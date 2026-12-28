"""An invented hexagonal grid and invented collisions on it, for the tests of the hexagons.

The grid stands in for H3's, whose hexagons are not regular: flat hexagons of about the same area,
on a plane that keeps distances only roughly. Its codes have the length of H3's, whose own grid is
tested in ``test_hexagon_grid.py``."""

from __future__ import annotations

from math import cos, radians, sqrt

import numpy as np
import pandas as pd

from goldenhour.params import load_params

PARAMS = load_params()
YEARS = sorted([*PARAMS.splits.train_years, *PARAMS.splits.validation_years])
MIDDLE = 54.5
"""The latitude of the middle of the invented land."""
AREA_KM2 = 32.0
SIDE = sqrt(2.0 * AREA_KM2 / (3.0 * sqrt(3.0)))
"""The side of a hexagon in km, which is also its centre's distance to a corner."""
NORTH = 111.2
EAST = NORTH * cos(radians(MIDDLE))
"""Kilometres per degree of latitude, and of longitude at the middle of the invented land."""
FORCES = {"1": "Eastshire", "2": "Northshire", "3": "Northshire", "4": "Westshire"}
"""Invented police forces. Two codes are one force, as for the forces that merged."""


class InventedGrid:
    """Hexagons with a corner to the north, numbered by column and row from 0° north, 0° east."""

    def cell(self, latitude: float, longitude: float) -> str:
        """The nearest centre's hexagon, by rounding in cube coordinates."""
        x, y = longitude * EAST, latitude * NORTH
        q, r = (sqrt(3.0) / 3.0 * x - y / 3.0) / SIDE, 2.0 / 3.0 * y / SIDE
        rounded = [round(q), round(r), round(-q - r)]
        gaps = [abs(rounded[0] - q), abs(rounded[1] - r), abs(rounded[2] + q + r)]
        if gaps[0] > gaps[1] and gaps[0] > gaps[2]:
            rounded[0] = -rounded[1] - rounded[2]
        elif gaps[1] > gaps[2]:
            rounded[1] = -rounded[0] - rounded[2]
        return self.code(rounded[0], rounded[1])

    @staticmethod
    def code(column: int, row: int) -> str:
        return f"hex{column + 5000:06d}{row + 5000:06d}"

    def centre(self, cell: str) -> tuple[float, float]:
        """Latitude and longitude."""
        q, r = int(cell[3:9]) - 5000, int(cell[9:]) - 5000
        x, y = SIDE * sqrt(3.0) * (q + r / 2.0), SIDE * 1.5 * r
        return y / NORTH, x / EAST

    def area_km2(self, cell: str) -> float:
        """On the ground, a degree of longitude is shorter in the north than this plane has it."""
        return AREA_KM2 * cos(radians(self.centre(cell)[0])) / cos(radians(MIDDLE))

    def boundary(self, cell: str) -> list[tuple[float, float]]:
        latitude, longitude = self.centre(cell)
        turns = [radians(60.0 * corner + 30.0) for corner in range(6)]
        return [
            (
                latitude + SIDE * float(np.sin(turn)) / NORTH,
                longitude + SIDE * float(np.cos(turn)) / EAST,
            )
            for turn in turns
        ]


GRID = InventedGrid()


def collisions(
    sizes: dict[str, int],
    *,
    true_excess: dict[str, float] | None = None,
    regime: dict[str, float] | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Invented collisions in the given hexagons, with known expected risks.

    Args:
        sizes: Each hexagon's number of collisions.
        true_excess: What to add to the probability of KSI, by hexagon.
        regime: The probability of an injury-based record, by hexagon. Half where not given.
        seed: The random generator's seed.
    """
    rng = np.random.default_rng(seed)
    excess, share = true_excess or {}, regime or {}
    code = np.repeat(np.array(list(sizes)), list(sizes.values()))
    size = len(code)
    expected = rng.uniform(0.15, 0.35, size)
    centres = np.array([GRID.centre(cell) for cell in sizes]).repeat(list(sizes.values()), axis=0)
    # Within the circle inside each hexagon.
    distance = 0.8 * SIDE * np.sqrt(rng.random(size))
    turn = rng.uniform(0.0, 2.0 * np.pi, size)
    added = np.array([excess.get(cell, 0.0) for cell in code])
    recorded = np.array([share.get(cell, 0.5) for cell in code])
    frame = pd.DataFrame(
        {
            "collision_index": [f"invented{number:07d}" for number in range(size)],
            "collision_year": rng.choice(YEARS, size),
            "ksi": rng.random(size) < expected + added,
            "reporting_regime": rng.random(size) < recorded,
            "expected": expected,
            "latitude": centres[:, 0] + distance * np.sin(turn) / NORTH,
            "longitude": centres[:, 1] + distance * np.cos(turn) / EAST,
            "hexagon": code,
        }
    )
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
