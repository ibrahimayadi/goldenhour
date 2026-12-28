"""The spatial layer's hexagonal grid (issue #20, ADR-0027).

The hexagons are H3's. The rest of the layer knows them only as a :class:`Grid`, so its tests can
use an invented one, whose hexagons are simple enough to check by hand.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import h3


class Grid(Protocol):
    """A division of the map into cells, each with a code of its own."""

    def cell(self, latitude: float, longitude: float) -> str:
        """The code of the cell that contains a point, in degrees."""
        ...

    def boundary(self, cell: str) -> Sequence[tuple[float, float]]:
        """A cell's corners in order, each as latitude and longitude in degrees."""
        ...

    def area_km2(self, cell: str) -> float:
        """A cell's area on the ground."""
        ...


class H3Grid:
    """H3's hexagons at one resolution. Their area varies from place to place."""

    def __init__(self, resolution: int) -> None:
        """Take the hexagons of ``resolution``, from 0 (the largest) to 15."""
        self.resolution = resolution

    def cell(self, latitude: float, longitude: float) -> str:
        """The code of the hexagon that contains a point, in degrees."""
        return str(h3.latlng_to_cell(latitude, longitude, self.resolution))

    def boundary(self, cell: str) -> list[tuple[float, float]]:
        """A hexagon's corners in order, each as latitude and longitude in degrees."""
        return [(float(corner[0]), float(corner[1])) for corner in h3.cell_to_boundary(cell)]

    def area_km2(self, cell: str) -> float:
        """A hexagon's area on the ground."""
        return float(h3.cell_area(cell, unit="km^2"))
