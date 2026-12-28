"""What the spatial layer needs from a hexagonal grid (issue #20, ADR-0027).

The hexagons are H3's. The H3 library is not among the dependencies yet: it changes ``uv.lock``, so
it comes with the change of issue #154 (ADR-0027, decision 7). Until then the code asks for a
:class:`Grid`, and the tests give it an invented one.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class Grid(Protocol):
    """A division of the map into cells, each with a code of its own."""

    def cell(self, latitude: float, longitude: float) -> str:
        """The code of the cell that contains a point, in degrees."""
        ...

    def boundary(self, cell: str) -> Sequence[tuple[float, float]]:
        """A cell's corners in order, each as latitude and longitude in degrees."""
        ...
