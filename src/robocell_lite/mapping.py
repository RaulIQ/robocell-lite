"""Static occupancy from depth scans, independent of the scene.

Only positive lengths of visible ray mark free space. A corner touch alone
reveals nothing. A hit owns its half-open endpoint cell and takes precedence
over free evidence, including evidence from later scans. The blind zone can
leave the robot footprint disconnected from mapped free space until another
viewpoint reveals the gap. Never assume cells under the robot are free.
"""

from dataclasses import dataclass
from math import cos, floor, inf, isfinite, sin, ulp
from typing import final

from robocell_lite.contracts import Grid, Map, Optics, Ray, Scan


@final
@dataclass(frozen=True, slots=True)
class Coverage:
    """Immutable occupancy snapshot and scan ordering for one episode."""

    map: Map
    optics: Optics
    captured: float


def reset(grid: Grid, optics: Optics) -> Coverage:
    """Begin with no measurements, including under the robot."""
    return Coverage(Map(grid, (-1,) * (grid.width * grid.height)), optics, -1)


@final
@dataclass(frozen=True, slots=True)
class _Edge:
    """Snap intersections within rounding tolerance to a cell edge."""

    _tolerance: float

    def __call__(self, value: float) -> float:
        edge = round(value)
        return edge if abs(value - edge) <= self._tolerance else value


@final
@dataclass(frozen=True, slots=True)
class _Axis:
    """First cell, next boundary distance and signed step on one axis."""

    _start: float
    _edge: _Edge

    def __call__(
        self,
        origin: float,
        direction: float,
    ) -> tuple[int, float, int]:
        coordinate = self._edge(origin + direction * self._start)
        index = floor(coordinate)
        if direction < 0 and index == coordinate:
            index -= 1
        if not direction:
            return index, inf, 0
        boundary = index + (direction > 0)
        return (
            index,
            (boundary - origin) / direction,
            1 if direction > 0 else -1,
        )


_Pair = tuple[float, float]


@final
@dataclass(frozen=True, slots=True)
class _Clip:
    """Intersect the sensor range with the two grid slabs."""

    _grid: Grid
    _origin: _Pair
    _direction: _Pair

    def __call__(self, start: float, end: float) -> _Pair:
        sizes = self._grid.width, self._grid.height
        for origin, direction, size in zip(
            self._origin, self._direction, sizes, strict=True
        ):
            if direction:
                near, far = -origin / direction, (size - origin) / direction
                start = max(start, min(near, far))
                end = min(end, max(near, far))
            elif not 0 <= origin < size:
                return end, end
        return start, end


@final
@dataclass(frozen=True, slots=True)
class _Path:
    """Cross both boundaries together at a corner to skip side cells."""

    _grid: Grid
    _origin: _Pair
    _direction: _Pair
    _tolerance: float

    def __call__(self, cells: list[int], start: float, end: float) -> None:
        x, y = self._origin
        dx, dy = self._direction
        axis = _Axis(start, _Edge(self._tolerance))
        column, vertical, right = axis(x, dx)
        row, horizontal, up = axis(y, dy)
        width = self._grid.width
        while 0 <= column < width and 0 <= row < self._grid.height:
            index = row * width + column
            if cells[index] == -1:
                cells[index] = 0
            crossing = min(vertical, horizontal)
            if crossing >= end - self._tolerance:
                break
            if vertical <= crossing + self._tolerance:
                column += right
                vertical = (column + (right > 0) - x) / dx
            if horizontal <= crossing + self._tolerance:
                row += up
                horizontal = (row + (up > 0) - y) / dy


@final
@dataclass(frozen=True, slots=True)
class _Beam:
    """Mark the measured endpoint before exposing free space."""

    _grid: Grid
    _origin: _Pair
    _minimum: float

    def __call__(self, cells: list[int], angle: float, ray: Ray) -> None:
        grid, (x, y) = self._grid, self._origin
        dx, dy = cos(angle), sin(angle)
        dx = 0 if abs(dx) <= 8 * ulp(1.0) else dx
        dy = 0 if abs(dy) <= 8 * ulp(1.0) else dy
        start = self._minimum / grid.resolution
        end = ray.distance / grid.resolution
        tolerance = (
            16 * ulp(max(abs(x), abs(y), end, 1))
            + 2 * max(ulp(grid.origin.x), ulp(grid.origin.y)) / grid.resolution
        )
        if ray.status == "hit":
            edge = _Edge(tolerance)
            column = floor(edge(x + dx * end))
            row = floor(edge(y + dy * end))
            if 0 <= column < grid.width and 0 <= row < grid.height:
                cells[row * grid.width + column] = 100
        start, end = _Clip(grid, self._origin, (dx, dy))(start, end)
        if start < end - tolerance:
            _Path(grid, self._origin, (dx, dy), tolerance)(cells, start, end)


@final
@dataclass(frozen=True, slots=True)
class _Update:
    """Integrate the usable beams of one delivered depth image."""

    _grid: Grid
    _optics: Optics

    def __call__(self, cells: list[int], scan: Scan) -> None:
        grid, pose, optics = self._grid, scan.stamp.pose, self._optics
        origin = (
            (pose.x - grid.origin.x) / grid.resolution,
            (pose.y - grid.origin.y) / grid.resolution,
        )
        beam = _Beam(grid, origin, optics.minimum)
        for ray in scan.rays:
            if ray.status in {"blind", "invalid"}:
                continue
            valid = optics.minimum <= ray.distance <= optics.maximum
            if not (valid and isfinite(ray.angle)):
                message = "Depth ray is outside the configured range"
                raise ValueError(message)
            beam(cells, pose.yaw + ray.angle, ray)


def integrate(coverage: Coverage, scan: Scan) -> Coverage:
    """Integrate one delivered scan in strictly increasing capture order."""
    stamp = scan.stamp
    if not (
        0 <= stamp.captured <= stamp.delivered < inf
        and stamp.captured > coverage.captured
    ):
        message = "Depth scan has invalid or out-of-order capture time"
        raise ValueError(message)
    prior = coverage.map
    cells = list(prior.cells)
    _Update(prior.grid, coverage.optics)(cells, scan)
    snapshot = tuple(cells)
    result = prior if snapshot == prior.cells else Map(prior.grid, snapshot)
    return Coverage(result, coverage.optics, stamp.captured)
