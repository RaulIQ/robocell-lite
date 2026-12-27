"""Static occupancy from depth scans, independent of the scene.

Only positive lengths of visible ray mark free space. A corner touch alone
reveals nothing. A hit owns its half-open endpoint cell and takes precedence
over free evidence, including evidence from later scans. The blind zone can
leave the robot footprint disconnected from mapped free space until another
viewpoint reveals the gap. Never assume cells under the robot are free.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from math import cos, floor, inf, isfinite, sin, ulp
from typing import TypedDict, final

from robocell_lite.contracts import Grid, Map, Optics, Scan


@final
class _Snapshot(TypedDict):
    """Mapping state at the last accepted scan."""

    map: Map
    optics: Optics
    captured: float


@final
@dataclass(frozen=True, slots=True)
class Coverage:
    """Immutable occupancy snapshot and scan ordering for one episode."""

    _map: Map
    _optics: Optics
    _captured: float

    def __call__(self) -> _Snapshot:
        """Return a detached view of the current occupancy and scan time."""
        return {
            "map": self._map,
            "optics": self._optics,
            "captured": self._captured,
        }


@final
@dataclass(frozen=True, slots=True)
class _Reset:
    """Initial map with no measurements, including under the robot."""

    _unknown: int

    def __call__(self, grid: Grid, optics: Optics) -> Coverage:
        bounds = grid()
        cells = (self._unknown,) * (bounds["width"] * bounds["height"])
        return Coverage(Map(grid, cells), optics, -1)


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
_Size = tuple[int, int]
_Crossing = tuple[int, float, int]


@final
@dataclass(frozen=True, slots=True)
class _Clip:
    """Intersect the sensor range with the two grid slabs."""

    _size: _Size
    _origin: _Pair
    _direction: _Pair

    def __call__(self, start: float, end: float) -> _Pair:
        for origin, direction, size in zip(
            self._origin, self._direction, self._size, strict=True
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
class _Advance:
    """Next crossing for an axis that has reached the current boundary."""

    _tolerance: float

    def __call__(
        self,
        axis: _Crossing,
        distance: float,
        origin: float,
        direction: float,
    ) -> _Crossing:
        index, boundary, step = axis
        if boundary > distance + self._tolerance:
            return axis
        index += step
        return index, (index + (step > 0) - origin) / direction, step


@final
@dataclass(frozen=True, slots=True)
class _Path:
    """Cross both boundaries together at a corner to skip side cells."""

    _size: _Size
    _origin: _Pair
    _direction: _Pair
    _tolerance: float

    def __call__(self, start: float, end: float) -> Iterator[int]:
        axis = _Axis(start, _Edge(self._tolerance))
        advance = _Advance(self._tolerance)
        column, row = (
            axis(self._origin[0], self._direction[0]),
            axis(self._origin[1], self._direction[1]),
        )
        while 0 <= column[0] < self._size[0] and 0 <= row[0] < self._size[1]:
            yield row[0] * self._size[0] + column[0]
            crossing = min(column[1], row[1])
            if crossing >= end - self._tolerance:
                break
            column = advance(
                column,
                crossing,
                self._origin[0],
                self._direction[0],
            )
            row = advance(row, crossing, self._origin[1], self._direction[1])


@final
@dataclass(frozen=True, slots=True)
class _Endpoint:
    """Half-open grid cell occupied by a measured hit."""

    _size: _Size
    _origin: _Pair
    _direction: _Pair
    _edge: _Edge

    def __call__(self, cells: list[int], end: float) -> None:
        column = floor(self._edge(self._origin[0] + self._direction[0] * end))
        row = floor(self._edge(self._origin[1] + self._direction[1] * end))
        width, height = self._size
        if 0 <= column < width and 0 <= row < height:
            cells[row * width + column] = 100


@final
@dataclass(frozen=True, slots=True)
class _Direction:
    """Unit vector with numerical noise removed on cardinal axes."""

    _tolerance: float

    def __call__(self, angle: float) -> _Pair:
        dx, dy = cos(angle), sin(angle)
        return (
            0 if abs(dx) <= self._tolerance else dx,
            0 if abs(dy) <= self._tolerance else dy,
        )


@final
@dataclass(frozen=True, slots=True)
class _Beam:
    """Mark the measured endpoint before exposing free space."""

    _size: _Size
    _origin: _Pair
    _rounding: float
    _minimum: float

    def __call__(
        self,
        cells: list[int],
        angle: float,
        end: float,
        status: str,
    ) -> None:
        direction = _direction(angle)
        x, y = self._origin
        tolerance = 16 * ulp(max(abs(x), abs(y), end, 1)) + self._rounding
        if status == "hit":
            _Endpoint(self._size, self._origin, direction, _Edge(tolerance))(
                cells,
                end,
            )
        start, end = _Clip(self._size, self._origin, direction)(
            self._minimum,
            end,
        )
        if start < end - tolerance:
            path = _Path(self._size, self._origin, direction, tolerance)
            for index in path(start, end):
                cells[index] = max(cells[index], 0)


@final
@dataclass(frozen=True, slots=True)
class _Update:
    """Integrate the usable beams of one delivered depth image."""

    _grid: Grid
    _optics: Optics

    def __call__(self, cells: list[int], scan: Scan) -> None:
        grid, pose, optics = (
            self._grid(),
            scan()["stamp"]()["pose"](),
            self._optics(),
        )
        origin, scale = grid["origin"](), grid["resolution"]
        beam = _Beam(
            (grid["width"], grid["height"]),
            (
                (pose["x"] - origin["x"]) / scale,
                (pose["y"] - origin["y"]) / scale,
            ),
            2 * max(ulp(origin["x"]), ulp(origin["y"])) / scale,
            optics["minimum"] / scale,
        )
        for angle, distance, status in _Rays(self._optics)(scan):
            beam(cells, pose["yaw"] + angle, distance / scale, status)


@final
@dataclass(frozen=True, slots=True)
class _Rays:
    """Usable depth measurements within the configured sensor range."""

    _optics: Optics

    def __call__(self, scan: Scan) -> Iterator[tuple[float, float, str]]:
        optics = self._optics()
        for ray in scan()["rays"]:
            data = ray()
            if data["status"] in {"blind", "invalid"}:
                continue
            valid = optics["minimum"] <= data["distance"] <= optics["maximum"]
            if not (valid and isfinite(data["angle"])):
                message = "Depth ray is outside the configured range"
                raise ValueError(message)
            yield data["angle"], data["distance"], data["status"]


@final
@dataclass(frozen=True, slots=True)
class _Integrate:
    """One delivered scan in strictly increasing capture order."""

    _epoch: float

    def __call__(self, coverage: Coverage, scan: Scan) -> Coverage:
        stamp, state = scan()["stamp"](), coverage()
        if not (
            self._epoch <= stamp["captured"] <= stamp["delivered"] < inf
            and stamp["captured"] > state["captured"]
        ):
            message = "Depth scan has invalid or out-of-order capture time"
            raise ValueError(message)
        old = state["map"]()
        cells = list(old["cells"])
        _Update(old["grid"], state["optics"])(cells, scan)
        new = tuple(cells)
        result = state["map"] if new == old["cells"] else Map(old["grid"], new)
        return Coverage(result, state["optics"], stamp["captured"])


_direction = _Direction(8 * ulp(1.0))
reset = _Reset(-1)
integrate = _Integrate(0)
