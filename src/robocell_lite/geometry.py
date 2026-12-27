"""Planar frames, half-open grid cells and closed walls in world metres."""

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from math import cos, floor, hypot, inf, isclose, sin, ulp
from typing import final

from robocell_lite.contracts import Grid, Point, Pose, Wall

_Position = Point | Pose
_Pair = tuple[float, float]
_Endpoint = tuple[float, float, float]
_Segment = tuple[_Endpoint, _Endpoint, float]
_Segments = tuple[_Segment, ...]
_Scan = tuple[_Segments, _Pair, float]


@final
@dataclass(frozen=True, slots=True)
class _World:
    """Rotate a local pose by the parent's yaw, then translate it."""

    _pose: type[Pose]

    def __call__(self, parent: Pose, local: Pose) -> Pose:
        c, s = cos(parent()["yaw"]), sin(parent()["yaw"])
        return self._pose(
            parent()["x"] + c * local()["x"] - s * local()["y"],
            parent()["y"] + s * local()["x"] + c * local()["y"],
            parent()["yaw"] + local()["yaw"],
        )


@final
@dataclass(frozen=True, slots=True)
class _Local:
    """Express a world pose in the parent frame without wrapping yaw."""

    _pose: type[Pose]

    def __call__(self, parent: Pose, world: Pose) -> Pose:
        c, s = cos(parent()["yaw"]), sin(parent()["yaw"])
        x, y = world()["x"] - parent()["x"], world()["y"] - parent()["y"]
        return self._pose(
            c * x + s * y, c * y - s * x, world()["yaw"] - parent()["yaw"]
        )


@final
@dataclass(frozen=True, slots=True)
class _Index:
    """Resolve near-edge coordinates using the scenario's decimal units."""

    _ulps: int

    def __call__(self, value: float, origin: float, resolution: float) -> int:
        offset = (value - origin) / resolution
        edge = round(offset)
        unit = ulp(max(abs(value), abs(origin), resolution))
        if abs(offset - edge) * resolution > self._ulps * unit:
            return floor(offset)
        boundary = Decimal(str(origin)) + edge * Decimal(str(resolution))
        return edge - 1 if Decimal(str(value)) < boundary else edge


@final
@dataclass(frozen=True, slots=True)
class _Bounds:
    """Reject grid coordinates beyond either half-open interval."""

    _message: str

    def __call__(self, grid: Grid, column: int, row: int) -> None:
        if not (0 <= column < grid()["width"] and 0 <= row < grid()["height"]):
            raise IndexError(self._message.format(column, row))


@final
@dataclass(frozen=True, slots=True)
class _Cell:
    """Identify a cell including its lower edges and excluding upper edges."""

    _index: _Index
    _check: _Bounds

    def __call__(self, grid: Grid, point: _Position) -> tuple[int, int]:
        column = self._index(
            point()["x"], grid()["origin"]()["x"], grid()["resolution"]
        )
        row = self._index(
            point()["y"], grid()["origin"]()["y"], grid()["resolution"]
        )
        self._check(grid, column, row)
        return column, row


@final
@dataclass(frozen=True, slots=True)
class _Midpoint:
    """Locate the world center of an in-bounds cell."""

    _check: _Bounds

    def __call__(self, grid: Grid, column: int, row: int) -> Point:
        self._check(grid, column, row)
        return Point(
            grid()["origin"]()["x"] + (column + 0.5) * grid()["resolution"],
            grid()["origin"]()["y"] + (row + 0.5) * grid()["resolution"],
        )


@final
@dataclass(frozen=True, slots=True)
class _Distance:
    """Measure distance to a finite segment, including both endpoints."""

    _norm: Callable[[float, float], float]

    def __call__(self, point: _Position, wall: Wall) -> float:
        x, y = (
            point()["x"] - wall()["start"]()["x"],
            point()["y"] - wall()["start"]()["y"],
        )
        dx, dy = (
            wall()["end"]()["x"] - wall()["start"]()["x"],
            wall()["end"]()["y"] - wall()["start"]()["y"],
        )
        length = dx * dx + dy * dy
        if not length:
            return self._norm(x, y)
        fraction = min(1.0, max(0.0, (x * dx + y * dy) / length))
        return self._norm(x - fraction * dx, y - fraction * dy)


@final
@dataclass(frozen=True, slots=True)
class _Offset:
    """Translate one wall endpoint with its rounding tolerance."""

    _ulps: int

    def __call__(self, point: Point, origin: _Position) -> _Endpoint:
        x, y = point()["x"] - origin()["x"], point()["y"] - origin()["y"]
        return x, y, self._ulps * ulp(max(abs(x), abs(y)))


@final
@dataclass(frozen=True, slots=True)
class _SegmentFrame:
    """Prepare segment endpoints and cross product relative to the origin."""

    _offset: _Offset
    _relative: float

    def __call__(
        self,
        wall: Wall,
        origin: _Position,
        errors: _Pair,
    ) -> _Segment:
        start = self._offset(wall()["start"], origin)
        end = self._offset(wall()["end"], origin)
        x, y, _ = start
        u, v, _ = end
        left, right = x * v, y * u
        tolerance = errors[0] * abs(v - y) + errors[1] * abs(u - x)
        if isclose(left, right, rel_tol=self._relative, abs_tol=tolerance):
            return start, end, 0.0
        return start, end, left - right


@final
@dataclass(frozen=True, slots=True)
class _Overlap:
    """Find a grazing endpoint or the first collinear overlap."""

    _miss: float

    def __call__(
        self,
        segment: _Segment,
        bearing: _Pair,
        a: float,
        b: float,
    ) -> float:
        start, end, _ = segment
        c, s = bearing
        first = c * start[0] + s * start[1]
        last = c * end[0] + s * end[1]
        if a or b:
            return last if a else first
        near = min(first, last)
        return self._miss if max(first, last) < 0 else max(0.0, near)


@final
@dataclass(frozen=True, slots=True)
class _Projection:
    """Classify both endpoints relative to the ray, including near corners."""

    _overlap: _Overlap

    def __call__(
        self,
        segment: _Segment,
        bearing: _Pair,
        lateral: float,
    ) -> float:
        c, s = bearing
        (x, y, left), (u, v, right), cross = segment
        a, b = c * y - s * x, c * v - s * u
        if abs(a) <= lateral + left:
            a = 0.0
        if abs(b) <= lateral + right:
            b = 0.0
        if a and b:
            return (cross and cross / (b - a)) if (a > 0) != (b > 0) else inf
        return self._overlap(segment, bearing, a, b)


@final
@dataclass(frozen=True, slots=True)
class _Scene:
    """Share translated wall geometry across the rays of a single scan."""

    _segment: _SegmentFrame

    def __call__(
        self,
        origin: _Position,
        walls: tuple[Wall, ...],
        maximum: float,
    ) -> _Scan:
        errors = 2 * ulp(origin()["x"]), 2 * ulp(origin()["y"])
        segments = tuple(self._segment(wall, origin, errors) for wall in walls)
        return segments, errors, maximum + 8 * ulp(maximum)


@final
@dataclass(frozen=True, slots=True)
class _Ray:
    """Return the nearest wall hit within inclusive range or infinity."""

    _projection: _Projection
    _scene: Callable[[_Position, tuple[Wall, ...], float], _Scan]

    def __call__(
        self,
        origin: _Position,
        angle: float,
        maximum: float,
        walls: tuple[Wall, ...],
    ) -> float:
        c, s = bearing = (cos(angle), sin(angle))
        segments, errors, limit = self._scene(origin, walls, maximum)
        dx, dy = errors
        lateral = abs(s) * dx + abs(c) * dy
        limit = limit + abs(c) * dx + abs(s) * dy
        nearest = inf
        for segment in segments:
            hit = self._projection(segment, bearing, lateral)
            if 0 <= hit <= limit:
                nearest = min(nearest, hit, maximum)
        return nearest


_bounds = _Bounds("Cell ({}, {}) is outside the grid")
world = _World(Pose)
local = _Local(Pose)
cell = _Cell(_Index(8), _bounds)
center = _Midpoint(_bounds)
distance = _Distance(hypot)
cast = _Ray(
    _Projection(_Overlap(inf)),
    lru_cache(maxsize=1)(_Scene(_SegmentFrame(_Offset(8), 8 * ulp(1.0)))),
)
