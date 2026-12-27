"""Planar frames, half-open grid cells and closed wall segments in world metres."""

from decimal import Decimal
from math import cos, floor, hypot, inf, isclose, sin, ulp

from .contracts import Grid, Point, Pose, Wall


def world(parent: Pose, local: Pose) -> Pose:
    """Rotate a local pose by the parent's yaw, then translate it."""
    c, s = cos(parent.yaw), sin(parent.yaw)
    return Pose(
        parent.x + c * local.x - s * local.y,
        parent.y + s * local.x + c * local.y,
        parent.yaw + local.yaw,
    )


def local(parent: Pose, world: Pose) -> Pose:
    """Express a world pose in the parent frame without wrapping yaw."""
    c, s = cos(parent.yaw), sin(parent.yaw)
    x, y = world.x - parent.x, world.y - parent.y
    return Pose(c * x + s * y, c * y - s * x, world.yaw - parent.yaw)


def _index(value: float, origin: float, resolution: float) -> int:
    """Resolve near-edge coordinates using the scenario's decimal units."""
    offset = (value - origin) / resolution
    edge = round(offset)
    if abs(offset - edge) * resolution > 8 * ulp(
        max(abs(value), abs(origin), resolution)
    ):
        return floor(offset)
    boundary = Decimal(str(origin)) + edge * Decimal(str(resolution))
    return edge - 1 if Decimal(str(value)) < boundary else edge


def _check(grid: Grid, column: int, row: int) -> None:
    if not (0 <= column < grid.width and 0 <= row < grid.height):
        raise IndexError(f"Cell ({column}, {row}) is outside the grid")


def cell(grid: Grid, point: Point | Pose) -> tuple[int, int]:
    """Return column and row, including lower edges and excluding upper edges."""
    column = _index(point.x, grid.origin.x, grid.resolution)
    row = _index(point.y, grid.origin.y, grid.resolution)
    _check(grid, column, row)
    return column, row


def center(grid: Grid, column: int, row: int) -> Point:
    """Return the world center of an in-bounds cell."""
    _check(grid, column, row)
    return Point(
        grid.origin.x + (column + 0.5) * grid.resolution,
        grid.origin.y + (row + 0.5) * grid.resolution,
    )


def distance(point: Point | Pose, wall: Wall) -> float:
    """Return the shortest distance to the finite segment, including its ends."""
    x, y = point.x - wall.start.x, point.y - wall.start.y
    dx, dy = wall.end.x - wall.start.x, wall.end.y - wall.start.y
    length = dx * dx + dy * dy
    if not length:
        return hypot(x, y)
    fraction = min(1.0, max(0.0, (x * dx + y * dy) / length))
    return hypot(x - fraction * dx, y - fraction * dy)


def cast(
    origin: Point | Pose, angle: float, maximum: float, walls: tuple[Wall, ...]
) -> float:
    """Return the nearest hit in [0, maximum] or infinity along a world bearing.

    Project both endpoints onto and across the ray. A segment straddling
    the axis crosses it at the linearly interpolated longitudinal position.
    Allow for rounding at both the original world coordinates and the
    projected endpoints so translations preserve corners and collinearity.
    """
    c, s = cos(angle), sin(angle)
    dx, dy = 2 * ulp(origin.x), 2 * ulp(origin.y)
    lateral = abs(s) * dx + abs(c) * dy
    limit = maximum + 8 * ulp(maximum) + abs(c) * dx + abs(s) * dy
    nearest = inf
    for wall in walls:
        x, y = wall.start.x - origin.x, wall.start.y - origin.y
        u, v = wall.end.x - origin.x, wall.end.y - origin.y
        a, b = c * y - s * x, c * v - s * u
        if abs(a) <= lateral + 8 * ulp(max(abs(x), abs(y))):
            a = 0.0
        if abs(b) <= lateral + 8 * ulp(max(abs(u), abs(v))):
            b = 0.0
        if a > 0 and b > 0 or a < 0 and b < 0:
            continue
        if a and b:
            left, right = x * v, y * u
            tolerance = dx * abs(v - y) + dy * abs(u - x)
            if isclose(left, right, rel_tol=8 * ulp(1.0), abs_tol=tolerance):
                return 0.0
            hit = (left - right) / (b - a)
        elif a:
            hit = c * u + s * v
        elif b:
            hit = c * x + s * y
        else:
            start, end = c * x + s * y, c * u + s * v
            if max(start, end) < 0:
                continue
            hit = max(0.0, min(start, end))
        if 0 <= hit <= limit:
            nearest = min(nearest, hit, maximum)
    return nearest
