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

from .contracts import Grid, Map, Optics, Ray, Scan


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


def _snap(value, tolerance):
    edge = round(value)
    return edge if abs(value - edge) <= tolerance else value


def _axis(origin, direction, start, tolerance):
    """First traversed cell, next boundary distance and signed index step."""
    coordinate = _snap(origin + direction * start, tolerance)
    index = floor(coordinate)
    if direction < 0 and index == coordinate:
        index -= 1
    if not direction:
        return index, inf, 0
    boundary = index + (direction > 0)
    return index, (boundary - origin) / direction, 1 if direction > 0 else -1


def _trace(grid: Grid, cells: list[int], x, y, angle, minimum, ray: Ray):
    """Clip the visible interval to the grid, then walk its boundary crossings."""
    dx, dy = cos(angle), sin(angle)
    dx = 0 if abs(dx) <= 8 * ulp(1.0) else dx
    dy = 0 if abs(dy) <= 8 * ulp(1.0) else dy
    start, end = minimum / grid.resolution, ray.distance / grid.resolution
    tolerance = (
        16 * ulp(max(abs(x), abs(y), end, 1))
        + 2 * max(ulp(grid.origin.x), ulp(grid.origin.y)) / grid.resolution
    )
    if ray.status == "hit":
        column = floor(_snap(x + dx * end, tolerance))
        row = floor(_snap(y + dy * end, tolerance))
        if 0 <= column < grid.width and 0 <= row < grid.height:
            cells[row * grid.width + column] = 100
    for origin, direction, size in ((x, dx, grid.width), (y, dy, grid.height)):
        if direction:
            near, far = -origin / direction, (size - origin) / direction
            start = max(start, min(near, far))
            end = min(end, max(near, far))
        elif not 0 <= origin < size:
            return
    if start >= end - tolerance:
        return
    column, vertical, right = _axis(x, dx, start, tolerance)
    row, horizontal, up = _axis(y, dy, start, tolerance)
    while 0 <= column < grid.width and 0 <= row < grid.height:
        index = row * grid.width + column
        if cells[index] == -1:
            cells[index] = 0
        crossing = min(vertical, horizontal)
        if crossing >= end - tolerance:
            break
        if vertical <= crossing + tolerance:
            column += right
            vertical = (column + (right > 0) - x) / dx
        if horizontal <= crossing + tolerance:
            row += up
            horizontal = (row + (up > 0) - y) / dy


def integrate(coverage: Coverage, scan: Scan) -> Coverage:
    """Integrate one delivered scan in strictly increasing capture order."""
    stamp = scan.stamp
    if not (
        0 <= stamp.captured <= stamp.delivered < inf
        and stamp.captured > coverage.captured
    ):
        raise ValueError("Depth scan has invalid or out-of-order capture time")
    grid, optics = coverage.map.grid, coverage.optics
    cells = list(coverage.map.cells)
    x = (stamp.pose.x - grid.origin.x) / grid.resolution
    y = (stamp.pose.y - grid.origin.y) / grid.resolution
    for ray in scan.rays:
        if ray.status in ("blind", "invalid"):
            continue
        if not (
            optics.minimum <= ray.distance <= optics.maximum and isfinite(ray.angle)
        ):
            raise ValueError("Depth ray is outside the configured range")
        _trace(grid, cells, x, y, stamp.pose.yaw + ray.angle, optics.minimum, ray)
    snapshot = tuple(cells)
    result = coverage.map if snapshot == coverage.map.cells else Map(grid, snapshot)
    return Coverage(result, optics, stamp.captured)
