"""Private captures for scheduled marker frames and static-wall depth scans.

Deliver only the sample, at its scheduled time. No return through maximum
range is a miss regardless of geometry farther away. A blind obstruction
withholds the entire ray, including the distance to the obstruction.
"""

from math import atan2, hypot, inf, pi, remainder, tau, ulp

from . import contracts as c
from .clock import Tick
from .geometry import cast
from .geometry import world as transform


def _tolerance(pose: c.Pose, distance: float) -> float:
    """Allow for subtraction of translated coordinates at inclusive range limits."""
    return 8 * ulp(max(abs(pose.x), abs(pose.y), distance))


def _outside(angle: float, aperture: float) -> bool:
    """Account for precision lost before reducing accumulated turns."""
    return abs(remainder(angle, tau)) > aperture / 2 + 8 * ulp(max(pi, abs(angle)))


def _visibility(scenario: c.Scenario, pose: c.Pose, target: c.Pose):
    optics = scenario.camera.optics
    marker = scenario.scene.target.marker
    x, y = target.x - pose.x, target.y - pose.y
    distance = hypot(x, y)
    tolerance = _tolerance(pose, distance)
    if not optics.minimum - tolerance <= distance <= optics.maximum + tolerance:
        return "range"
    angle = atan2(y, x)
    if _outside(angle - pose.yaw, optics.fov):
        return "fov"
    facing = angle + pi - target.yaw - marker.yaw
    if _outside(facing, marker.fov):
        return "facing"
    if cast(pose, angle, distance, scenario.scene.walls) != inf:
        return "occluded"
    return "visible"


def _ray(scenario: c.Scenario, pose: c.Pose, index: int) -> c.Ray:
    optics = scenario.camera.optics
    angle = optics.fov * (index / (optics.rays - 1) - 0.5) if optics.rays > 1 else 0.0
    distance = cast(pose, pose.yaw + angle, optics.maximum, scenario.scene.walls)
    if distance == inf:
        return c.Ray(angle, optics.maximum, "miss")
    if distance < optics.minimum - _tolerance(pose, distance):
        return c.Ray(angle, optics.minimum, "blind")
    return c.Ray(angle, max(distance, optics.minimum), "hit")


def capture(scenario: c.Scenario, world: c.World, tick: Tick) -> tuple[c.Capture, ...]:
    """Sample the current world in clock order, keeping causes private."""
    pose = transform(world.robot, scenario.camera.mount)
    captures = []
    for due in tick.captures:
        stamp = c.Stamp(tick.time, due.delivered, pose)
        if due.sensor == "depth":
            rays = tuple(
                _ray(scenario, pose, i) for i in range(scenario.camera.optics.rays)
            )
            captures.append(c.Capture(c.Scan(stamp, rays), "depth"))
        else:
            reason = _visibility(scenario, pose, world.target)
            dropout = any(
                gap.start <= tick.time < gap.end
                for gap in scenario.run.experiment.dropouts
            )
            detections = ()
            if reason == "visible" and not dropout:
                point = c.Point(world.target.x, world.target.y)
                detections = (c.Detection(scenario.scene.target.marker.id, point),)
            captures.append(c.Capture(c.Frame(stamp, detections), reason, dropout))
    return tuple(captures)
