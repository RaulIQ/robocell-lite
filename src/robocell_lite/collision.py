"""Conservative first impact for the constant-twist arcs of one tick.

Treat clearance within 1e-12 m as touching. Subdivide uncertain intervals
to at most 1e-9 s and 1e-9 m of relative travel. The reported elapsed time
is the upper endpoint of the first possible contact interval. The robot
stops at its clear lower endpoint with zero velocity for the rest of the
tick. For initial overlap, report time zero and keep the starting pose.
The target always finishes its scripted step.

Record contacts at the tick start plus elapsed, capped at the next tick.
Pass contacts to the next sweep. The same partner blocks repeatedly
if the new safe travel is at most 1e-9 m, including target travel for
robot-target contact.
Equal times prefer walls in scene order, then the target. Reset with ().
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import hypot, inf, isfinite
from typing import Literal, final

from robocell_lite.contracts import Command, Contact, Scene, Wall, World
from robocell_lite.geometry import distance
from robocell_lite.motion import Motion


@final
@dataclass(frozen=True, slots=True)
class Result:
    """World at the next tick and the first contact, if any."""

    world: World
    elapsed: float
    contacts: tuple[Contact, ...]


@final
@dataclass(frozen=True, slots=True)
class _Gap:
    """Distance from the robot disc to one closed wall."""

    _robot: Motion
    _wall: Wall
    _radius: float

    def __call__(self, time: float) -> float:
        return distance(self._robot.at(time), self._wall) - self._radius


@final
@dataclass(frozen=True, slots=True)
class _Separation:
    """Signed distance between the moving discs."""

    _robot: Motion
    _target: Motion
    _scene: Scene

    def __call__(self, time: float) -> float:
        a, b = self._robot.at(time), self._target.at(time)
        return (
            hypot(a.x - b.x, a.y - b.y)
            - self._scene.robot.radius
            - self._scene.target.radius
        )


_PRECISION = 1e-9


def _first(
    clearance: Callable[[float], float],
    step: float,
    speed: float,
    acceleration: float,
) -> tuple[float, float]:
    """Bound distance to a convex body without assuming straight motion.

    Center paths deviate from their chords by at most e = a * dt² / 8.
    On a chord the distance is convex. Reflect any point in its midpoint:
    the two distances sum to at least twice the midpoint distance, and
    neither exceeds the larger endpoint distance. Allow 2e for the
    midpoint and e for the point being tested on the actual arc.
    """
    tolerance = 1e-12
    start = clearance(0)
    if start <= tolerance:
        return 0.0, 0.0
    if start > speed * step + tolerance:
        return inf, inf
    intervals = [(0.0, step, start, clearance(step))]
    while intervals:
        low, high, left, right = intervals.pop()
        span = high - low
        if max(left, right) > speed * span + tolerance:
            continue
        middle = (low + high) / 2
        center = clearance(middle)
        error = acceleration * span * span / 8
        if 2 * center - max(left, right) > 3 * error + tolerance:
            continue
        if span * max(1, speed) <= _PRECISION or middle in {low, high}:
            return high, low
        intervals.extend(
            (
                (middle, high, center, right),
                (low, middle, left, center),
            )
        )
    return inf, inf


def sweep(
    scene: Scene,
    robot: Motion,
    target: Motion,
    step: float,
    previous: tuple[Contact, ...] = (),
) -> Result:
    """Resolve a step from the two motions and physical geometry."""
    if not isfinite(step) or step <= 0:
        message = "Collision step must be positive and finite"
        raise ValueError(message)
    radius = scene.robot.radius
    other = abs(target.twist.linear) if scene.target.radius > 0 else 0
    speed = abs(robot.twist.linear) + other
    acceleration = abs(robot.twist.linear * robot.twist.angular)
    body: Literal["wall", "target"]
    elapsed = inf
    for index, wall in enumerate(scene.walls):
        hit, safe = _first(
            _Gap(robot, wall, radius),
            step,
            speed,
            acceleration,
        )
        if hit < elapsed:
            elapsed, last, body, partner = hit, safe, "wall", index
    if scene.target.radius > 0:
        hit, safe = _first(
            _Separation(robot, target, scene),
            step,
            speed,
            acceleration + other * abs(target.twist.angular),
        )
        if hit < elapsed:
            elapsed, last, body, partner = hit, safe, "target", 0
    endpoint = target.at(step)
    if elapsed == inf:
        return Result(World(robot.at(step), endpoint, robot.velocity), step, ())
    pose = robot.at(last)
    travel = last * (speed if body == "target" else abs(robot.twist.linear))
    repeated = travel <= _PRECISION and any(
        c.body == body and c.index == partner for c in previous
    )
    contact = Contact(body, partner, pose, repeated)
    return Result(World(pose, endpoint, Command(0, 0)), elapsed, (contact,))
