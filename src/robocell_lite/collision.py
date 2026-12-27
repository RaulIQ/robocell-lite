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

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import hypot, inf, isfinite
from operator import itemgetter
from typing import Literal, final

from robocell_lite.contracts import Command, Contact, Pose, Scene, Wall, World
from robocell_lite.geometry import distance
from robocell_lite.motion import Motion


@final
@dataclass(frozen=True, slots=True)
class Result:
    """World at the next tick and the first contact, if any."""

    _world: World
    _elapsed: float
    _contacts: tuple[Contact, ...]

    def __call__(self) -> tuple[World, float, tuple[Contact, ...]]:
        """Return the new world, elapsed time and first contacts."""
        return self._world, self._elapsed, self._contacts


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
            hypot(a()["x"] - b()["x"], a()["y"] - b()["y"])
            - self._scene()["robot"]()["radius"]
            - self._scene()["target"]()["radius"]
        )


_PRECISION = 1e-9
_TOLERANCE = 1e-12
_Interval = tuple[float, float, float, float]
_Hit = tuple[float, float, Literal["wall", "target"], int, float]


@final
@dataclass(frozen=True, slots=True)
class _Chord:
    """Bound distance to a convex body without assuming straight motion.

    Center paths deviate from their chords by at most e = a * dt² / 8.
    On a chord the distance is convex. Reflect any point in its midpoint:
    the two distances sum to at least twice the midpoint distance, and
    neither exceeds the larger endpoint distance. Allow 2e for the
    midpoint and e for the point being tested on the actual arc.
    """

    _clearance: Callable[[float], float]
    _speed: float
    _acceleration: float

    def __call__(self, interval: _Interval) -> float:
        """Return midpoint clearance or infinity for a guaranteed miss."""
        low, high, left, right = interval
        span = high - low
        edge = max(left, right)
        if edge > self._speed * span + _TOLERANCE:
            return inf
        center = self._clearance((low + high) / 2)
        error = self._acceleration * span * span / 8
        return inf if 2 * center - edge > 3 * error + _TOLERANCE else center


@final
@dataclass(frozen=True, slots=True)
class _Intervals:
    """Depth-first subdivision with the earliest interval examined first."""

    _chord: _Chord
    _speed: float

    def __call__(self, initial: _Interval) -> tuple[float, float]:
        intervals = [initial]
        while intervals:
            interval = intervals.pop()
            center = self._chord(interval)
            if center == inf:
                continue
            low, high, left, right = interval
            middle = (low + high) / 2
            if (high - low) * self._speed <= _PRECISION or middle in {
                low,
                high,
            }:
                return high, low
            intervals.extend(
                ((middle, high, center, right), (low, middle, left, center))
            )
        return inf, inf


@final
@dataclass(frozen=True, slots=True)
class _First:
    """Time bounds for the first possible contact in one tick."""

    _step: float
    _speed: float

    def __call__(
        self,
        clearance: Callable[[float], float],
        acceleration: float,
    ) -> tuple[float, float]:
        start = clearance(0)
        if start > self._speed * self._step + _TOLERANCE:
            return inf, inf
        chord = _Chord(clearance, self._speed, acceleration)
        intervals = _Intervals(chord, max(1, self._speed))
        return (
            (0.0, 0.0)
            if start <= _TOLERANCE
            else intervals((0.0, self._step, start, clearance(self._step)))
        )


@final
@dataclass(frozen=True, slots=True)
class _Impacts:
    """Wall and target contact candidates in tie-breaking order."""

    _scene: Scene
    _robot: Motion
    _target: Motion
    _step: float

    def __iter__(self) -> Iterator[_Hit]:
        twist, motion = self._robot()[1], self._target()[1]
        other = (
            abs(motion()["linear"])
            if self._scene()["target"]()["radius"] > 0
            else 0
        )
        speed = abs(twist()["linear"]) + other
        acceleration = abs(twist()["linear"] * twist()["angular"])
        first = _First(self._step, speed)
        for index, wall in enumerate(self._scene()["walls"]):
            gap = _Gap(self._robot, wall, self._scene()["robot"]()["radius"])
            yield (
                *first(gap, acceleration),
                "wall",
                index,
                abs(twist()["linear"]),
            )
        if self._scene()["target"]()["radius"] > 0:
            discs = _Separation(self._robot, self._target, self._scene)
            yield (
                *first(discs, acceleration + other * abs(motion()["angular"])),
                "target",
                0,
                speed,
            )


@final
@dataclass(frozen=True, slots=True)
class _Sweep:
    """Contact resolution for two moving discs and fixed walls."""

    _rest: Command

    def __call__(
        self,
        scene: Scene,
        motions: tuple[Motion, Motion],
        step: float,
        previous: tuple[Contact, ...] = (),
    ) -> Result:
        if not isfinite(step) or step <= 0:
            message = "Collision step must be positive and finite"
            raise ValueError(message)
        robot, target = motions
        impacts = _Impacts(scene, robot, target, step)
        miss: _Hit = (inf, inf, "wall", 0, 0)
        hit = min(impacts, key=itemgetter(0), default=miss)
        if hit[0] == inf:
            world = World(robot.at(step), target.at(step), robot()[2])
            return Result(world, step, ())
        return _Stop(robot, self._rest)(hit, target.at(step), previous)


@final
@dataclass(frozen=True, slots=True)
class _Stop:
    """Blocked robot at its last safe pose while the target moves on."""

    _robot: Motion
    _rest: Command

    def __call__(
        self,
        hit: _Hit,
        endpoint: Pose,
        previous: tuple[Contact, ...],
    ) -> Result:
        elapsed, last, body, partner, speed = hit
        pose = self._robot.at(last)
        repeated = last * speed <= _PRECISION and any(
            c()["body"] == body and c()["index"] == partner for c in previous
        )
        contact = Contact(body, partner, pose, repeated)
        return Result(World(pose, endpoint, self._rest), elapsed, (contact,))


sweep = _Sweep(Command(0, 0))
