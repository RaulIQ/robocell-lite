"""Planar differential drive with commands sampled at tick boundaries.

Start each trial from the scenario poses with zero robot velocity. Each axis
ramps to its bounded request and holds for the rest of the tick. Reversals
brake to zero and can accelerate in the opposite direction on the next tick.
Use the mean twist over that tick for both the sweep and the endpoint. This
preserves signed travel and yaw, approximating changes of curvature and
timing within the tick. Constant twists follow the exact circular arc
(straight line at zero yaw rate), tested to 1e-12 m and rad at unit scale.
"""

from dataclasses import dataclass
from math import copysign, cos, isclose, isfinite, sin
from typing import Protocol, final, override

from robocell_lite.contracts import Command, Limits, Pose, Robot, Target


class _Trajectory(Protocol):
    """Continuous pose along a single tick."""

    def at(self, elapsed: float) -> Pose:
        """Return the pose after the given number of seconds."""
        ...


@final
@dataclass(frozen=True, slots=True)
class Motion(_Trajectory):
    """One tick's constant sweep twist and the velocity at the next boundary."""

    _origin: Pose
    _twist: Command
    _velocity: Command

    def __call__(self) -> tuple[Pose, Command, Command]:
        """Return the initial pose, sweep twist and end velocity."""
        return self._origin, self._twist, self._velocity

    @override
    def at(self, elapsed: float) -> Pose:
        """Return the pose at elapsed seconds from the start of this tick."""
        half = self._twist()["angular"] * elapsed / 2
        distance = self._twist()["linear"] * elapsed
        if half:
            distance *= sin(half) / half
        heading = self._origin()["yaw"] + half
        return Pose(
            self._origin()["x"] + distance * cos(heading),
            self._origin()["y"] + distance * sin(heading),
            self._origin()["yaw"] + 2 * half,
        )


@final
@dataclass(frozen=True, slots=True)
class _Request:
    """Bounded axis goal and permitted rate of change."""

    _limits: Limits

    def __call__(self, speed: float, request: float) -> tuple[float, float]:
        if not isfinite(request):
            message = "Motion command must be finite"
            raise ValueError(message)
        goal = max(
            -self._limits()["speed"], min(self._limits()["speed"], request)
        )
        if speed * goal < 0:
            goal = 0.0
        if abs(goal) > abs(speed):
            return goal, self._limits()["acceleration"]
        return goal, self._limits()["braking"]


@final
@dataclass(frozen=True, slots=True)
class _Axis:
    """Mean and final speeds for a ramp followed by a constant speed."""

    _tolerance: float

    def __call__(
        self, limits: Limits, speed: float, request: float, step: float
    ) -> tuple[float, float]:
        goal, rate = _Request(limits)(speed, request)
        change = goal - speed
        bound = rate * step
        if abs(change) > bound and not isclose(
            abs(change), bound, rel_tol=self._tolerance
        ):
            delta = copysign(bound, change)
            return speed + delta / 2, speed + delta
        ramp = min(abs(change) / rate, step)
        return goal - change * (ramp / step) / 2, goal


@final
@dataclass(frozen=True, slots=True)
class _Drive:
    """Differential drive with independent translation and rotation limits."""

    _axis: _Axis

    def __call__(
        self,
        robot: Robot,
        state: tuple[Pose, Command],
        command: Command,
        step: float,
    ) -> Motion:
        if not isfinite(step) or step <= 0:
            message = "Motion step must be positive and finite"
            raise ValueError(message)
        pose, velocity = state
        linear, speed = self._axis(
            robot()["linear"],
            velocity()["linear"],
            command()["linear"],
            step,
        )
        angular, rate = self._axis(
            robot()["angular"],
            velocity()["angular"],
            command()["angular"],
            step,
        )
        return Motion(pose, Command(linear, angular), Command(speed, rate))


@final
@dataclass(frozen=True, slots=True)
class _Script:
    """Last target instruction at or before this tick, or rest."""

    _rest: Command

    def __call__(self, target: Target, pose: Pose, time: float) -> Motion:
        low, high = 0, len(target()["script"])
        while low < high:
            middle = (low + high) // 2
            if time < target()["script"][middle]()["time"]:
                high = middle
            else:
                low = middle + 1
        command = (
            target()["script"][low - 1]()["command"] if low else self._rest
        )
        return Motion(pose, command, command)


drive = _Drive(_Axis(1e-12))
script = _Script(Command(0, 0))
