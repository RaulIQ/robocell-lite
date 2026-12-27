"""Planar differential drive with commands sampled at tick boundaries.

Start each trial from the scenario poses with zero robot velocity. Each axis
ramps to its bounded request and holds for the rest of the tick. Reversals
brake to zero and can accelerate in the opposite direction on the next tick.
Use the mean twist over that tick for both the sweep and the endpoint. This
preserves signed travel and yaw, approximating changes of curvature and
timing within the tick. Constant twists follow the exact circular arc
(straight line at zero yaw rate), tested to 1e-12 m and rad at unit scale.
"""

from bisect import bisect_right
from dataclasses import dataclass
from math import copysign, cos, isclose, isfinite, sin
from operator import attrgetter
from typing import final

from .contracts import Command, Limits, Pose, Robot, Target


@final
@dataclass(frozen=True, slots=True)
class Motion:
    """One tick's constant sweep twist and the velocity at the next boundary."""

    origin: Pose
    twist: Command
    velocity: Command

    def at(self, elapsed: float) -> Pose:
        """Return the pose at elapsed seconds from the start of this tick."""
        half = self.twist.angular * elapsed / 2
        distance = self.twist.linear * elapsed
        if half:
            distance *= sin(half) / half
        heading = self.origin.yaw + half
        return Pose(
            self.origin.x + distance * cos(heading),
            self.origin.y + distance * sin(heading),
            self.origin.yaw + 2 * half,
        )


def _axis(
    limits: Limits, speed: float, request: float, step: float
) -> tuple[float, float]:
    """Return mean and final speeds for a ramp followed by a constant speed."""
    if not isfinite(request):
        raise ValueError("Motion command must be finite")
    goal = max(-limits.speed, min(limits.speed, request))
    if speed * goal < 0:
        goal = 0.0
    rate = limits.acceleration if abs(goal) > abs(speed) else limits.braking
    change = goal - speed
    bound = rate * step
    if abs(change) > bound and not isclose(abs(change), bound, rel_tol=1e-12):
        delta = copysign(bound, change)
        return speed + delta / 2, speed + delta
    ramp = min(abs(change) / rate, step)
    return goal - change * (ramp / step) / 2, goal


def drive(
    robot: Robot, pose: Pose, velocity: Command, command: Command, step: float
) -> Motion:
    """Apply one robot command for a fixed number of seconds."""
    if not isfinite(step) or step <= 0:
        raise ValueError("Motion step must be positive and finite")
    linear, speed = _axis(robot.linear, velocity.linear, command.linear, step)
    angular, rate = _axis(robot.angular, velocity.angular, command.angular, step)
    return Motion(pose, Command(linear, angular), Command(speed, rate))


def script(target: Target, pose: Pose, time: float) -> Motion:
    """Use the last target instruction at or before this tick, or rest."""
    index = bisect_right(target.script, time, key=attrgetter("time"))
    command = target.script[index - 1].command if index else Command(0, 0)
    return Motion(pose, command, command)
