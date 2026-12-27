"""Private captures for scheduled marker frames and static-wall depth scans.

Deliver only the sample, at its scheduled time. No return through maximum
range is a miss regardless of geometry farther away. A blind obstruction
withholds the entire ray, including the distance to the obstruction.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import atan2, hypot, inf, pi, remainder, tau, ulp
from typing import Literal, final

from robocell_lite import contracts as c
from robocell_lite import geometry
from robocell_lite.clock import Tick
from robocell_lite.geometry import world as transform

_Reason = Literal["range", "fov", "facing", "occluded", "visible"]


@final
@dataclass(frozen=True, slots=True)
class _Aperture:
    """Include the edge even after a large accumulated turn."""

    _width: float

    def __call__(self, angle: float) -> bool:
        tolerance = 8 * ulp(max(pi, abs(angle)))
        return abs(remainder(angle, tau)) <= self._width / 2 + tolerance


@final
@dataclass(frozen=True, slots=True)
class _Tolerance:
    """Account for subtraction of translated positions at range limits."""

    _pose: c.Pose

    def __call__(self, distance: float) -> float:
        return 8 * ulp(
            max(abs(self._pose()["x"]), abs(self._pose()["y"]), distance)
        )


@final
@dataclass(frozen=True, slots=True)
class _Visibility:
    """Resolve range and bearing before testing wall occlusion."""

    _scenario: c.Scenario
    _pose: c.Pose

    def __call__(self, target: c.Pose) -> _Reason:
        optics, pose = self._scenario()["camera"]()["optics"], self._pose
        x, y = target()["x"] - pose()["x"], target()["y"] - pose()["y"]
        distance = hypot(x, y)
        tolerance = _Tolerance(pose)(distance)
        near, far = (
            optics()["minimum"] - tolerance,
            optics()["maximum"] + tolerance,
        )
        if not near <= distance <= far:
            return "range"
        return _Sight(self._scenario, pose)(atan2(y, x), distance, target)


@final
@dataclass(frozen=True, slots=True)
class _Sight:
    """Respect both apertures and opaque walls."""

    _scenario: c.Scenario
    _pose: c.Pose

    def __call__(
        self,
        angle: float,
        distance: float,
        target: c.Pose,
    ) -> _Reason:
        scene = self._scenario()["scene"]
        marker = scene()["target"]()["marker"]
        reason: _Reason = "visible"
        aperture = _Aperture(self._scenario()["camera"]()["optics"]()["fov"])
        if not aperture(angle - self._pose()["yaw"]):
            reason = "fov"
        elif not _Aperture(marker()["fov"])(
            angle + pi - target()["yaw"] - marker()["yaw"]
        ):
            reason = "facing"
        elif (
            geometry.cast(self._pose, angle, distance, scene()["walls"]) != inf
        ):
            reason = "occluded"
        return reason


@final
@dataclass(frozen=True, slots=True)
class _Depth:
    """Sample the first wall along one bearing."""

    _scenario: c.Scenario
    _pose: c.Pose

    def __call__(self, index: int) -> c.Ray:
        optics, pose = self._scenario()["camera"]()["optics"], self._pose
        rays = optics()["rays"]
        angle = (
            optics()["fov"] * (index / (rays - 1) - 0.5) if rays > 1 else 0.0
        )
        distance = geometry.cast(
            pose,
            pose()["yaw"] + angle,
            optics()["maximum"],
            self._scenario()["scene"]()["walls"],
        )
        if distance == inf:
            ray = c.Ray(angle, optics()["maximum"], "miss")
        elif distance < optics()["minimum"] - _Tolerance(pose)(distance):
            ray = c.Ray(angle, optics()["minimum"], "blind")
        else:
            ray = c.Ray(angle, max(distance, optics()["minimum"]), "hit")
        return ray


@final
@dataclass(frozen=True, slots=True)
class _Exposure:
    """Apply configured outages only to marker detections."""

    _scenario: c.Scenario
    _target: c.Pose

    def __call__(self, stamp: c.Stamp) -> c.Capture:
        reason = _Visibility(self._scenario, stamp()["pose"])(self._target)
        dropout = any(
            gap()["start"] <= stamp()["captured"] < gap()["end"]
            for gap in self._scenario()["run"]()["experiment"]()["dropouts"]
        )
        detections: tuple[c.Detection, ...] = ()
        if reason == "visible" and not dropout:
            point = c.Point(self._target()["x"], self._target()["y"])
            marker = self._scenario()["scene"]()["target"]()["marker"]
            detections = (c.Detection(marker()["id"], point),)
        return c.Capture(c.Frame(stamp, detections), reason, dropout)


@final
@dataclass(frozen=True, slots=True)
class _Capture:
    """Collect simultaneous readings in clock order."""

    _transform: Callable[[c.Pose, c.Pose], c.Pose]

    def __call__(
        self,
        scenario: c.Scenario,
        world: c.World,
        tick: Tick,
    ) -> tuple[c.Capture, ...]:
        """Sample the current world in clock order, keeping causes private."""
        pose = self._transform(
            world()["robot"], scenario()["camera"]()["mount"]
        )
        captures = []
        for sensor, delivered in tick[1]:
            stamp = c.Stamp(tick[0], delivered, pose)
            if sensor == "depth":
                rays = tuple(
                    map(
                        _Depth(scenario, pose),
                        range(scenario()["camera"]()["optics"]()["rays"]),
                    )
                )
                captures.append(c.Capture(c.Scan(stamp, rays), "depth"))
            else:
                captures.append(_Exposure(scenario, world()["target"])(stamp))
        return tuple(captures)


capture = _Capture(transform)
