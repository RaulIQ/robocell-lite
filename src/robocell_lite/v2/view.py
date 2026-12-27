"""Immutable projections of a delivered observation."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, final, override

from robocell_lite import contracts as c

Pose = tuple[float, float, float]
Grid = tuple[tuple[float, float], int, int, float, tuple[int, ...]]
Stamp = tuple[float, float, Pose]
Frame = tuple[Stamp, tuple[tuple[str, float, float], ...]]
Scan = tuple[Stamp, tuple[tuple[float, float, str], ...]]
Report = tuple[float, float, c.Diagnostics]


class _Evidence(Protocol):
    """Provide immutable, typed projections to a policy."""

    def pose(self) -> tuple[float, Pose]: ...
    def grid(self) -> Grid: ...
    def frames(self) -> tuple[Frame, ...]: ...
    def scans(self) -> tuple[Scan, ...]: ...
    def delegate(
        self,
        decide: Callable[[c.Observation], c.Action],
    ) -> Report: ...


@final
@dataclass(frozen=True, slots=True)
class _Capture:
    """Preserve both clocks and the sensor pose at exposure."""

    _stamp: c.Stamp

    def __call__(self) -> Stamp:
        pose = self._stamp.pose
        return (
            self._stamp.captured,
            self._stamp.delivered,
            (
                pose.x,
                pose.y,
                pose.yaw,
            ),
        )


@final
@dataclass(frozen=True, slots=True)
class View(_Evidence):
    """Expose one public delivery, without retaining its world or trace."""

    _observation: c.Observation

    @override
    def pose(self) -> tuple[float, Pose]:
        pose = self._observation.pose
        return self._observation.time, (pose.x, pose.y, pose.yaw)

    @override
    def grid(self) -> Grid:
        occupancy = self._observation.map
        grid = occupancy.grid
        return (
            (grid.origin.x, grid.origin.y),
            grid.width,
            grid.height,
            grid.resolution,
            occupancy.cells,
        )

    @override
    def frames(self) -> tuple[Frame, ...]:
        return tuple(
            (
                _Capture(frame.stamp)(),
                tuple(
                    (item.id, item.position.x, item.position.y)
                    for item in frame.detections
                ),
            )
            for frame in self._observation.samples.frames
        )

    @override
    def scans(self) -> tuple[Scan, ...]:
        return tuple(
            (
                _Capture(scan.stamp)(),
                tuple((r.angle, r.distance, r.status) for r in scan.rays),
            )
            for scan in self._observation.samples.scans
        )

    @override
    def delegate(
        self,
        decide: Callable[[c.Observation], c.Action],
    ) -> Report:
        action = decide(self._observation)
        return action.command.linear, action.command.angular, action.diagnostics
