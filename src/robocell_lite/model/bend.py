"""Directed crossing gate and map discovery probe on the outgoing leg."""

from dataclasses import dataclass
from typing import TypedDict, final

from robocell_lite.model.point import Point
from robocell_lite.model.pose import Pose


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    center: Pose
    width: float
    probe: Point


@final
@dataclass(frozen=True, slots=True)
class Bend:
    """Directed crossing gate and map discovery probe on the outgoing leg."""

    _center: Pose
    _width: float
    _probe: Point

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {
            "center": self._center,
            "width": self._width,
            "probe": self._probe,
        }
