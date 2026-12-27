"""A closed line segment in world coordinates."""

from dataclasses import dataclass
from typing import TypedDict, final

from robocell_lite.model.point import Point


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    start: Point
    end: Point


@final
@dataclass(frozen=True, slots=True)
class Wall:
    """A closed line segment in world coordinates."""

    _start: Point
    _end: Point

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {"start": self._start, "end": self._end}
