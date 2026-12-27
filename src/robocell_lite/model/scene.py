"""Static geometry and initial bodies."""

from dataclasses import dataclass
from typing import TypedDict, final

from robocell_lite.model.grid import Grid
from robocell_lite.model.robot import Robot
from robocell_lite.model.target import Target
from robocell_lite.model.wall import Wall


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    grid: Grid
    walls: tuple[Wall, ...]
    robot: Robot
    target: Target


@final
@dataclass(frozen=True, slots=True)
class Scene:
    """Static geometry and initial bodies."""

    _grid: Grid
    _walls: tuple[Wall, ...]
    _robot: Robot
    _target: Target

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {
            "grid": self._grid,
            "walls": self._walls,
            "robot": self._robot,
            "target": self._target,
        }
