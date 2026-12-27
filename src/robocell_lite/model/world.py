"""Private true poses and actual robot velocity at a tick."""

from dataclasses import dataclass
from typing import Literal, TypedDict, final, override

from robocell_lite.model.command import Command
from robocell_lite.model.pose import Pose
from robocell_lite.model.tag import Tag


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    robot: Pose
    target: Pose
    velocity: Command


@final
@dataclass(frozen=True, slots=True)
class World(Tag):
    """Private true poses and actual robot velocity at a tick."""

    _robot: Pose
    _target: Pose
    _velocity: Command

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {
            "robot": self._robot,
            "target": self._target,
            "velocity": self._velocity,
        }

    @override
    def kind(self) -> Literal["world"]:
        """Identify the payload in the event stream."""
        return "world"
