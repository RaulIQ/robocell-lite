"""Initial target, optional physical footprint and private route."""

from dataclasses import dataclass
from typing import TypedDict, final

from robocell_core.contracts import Pose

from robocell_lite.model.instruction import Instruction
from robocell_lite.model.marker import Beacon as Marker


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    pose: Pose
    radius: float
    marker: Marker
    script: tuple[Instruction, ...]


@final
@dataclass(frozen=True, slots=True)
class Target:
    """Initial target, optional physical footprint and private route."""

    _pose: Pose
    _radius: float
    _marker: Marker
    _script: tuple[Instruction, ...]

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {
            "pose": self._pose,
            "radius": self._radius,
            "marker": self._marker,
            "script": self._script,
        }
