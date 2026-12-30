"""Initial circular robot and velocity limits."""

from dataclasses import dataclass
from typing import TypedDict, final

from robocell_core.contracts import Pose

from robocell_lite.model.limits import Limits


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    pose: Pose
    radius: float
    linear: Limits
    angular: Limits


@final
@dataclass(frozen=True, slots=True)
class Robot:
    """Initial circular robot and velocity limits."""

    _pose: Pose
    _radius: float
    _linear: Limits
    _angular: Limits

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {
            "pose": self._pose,
            "radius": self._radius,
            "linear": self._linear,
            "angular": self._angular,
        }
