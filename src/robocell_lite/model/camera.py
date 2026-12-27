"""Robot-relative mount and independently scheduled measurements."""

from dataclasses import dataclass
from typing import TypedDict, final

from robocell_lite.model.optics import Optics
from robocell_lite.model.pose import Pose
from robocell_lite.model.schedule import Schedule


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    mount: Pose
    optics: Optics
    detection: Schedule
    depth: Schedule


@final
@dataclass(frozen=True, slots=True)
class Camera:
    """Robot-relative mount and independently scheduled measurements."""

    _mount: Pose
    _optics: Optics
    _detection: Schedule
    _depth: Schedule

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {
            "mount": self._mount,
            "optics": self._optics,
            "detection": self._detection,
            "depth": self._depth,
        }
