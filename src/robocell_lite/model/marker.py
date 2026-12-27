"""Target identity and facing relative to target heading."""

from dataclasses import dataclass
from typing import TypedDict, final


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    id: str
    yaw: float
    fov: float


@final
@dataclass(frozen=True, slots=True)
class Beacon:
    """Target identity and facing relative to target heading."""

    _id: str
    _yaw: float
    _fov: float

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {"id": self._id, "yaw": self._yaw, "fov": self._fov}
