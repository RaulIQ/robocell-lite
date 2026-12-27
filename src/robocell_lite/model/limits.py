"""Absolute speed, acceleration and braking bounds for one axis."""

from dataclasses import dataclass
from typing import TypedDict, final


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    speed: float
    acceleration: float
    braking: float


@final
@dataclass(frozen=True, slots=True)
class Limits:
    """Absolute speed, acceleration and braking bounds for one axis."""

    _speed: float
    _acceleration: float
    _braking: float

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {
            "speed": self._speed,
            "acceleration": self._acceleration,
            "braking": self._braking,
        }
