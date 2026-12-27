"""Shared full field of view, usable range and depth ray count."""

from dataclasses import dataclass
from typing import TypedDict, final


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    fov: float
    minimum: float
    maximum: float
    rays: int


@final
@dataclass(frozen=True, slots=True)
class Optics:
    """Shared full field of view, usable range and depth ray count."""

    _fov: float
    _minimum: float
    _maximum: float
    _rays: int

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {
            "fov": self._fov,
            "minimum": self._minimum,
            "maximum": self._maximum,
            "rays": self._rays,
        }
