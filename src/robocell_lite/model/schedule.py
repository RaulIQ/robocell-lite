"""Sampling frequency in hertz and latency in seconds."""

from dataclasses import dataclass
from typing import TypedDict, final


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    rate: float
    latency: float


@final
@dataclass(frozen=True, slots=True)
class Schedule:
    """Sampling frequency in hertz and latency in seconds."""

    _rate: float
    _latency: float

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {"rate": self._rate, "latency": self._latency}
