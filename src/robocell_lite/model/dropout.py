"""A half-open interval of suppressed marker captures."""

from dataclasses import dataclass
from typing import TypedDict, final


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    start: float
    end: float


@final
@dataclass(frozen=True, slots=True)
class Dropout:
    """A half-open interval of suppressed marker captures."""

    _start: float
    _end: float

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {"start": self._start, "end": self._end}
