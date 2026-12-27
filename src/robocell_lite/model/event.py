"""One ordered trace entry. Observation events carry deliveries."""

from dataclasses import dataclass
from typing import Literal, TypedDict, final

from robocell_lite.model.capture import Capture
from robocell_lite.model.command import Command
from robocell_lite.model.contact import Contact
from robocell_lite.model.diagnostics import Diagnostics
from robocell_lite.model.observation import Observation
from robocell_lite.model.world import World


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    time: float
    sequence: int
    data: (
        World
        | Capture
        | Observation
        | Command
        | Diagnostics
        | Contact
        | Literal["finished"]
    )
    version: Literal[1]


@final
@dataclass(frozen=True, slots=True)
class Event:
    """One ordered trace entry. Observation events carry deliveries."""

    _time: float
    _sequence: int
    _data: (
        World
        | Capture
        | Observation
        | Command
        | Diagnostics
        | Contact
        | Literal["finished"]
    )
    _version: Literal[1] = 1

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {
            "time": self._time,
            "sequence": self._sequence,
            "data": self._data,
            "version": self._version,
        }
