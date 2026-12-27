"""A scripted target command beginning at a simulation time."""

from dataclasses import dataclass
from typing import TypedDict, final

from robocell_lite.model.command import Command


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    time: float
    command: Command


@final
@dataclass(frozen=True, slots=True)
class Instruction:
    """A scripted target command beginning at a simulation time."""

    _time: float
    _command: Command

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {"time": self._time, "command": self._command}
