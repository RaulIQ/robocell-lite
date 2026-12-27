"""Private measurement interventions and evaluation landmarks."""

from dataclasses import dataclass
from typing import TypedDict, final

from robocell_lite.model.bend import Bend
from robocell_lite.model.dropout import Dropout


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    dropouts: tuple[Dropout, ...]
    bends: tuple[Bend, ...]


@final
@dataclass(frozen=True, slots=True)
class Experiment:
    """Private measurement interventions and evaluation landmarks."""

    _dropouts: tuple[Dropout, ...] = ()
    _bends: tuple[Bend, ...] = ()

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {"dropouts": self._dropouts, "bends": self._bends}
