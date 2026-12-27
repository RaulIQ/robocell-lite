"""Source revisions supplied by the experiment owner."""

from dataclasses import dataclass
from typing import TypedDict, final


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    simulator: str
    controller: str


@final
@dataclass(frozen=True, slots=True)
class Revisions:
    """Source revisions supplied by the experiment owner."""

    _simulator: str = "unknown"
    _controller: str = "unknown"

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {"simulator": self._simulator, "controller": self._controller}
