"""Check the evidence and commands preceding a paired intervention."""

from dataclasses import dataclass
from typing import final

from robocell_lite import contracts as c
from robocell_lite.trace import Trace


@final
@dataclass(frozen=True, slots=True)
class _History:
    """Stop immediately before the first recovery decision."""

    _until: float

    def __call__(self, recording: Trace) -> tuple[c.Event, ...]:
        return tuple(
            event
            for event in recording()["events"]
            if (
                event()["time"] <= self._until
                and c.observation(event()["data"])
            )
            or (event()["time"] < self._until and c.command(event()["data"]))
        )


@final
@dataclass(frozen=True, slots=True)
class Prefix:
    """Compare only public evidence and issued commands."""

    _lost: float

    def __call__(self, left: Trace, right: Trace) -> bool:
        """Allow the recovery commands to differ from the first miss."""
        history = _History(self._lost)
        return history(left) == history(right)
