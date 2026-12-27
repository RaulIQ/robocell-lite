"""Read existing JSON traces with their original validation."""

from dataclasses import dataclass
from pathlib import Path
from typing import final

from robocell_lite import trace
from robocell_lite.v2.view import View


@final
@dataclass(frozen=True, slots=True)
class Replay:
    """Project public observations up to an inclusive delivery time."""

    _path: Path

    def __call__(self, until: float) -> tuple[View, ...]:
        """Read only observations delivered by the requested instant."""
        observations = trace.observations(trace.read(self._path), until)
        return tuple(map(View, observations))
