"""Fixed policy for deterministic benchmark trials."""

from dataclasses import dataclass
from typing import final, override

from robocell_lite import contracts as c


@final
@dataclass(frozen=True, slots=True)
class Advance(c.Policy):
    """Request a constant forward speed in metres per second."""

    _speed: float = 0.5

    @override
    def reset(self) -> None:
        pass

    @override
    def step(self, observation: c.Observation) -> c.Command:
        return c.Command(self._speed, 0)
