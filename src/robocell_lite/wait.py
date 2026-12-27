"""Fixed policy for deterministic benchmark trials."""

from dataclasses import dataclass, field
from functools import partial
from typing import final, override

from robocell_lite import contracts as c


@final
@dataclass(frozen=True, slots=True)
class Wait(c.Policy):
    """Hold the initial viewpoint."""

    _stop: c.Command = field(default_factory=partial(c.Command, 0, 0))

    @override
    def reset(self) -> None:
        pass

    @override
    def step(self, observation: c.Observation) -> c.Command:
        return self._stop
