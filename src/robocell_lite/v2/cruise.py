"""A v2 counterpart to the original Advance policy."""

from dataclasses import dataclass
from typing import final, override

from robocell_lite.v2.policy import Policy
from robocell_lite.v2.view import View


@final
@dataclass(frozen=True, slots=True)
class Cruise(Policy):
    """Request a constant forward speed in metres per second."""

    _speed: float

    @override
    def reset(self) -> None:
        """Start each trial with the original constant request."""

    @override
    def step(self, view: View) -> tuple[float, float]:
        return self._speed, 0
