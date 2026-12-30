"""Open a configured headless trial for an external policy loop."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import final

from robocell_lite.benchmark import clearance
from robocell_lite.contracts import Scenario
from robocell_lite.simulation import Simulation


@final
@dataclass(frozen=True, slots=True)
class _Open:
    """Check physical preconditions before handing a trial to an evaluator."""

    _validate: Callable[[Scenario], None]

    def __call__(self, scenario: Scenario) -> Simulation:
        self._validate(scenario)
        return Simulation(scenario)


opened = _Open(clearance)
