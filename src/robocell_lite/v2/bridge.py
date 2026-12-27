"""Connect a v2 policy to the v1 runner."""

from dataclasses import dataclass
from typing import Final, final, override

from robocell_lite import contracts as c
from robocell_lite.v2.policy import Policy
from robocell_lite.v2.view import View

_AXES: Final = 2


@final
@dataclass(frozen=True, slots=True)
class Bridge(c.Controller):
    """Keep stepping, scoring and trace storage on the same simulation."""

    _policy: Policy

    @override
    def reset(self) -> None:
        self._policy.reset()

    @override
    def step(self, observation: c.Observation) -> c.Command | c.Action:
        decision = self._policy.step(View(observation))
        if len(decision) == _AXES:
            return c.Command(*decision)
        linear, angular, diagnostics = decision
        return c.Action(c.Command(linear, angular), diagnostics)
