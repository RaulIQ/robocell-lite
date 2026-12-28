"""Run a configurable Lite scenario without exposing it to the policy."""

from dataclasses import dataclass
from typing import final

from robocell_lite import contracts as c
from robocell_lite import trace
from robocell_lite.simulation import Simulation

from examples.predictive.control import Pursuit


@final
@dataclass(frozen=True, slots=True)
class Trial:
    """Record the complete terminal observation and policy diagnostics."""

    _scenario: c.Scenario
    _revisions: trace.Revisions

    def __call__(self, variant: str) -> trace.Trace:
        """Run the selected policy to the configured endpoint."""
        if variant not in {
            "cv",
            "predictive",
            "frozen",
            "wait",
            "passive",
            "advance",
        }:
            message = f"Unknown policy {variant}"
            raise ValueError(message)
        policy = Pursuit(variant)
        simulation = Simulation(self._scenario)
        policy.reset()
        observation = simulation.reset(self._scenario()["run"]()["seed"])
        while not simulation.finished():
            observation = simulation.step(policy.step(observation))
        return simulation.trace(
            {"name": variant, "marker": "blue", "distance": 1.0},
            self._revisions,
        )
