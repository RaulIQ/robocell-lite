"""Headless trials driven by commands at virtual tick boundaries."""

from collections.abc import Generator
from dataclasses import asdict, dataclass, replace
from typing import final

from . import clock, collision, mapping, metrics, motion, records, sensors
from . import contracts as c
from .trace import Revisions, Trace

_UNKNOWN = Revisions()


@final
@dataclass(frozen=True, slots=True)
class Wait:
    """Hold the initial viewpoint."""

    def reset(self) -> None:
        pass

    def step(self, observation: c.Observation) -> c.Command:
        return c.Command(0, 0)


@final
@dataclass(frozen=True, slots=True)
class Advance:
    """Request a constant forward speed in metres per second."""

    speed: float = 0.5

    def reset(self) -> None:
        pass

    def step(self, observation: c.Observation) -> c.Command:
        return c.Command(self.speed, 0)


def _steps(
    scenario: c.Scenario, events: list[c.Event]
) -> Generator[c.Observation, c.Command | c.Action, None]:
    def record(time, data):
        events.append(c.Event(time, len(events), data))

    run, scene = scenario.run, scenario.scene
    ticks = clock.reset(run, scenario.camera).ticks
    tick = next(ticks)
    world = c.World(scene.robot.pose, scene.target.pose, c.Command(0, 0))
    coverage = mapping.reset(scene.grid, scenario.camera.optics)
    frames, scans = {}, {}
    contacts = ()
    while True:
        record(tick.time, world)
        for capture in sensors.capture(scenario, world, tick):
            record(tick.time, capture)
            match capture.sample:
                case c.Frame(stamp):
                    frames[stamp.delivered] = (capture.sample,)
                case c.Scan(stamp):
                    scans[stamp.delivered] = (capture.sample,)
        samples = c.Samples(frames.pop(tick.time, ()), scans.pop(tick.time, ()))
        for scan in samples.scans:
            coverage = mapping.integrate(coverage, scan)
        observation = c.Observation(tick.time, world.robot, coverage.map, samples)
        record(tick.time, observation)
        if tick.finished:
            record(tick.time, "finished")
        decision = yield observation
        match decision:
            case c.Action(command, diagnostics):
                record(tick.time, command)
                record(tick.time, diagnostics)
            case command:
                record(tick.time, command)
        robot = motion.drive(
            scene.robot, world.robot, world.velocity, command, run.step
        )
        target = motion.script(scene.target, world.target, tick.time)
        result = collision.sweep(scene, robot, target, run.step, contacts)
        world, contacts = result.world, result.contacts
        following = next(ticks)
        for contact in contacts:
            record(min(following.time, tick.time + result.elapsed), contact)
        tick = following


@final
class Simulation:
    """One resettable trial with private world state and ordered evaluator evidence."""

    def __init__(self, scenario: c.Scenario):
        self._scenario = scenario
        self._events: list[c.Event] = []

    def reset(self, seed: int) -> c.Observation:
        run = replace(self._scenario.run, seed=records.integer(seed))
        self._scenario = replace(self._scenario, run=run)
        self._events = []
        self._steps = _steps(self._scenario, self._events)
        return next(self._steps)

    @property
    def finished(self) -> bool:
        return bool(self._events) and self._events[-1].data == "finished"

    def step(self, decision: c.Command | c.Action) -> c.Observation:
        if not self._events:
            raise RuntimeError("Call reset before stepping the simulation")
        if self.finished:
            raise RuntimeError("Cannot step a finished simulation")
        match decision:
            case c.Command(linear, angular):
                records.number(linear)
                records.number(angular)
            case c.Action(c.Command(), c.Diagnostics()):
                decision = records.action(asdict(decision))
            case _:
                raise ValueError(
                    "Expected a velocity command or action with diagnostics"
                )
        return self._steps.send(decision)

    def trace(self, controller: dict, revisions: Revisions = _UNKNOWN) -> Trace:
        return Trace(self._scenario, tuple(self._events), controller, revisions)

    def metrics(self) -> metrics.Report:
        return metrics.score(self.trace({}))


def run_trial(
    simulation: Simulation, controller: c.Controller, seed: int
) -> metrics.Report:
    """Reset both parties, then deliver only public nonterminal observations."""
    controller.reset()
    observation = simulation.reset(seed)
    while not simulation.finished:
        observation = simulation.step(controller.step(observation))
    return simulation.metrics()
