"""Headless trials driven by commands at virtual tick boundaries."""

from collections.abc import Generator, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from typing import Literal, Protocol, final, override

from robocell_lite import (
    clock,
    collision,
    mapping,
    metrics,
    motion,
    records,
    sensors,
)
from robocell_lite import contracts as c
from robocell_lite.trace import Revisions, Trace

_UNKNOWN = Revisions()
_INVALID = "Expected a velocity command or action with diagnostics"
_Decision = c.Command | c.Action
_Payload = (
    c.World
    | c.Capture
    | c.Observation
    | c.Command
    | c.Diagnostics
    | c.Contact
    | Literal["finished"]
)


class _Journal(Protocol):
    """Append-only evidence for a single trial."""

    def __len__(self) -> int: ...
    def append(self, event: c.Event, /) -> None: ...


@final
@dataclass(frozen=True, slots=True)
class _Record:
    """Assign each event its position in the trial."""

    _events: _Journal

    def __call__(self, time: float, data: _Payload) -> None:
        self._events.append(c.Event(time, len(self._events), data))


@final
@dataclass(frozen=True, slots=True)
class _Steps:
    """Run the private world and deliver one observation per tick."""

    _scenario: c.Scenario

    def __call__(
        self,
        events: _Journal,
    ) -> Generator[c.Observation, _Decision, None]:
        record = _Record(events)
        scenario = self._scenario
        run, scene = scenario.run, scenario.scene
        ticks = clock.reset(run, scenario.camera).ticks
        tick = next(ticks)
        world = c.World(scene.robot.pose, scene.target.pose, c.Command(0, 0))
        coverage = mapping.reset(scene.grid, scenario.camera.optics)
        frames: dict[float, tuple[c.Frame, ...]] = {}
        scans: dict[float, tuple[c.Scan, ...]] = {}
        contacts: tuple[c.Contact, ...] = ()
        while True:
            record(tick.time, world)
            for capture in sensors.capture(scenario, world, tick):
                record(tick.time, capture)
                match capture.sample:
                    case c.Frame(stamp):
                        frames[stamp.delivered] = (capture.sample,)
                    case c.Scan(stamp):
                        scans[stamp.delivered] = (capture.sample,)
            samples = c.Samples(
                frames.pop(tick.time, ()),
                scans.pop(tick.time, ()),
            )
            for scan in samples.scans:
                coverage = mapping.integrate(coverage, scan)
            observation = c.Observation(
                tick.time,
                world.robot,
                coverage.map,
                samples,
            )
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
                scene.robot,
                world.robot,
                world.velocity,
                command,
                run.step,
            )
            target = motion.script(scene.target, world.target, tick.time)
            result = collision.sweep(scene, robot, target, run.step, contacts)
            world, contacts = result.world, result.contacts
            following = next(ticks)
            for contact in contacts:
                record(min(following.time, tick.time + result.elapsed), contact)
            tick = following


@final
@dataclass(frozen=True, slots=True)
class _Validated:
    """Reject malformed commands and diagnostics before advancing time."""

    _decision: object

    def __call__(self) -> _Decision:
        match self._decision:
            case c.Command(linear, angular):
                records.number(linear)
                records.number(angular)
                return self._decision
            case c.Action(c.Command(), c.Diagnostics()):
                return records.action(asdict(self._decision))
            case _:
                raise ValueError(_INVALID)


class _Trial(Protocol):
    """Run a trial and preserve its evaluator evidence."""

    def reset(self, seed: int) -> c.Observation: ...
    def step(self, decision: _Decision) -> c.Observation: ...
    def trace(
        self,
        controller: Mapping[str, object],
        revisions: Revisions = _UNKNOWN,
    ) -> Trace: ...
    def metrics(self) -> metrics.Report: ...


@final
@dataclass(frozen=True, slots=True)
class Wait(c.Controller):
    """Hold the initial viewpoint."""

    @override
    def reset(self) -> None:
        pass

    @override
    def step(self, observation: c.Observation) -> c.Command:
        return c.Command(0, 0)


@final
@dataclass(frozen=True, slots=True)
class Advance(c.Controller):
    """Request a constant forward speed in metres per second."""

    speed: float = 0.5

    @override
    def reset(self) -> None:
        pass

    @override
    def step(self, observation: c.Observation) -> c.Command:
        return c.Command(self.speed, 0)


@final
class Simulation(_Trial):
    """One resettable trial with private world state and ordered evidence."""

    def __init__(self, scenario: c.Scenario) -> None:
        """Keep the supplied inputs until the first reset."""
        self._scenario = scenario
        self._events: list[c.Event] = []

    @override
    def reset(self, seed: int) -> c.Observation:
        """Start a fresh trial at time zero with empty queues and map."""
        run = replace(self._scenario.run, seed=records.integer(seed))
        self._scenario = replace(self._scenario, run=run)
        self._events = []
        self._steps = _Steps(self._scenario)(self._events)
        return next(self._steps)

    @property
    def finished(self) -> bool:
        """Report whether the final observation has been delivered."""
        return bool(self._events) and self._events[-1].data == "finished"

    @override
    def step(self, decision: c.Command | c.Action) -> c.Observation:
        """Run one tick using the validated controller decision."""
        if not self._events:
            message = "Call reset before stepping the simulation"
            raise RuntimeError(message)
        if self.finished:
            message = "Cannot step a finished simulation"
            raise RuntimeError(message)
        return self._steps.send(_Validated(decision)())

    @override
    def trace(
        self,
        controller: Mapping[str, object],
        revisions: Revisions = _UNKNOWN,
    ) -> Trace:
        """Snapshot the resolved trial, including private events."""
        return Trace(
            self._scenario,
            tuple(self._events),
            deepcopy(dict(controller)),
            revisions,
        )

    @override
    def metrics(self) -> metrics.Report:
        """Score the recorded evidence independently of the policy."""
        return metrics.score(self.trace({}))


def run_trial(
    simulation: Simulation,
    controller: c.Controller,
    seed: int,
) -> metrics.Report:
    """Reset both parties, then deliver only public nonterminal observations."""
    controller.reset()
    observation = simulation.reset(seed)
    while not simulation.finished:
        observation = simulation.step(controller.step(observation))
    return simulation.metrics()
