"""Headless trials driven by commands at virtual tick boundaries."""

from collections.abc import Callable, Generator, Iterator, Mapping
from contextvars import Context, ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, replace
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
from robocell_lite.advance import Advance
from robocell_lite.trace import Revisions, Trace
from robocell_lite.wait import Wait

__all__ = ["Advance", "Simulation", "Wait", "run_trial"]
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
class _Readings:
    """Schedule each sample for delivery on its own sensor clock."""

    _scenario: c.Scenario
    _record: _Record

    def __call__(
        self,
        world: c.World,
        tick: clock.Tick,
        frames: dict[float, tuple[c.Frame, ...]],
        scans: dict[float, tuple[c.Scan, ...]],
    ) -> c.Samples:
        time = tick[0]
        self._record(time, world)
        for capture in sensors.capture(self._scenario, world, tick):
            self._record(time, capture)
            sample = capture()["sample"]
            delivered = sample()["stamp"]()["delivered"]
            if c.frame(sample):
                frames[delivered] = (sample,)
            elif c.scan(sample):
                scans[delivered] = (sample,)
        return c.Samples(frames.pop(time, ()), scans.pop(time, ()))


@final
@dataclass(frozen=True, slots=True)
class _Decisions:
    """Keep the request and its optional diagnostics in trace order."""

    _record: _Record

    def __call__(self, time: float, decision: _Decision) -> c.Command:
        if c.action(decision):
            self._record(time, decision()["command"])
            self._record(time, decision()["diagnostics"])
            return decision()["command"]
        if c.command(decision):
            self._record(time, decision)
            return decision
        raise ValueError(_INVALID)


@final
@dataclass(frozen=True, slots=True)
class _Physics:
    """Advance the swept trajectories up to the first contact."""

    _scene: c.Scene
    _step: float
    _record: _Record

    def __call__(
        self,
        state: tuple[c.World, tuple[c.Contact, ...]],
        command: c.Command,
        time: float,
        following: float,
    ) -> tuple[c.World, tuple[c.Contact, ...]]:
        world, previous = state
        robot = motion.drive(
            self._scene()["robot"],
            (world()["robot"], world()["velocity"]),
            command,
            self._step,
        )
        target = motion.script(self._scene()["target"], world()["target"], time)
        result = collision.sweep(
            self._scene, (robot, target), self._step, previous
        )
        after, elapsed, contacts = result()
        for contact in contacts:
            self._record(min(following, time + elapsed), contact)
        return after, contacts


_Pending = tuple[
    dict[float, tuple[c.Frame, ...]], dict[float, tuple[c.Scan, ...]]
]
_Steps = Generator[c.Observation, _Decision, None]


@final
@dataclass(frozen=True, slots=True)
class _Publish:
    """Update occupancy before publishing deliveries on the current tick."""

    _record: _Record
    _readings: _Readings

    def __call__(
        self,
        tick: clock.Tick,
        world: c.World,
        coverage: mapping.Coverage,
        pending: _Pending,
    ) -> tuple[c.Observation, mapping.Coverage]:
        samples = self._readings(world, tick, *pending)
        for scan in samples()["scans"]:
            coverage = mapping.integrate(coverage, scan)
        observation = c.Observation(
            tick[0], world()["robot"], coverage()["map"], samples
        )
        self._record(tick[0], observation)
        if tick[2]:
            self._record(tick[0], "finished")
        return observation, coverage


@final
@dataclass(frozen=True, slots=True)
class _Loop:
    """Deliver the final observation without requesting another command."""

    _decide: _Decisions
    _publish: _Publish
    _advance: _Physics

    def __call__(
        self,
        ticks: Iterator[clock.Tick],
        world: c.World,
        coverage: mapping.Coverage,
    ) -> _Steps:
        pending: _Pending = ({}, {})
        contacts: tuple[c.Contact, ...] = ()
        tick = next(ticks)
        while True:
            observation, coverage = self._publish(
                tick, world, coverage, pending
            )
            decision = yield observation
            command = self._decide(tick[0], decision)
            following = next(ticks)
            world, contacts = self._advance(
                (world, contacts), command, tick[0], following[0]
            )
            tick = following


@final
@dataclass(frozen=True, slots=True)
class _Start:
    """Create independent world, map, clocks and evidence for a new run."""

    _scenario: c.Scenario

    def __call__(self, events: _Journal) -> _Steps:
        scenario = self._scenario
        run, scene = scenario()["run"], scenario()["scene"]
        record = _Record(events)
        loop = _Loop(
            _Decisions(record),
            _Publish(record, _Readings(scenario, record)),
            _Physics(scene, run()["step"], record),
        )
        return loop(
            clock.reset(run, scenario()["camera"])[0],
            c.World(
                scene()["robot"]()["pose"],
                scene()["target"]()["pose"],
                c.Command(0, 0),
            ),
            mapping.reset(scene()["grid"], scenario()["camera"]()["optics"]),
        )


@final
@dataclass(frozen=True, slots=True)
class _Validated:
    """Reject malformed commands and diagnostics before advancing time."""

    _decision: _Decision

    def __call__(self) -> _Decision:
        try:
            if c.command(self._decision):
                records.number(self._decision()["linear"])
                records.number(self._decision()["angular"])
                return self._decision
            if (
                c.action(self._decision)
                and c.command(self._decision()["command"])
                and c.diagnostics(self._decision()["diagnostics"])
            ):
                return records.action(records.wire(self._decision))
        except (AttributeError, TypeError) as error:
            raise ValueError(_INVALID) from error
        raise ValueError(_INVALID)


class _Trial(Protocol):
    """Run a trial and preserve its evaluator evidence."""

    def reset(self, seed: int) -> c.Observation: ...
    def finished(self) -> bool: ...
    def step(self, decision: _Decision) -> c.Observation: ...
    def trace(
        self,
        controller: Mapping[str, object],
        revisions: Revisions = _UNKNOWN,
    ) -> Trace: ...
    def metrics(self) -> metrics.Report: ...


_Session = tuple[c.Scenario, list[c.Event], _Steps]
_CURRENT: ContextVar[_Session] = ContextVar("trial")


@final
@dataclass(frozen=True, slots=True)
class Simulation(_Trial):
    """Own a separate trial context for each running environment."""

    _scenario: c.Scenario
    _context: Context = field(default_factory=Context, init=False)

    @override
    def reset(self, seed: int) -> c.Observation:
        """Start a fresh trial at time zero with empty queues and map."""
        run = replace(self._scenario()["run"], _seed=records.integer(seed))
        scenario = replace(self._scenario, _run=run)
        events: list[c.Event] = []
        steps = _Start(scenario)(events)
        first = next(steps)
        self._context.run(_CURRENT.set, (scenario, events, steps))
        return first

    @override
    def finished(self) -> bool:
        """Report whether the final observation has been delivered."""
        return (
            _CURRENT in self._context
            and self._context[_CURRENT][1][-1]()["data"] == "finished"
        )

    @override
    def step(self, decision: _Decision) -> c.Observation:
        """Run one tick using the validated controller decision."""
        if _CURRENT not in self._context:
            message = "Call reset before stepping the simulation"
            raise RuntimeError(message)
        if self.finished():
            message = "Cannot step a finished simulation"
            raise RuntimeError(message)
        return self._context[_CURRENT][2].send(_Validated(decision)())

    @override
    def trace(
        self,
        controller: Mapping[str, object],
        revisions: Revisions = _UNKNOWN,
    ) -> Trace:
        """Snapshot the resolved trial, including private events."""
        if _CURRENT not in self._context:
            return Trace(
                self._scenario, (), deepcopy(dict(controller)), revisions
            )
        scenario, events, _ = self._context[_CURRENT]
        return Trace(
            scenario, tuple(events), deepcopy(dict(controller)), revisions
        )

    @override
    def metrics(self) -> metrics.Report:
        """Score the recorded evidence independently of the policy."""
        return metrics.score(self.trace({}))


@final
@dataclass(frozen=True, slots=True)
class _TrialRun:
    """Run a policy to completion and score only the recorded evidence."""

    _score: Callable[[Trace], metrics.Report]

    def __call__(
        self, simulation: Simulation, controller: c.Policy, seed: int
    ) -> metrics.Report:
        controller.reset()
        observation = simulation.reset(seed)
        while not simulation.finished():
            observation = simulation.step(controller.step(observation))
        return self._score(simulation.trace({}))


run_trial = _TrialRun(metrics.score)
