"""Offline loss and recovery evidence. See docs/metrics.md for alignment."""

import csv
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice, pairwise
from math import hypot, isclose, ulp
from pathlib import Path
from statistics import fmean
from typing import Protocol, final, override

from robocell_lite import clock
from robocell_lite import contracts as c
from robocell_lite.geometry import cell, local
from robocell_lite.trace import Trace

_Position = c.Point | c.Pose
_Gate = tuple[float | None, float | None, float | None]
_Views = Sequence[c.Observation]
_Worlds = Mapping[float, c.World]
_PATH = 2
_DISTANCE = 0.2
_FOLLOW_DEADLINE = 16
_Timing = tuple[float, float, float | None, float | None]
_Travel = tuple[float, float, float]
_Accuracy = tuple[float | None, float, float | None, float]
_Decisions = Mapping[float, c.Diagnostics]
Crossing = tuple[float | None, float | None, float | None, float | None, bool]
_Outcome = tuple[float | None, float | None, tuple[Crossing, ...]]
_Estimate = tuple[float | None, float]


class _Results(Protocol):
    """Offer the timing, motion and evidence for a single loss."""

    def timing(self) -> _Timing: ...
    def travel(self) -> _Travel: ...
    def bends(self) -> tuple[Crossing, ...]: ...
    def evidence(self) -> tuple[float, int]: ...
    def accuracy(self) -> _Accuracy: ...


@final
@dataclass(frozen=True, slots=True)
class Episode(_Results):
    """One same-ID loss with distances in metres and times in seconds."""

    _start: tuple[float, float, float]
    _end: _Outcome
    _motion: tuple[float, float, float, int]
    _forecast: tuple[_Estimate, _Estimate]

    @override
    def timing(self) -> _Timing:
        """Return last capture, loss, same-ID return and accepted follow."""
        return self._start[:2] + self._end[:2]

    @override
    def travel(self) -> _Travel:
        """Return predictive travel, other travel and stationary hold time."""
        return self._motion[:3]

    @override
    def bends(self) -> tuple[Crossing, ...]:
        """Return the gate evidence in scenario order."""
        return self._end[2]

    @override
    def evidence(self) -> tuple[float, int]:
        """Return initial mapped fraction and contacts during the loss."""
        return self._start[2], self._motion[3]

    @override
    def accuracy(self) -> _Accuracy:
        """Pair error with coverage for exact and clamped forecasts."""
        return self._forecast[0] + self._forecast[1]


Report = tuple[tuple[Episode, ...], int, str]


@final
@dataclass(frozen=True, slots=True)
class _Frames(Iterable[tuple[int, c.Frame]]):
    """Only newer camera captures can change visibility."""

    _views: _Views

    @override
    def __iter__(self) -> Iterator[tuple[int, c.Frame]]:
        newest = -1.0
        frames = (
            (index, frame)
            for index, view in enumerate(self._views)
            for frame in view()["samples"]()["frames"]
        )
        for index, frame in frames:
            if frame()["stamp"]()["captured"] > newest:
                newest = frame()["stamp"]()["captured"]
                yield index, frame


@final
@dataclass(frozen=True, slots=True)
class _Losses(Iterable[tuple[float, int, int]]):
    """Last capture and half-open delivery bounds for each loss."""

    _views: _Views
    _marker: str

    @override
    def __iter__(self) -> Iterator[tuple[float, int, int]]:
        last, lost = -1.0, -1
        for index, frame in _Frames(self._views):
            seen = any(d()["id"] == self._marker for d in frame()["detections"])
            if seen and lost >= 0:
                yield last, lost, index
                lost = -1
            elif not seen and last >= 0 and lost < 0:
                lost = index
            last = frame()["stamp"]()["captured"] if seen else last
        if lost >= 0:
            yield last, lost, len(self._views)


@final
@dataclass(frozen=True, slots=True)
class _Crosses:
    """Check a directed crossing within the lateral span of a bend."""

    _precision: int

    def __call__(self, bend: c.Bend, start: _Position, end: _Position) -> bool:
        a = local(bend()["center"], c.Pose(start()["x"], start()["y"], 0))
        b = local(bend()["center"], c.Pose(end()["x"], end()["y"], 0))
        scale = max(
            abs(bend()["center"]()["x"]),
            abs(bend()["center"]()["y"]),
            bend()["width"],
        )
        if not a()["x"] <= self._precision * ulp(scale) < b()["x"]:
            return False
        lateral = (
            a()["y"]
            if a()["x"] >= 0
            else a()["y"]
            - a()["x"] * (b()["y"] - a()["y"]) / (b()["x"] - a()["x"])
        )
        return abs(lateral) <= bend()["width"] / 2


_crosses = _Crosses(8)


@final
@dataclass(frozen=True, slots=True)
class _Gates:
    """Locate first discovery and physical crossings over the whole run."""

    _views: _Views
    _worlds: _Worlds

    def __call__(self, bend: c.Bend) -> _Gate:
        grid = self._views[0]()["map"]()["grid"]
        column, row = cell(grid, bend()["probe"])
        index = row * grid()["width"] + column
        known = (
            o()["time"]
            for o in self._views
            if o()["map"]()["cells"][index] != -1
        )
        discovery = tuple(islice(known, 1))
        target = robot = None
        for (_, a), (time, b) in pairwise(self._worlds.items()):
            if target is None and _crosses(bend, a()["target"], b()["target"]):
                target = time
            if robot is None and _crosses(bend, a()["robot"], b()["robot"]):
                robot = time
        return discovery[0] if discovery else None, target, robot


@final
@dataclass(frozen=True, slots=True)
class _Extensions:
    """Find the first validated path through each gate while hidden."""

    _gates: Mapping[c.Bend, _Gate]
    _decisions: _Decisions

    def __call__(self, segment: _Views) -> dict[c.Bend, float]:
        extensions: dict[c.Bend, float] = {}
        predictions = (
            (o()["time"], p)
            for o in segment[:-1]
            if o()["time"] in self._decisions
            for p in self._decisions[o()["time"]]()["predictions"][:1]
            if p()["validated"]
        )
        for time, prediction in predictions:
            crossed = {
                gate: time
                for gate in self._gates
                if gate not in extensions
                and any(
                    _crosses(gate, start, end)
                    for start, end in pairwise(prediction()["path"])
                )
            }
            extensions.update(crossed)
        return extensions


@final
@dataclass(frozen=True, slots=True)
class _Motion:
    """Credit displacement to the decision at the start of the interval."""

    _worlds: _Worlds
    _decisions: _Decisions

    def __call__(self, start: float, stop: float) -> _Travel:
        a, b = self._worlds[start]()["robot"], self._worlds[stop]()["robot"]
        distance = hypot(a()["x"] - b()["x"], a()["y"] - b()["y"])
        decision = self._decisions.get(start)
        if not decision or not decision()["predictions"]:
            return 0.0, distance, 0.0
        prediction = decision()["predictions"][0]
        hold = (
            stop - start if prediction()["exhausted"] and not distance else 0.0
        )
        predictive = (
            prediction()["validated"]
            and not prediction()["exhausted"]
            and decision()["mode"] == "Predict"
            and len(prediction()["path"]) >= _PATH
        )
        return (distance, 0.0, hold) if predictive else (0.0, distance, hold)


@final
@dataclass(frozen=True, slots=True)
class _Distance:
    """Aggregate motion across consecutive decisions and count contacts."""

    _motion: _Motion
    _contacts: Sequence[float]

    def __call__(self, segment: _Views) -> tuple[float, float, float, int]:
        predictive = observation = hold = 0.0
        for before, after in pairwise(segment):
            travel, other, waiting = self._motion(
                before()["time"], after()["time"]
            )
            predictive += travel
            observation += other
            hold += waiting
        start, stop = segment[0]()["time"], segment[-1]()["time"]
        contacts = sum(start <= t <= stop for t in self._contacts)
        return predictive, observation, hold, contacts


@final
@dataclass(frozen=True, slots=True)
class _Errors(Iterable[tuple[float, bool]]):
    """Compare the active forecast to the true target at each tick end."""

    _worlds: _Worlds
    _decisions: _Decisions
    _segment: _Views

    @override
    def __iter__(self) -> Iterator[tuple[float, bool]]:
        forecasts: dict[float, c.Point] = {}
        for before, after in pairwise(self._segment):
            decision = self._decisions.get(before()["time"])
            if decision and decision()["predictions"]:
                forecasts = {
                    item()["time"]: item()["position"]
                    for item in decision()["predictions"][0]()["forecasts"]
                    if item()["time"] >= before()["time"]
                }
            if not forecasts:
                continue
            time = min(after()["time"], max(forecasts))
            if (point := forecasts.get(time)) is not None:
                truth = self._worlds[after()["time"]]()["target"]
                yield (
                    hypot(
                        truth()["x"] - point()["x"], truth()["y"] - point()["y"]
                    ),
                    time == after()["time"],
                )


@final
@dataclass(frozen=True, slots=True)
class _AccuracyAt:
    """Pair mean forecast errors with their interval coverage."""

    _steps: int

    def __call__(self, errors: Sequence[float]) -> _Estimate:
        return fmean(errors) if errors else None, len(errors) / self._steps


@final
@dataclass(frozen=True, slots=True)
class _Recovery:
    """Match the first new frame and follow decision to one loss."""

    _decisions: _Decisions
    _gates: Mapping[c.Bend, _Gate]

    def __call__(self, segment: _Views, recovery: _Views) -> _Outcome:
        fresh = recovery[0]()["time"] if recovery else None
        follow = None
        for reading in recovery:
            decision = self._decisions.get(reading()["time"])
            if decision and decision()["mode"] == "Follow":
                follow = reading()["time"]
                break
        extensions = _Extensions(self._gates, self._decisions)(segment)
        bends = tuple(
            (
                discovered,
                extensions.get(gate),
                target,
                robot,
                robot is not None
                and segment[0]()["time"] < robot
                and (fresh is None or robot < fresh),
            )
            for gate, (discovered, target, robot) in self._gates.items()
        )
        return fresh, follow, bends


@final
@dataclass(frozen=True, slots=True)
class _Loss:
    """Measure one loss through its first fresh frame or the terminal tick."""

    _worlds: _Worlds
    _decisions: _Decisions
    _contacts: Sequence[float]
    _gates: Mapping[c.Bend, _Gate]

    def __call__(
        self,
        last: float,
        segment: _Views,
        recovery: _Views,
    ) -> Episode:
        cells = segment[0]()["map"]()["cells"]
        mapped = 1 - cells.count(-1) / len(cells)
        errors = tuple(_Errors(self._worlds, self._decisions, segment))
        accuracy = _AccuracyAt(max(1, len(segment) - 1))
        exact = accuracy([value for value, matched in errors if matched])
        clamped = accuracy([value for value, _ in errors])
        distance = _Distance(
            _Motion(self._worlds, self._decisions),
            self._contacts,
        )
        return Episode(
            (last, segment[0]()["time"], mapped),
            _Recovery(self._decisions, self._gates)(segment, recovery),
            distance(segment),
            (exact, clamped),
        )


@final
@dataclass(frozen=True, slots=True)
class _Verdict:
    """Apply the hidden-bend benchmark only to the first loss."""

    _distance: float
    _deadline: int

    def __call__(
        self,
        episodes: Sequence[Episode],
        contacts: Sequence[float],
    ) -> str:
        if not episodes:
            return "invalid"
        last, lost, _, follow = episodes[0].timing()
        discovered, extended, target, _, _ = episodes[0].bends()[0]
        predictive, _, _ = episodes[0].travel()
        verdict = "invalid"
        if target is not None and (discovered is None or discovered > lost):
            distance = predictive >= self._distance or isclose(
                predictive, self._distance, rel_tol=1e-12
            )
            limit = Fraction(str(last)) + self._deadline
            passed = (
                not contacts
                and extended is not None
                and distance
                and follow is not None
                and Fraction(str(follow)) <= limit
            )
            verdict = "pass" if passed else "fail"
        return verdict


_verdict = _Verdict(_DISTANCE, _FOLLOW_DEADLINE)


@final
@dataclass(frozen=True, slots=True)
class _Episodes(Iterable[Episode]):
    """Stop each follow window at the next loss."""

    _views: _Views
    _marker: str
    _loss: _Loss

    @override
    def __iter__(self) -> Iterator[Episode]:
        losses = list(_Losses(self._views, self._marker))
        for index, (last, start, end) in enumerate(losses):
            following = index + 1
            size = len(self._views)
            stop = losses[following][1] if following < len(losses) else size
            yield self._loss(
                last,
                self._views[start : end + 1],
                self._views[end:stop],
            )


@final
@dataclass(frozen=True, slots=True)
class _Evaluation:
    """Check clock alignment before scoring any recorded evidence."""

    _views: _Views
    _worlds: _Worlds
    _decisions: _Decisions
    _contacts: Sequence[float]

    def __call__(self, scenario: c.Scenario) -> Report:
        ticks, _ = clock.reset(scenario()["run"], scenario()["camera"])
        aligned = zip(self._views, self._worlds, ticks, strict=True)
        if not all(view()["time"] == t == tick[0] for view, t, tick in aligned):
            return (), len(self._contacts), "invalid"
        gate = _Gates(self._views, self._worlds)
        gates = {
            bend: gate(bend)
            for bend in scenario()["run"]()["experiment"]()["bends"]
        }
        loss = _Loss(self._worlds, self._decisions, self._contacts, gates)
        marker = scenario()["scene"]()["target"]()["marker"]()["id"]
        episodes = tuple(_Episodes(self._views, marker, loss))
        verdict = _verdict(episodes, self._contacts) if gates else "unscored"
        return episodes, len(self._contacts), verdict


@final
@dataclass(frozen=True, slots=True)
class _Scoring:
    """Require a complete recording through the configured duration."""

    _verdict: str

    def __call__(self, trace: Trace) -> Report:
        contacts: list[float] = []
        worlds: dict[float, c.World] = {}
        for event in trace()["events"]:
            data = event()["data"]
            if c.contact(data):
                contacts.append(event()["time"])
            if not c.world(data):
                continue
            if event()["time"] in worlds:
                return (), len(contacts), self._verdict
            worlds[event()["time"]] = data
        return _Recording(contacts, worlds)(trace)


@final
@dataclass(frozen=True, slots=True)
class _Recording:
    """Extract delivered views and matching controller evidence."""

    _contacts: Sequence[float]
    _worlds: _Worlds

    def __call__(self, trace: Trace) -> Report:
        marker = trace()["scenario"]()["scene"]()["target"]()["marker"]()["id"]
        views = [
            view
            for event in trace()["events"]
            if c.observation(view := event()["data"])
        ]
        decisions = {
            event()["time"]: decision
            for event in trace()["events"]
            if c.diagnostics(decision := event()["data"])
            and decision()["id"] == marker
        }
        invalid: Report = (), len(self._contacts), "invalid"
        if (
            not views
            or trace()["events"][-1]()["data"] != "finished"
            or trace()["events"][-1]()["time"]
            != trace()["scenario"]()["run"]()["duration"]
        ):
            return invalid
        try:
            result = _Evaluation(
                views,
                self._worlds,
                decisions,
                self._contacts,
            )(trace()["scenario"])
        except (ValueError, IndexError):
            result = invalid
        return result


score = _Scoring("invalid")


@final
@dataclass(frozen=True, slots=True)
class _Csv:
    """Save episode evidence with a JSON array of gates in scenario order."""

    _fields: tuple[str, ...]
    _gates: tuple[str, ...]

    def __call__(self, path: str | Path, report: Report) -> None:
        with Path(path).open("w", newline="", encoding="utf-8") as stream:
            rows = csv.writer(stream)
            rows.writerow(self._fields)
            for episode in report[0]:
                bends = [
                    dict(zip(self._gates, gate, strict=True))
                    for gate in episode.bends()
                ]
                mapped, contacts = episode.evidence()
                rows.writerow(
                    (
                        *episode.timing(),
                        mapped,
                        json.dumps(bends, separators=(",", ":")),
                        *episode.travel(),
                        contacts,
                        *episode.accuracy(),
                    )
                )


write = _Csv(
    (
        "last",
        "lost",
        "fresh",
        "follow",
        "mapped",
        "bends",
        "predictive",
        "observation",
        "hold",
        "contacts",
        "error",
        "coverage",
        "clamped_error",
        "clamped_coverage",
    ),
    ("discovered", "extended", "target", "robot", "hidden"),
)
