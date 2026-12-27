"""Offline loss and recovery evidence. See docs/metrics.md for alignment."""

import csv
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from fractions import Fraction
from itertools import pairwise
from math import hypot, isclose, ulp
from pathlib import Path
from statistics import fmean
from typing import final, override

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


@final
@dataclass(frozen=True, slots=True)
class Crossing:
    """Map, path and physical evidence for one directed gate."""

    discovered: float | None
    extended: float | None
    target: float | None
    robot: float | None
    hidden: bool


@final
@dataclass(frozen=True, slots=True)
class Episode:
    """One same-ID loss with distances in metres and times in seconds."""

    last: float
    lost: float
    fresh: float | None
    follow: float | None
    mapped: float
    bends: tuple[Crossing, ...]
    predictive: float
    observation: float
    hold: float
    contacts: int
    error: float | None
    coverage: float
    clamped_error: float | None
    clamped_coverage: float


@final
@dataclass(frozen=True, slots=True)
class Report:
    """Generic per-loss results and the separate RoboCell trial verdict."""

    episodes: tuple[Episode, ...]
    contacts: int
    verdict: str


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
            for frame in view.samples.frames
        )
        for index, frame in frames:
            if frame.stamp.captured > newest:
                newest = frame.stamp.captured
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
            seen = any(d.id == self._marker for d in frame.detections)
            if seen and lost >= 0:
                yield last, lost, index
                lost = -1
            elif not seen and last >= 0 and lost < 0:
                lost = index
            last = frame.stamp.captured if seen else last
        if lost >= 0:
            yield last, lost, len(self._views)


def _crosses(bend: c.Bend, start: _Position, end: _Position) -> bool:
    a = local(bend.center, c.Pose(start.x, start.y, 0))
    b = local(bend.center, c.Pose(end.x, end.y, 0))
    tolerance = 8 * ulp(max(abs(bend.center.x), abs(bend.center.y), bend.width))
    if not a.x <= tolerance < b.x:
        return False
    lateral = a.y if a.x >= 0 else a.y - a.x * (b.y - a.y) / (b.x - a.x)
    return abs(lateral) <= bend.width / 2


def _gate(bend: c.Bend, observations: _Views, worlds: _Worlds) -> _Gate:
    column, row = cell(observations[0].map.grid, bend.probe)
    index = row * observations[0].map.grid.width + column
    discovered = next(
        (o.time for o in observations if o.map.cells[index] != -1),
        None,
    )
    target = next(
        (
            t
            for (_, a), (t, b) in pairwise(worlds.items())
            if _crosses(bend, a.target, b.target)
        ),
        None,
    )
    robot = next(
        (
            t
            for (_, a), (t, b) in pairwise(worlds.items())
            if _crosses(bend, a.robot, b.robot)
        ),
        None,
    )
    return discovered, target, robot


def _distance(a: _Position, b: _Position) -> float:
    return hypot(a.x - b.x, a.y - b.y)


def _episode(
    last: float,
    segment: _Views,
    fresh: float | None,
    follow: float | None,
    diagnostics: Mapping[float, c.Diagnostics],
    contacts: Sequence[float],
    gates: Mapping[c.Bend, _Gate],
    worlds: _Worlds,
) -> Episode:
    initial = segment[0]
    mapped = 1 - initial.map.cells.count(-1) / len(initial.map.cells)
    predictive = observation = hold = 0.0
    extensions: dict[c.Bend, float] = {}
    forecasts: dict[float, c.Point] = {}
    errors, clamped = [], []
    for before, after in pairwise(segment):
        time = before.time
        distance = _distance(worlds[time].robot, worlds[after.time].robot)
        decision = diagnostics.get(time)
        predicted = False
        if decision and decision.predictions:
            prediction = decision.predictions[0]
            forecasts = {
                item.time: item.position
                for item in prediction.forecasts
                if item.time >= time
            }
            if prediction.validated:
                for gate in gates:
                    if gate not in extensions and any(
                        _crosses(gate, start, end)
                        for start, end in pairwise(prediction.path)
                    ):
                        extensions[gate] = time
            if prediction.exhausted and not distance:
                hold += after.time - time
            predicted = (
                prediction.validated
                and not prediction.exhausted
                and decision.mode == "Predict"
                and len(prediction.path) >= _PATH
            )
        if predicted:
            predictive += distance
        else:
            observation += distance
        truth = worlds[after.time].target
        if after.time in forecasts:
            errors.append(_distance(truth, forecasts[after.time]))
            clamped.append(errors[-1])
        elif forecasts and after.time > max(forecasts):
            clamped.append(_distance(truth, forecasts[max(forecasts)]))
    bends = tuple(
        Crossing(
            discovered,
            extensions.get(gate),
            target,
            robot,
            robot is not None
            and initial.time < robot
            and (fresh is None or robot < fresh),
        )
        for gate, (discovered, target, robot) in gates.items()
    )
    steps = max(1, len(segment) - 1)
    return Episode(
        last,
        initial.time,
        fresh,
        follow,
        mapped,
        bends,
        predictive,
        observation,
        hold,
        sum(initial.time <= t <= segment[-1].time for t in contacts),
        fmean(errors) if errors else None,
        len(errors) / steps,
        fmean(clamped) if clamped else None,
        len(clamped) / steps,
    )


def _verdict(episodes: Sequence[Episode], contacts: Sequence[float]) -> str:
    if not episodes:
        return "invalid"
    loss = episodes[0]
    gate = loss.bends[0]
    verdict = "invalid"
    if gate.target is not None and (
        gate.discovered is None or gate.discovered > loss.lost
    ):
        distance = loss.predictive >= _DISTANCE or isclose(
            loss.predictive, _DISTANCE, rel_tol=1e-12
        )
        passed = (
            not contacts
            and gate.extended is not None
            and distance
            and loss.follow is not None
            and Fraction(str(loss.follow)) - Fraction(str(loss.last))
            <= _FOLLOW_DEADLINE
        )
        verdict = "pass" if passed else "fail"
    return verdict


def score(trace: Trace) -> Report:
    """Evaluate a complete recording using the configured target ID."""
    marker = trace.scenario.scene.target.marker.id
    observations: list[c.Observation] = []
    contacts: list[float] = []
    worlds: dict[float, c.World] = {}
    diagnostics: dict[float, c.Diagnostics] = {}
    for event in trace.events:
        match event.data:
            case c.Observation() as observation:
                observations.append(observation)
            case c.World() as world:
                if event.time in worlds:
                    return Report((), len(contacts), "invalid")
                worlds[event.time] = world
            case c.Diagnostics(id=identity) as decision if identity == marker:
                diagnostics[event.time] = decision
            case c.Contact():
                contacts.append(event.time)
    if (
        not observations
        or trace.events[-1].data != "finished"
        or trace.events[-1].time != trace.scenario.run.duration
    ):
        return Report((), len(contacts), "invalid")
    try:
        ticks = clock.reset(trace.scenario.run, trace.scenario.camera).ticks
        for view, time, tick in zip(observations, worlds, ticks, strict=True):
            if not view.time == time == tick.time:
                return Report((), len(contacts), "invalid")
        gates = {
            bend: _gate(bend, observations, worlds)
            for bend in trace.scenario.run.experiment.bends
        }
    except (ValueError, IndexError):
        return Report((), len(contacts), "invalid")
    losses = list(_Losses(observations, marker))
    episodes: list[Episode] = []
    for index, (last, start, end) in enumerate(losses):
        following = index + 1
        size = len(observations)
        stop = losses[following][1] if following < len(losses) else size
        fresh = observations[end].time if end < size else None
        follow = next(
            (
                reading.time
                for reading in observations[end:stop]
                if reading.time in diagnostics
                and diagnostics[reading.time].mode == "Follow"
            ),
            None,
        )
        episodes.append(
            _episode(
                last,
                observations[start : end + 1],
                fresh,
                follow,
                diagnostics,
                contacts,
                gates,
                worlds,
            )
        )
    verdict = _verdict(episodes, contacts) if gates else "unscored"
    return Report(tuple(episodes), len(contacts), verdict)


def write(path: str | Path, report: Report) -> None:
    """Save episode evidence with a JSON array of gates in scenario order."""
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[f.name for f in fields(Episode)],
        )
        writer.writeheader()
        for episode in report.episodes:
            row = asdict(episode)
            row["bends"] = json.dumps(row["bends"], separators=(",", ":"))
            writer.writerow(row)
