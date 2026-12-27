"""Offline loss and recovery evidence. See docs/metrics.md for alignment."""

import csv
import json
from dataclasses import asdict, dataclass, fields
from fractions import Fraction
from itertools import pairwise
from math import hypot, isclose, ulp
from pathlib import Path
from statistics import fmean
from typing import final

from . import clock
from . import contracts as c
from .geometry import cell, local
from .trace import Trace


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


def _losses(observations, marker):
    last = lost = newest = -1
    for index, observation in enumerate(observations):
        for frame in observation.samples.frames:
            if frame.stamp.captured <= newest:
                continue
            newest = frame.stamp.captured
            if any(d.id == marker for d in frame.detections):
                if lost >= 0:
                    yield last, lost, index
                    lost = -1
                last = newest
            elif last >= 0 and lost < 0:
                lost = index
    if lost >= 0:
        yield last, lost, len(observations)


def _crosses(bend, start, end):
    a = local(bend.center, c.Pose(start.x, start.y, 0))
    b = local(bend.center, c.Pose(end.x, end.y, 0))
    tolerance = 8 * ulp(max(abs(bend.center.x), abs(bend.center.y), bend.width))
    if not a.x <= tolerance < b.x:
        return False
    lateral = a.y if a.x >= 0 else a.y - a.x * (b.y - a.y) / (b.x - a.x)
    return abs(lateral) <= bend.width / 2


def _gate(bend, observations, worlds):
    column, row = cell(observations[0].map.grid, bend.probe)
    index = row * observations[0].map.grid.width + column
    discovered = next((o.time for o in observations if o.map.cells[index] != -1), None)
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


def _distance(a, b):
    return hypot(a.x - b.x, a.y - b.y)


def _episode(last, segment, fresh, follow, diagnostics, contacts, gates, worlds):
    initial = segment[0]
    mapped = 1 - initial.map.cells.count(-1) / len(initial.map.cells)
    predictive = observation = hold = 0.0
    extensions = {}
    forecasts = {}
    errors, clamped = [], []
    for before, after in pairwise(segment):
        time = before.time
        distance = _distance(worlds[time].robot, worlds[after.time].robot)
        decision = diagnostics.get(time)
        prediction = (
            decision.predictions[0] if decision and decision.predictions else None
        )
        if prediction:
            forecasts = {
                f.time: f.position for f in prediction.forecasts if f.time >= time
            }
            if prediction.validated:
                for gate in gates:
                    if gate not in extensions and any(
                        _crosses(gate, a, b) for a, b in pairwise(prediction.path)
                    ):
                        extensions[gate] = time
            if prediction.exhausted and not distance:
                hold += after.time - time
        if (
            prediction
            and prediction.validated
            and not prediction.exhausted
            and decision.mode == "Predict"
            and len(prediction.path) >= 2
        ):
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


def _verdict(episodes, contacts):
    if not episodes:
        return "invalid"
    loss = episodes[0]
    gate = loss.bends[0]
    if gate.target is None or (
        gate.discovered is not None and gate.discovered <= loss.lost
    ):
        return "invalid"
    if (
        not contacts
        and gate.extended is not None
        and (loss.predictive >= 0.2 or isclose(loss.predictive, 0.2, rel_tol=1e-12))
        and loss.follow is not None
        and Fraction(str(loss.follow)) - Fraction(str(loss.last)) <= 16
    ):
        return "pass"
    return "fail"


def score(trace: Trace) -> Report:
    """Evaluate a complete recording using the configured target ID."""
    marker = trace.scenario.scene.target.marker.id
    observations, contacts = [], []
    worlds, diagnostics = {}, {}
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
        for observation, time, tick in zip(observations, worlds, ticks, strict=True):
            if not observation.time == time == tick.time:
                return Report((), len(contacts), "invalid")
        gates = {
            bend: _gate(bend, observations, worlds)
            for bend in trace.scenario.run.experiment.bends
        }
    except (ValueError, IndexError):
        return Report((), len(contacts), "invalid")
    losses = list(_losses(observations, marker))
    episodes = []
    for index, (last, start, end) in enumerate(losses):
        stop = losses[index + 1][1] if index + 1 < len(losses) else len(observations)
        fresh = observations[end].time if end < len(observations) else None
        follow = next(
            (
                o.time
                for o in observations[end:stop]
                if o.time in diagnostics and diagnostics[o.time].mode == "Follow"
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
        writer = csv.DictWriter(stream, fieldnames=[f.name for f in fields(Episode)])
        writer.writeheader()
        for episode in report.episodes:
            row = asdict(episode)
            row["bends"] = json.dumps(row["bends"], separators=(",", ":"))
            writer.writerow(row)
