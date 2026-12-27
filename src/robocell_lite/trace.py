"""Versioned JSON evidence for offline evaluation and observation replay."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import final

from . import contracts as c
from .records import (
    command,
    integer,
    many,
    number,
    point,
    pose,
    record,
    scenario,
    text,
    version,
)


@final
@dataclass(frozen=True, slots=True)
class Revisions:
    """Source revisions supplied by the experiment owner."""

    simulator: str = "unknown"
    controller: str = "unknown"


@final
@dataclass(frozen=True, slots=True)
class Trace:
    """Simulation inputs and ordered evidence, excluding performance measurements."""

    scenario: c.Scenario
    events: tuple[c.Event, ...]
    controller: dict
    revisions: Revisions = Revisions()


def _flag(value):
    if value is True or value is False:
        return value
    raise ValueError("expected a boolean")


def _choice(*choices):
    def decode(value):
        if value not in choices:
            raise ValueError(f"expected one of {choices}")
        return value

    return decode


_stamp = record(c.Stamp, captured=number, delivered=number, pose=pose)
_frame = record(
    c.Frame, stamp=_stamp, detections=many(record(c.Detection, id=text, position=point))
)
_ray = record(
    c.Ray,
    angle=number,
    distance=number,
    status=_choice("hit", "miss", "blind", "invalid"),
)
_scan = record(c.Scan, stamp=_stamp, rays=many(_ray))
_samples = record(c.Samples, frames=many(_frame), scans=many(_scan))
_prediction = record(
    c.Prediction,
    path=many(point),
    forecasts=many(record(c.Forecast, time=number, position=point)),
    validated=_flag,
    exhausted=_flag,
)
_payloads = {
    "world": record(c.World, robot=pose, target=pose, velocity=command),
    "frame": record(
        c.Capture,
        sample=_frame,
        reason=_choice("visible", "range", "fov", "facing", "occluded"),
        dropout=_flag,
    ),
    "scan": record(c.Capture, sample=_scan, reason=_choice("depth"), dropout=_flag),
    "command": command,
    "diagnostics": record(
        c.Diagnostics, mode=text, id=text, predictions=many(_prediction)
    ),
    "contact": record(
        c.Contact,
        body=_choice("wall", "target"),
        index=integer,
        pose=pose,
        repeated=_flag,
    ),
}
_cells = {-1: "?", 0: ".", 100: "#"}
_values = {symbol: value for value, symbol in _cells.items()}


def _encode(events, grid):
    previous = ()
    for event in events:
        match event.data:
            case c.Observation(time, location, occupancy, samples):
                if occupancy.grid != grid:
                    raise ValueError("Observation grid differs from the scenario")
                cells = occupancy.cells
                try:
                    image = (
                        "=" if cells == previous else "".join(_cells[v] for v in cells)
                    )
                except KeyError as error:
                    raise ValueError("Invalid map cell") from error
                previous = cells
                payload = {
                    "observation": {
                        "time": time,
                        "pose": asdict(location),
                        "map": image,
                        "samples": asdict(samples),
                    }
                }
            case "finished":
                payload = "finished"
            case data:
                match data:
                    case c.World():
                        key = "world"
                    case c.Capture(c.Frame()):
                        key = "frame"
                    case c.Capture(c.Scan()):
                        key = "scan"
                    case c.Command():
                        key = "command"
                    case c.Diagnostics():
                        key = "diagnostics"
                    case c.Contact():
                        key = "contact"
                    case _:
                        raise ValueError("Unknown event data")
                payload = {key: asdict(data)}
        yield {
            "time": event.time,
            "sequence": event.sequence,
            "version": event.version,
            "data": payload,
        }


def _events(values, grid):
    previous = ()

    def occupancy(image):
        nonlocal previous
        if image != "=":
            try:
                previous = tuple(_values[symbol] for symbol in text(image))
            except KeyError as error:
                raise ValueError("invalid map cell") from error
        if not previous or len(previous) != grid.width * grid.height:
            raise ValueError("map size differs from the scenario")
        return c.Map(grid, previous)

    observation = record(
        c.Observation, time=number, pose=pose, map=occupancy, samples=_samples
    )
    parsers = {**_payloads, "observation": observation}

    def payload(value):
        match value:
            case "finished":
                return value
            case dict() if len(value) == 1:
                key, fields = next(iter(value.items()))
                if key in parsers:
                    return parsers[key](fields)
        raise ValueError("unknown event data")

    return many(
        record(c.Event, time=number, sequence=integer, version=version, data=payload)
    )(values)


def _validate(event):
    match event.data:
        case c.Observation(time, _, _, samples):
            if time != event.time:
                raise ValueError("Observation time differs from event time")
            for sample in (*samples.frames, *samples.scans):
                stamp = sample.stamp
                if not 0 <= stamp.captured <= stamp.delivered == time:
                    raise ValueError("Invalid sample delivery time")
        case c.Capture(sample):
            if not sample.stamp.captured == event.time <= sample.stamp.delivered:
                raise ValueError("Invalid capture time")


def _decode(raw):
    match raw:
        case {
            "version": v,
            "scenario": inputs,
            "events": values,
            "controller": dict() as policy,
            "revisions": revisions,
        } if len(raw) == 5:
            version(v)
            resolved = scenario(inputs)
            events = _events(values, resolved.scene.grid)
            time, sequence = 0, -1
            for event in events:
                if event.sequence <= sequence or event.time < time:
                    raise ValueError(
                        "Events must increase in sequence and never decrease in time"
                    )
                _validate(event)
                time, sequence = event.time, event.sequence
            if any(event.data == "finished" for event in events[:-1]):
                raise ValueError("Unexpected event after finished")
            return Trace(
                resolved,
                events,
                policy,
                record(Revisions, simulator=text, controller=text)(revisions),
            )
    raise ValueError("Malformed trace header")


def write(path: str | Path, trace: Trace) -> None:
    """Persist validated deterministic evidence as UTF-8 JSON."""
    raw = {
        "version": 1,
        "scenario": asdict(trace.scenario),
        "controller": trace.controller,
        "revisions": asdict(trace.revisions),
        "events": list(_encode(trace.events, trace.scenario.scene.grid)),
    }
    _decode(raw)
    Path(path).write_text(
        json.dumps(raw, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def _finite(value):
    return number(float(value))


def _object(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f"Duplicate trace field {key}")
        values[key] = value
    return values


def read(path: str | Path) -> Trace:
    """Load evaluator data only from the fixed version 1 schema."""
    return _decode(
        json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_object,
            parse_constant=_finite,
            parse_float=_finite,
        )
    )


def observations(trace: Trace, until: float) -> tuple[c.Observation, ...]:
    """Project only validated, public deliveries through the inclusive time bound."""
    number(until)
    result = []
    for event in trace.events:
        if event.time > until:
            break
        match event.data:
            case c.Observation() as observation:
                _validate(event)
                result.append(observation)
    return tuple(result)
