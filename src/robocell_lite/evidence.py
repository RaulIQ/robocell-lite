"""Version 1 event encoding and validation."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import chain
from typing import Literal, Protocol, final, override

from robocell_lite import contracts as c
from robocell_lite.records import (
    command,
    diagnostics,
    flag,
    grid,
    integer,
    many,
    number,
    point,
    pose,
    record,
    text,
    version,
    wire,
)


@final
@dataclass(frozen=True, slots=True)
class _Choice:
    """Restrict one string to the vocabulary of a tagged payload."""

    _choices: tuple[str, ...]

    def __call__(self, value: object) -> str:
        if value not in self._choices:
            message = f"expected one of {self._choices}"
            raise ValueError(message)
        return text(value)


_Data = c.World | c.Capture | c.Command | c.Diagnostics | c.Contact
_Payload = _Data | c.Observation | Literal["finished"]
_Cells = tuple[int, ...]
_INVALID = "Invalid map cell"
_UNKNOWN = "unknown event data"
_ARRAY = "expected an array"
_Row = dict[str, object]

_stamp = record(c.Stamp, captured=number, delivered=number, pose=pose)
_frame = record(
    c.Frame,
    stamp=_stamp,
    detections=many(record(c.Detection, id=text, position=point)),
)
_ray = record(
    c.Ray,
    angle=number,
    distance=number,
    status=_Choice(("hit", "miss", "blind", "invalid")),
)
_scan = record(c.Scan, stamp=_stamp, rays=many(_ray))
samples = record(c.Samples, frames=many(_frame), scans=many(_scan))
observation = record(
    c.Observation,
    time=number,
    pose=pose,
    map=record(c.Map, grid=grid, cells=many(integer)),
    samples=samples,
)
_payloads: dict[str, Callable[[object], _Data]] = {
    "world": record(c.World, robot=pose, target=pose, velocity=command),
    "frame": record(
        c.Capture,
        sample=_frame,
        reason=_Choice(("visible", "range", "fov", "facing", "occluded")),
        dropout=flag,
    ),
    "scan": record(
        c.Capture,
        sample=_scan,
        reason=_Choice(("depth",)),
        dropout=flag,
    ),
    "command": command,
    "diagnostics": diagnostics,
    "contact": record(
        c.Contact,
        body=_Choice(("wall", "target")),
        index=integer,
        pose=pose,
        repeated=flag,
    ),
}
_cells = {-1: "?", 0: ".", 100: "#"}
_values = {symbol: value for value, symbol in _cells.items()}


@final
@dataclass(frozen=True, slots=True)
class _Image:
    """Encode an observation map relative to its immediate predecessor."""

    _grid: c.Grid
    _previous: _Cells

    def __call__(self, occupancy: c.Map) -> str:
        if occupancy()["grid"] != self._grid:
            message = "Observation grid differs from the scenario"
            raise ValueError(message)
        cells = occupancy()["cells"]
        if cells is not self._previous and any(v is False for v in cells):
            raise ValueError(_INVALID)
        try:
            return (
                "="
                if cells == self._previous
                else "".join(map(_cells.__getitem__, cells))
            )
        except KeyError as error:
            raise ValueError(_INVALID) from error


@final
@dataclass(frozen=True, slots=True)
class _Occupancy:
    """Rebuild a map from the saved symbols or the previous cells."""

    _grid: c.Grid
    _previous: _Cells

    def __call__(self, image: object) -> c.Map:
        cells = self._previous
        if image != "=":
            try:
                cells = tuple(_values[symbol] for symbol in text(image))
            except KeyError as error:
                message = "invalid map cell"
                raise ValueError(message) from error
        if (
            not cells
            or len(cells) != self._grid()["width"] * self._grid()["height"]
        ):
            message = "map size differs from the scenario"
            raise ValueError(message)
        return c.Map(self._grid, cells)


@final
@dataclass(frozen=True, slots=True)
class _Contents:
    """Accept exactly one v1 payload per event."""

    _map: _Occupancy

    def __call__(self, value: object) -> _Payload:
        match value:
            case "finished":
                return "finished"
            case {**entries} if entries.keys() == {"observation"}:
                parse = record(
                    c.Observation,
                    time=number,
                    pose=pose,
                    map=self._map,
                    samples=samples,
                )
                data: _Payload = parse(entries["observation"])
            case {**entries} if (
                len(entries) == 1 and entries.keys() <= _payloads.keys()
            ):
                key, fields = entries.popitem()
                data = _payloads[text(key)](fields)
            case _:
                raise ValueError(_UNKNOWN)
        return data


@final
@dataclass(frozen=True, slots=True)
class _RowAt:
    """Attach the event index to schema violations."""

    _grid: c.Grid
    _previous: _Cells

    def __call__(self, index: int, row: object) -> c.Event:
        parse = record(
            c.Event,
            time=number,
            sequence=integer,
            version=version,
            data=_Contents(_Occupancy(self._grid, self._previous)),
        )
        try:
            return parse(row)
        except ValueError as error:
            message = f"[{index}]: {error}"
            raise ValueError(message) from error


@final
@dataclass(frozen=True, slots=True)
class _Delivery:
    """Check capture, delivery and publication times together."""

    _time: float

    def __call__(self, view: c.Observation) -> None:
        if view()["time"] != self._time:
            message = "Observation time differs from event time"
            raise ValueError(message)
        frames = (frame()["stamp"] for frame in view()["samples"]()["frames"])
        scans = (scan()["stamp"] for scan in view()["samples"]()["scans"])
        for stamp in chain(frames, scans):
            if (
                not 0
                <= stamp()["captured"]
                <= stamp()["delivered"]
                == self._time
            ):
                message = "Invalid sample delivery time"
                raise ValueError(message)


@final
@dataclass(frozen=True, slots=True)
class _Sequence:
    """Enforce sequence, time and terminal event constraints."""

    _events: tuple[c.Event, ...]

    def __call__(self) -> None:
        time, sequence = 0.0, -1
        for event in self._events:
            if event()["sequence"] <= sequence or event()["time"] < time:
                message = "Invalid event sequence or time"
                raise ValueError(message)
            _Stamp(event()["time"])(event()["data"])
            time, sequence = event()["time"], event()["sequence"]
        if any(event()["data"] == "finished" for event in self._events[:-1]):
            message = "Unexpected event after finished"
            raise ValueError(message)


@final
@dataclass(frozen=True, slots=True)
class _Stamp:
    """Enforce each sensor event's own clock contract."""

    _time: float

    def __call__(self, data: _Payload) -> None:
        if c.observation(data):
            _Delivery(self._time)(data)
        elif c.capture(data):
            stamp = data()["sample"]()["stamp"]
            if not stamp()["captured"] == self._time <= stamp()["delivered"]:
                message = "Invalid capture time"
                raise ValueError(message)


@final
@dataclass(frozen=True, slots=True)
class _PayloadRow:
    """Encode the domain tag and carry only the latest map forward."""

    _grid: c.Grid
    _previous: _Cells

    def __call__(self, data: _Payload) -> tuple[object, _Cells]:
        if c.observation(data):
            view = data()
            occupancy = view["map"]
            return {
                "observation": {
                    "time": view["time"],
                    "pose": wire(view["pose"]),
                    "map": _Image(self._grid, self._previous)(occupancy),
                    "samples": wire(view["samples"]),
                }
            }, occupancy()["cells"]
        payload: object = "finished"
        if data != "finished":
            tag = data()["sample"].kind() if c.capture(data) else data.kind()
            payload = {tag: wire(data)}
        return payload, self._previous


class _Codec(Protocol):
    """Preserve v1 rows across recording and replay."""

    def encode(self, events: tuple[c.Event, ...]) -> Iterator[_Row]: ...
    def decode(self, values: object) -> tuple[c.Event, ...]: ...
    def replay(
        self, events: tuple[c.Event, ...], until: float
    ) -> tuple[c.Observation, ...]: ...


@final
@dataclass(frozen=True, slots=True)
class Evidence(_Codec):
    """Ordered events with repeated maps scoped to one scenario."""

    _grid: c.Grid

    @override
    def replay(
        self, events: tuple[c.Event, ...], until: float
    ) -> tuple[c.Observation, ...]:
        """Validate each replayed observation up to the inclusive cutoff."""
        number(until)
        result = []
        for event in events:
            if event()["time"] > until:
                break
            if c.observation(observation := event()["data"]):
                _Delivery(event()["time"])(observation)
                result.append(observation)
        return tuple(result)

    @override
    def encode(self, events: tuple[c.Event, ...]) -> Iterator[_Row]:
        """Emit one row per event, referencing only the previous map."""
        previous: _Cells = ()
        for event in events:
            data = event()["data"]
            payload, previous = _PayloadRow(self._grid, previous)(data)
            yield {
                "time": event()["time"],
                "sequence": event()["sequence"],
                "version": event()["version"],
                "data": payload,
            }

    @override
    def decode(self, values: object) -> tuple[c.Event, ...]:
        """Validate event order and delivery before returning the stream."""
        events = tuple(_Stream(self._grid)(values))
        _Sequence(events)()
        return events


@final
@dataclass(frozen=True, slots=True)
class _Stream:
    """Track only the last delivered map while decoding."""

    _grid: c.Grid

    def __call__(self, values: object) -> Iterator[c.Event]:
        previous: _Cells = ()
        match values:
            case [*rows]:
                for index, row in enumerate(rows):
                    event = _RowAt(self._grid, previous)(index, row)
                    yield event
                    if c.observation(view := event()["data"]):
                        previous = view()["map"]()["cells"]
            case _:
                raise ValueError(_ARRAY)
