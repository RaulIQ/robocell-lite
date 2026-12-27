"""Decode fully resolved records from plain JSON or YAML values."""

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from sys import float_info
from typing import Literal, final

from robocell_lite import contracts as c

_Decode = Callable[[object], object]


def number(value: object) -> int | float:
    """Preserve integers and reject booleans and non-finite quantities."""
    match value:
        case int() | float() if value is not True and value is not False:
            if abs(value) <= float_info.max:
                return value
    message = "expected a finite number"
    raise ValueError(message)


@final
@dataclass(frozen=True, slots=True)
class _Decimal:
    """Apply the numeric schema to JSON floating point tokens."""

    _parse: Callable[[object], float]

    def __call__(self, value: str) -> float:
        return self._parse(float(value))


@final
@dataclass(frozen=True, slots=True)
class Fields:
    """Build a string-keyed object without overwriting duplicate fields."""

    _message: str

    def __call__(
        self,
        pairs: Iterable[tuple[object, object]],
    ) -> dict[str, object]:
        """Validate all keys before materializing the record."""
        result: dict[str, object] = {}
        for key, value in pairs:
            match key:
                case str() if key not in result:
                    result[key] = value
                case _:
                    message = self._message.format(key=key)
                    raise ValueError(message)
        return result


def read(path: str | Path) -> object:
    """Reject duplicate fields and non-finite numbers throughout JSON."""
    decimal = _Decimal(number)
    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        object_pairs_hook=Fields("Duplicate JSON field {key}"),
        parse_constant=decimal,
        parse_float=decimal,
    )


def integer(value: object) -> int:
    """Accept an integer without coercing booleans or floats."""
    match value:
        case int() if value is not True and value is not False:
            return value
    message = "expected an integer"
    raise ValueError(message)


def text(value: object) -> str:
    """Require a string without converting another scalar."""
    match value:
        case str():
            return value
    message = "expected a string"
    raise ValueError(message)


def flag(value: object) -> bool:
    """Require a boolean without converting numbers."""
    if value is True or value is False:
        return value
    message = "expected a boolean"
    raise ValueError(message)


def version(value: object) -> Literal[1]:
    """Accept only the v1 integer tag."""
    match integer(value):
        case 1 as tag:
            return tag
    message = f"unsupported version {value}"
    raise ValueError(message)


@final
@dataclass(frozen=True, slots=True)
class _Array[T]:
    """Preserve element order and report the first invalid index."""

    _parse: Callable[[object], T]

    def __call__(self, values: object) -> tuple[T, ...]:
        match values:
            case list() | tuple():
                result = []
                for index, value in enumerate(values):
                    try:
                        result.append(self._parse(value))
                    except ValueError as error:
                        message = f"[{index}]: {error}"
                        raise ValueError(message) from error
                return tuple(result)
        message = "expected an array"
        raise ValueError(message)


def many[T](parse: Callable[[object], T]) -> Callable[[object], tuple[T, ...]]:
    """Decode a sequence using the given element schema."""
    return _Array(parse)


@final
@dataclass(frozen=True, slots=True)
class _Keys:
    """Require exactly the declared record fields before reading any."""

    _expected: frozenset[str]

    def __call__(self, values: object) -> dict[str, object]:
        match values:
            case dict():
                if values.keys() == self._expected:
                    return values
                difference = values.keys() ^ self._expected
                message = f"missing or unexpected fields {difference}"
            case _:
                message = "expected an object"
        raise ValueError(message)


@final
@dataclass(frozen=True, slots=True)
class _Record[T]:
    """Construct a record after parsing each named field in schema order."""

    _build: Callable[..., T]
    _keys: _Keys
    _fields: tuple[tuple[str, _Decode], ...]

    def __call__(self, values: object) -> T:
        fields = self._keys(values)
        result = {}
        for key, parse in self._fields:
            try:
                result[key] = parse(fields[key])
            except ValueError as error:
                message = f"{key}: {error}"
                raise ValueError(message) from error
        return self._build(**result)


def record[T](
    build: Callable[..., T],
    **schema: _Decode,
) -> Callable[[object], T]:
    """Bind the required keys and their decoders to a record constructor."""
    return _Record(build, _Keys(frozenset(schema)), tuple(schema.items()))


@final
@dataclass(frozen=True, slots=True)
class _Predictions:
    """Allow one active prediction or no prediction."""

    _parse: Callable[[object], tuple[c.Prediction, ...]]

    def __call__(self, values: object) -> tuple[c.Prediction, ...]:
        matches = self._parse(values)
        if len(matches) > 1:
            message = "expected at most one active prediction"
            raise ValueError(message)
        return matches


point = record(c.Point, x=number, y=number)
pose = record(c.Pose, x=number, y=number, yaw=number)
command = record(c.Command, linear=number, angular=number)
_prediction = record(
    c.Prediction,
    path=many(point),
    forecasts=many(record(c.Forecast, time=number, position=point)),
    validated=flag,
    exhausted=flag,
)
diagnostics = record(
    c.Diagnostics,
    mode=text,
    id=text,
    predictions=_Predictions(many(_prediction)),
)
action = record(c.Action, command=command, diagnostics=diagnostics)
_limits = record(c.Limits, speed=number, acceleration=number, braking=number)
_schedule = record(c.Schedule, rate=number, latency=number)
_experiment = record(
    c.Experiment,
    dropouts=many(record(c.Dropout, start=number, end=number)),
    bends=many(record(c.Bend, center=pose, width=number, probe=point)),
)
_scene = record(
    c.Scene,
    grid=record(
        c.Grid,
        origin=point,
        width=integer,
        height=integer,
        resolution=number,
    ),
    walls=many(record(c.Wall, start=point, end=point)),
    robot=record(
        c.Robot,
        pose=pose,
        radius=number,
        linear=_limits,
        angular=_limits,
    ),
    target=record(
        c.Target,
        pose=pose,
        radius=number,
        marker=record(c.Marker, id=text, yaw=number, fov=number),
        script=many(record(c.Instruction, time=number, command=command)),
    ),
)
_camera = record(
    c.Camera,
    mount=pose,
    detection=_schedule,
    depth=_schedule,
    optics=record(
        c.Optics,
        fov=number,
        minimum=number,
        maximum=number,
        rays=integer,
    ),
)
scenario = record(
    c.Scenario,
    version=version,
    run=record(
        c.Run,
        step=number,
        duration=number,
        seed=integer,
        experiment=_experiment,
    ),
    scene=_scene,
    camera=_camera,
)
