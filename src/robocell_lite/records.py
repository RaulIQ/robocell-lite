"""Decode fully resolved records from plain JSON or YAML values."""

import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from sys import float_info
from typing import Literal, Protocol, TypeVar, final, override

from msgspec import convert

from robocell_lite import contracts as c

_Decode = Callable[[object], object]
_T = TypeVar("_T")
_T_co = TypeVar("_T_co", covariant=True)


class _SchemaValue(Protocol[_T_co]):
    """Recover a typed value from untrusted input."""

    def __call__(self, value: object, /) -> _T_co: ...


@final
@dataclass(frozen=True, slots=True)
class _Scalar(_SchemaValue[_T]):
    """Accept an exact scalar type without implicit conversions."""

    _schema: type[_T]
    _message: str

    @override
    def __call__(self, value: object) -> _T:
        try:
            return convert(value, self._schema, strict=True)
        except ValueError as error:
            raise ValueError(self._message) from error


@final
@dataclass(frozen=True, slots=True)
class _Quantity:
    """Preserve integers and reject booleans and non-finite quantities."""

    _limit: float

    def __call__(self, value: object) -> int | float:
        message = "expected a finite number"
        try:
            result: int | float = convert(value, int | float, strict=True)
        except ValueError as error:
            raise ValueError(message) from error
        if abs(result) <= self._limit:
            return result
        raise ValueError(message)


integer = _Scalar(int, "expected an integer")
text = _Scalar(str, "expected a string")
flag = _Scalar(bool, "expected a boolean")
number = _Quantity(float_info.max)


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
            try:
                name = text(key)
            except ValueError as error:
                raise ValueError(self._message.format(key=key)) from error
            if name in result:
                raise ValueError(self._message.format(key=key))
            result[name] = value
        return result


@final
@dataclass(frozen=True, slots=True)
class _Document:
    """Reject duplicate fields and non-finite numbers throughout JSON."""

    _decimal: _Decimal
    _fields: Fields

    def __call__(self, path: str | Path) -> object:
        return json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=self._fields,
            parse_constant=self._decimal,
            parse_float=self._decimal,
        )


@final
@dataclass(frozen=True, slots=True)
class _Version:
    """Require the integer version declared by the record schema."""

    _tag: Literal[1]

    def __call__(self, value: object) -> Literal[1]:
        if integer(value) != self._tag:
            message = f"unsupported version {value}"
            raise ValueError(message)
        return self._tag


read = _Document(_Decimal(number), Fields("Duplicate JSON field {key}"))
version = _Version(1)


@final
@dataclass(frozen=True, slots=True)
class _Array(_SchemaValue[tuple[_T, ...]]):
    """Preserve element order and report the first invalid index."""

    _parse: Callable[[object], _T]

    @override
    def __call__(self, values: object) -> tuple[_T, ...]:
        match values:
            case [*rows]:
                result = []
                for index, value in enumerate(rows):
                    try:
                        result.append(self._parse(value))
                    except ValueError as error:
                        message = f"[{index}]: {error}"
                        raise ValueError(message) from error
                return tuple(result)
        message = "expected an array"
        raise ValueError(message)


many = _Array


@final
@dataclass(frozen=True, slots=True)
class _Keys:
    """Require exactly the declared record fields before reading any."""

    _expected: frozenset[str]

    def __call__(self, values: object) -> dict[object, object]:
        match values:
            case {**entries}:
                if entries.keys() == self._expected:
                    return entries
                difference = entries.keys() ^ self._expected
                message = f"missing or unexpected fields {difference}"
            case _:
                message = "expected an object"
        raise ValueError(message)


@final
@dataclass(frozen=True, slots=True)
class _Record(_SchemaValue[_T]):
    """Construct a record after parsing each named field in schema order."""

    _prefix: str
    _build: Callable[..., _T]
    _keys: _Keys
    _fields: tuple[tuple[str, _Decode], ...]

    @override
    def __call__(self, values: object) -> _T:
        fields = self._keys(values)
        result = {}
        for key, parse in self._fields:
            try:
                result[self._prefix + key] = parse(fields[key])
            except ValueError as error:
                message = f"{key}: {error}"
                raise ValueError(message) from error
        return self._build(**result)


@final
@dataclass(frozen=True, slots=True)
class _Schema:
    """Bind wire keys and their decoders to a model constructor."""

    _prefix: str

    def __call__(
        self,
        build: Callable[..., _T],
        **schema: _Decode,
    ) -> _Record[_T]:
        return _Record(
            self._prefix,
            build,
            _Keys(frozenset(schema)),
            tuple(schema.items()),
        )


@final
@dataclass(frozen=True, slots=True)
class _Names:
    """Restore public names at every level of a serialized record."""

    _prefix: str

    def __call__(
        self,
        fields: Iterable[tuple[str, object]],
    ) -> dict[str, object]:
        return {key.removeprefix(self._prefix): value for key, value in fields}


record = _Schema("_")
wire = partial(asdict, dict_factory=_Names("_"))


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
