"""Decode fully resolved records from plain JSON or YAML values."""

import json
from pathlib import Path
from sys import float_info

from . import contracts as c


def number(value):
    match value:
        case int() | float() if value is not True and value is not False:
            if abs(value) <= float_info.max:
                return value
    raise ValueError("expected a finite number")


def _finite(value):
    return number(float(value))


def _object(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f"Duplicate JSON field {key}")
        values[key] = value
    return values


def read(path: str | Path):
    """Reject duplicate fields and non-finite numbers throughout a recording or manifest."""
    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        object_pairs_hook=_object,
        parse_constant=_finite,
        parse_float=_finite,
    )


def integer(value):
    match value:
        case int() if value is not True and value is not False:
            return value
    raise ValueError("expected an integer")


def text(value):
    match value:
        case str():
            return value
    raise ValueError("expected a string")


def flag(value):
    if value is True or value is False:
        return value
    raise ValueError("expected a boolean")


def version(value):
    if integer(value) != 1:
        raise ValueError(f"unsupported version {value}")
    return value


def many(parse):
    def decode(values):
        match values:
            case list() | tuple():
                result = []
                for index, value in enumerate(values):
                    try:
                        result.append(parse(value))
                    except ValueError as error:
                        raise ValueError(f"[{index}]: {error}") from error
                return tuple(result)
        raise ValueError("expected an array")

    return decode


def record(build, **schema):
    def decode(values):
        match values:
            case dict():
                if values.keys() != schema.keys():
                    raise ValueError(
                        f"missing or unexpected fields {values.keys() ^ schema.keys()}"
                    )
                result = {}
                for key, parse in schema.items():
                    try:
                        result[key] = parse(values[key])
                    except ValueError as error:
                        raise ValueError(f"{key}: {error}") from error
                return build(**result)
        raise ValueError("expected an object")

    return decode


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


def _predictions(values):
    matches = many(_prediction)(values)
    if len(matches) > 1:
        raise ValueError("expected at most one active prediction")
    return matches


diagnostics = record(c.Diagnostics, mode=text, id=text, predictions=_predictions)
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
    grid=record(c.Grid, origin=point, width=integer, height=integer, resolution=number),
    walls=many(record(c.Wall, start=point, end=point)),
    robot=record(c.Robot, pose=pose, radius=number, linear=_limits, angular=_limits),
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
    optics=record(c.Optics, fov=number, minimum=number, maximum=number, rays=integer),
)
scenario = record(
    c.Scenario,
    version=version,
    run=record(
        c.Run, step=number, duration=number, seed=integer, experiment=_experiment
    ),
    scene=_scene,
    camera=_camera,
)
