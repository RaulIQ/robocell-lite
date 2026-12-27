"""Version 1 YAML inputs and effective settings for reproducible trials."""

from dataclasses import asdict
from fractions import Fraction
from math import tau
from pathlib import Path

import yaml

from . import clock, geometry, records
from .contracts import Scenario


def _mapping(loader, node):
    result = {}
    for key, value in loader.construct_pairs(node):
        match key:
            case str() if key not in result:
                result[key] = value
            case _:
                raise ValueError(
                    f"Invalid or duplicate key {key!r} at line {node.start_mark.line + 1}"
                )
    return result


def _defaults(data):
    match data:
        case {"run": dict() as run}:
            experiment = run.setdefault("experiment", {})
            match experiment:
                case dict():
                    experiment.setdefault("bends", [])
                    experiment.setdefault("dropouts", [])
    match data:
        case {"scene": {"target": dict() as target}}:
            target.setdefault("radius", 0)
    for sensor in ("detection", "depth"):
        match data:
            case {"camera": dict() as camera} if sensor in camera:
                match camera[sensor]:
                    case dict() as schedule:
                        schedule.setdefault("latency", 0)


def _positive(path, value):
    if value <= 0:
        raise ValueError(f"{path} must be positive")


def _validate(scenario: Scenario) -> None:
    run, scene, camera = scenario.run, scenario.scene, scenario.camera
    try:
        clock.reset(run, camera)
    except ValueError as error:
        if str(error).startswith("run."):
            raise
        raise ValueError(f"camera.{error}") from error
    for field, value in (
        ("width", scene.grid.width),
        ("height", scene.grid.height),
        ("resolution", scene.grid.resolution),
    ):
        _positive(f"scene.grid.{field}", value)
    for index, wall in enumerate(scene.walls):
        if wall.start == wall.end:
            raise ValueError(f"scene.walls[{index}] must have distinct endpoints")
    _positive("scene.robot.radius", scene.robot.radius)
    for axis, limits in (
        ("linear", scene.robot.linear),
        ("angular", scene.robot.angular),
    ):
        for field, value in asdict(limits).items():
            _positive(f"scene.robot.{axis}.{field}", value)
    target = scene.target
    if target.radius < 0:
        raise ValueError("scene.target.radius must be nonnegative")
    if not target.marker.id.strip():
        raise ValueError("scene.target.marker.id cannot be blank")
    step = Fraction(str(run.step))
    previous = -1
    for index, instruction in enumerate(target.script):
        time = instruction.time
        if not previous < time < run.duration or time < 0 or Fraction(str(time)) % step:
            raise ValueError(
                f"scene.target.script[{index}].time must increase on ticks before run.duration"
            )
        previous = time
    for path, fov in (
        ("scene.target.marker", target.marker.fov),
        ("camera.optics", camera.optics.fov),
    ):
        if not 0 < fov <= tau:
            raise ValueError(f"{path}.fov must be in (0, 2π] radians")
    _positive("camera.optics.rays", camera.optics.rays)
    if not 0 <= camera.optics.minimum < camera.optics.maximum:
        raise ValueError(
            "camera.optics.minimum must be nonnegative and below camera.optics.maximum"
        )
    end = 0
    for index, gap in enumerate(run.experiment.dropouts):
        if not end <= gap.start < gap.end <= run.duration:
            raise ValueError(
                f"run.experiment.dropouts[{index}] must follow earlier intervals within the run"
            )
        end = gap.end
    for index, bend in enumerate(run.experiment.bends):
        _positive(f"run.experiment.bends[{index}].width", bend.width)
        try:
            geometry.cell(scene.grid, bend.probe)
        except (IndexError, OverflowError) as error:
            raise ValueError(
                f"run.experiment.bends[{index}].probe must be inside the grid"
            ) from error


def _read(path):
    loader = yaml.SafeLoader(Path(path).read_text(encoding="utf-8"))
    try:
        loader.yaml_constructors = {
            tag: constructor
            for tag, constructor in loader.yaml_constructors.items()
            if not tag
            or tag.split(":")[-1] in ("seq", "str", "int", "float", "bool", "null")
        }
        loader.yaml_constructors["tag:yaml.org,2002:map"] = _mapping
        return loader.get_single_data()
    except (LookupError, OverflowError) as error:
        raise ValueError("Invalid YAML scalar") from error
    finally:
        loader.dispose()


def load(path: str | Path) -> Scenario:
    """Load a single YAML file without advancing the simulation."""
    try:
        data = _read(path)
        _defaults(data)
        scenario = records.scenario(data)
        _validate(scenario)
        return scenario
    except (yaml.YAMLError, ValueError, RecursionError) as error:
        raise ValueError(f"{path}: {error}") from error


def dump(path: str | Path, scenario: Scenario) -> None:
    """Write all resolved inputs, including the effective seed."""
    Path(path).write_text(
        yaml.safe_dump(asdict(scenario), sort_keys=False), encoding="utf-8"
    )
