"""Version 1 YAML inputs and effective settings for reproducible trials."""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import tau
from pathlib import Path
from typing import Protocol, final, override

import yaml
from yaml.constructor import SafeConstructor

from robocell_lite import clock, geometry, records
from robocell_lite.contracts import Bend, Grid, Instruction, Run, Scenario

_SCALARS = frozenset(
    (
        "tag:yaml.org,2002:str",
        "tag:yaml.org,2002:int",
        "tag:yaml.org,2002:float",
        "tag:yaml.org,2002:bool",
        "tag:yaml.org,2002:null",
    )
)
_Node = yaml.MappingNode | yaml.SequenceNode | yaml.ScalarNode


class _Yaml(Protocol):
    """Convert each supported kind of YAML node."""

    def decode(self, node: _Node) -> object: ...


@final
@dataclass(frozen=True, slots=True)
class _Document(_Yaml):
    """Decode a safe YAML graph while retaining the original key pairs."""

    _source: SafeConstructor

    def __call__(self, node: _Node) -> object:
        cache = self._source.constructed_objects
        if node not in cache:
            cache[node] = self.decode(node)
        return cache[node]

    @override
    def decode(self, node: _Node) -> object:
        match node.id, node.tag:
            case "mapping", "tag:yaml.org,2002:map":
                fields = records.Fields(
                    "Invalid or duplicate key {key!r} "
                    f"at line {node.start_mark.line + 1}",
                )
                result: object = fields(
                    (self(key), self(value)) for key, value in node.value
                )
            case "sequence", "tag:yaml.org,2002:seq":
                result = [self(item) for item in node.value]
            case "scalar", tag if tag in _SCALARS:
                result = self._source.construct_object(node)
            case _:
                self._source.construct_undefined(node)
        return result


@final
@dataclass(frozen=True, slots=True)
class _Default:
    """Supply one absent field only when its containing object exists."""

    _path: tuple[str, ...]
    _build: Callable[[], object]

    def __call__(self, data: object) -> object:
        match data:
            case {**entries}:
                name, *rest = self._path
                if not rest:
                    entries.setdefault(name, self._build())
                elif name in entries:
                    entries[name] = _Default(tuple(rest), self._build)(
                        entries[name],
                    )
                return entries
        return data


_defaults = (
    _Default(("run", "experiment"), dict),
    _Default(("run", "experiment", "bends"), list),
    _Default(("run", "experiment", "dropouts"), list),
    _Default(("scene", "target", "radius"), int),
    _Default(("camera", "detection", "latency"), int),
    _Default(("camera", "depth", "latency"), int),
)


@final
@dataclass(frozen=True, slots=True)
class _Positive:
    """Check all positive dimensions or limits of one named object."""

    _path: str

    def __call__(self, **values: float) -> None:
        for field, value in values.items():
            if value <= 0:
                message = f"{self._path}.{field} must be positive"
                raise ValueError(message)


class _Checks(Protocol):
    """Independent constraints on a resolved scenario."""

    def scene(self) -> None: ...
    def target(self) -> None: ...
    def optics(self) -> None: ...
    def experiment(self) -> None: ...


@final
@dataclass(frozen=True, slots=True)
class _Validation(_Checks):
    """Validate settings before starting the simulation."""

    _scenario: Scenario

    def __call__(self) -> None:
        try:
            clock.reset(self._scenario()["run"], self._scenario()["camera"])
        except ValueError as error:
            if str(error).startswith("run."):
                raise
            message = f"camera.{error}"
            raise ValueError(message) from error
        self.scene()
        self.optics()
        self.experiment()

    @override
    def scene(self) -> None:
        scene = self._scenario()["scene"]()
        grid, robot = scene["grid"](), scene["robot"]()
        _Positive("scene.grid")(
            width=grid["width"],
            height=grid["height"],
            resolution=grid["resolution"],
        )
        for index, wall in enumerate(scene["walls"]):
            if wall()["start"] == wall()["end"]:
                message = f"scene.walls[{index}] must have distinct endpoints"
                raise ValueError(message)
        _Positive("scene.robot")(radius=robot["radius"])
        _Positive("scene.robot.linear")(**robot["linear"]())
        _Positive("scene.robot.angular")(**robot["angular"]())
        self.target()

    @override
    def target(self) -> None:
        target = self._scenario()["scene"]()["target"]()
        if target["radius"] < 0:
            message = "scene.target.radius must be nonnegative"
            raise ValueError(message)
        if not target["marker"]()["id"].strip():
            message = "scene.target.marker.id cannot be blank"
            raise ValueError(message)
        _Script(self._scenario()["run"])(target["script"])

    @override
    def optics(self) -> None:
        target = self._scenario()["scene"]()["target"]()
        optics = self._scenario()["camera"]()["optics"]()
        for path, fov in (
            ("scene.target.marker", target["marker"]()["fov"]),
            ("camera.optics", optics["fov"]),
        ):
            if not 0 < fov <= tau:
                message = f"{path}.fov must be in (0, 2π] radians"
                raise ValueError(message)
        _Positive("camera.optics")(rays=optics["rays"])
        if not 0 <= optics["minimum"] < optics["maximum"]:
            message = (
                "camera.optics.minimum must be nonnegative "
                "and below camera.optics.maximum"
            )
            raise ValueError(message)

    @override
    def experiment(self) -> None:
        run = self._scenario()["run"]()
        experiment = run["experiment"]()
        end = 0.0
        for index, dropout in enumerate(experiment["dropouts"]):
            gap = dropout()
            if not end <= gap["start"] < gap["end"] <= run["duration"]:
                message = (
                    f"run.experiment.dropouts[{index}] must follow earlier "
                    "intervals within the run"
                )
                raise ValueError(message)
            end = gap["end"]
        _Probes(self._scenario()["scene"]()["grid"])(experiment["bends"])


@final
@dataclass(frozen=True, slots=True)
class _Script:
    """Enforce strict command ordering on the simulation tick grid."""

    _run: Run

    def __call__(self, script: tuple[Instruction, ...]) -> None:
        step = Fraction(str(self._run()["step"]))
        previous = -1.0
        for index, instruction in enumerate(script):
            time = instruction()["time"]
            if (
                not previous < time < self._run()["duration"]
                or time < 0
                or Fraction(str(time)) % step
            ):
                message = (
                    f"scene.target.script[{index}].time must increase "
                    "on ticks before run.duration"
                )
                raise ValueError(message)
            previous = time


@final
@dataclass(frozen=True, slots=True)
class _Probes:
    """Keep all directed gate probes inside the known grid bounds."""

    _grid: Grid

    def __call__(self, bends: tuple[Bend, ...]) -> None:
        for index, bend in enumerate(bends):
            path = f"run.experiment.bends[{index}]"
            _Positive(path)(width=bend()["width"])
            try:
                geometry.cell(self._grid, bend()["probe"])
            except (IndexError, OverflowError) as error:
                message = f"{path}.probe must be inside the grid"
                raise ValueError(message) from error


@final
@dataclass(frozen=True, slots=True)
class _Inputs:
    """Resolve the settings of a single scenario before validation."""

    _defaults: tuple[_Default, ...]

    def __call__(self, path: str | Path) -> Scenario:
        root = yaml.compose(
            Path(path).read_text(encoding="utf-8"), Loader=yaml.SafeLoader
        )
        if not root:
            message = "Empty YAML document"
            raise ValueError(message)
        try:
            data = _Document(SafeConstructor())(root)
        except (LookupError, OverflowError) as error:
            message = "Invalid YAML scalar"
            raise ValueError(message) from error
        for default in self._defaults:
            data = default(data)
        return records.scenario(data)


@final
@dataclass(frozen=True, slots=True)
class _Load:
    """Load a single YAML file without advancing the simulation."""

    _inputs: _Inputs

    def __call__(self, path: str | Path) -> Scenario:
        try:
            scenario = self._inputs(path)
            _Validation(scenario)()
        except (yaml.YAMLError, ValueError, RecursionError) as error:
            message = f"{path}: {error}"
            raise ValueError(message) from error
        return scenario


@final
@dataclass(frozen=True, slots=True)
class _Export:
    """Write all resolved inputs, including the effective seed."""

    _encoding: str

    def __call__(self, path: str | Path, scenario: Scenario) -> None:
        Path(path).write_text(
            yaml.safe_dump(records.wire(scenario), sort_keys=False),
            encoding=self._encoding,
        )


load = _Load(_Inputs(_defaults))
dump = _Export("utf-8")
