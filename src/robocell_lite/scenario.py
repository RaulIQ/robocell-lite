"""Version 1 YAML inputs and effective settings for reproducible trials."""

from collections.abc import Callable, Hashable
from dataclasses import asdict, dataclass
from fractions import Fraction
from math import tau
from pathlib import Path
from typing import Protocol, final, override

import yaml

from robocell_lite import clock, geometry, records
from robocell_lite.contracts import Bend, Grid, Instruction, Run, Scenario

_TAGS = frozenset(
    f"tag:yaml.org,2002:{name}"
    for name in ("seq", "str", "int", "float", "bool", "null", "map")
)


@final
class _Document(yaml.SafeLoader):
    """Restrict the YAML constructors without changing other safe loads."""

    @override
    def construct_object(self, node: yaml.Node, deep: bool = False) -> object:
        if node.tag not in _TAGS:
            self.construct_undefined(node)
        return super().construct_object(node, deep=deep)

    @override
    def construct_mapping(
        self,
        node: yaml.MappingNode,
        deep: bool = False,
    ) -> dict[Hashable, object]:
        line = node.start_mark.line + 1
        fields = records.Fields(
            f"Invalid or duplicate key {{key!r}} at line {line}",
        )
        return dict(fields(self.construct_pairs(node, deep=deep)).items())

    def __call__(self) -> object:
        try:
            return self.get_single_data()
        except (LookupError, OverflowError) as error:
            message = "Invalid YAML scalar"
            raise ValueError(message) from error
        finally:
            self.dispose()


_Document.add_constructor("tag:yaml.org,2002:map", _Document.construct_mapping)


@final
@dataclass(frozen=True, slots=True)
class _Default:
    """Supply one absent field only when its containing object exists."""

    _path: tuple[str, ...]
    _build: Callable[[], object]

    def __call__(self, data: object) -> None:
        for name in self._path[:-1]:
            match data:
                case {} if name in data:
                    data = data[name]
                case _:
                    return
        match data:
            case dict():
                data.setdefault(self._path[-1], self._build())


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
            clock.reset(self._scenario.run, self._scenario.camera)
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
        scene = self._scenario.scene
        grid = scene.grid
        _Positive("scene.grid")(
            width=grid.width,
            height=grid.height,
            resolution=grid.resolution,
        )
        for index, wall in enumerate(scene.walls):
            if wall.start == wall.end:
                message = f"scene.walls[{index}] must have distinct endpoints"
                raise ValueError(message)
        _Positive("scene.robot")(radius=scene.robot.radius)
        _Positive("scene.robot.linear")(**asdict(scene.robot.linear))
        _Positive("scene.robot.angular")(**asdict(scene.robot.angular))
        self.target()

    @override
    def target(self) -> None:
        target = self._scenario.scene.target
        if target.radius < 0:
            message = "scene.target.radius must be nonnegative"
            raise ValueError(message)
        if not target.marker.id.strip():
            message = "scene.target.marker.id cannot be blank"
            raise ValueError(message)
        _Script(self._scenario.run)(target.script)

    @override
    def optics(self) -> None:
        target = self._scenario.scene.target
        optics = self._scenario.camera.optics
        for path, fov in (
            ("scene.target.marker", target.marker.fov),
            ("camera.optics", optics.fov),
        ):
            if not 0 < fov <= tau:
                message = f"{path}.fov must be in (0, 2π] radians"
                raise ValueError(message)
        _Positive("camera.optics")(rays=optics.rays)
        if not 0 <= optics.minimum < optics.maximum:
            message = (
                "camera.optics.minimum must be nonnegative "
                "and below camera.optics.maximum"
            )
            raise ValueError(message)

    @override
    def experiment(self) -> None:
        run = self._scenario.run
        end = 0.0
        for index, gap in enumerate(run.experiment.dropouts):
            if not end <= gap.start < gap.end <= run.duration:
                message = (
                    f"run.experiment.dropouts[{index}] must follow earlier "
                    "intervals within the run"
                )
                raise ValueError(message)
            end = gap.end
        _Probes(self._scenario.scene.grid)(run.experiment.bends)


@final
@dataclass(frozen=True, slots=True)
class _Script:
    """Enforce strict command ordering on the simulation tick grid."""

    _run: Run

    def __call__(self, script: tuple[Instruction, ...]) -> None:
        step = Fraction(str(self._run.step))
        previous = -1.0
        for index, instruction in enumerate(script):
            time = instruction.time
            if (
                not previous < time < self._run.duration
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
            _Positive(path)(width=bend.width)
            try:
                geometry.cell(self._grid, bend.probe)
            except (IndexError, OverflowError) as error:
                message = f"{path}.probe must be inside the grid"
                raise ValueError(message) from error


def load(path: str | Path) -> Scenario:
    """Load a single YAML file without advancing the simulation."""
    try:
        data = _Document(Path(path).read_text(encoding="utf-8"))()
        for default in _defaults:
            default(data)
        scenario = records.scenario(data)
        _Validation(scenario)()
    except (yaml.YAMLError, ValueError, RecursionError) as error:
        message = f"{path}: {error}"
        raise ValueError(message) from error
    return scenario


def dump(path: str | Path, scenario: Scenario) -> None:
    """Write all resolved inputs, including the effective seed."""
    Path(path).write_text(
        yaml.safe_dump(asdict(scenario), sort_keys=False), encoding="utf-8"
    )
