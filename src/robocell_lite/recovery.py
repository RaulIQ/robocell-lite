"""Fixed corner recovery trial backed by the Lite simulation."""

from dataclasses import dataclass, field
from functools import partial
from math import atan, pi, radians, tan, tau
from threading import Event
from typing import Protocol, final, override

from robocell_core.episode import Frame, Plant, Reading

from robocell_lite import contracts as c
from robocell_lite.simulation import Simulation

_TURN = 3.2
_WALLS = (
    c.Wall(c.Point(-1, 0.24), c.Point(1, 0.24)),
    c.Wall(c.Point(1, 0.24), c.Point(1, 2)),
)
_ROBOT = c.Robot(
    c.Pose(0, 0, 0),
    0.16,
    c.Limits(0.22, 1, 1),
    c.Limits(0.8, 2, 2),
)
_TARGET = c.Target(
    c.Pose(2, 0, pi / 2),
    0.05,
    c.Marker("0", pi / 2, tau),
    (
        c.Instruction(0, c.Command(0.25, 0)),
        c.Instruction(_TURN, c.Command(-0.25, 0)),
        c.Instruction(2 * _TURN, c.Command(0, 0)),
    ),
)
_SCENARIO = c.Scenario(
    c.Run(0.1, 8, 284),
    c.Scene(c.Grid(c.Point(-4, -4), 80, 80, 0.1), _WALLS, _ROBOT, _TARGET),
    c.Camera(
        c.Pose(0.076, 0, 0),
        c.Optics(2 * atan(16 / 9 * tan(radians(42.5) / 2)), 0.1, 3.5, 35),
        c.Schedule(5, 0),
        c.Schedule(5, 0),
    ),
)


class _Display(Protocol):
    """Select the code schedule for the next trial."""

    def program(self, *, swap: bool) -> None: ...


@final
@dataclass(frozen=True, slots=True)
class _View(_Display):
    """Project delivered evidence with the code displayed at capture."""

    _swap: Event = field(default_factory=Event, init=False)

    @override
    def program(self, *, swap: bool) -> None:
        if swap:
            self._swap.set()
        else:
            self._swap.clear()

    def __call__(self, observation: c.Observation) -> Reading:
        pose = observation()["pose"]
        image: Frame = ()
        for frame in observation()["samples"]()["frames"]:
            time = frame()["stamp"]()["captured"]
            image = time, ()
            for detection in frame()["detections"]:
                changed = self._swap.is_set() and time >= _TURN
                code = 1 if changed else int(detection()["id"])
                point = detection()["position"]
                image = time, (code, point()["x"], point()["y"])
        return (
            observation()["time"],
            (pose()["x"], pose()["y"], pose()["yaw"]),
            observation()["map"]()["cells"],
            image,
        )


@final
@dataclass(frozen=True, slots=True)
class Bend(Plant):
    """Advance the robot by one virtual tick per velocity request."""

    _simulation: Simulation = field(
        default_factory=partial(Simulation, _SCENARIO),
        init=False,
    )
    _view: _View = field(default_factory=_View, init=False)

    @override
    def reset(self, seed: int, *, swap: bool) -> Reading:
        self._view.program(swap=swap)
        return self._view(self._simulation.reset(seed))

    @override
    def step(self, linear: float, angular: float) -> Reading:
        observation = self._simulation.step(c.Command(linear, angular))
        return self._view(observation)

    @override
    def close(self) -> None:
        """Lite owns no external resources."""
