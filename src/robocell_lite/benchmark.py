"""Private fixture checks independent of a controller's decisions."""

from dataclasses import dataclass, replace
from typing import final

from robocell_lite import clock, collision, motion
from robocell_lite.contracts import Command, Scenario

_CONTACT = "Invalid target path touching a wall at {:g} s"


@final
@dataclass(frozen=True, slots=True)
class _Route:
    """Check the target against walls using its own footprint."""

    _scenario: Scenario
    _stationary: motion.Motion

    def __call__(self) -> None:
        scene, run = self._scenario()["scene"], self._scenario()["run"]
        route = replace(
            scene,
            _robot=replace(
                scene()["robot"], _radius=scene()["target"]()["radius"]
            ),
            _target=replace(scene()["target"], _radius=0),
        )
        pose = scene()["target"]()["pose"]
        for tick in clock.reset(run, self._scenario()["camera"])[0]:
            if tick[2]:
                return
            move = motion.script(scene()["target"], pose, tick[0])
            state, elapsed, contacts = collision.sweep(
                route, (move, self._stationary), run()["step"]
            )()
            if contacts:
                raise ValueError(_CONTACT.format(tick[0] + elapsed))
            pose = state()["robot"]


@final
@dataclass(frozen=True, slots=True)
class _Clearance:
    """Reject overlapping spawns and target paths intersecting walls."""

    _zero: Command

    def __call__(self, scenario: Scenario) -> None:
        scene = scenario()["scene"]
        robot = motion.Motion(
            scene()["robot"]()["pose"], self._zero, self._zero
        )
        target = motion.Motion(
            scene()["target"]()["pose"], self._zero, self._zero
        )
        if collision.sweep(
            scene, (robot, target), scenario()["run"]()["step"]
        )()[2]:
            message = "Invalid robot spawn touching a wall or target"
            raise ValueError(message)
        _Route(scenario, target)()


clearance = _Clearance(Command(0, 0))
