"""Append south and east legs to the preregistered dogleg."""

from dataclasses import dataclass
from math import pi
from typing import final

from robocell_lite import contracts as c
from robocell_lite import records

from examples.predictive.scenes import _Gap, _Layout, scenes

_QUARTER = pi / 2
_FOUR = 4


@final
@dataclass(frozen=True, slots=True)
class _Route:
    """Continue the two original bends without changing the prior controls."""

    _count: int

    def __call__(self, base: c.Scenario) -> c.Scenario:
        middle = (
            ((6.4, -0.8), (11.2, -0.8), (11.2, 0.8), (8, 0.8))
            if self._count == _FOUR
            else ((6.4, -1), (8, -1))
        )
        layout = _Layout(
            base,
            (
                (-1, -0.8),
                (4.8, -0.8),
                (4.8, 2.2),
                (6.4, 2.2),
                *middle,
                (8, 3.8),
                (3.2, 3.8),
                (3.2, 0.8),
                (-1, 0.8),
            ),
            0,
        )
        script = base()["scene"]()["target"]()["script"]
        moves = (
            c.Instruction(48, c.Command(0, -_QUARTER)),
            c.Instruction(49, c.Command(0.2, 0)),
            c.Instruction(64, c.Command(0, _QUARTER)),
            c.Instruction(65, c.Command(0.2, 0)),
        )
        stop = c.Instruction(
            77 if self._count == _FOUR else 61, c.Command(0, 0)
        )
        bends = (
            *base()["run"]()["experiment"]()["bends"],
            c.Bend(c.Pose(7.2, 1.5, -_QUARTER), 1.6, c.Point(7.2, 1.1)),
            c.Bend(c.Pose(8.7, 0, 0), 1.6, c.Point(9.1, 0)),
        )
        return layout(
            (*script[:-1], *moves[: 2 * (self._count - 2)], stop),
            bends[: self._count],
        )


@final
@dataclass(frozen=True, slots=True)
class _Extension:
    """Generate an unmasked and matched masked run on a wider grid."""

    _gap: _Gap

    def __call__(self, count: int) -> dict[str, c.Scenario]:
        name = {3: "three", 4: "four"}[count]
        settings = records.wire(scenes("chain")["two_clear"])
        settings["scene"]["grid"]["width"] = 140
        clear = _Route(count)(records.scenario(settings))
        return {
            name + "_clear": clear,
            name + "_lead1": self._gap(clear, *(14, 30, 47, 63)[:count]),
        }


extension = _Extension(_Gap(5))
