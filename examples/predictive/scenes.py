"""Private scene splits derived from the version 1 pilot bend."""

from dataclasses import dataclass
from itertools import pairwise, product
from math import pi
from pathlib import Path
from typing import TYPE_CHECKING, final

from robocell_lite import contracts as c
from robocell_lite import records, scenario

if TYPE_CHECKING:
    from collections.abc import Callable

_Cases = dict[str, c.Scenario]
_XY = tuple[float, float]
_QUARTER = pi / 2


@final
@dataclass(frozen=True, slots=True)
class _Layout:
    """Close the perimeter and leave time for a complete recovery window."""

    _base: c.Scenario
    _vertices: tuple[_XY, ...]
    _yaw: float

    def __call__(
        self, script: tuple[c.Instruction, ...], bends: tuple[c.Bend, ...]
    ) -> c.Scenario:
        vertices = (*self._vertices, self._vertices[0])
        settings = records.wire(self._base)
        settings["run"]["duration"] = script[-1]()["time"] + 20
        settings["run"]["experiment"]["bends"] = tuple(map(records.wire, bends))
        scene = settings["scene"]
        scene["walls"] = tuple(
            records.wire(c.Wall(c.Point(*a), c.Point(*b)))
            for a, b in pairwise(vertices)
        )
        scene["robot"]["pose"]["yaw"] = self._yaw
        scene["robot"]["linear"]["speed"] = 0.22
        scene["target"]["script"] = tuple(map(records.wire, script))
        return records.scenario(settings)


@final
@dataclass(frozen=True, slots=True)
class _Gap:
    """Vary only the camera mask in a matched comparison."""

    _duration: float

    def __call__(self, base: c.Scenario, *starts: float) -> c.Scenario:
        settings = records.wire(base)
        settings["run"]["experiment"]["dropouts"] = [
            {"start": start, "end": start + self._duration} for start in starts
        ]
        return records.scenario(settings)


@final
@dataclass(frozen=True, slots=True)
class _Bend:
    """Rectilinear corridor with independently varied entry and exit."""

    _base: c.Scenario
    _dimensions: tuple[float, float, float]
    _motion: tuple[float, float, float]

    def __call__(self, name: str) -> _Cases:
        x, entry, width = self._dimensions
        speed, distance, yaw = self._motion
        side = 1 if distance > 0 else -1
        high, far, near = side * entry / 2, x + width / 2, x - width / 2
        end = side * 4
        layout = _Layout(
            self._base,
            (
                (-1, -high),
                (far, -high),
                (far, end),
                (near, end),
                (near, high),
                (-1, high),
            ),
            yaw,
        )
        return _Variants(layout, speed, distance)(name, x, width)


@final
@dataclass(frozen=True, slots=True)
class _Variants:
    """Same target speed before and after a one-second turn."""

    _layout: _Layout
    _speed: float
    _distance: float

    def __call__(self, name: str, x: float, width: float) -> _Cases:
        turn = round((x - 1) / self._speed, 1)
        stop = round(turn + 1 + abs(self._distance) / self._speed, 1)
        side = 1 if self._distance > 0 else -1
        gate = c.Bend(
            c.Pose(x, 1.5 * side, _QUARTER * side),
            width,
            c.Point(x, 1.9 * side),
        )
        script = (
            c.Instruction(0, c.Command(self._speed, 0)),
            c.Instruction(turn, c.Command(0, _QUARTER * side)),
            c.Instruction(turn + 1, c.Command(self._speed, 0)),
            c.Instruction(stop, c.Command(0, 0)),
        )
        full = self._layout(script, (gate,))
        return {
            name + "_clear": full,
            name + "_lead0.5": _Gap(5)(full, turn - 0.5),
            name + "_lead1": _Gap(5)(full, turn - 1),
        }


@final
@dataclass(frozen=True, slots=True)
class _Pilot:
    """Pilot matrix, translated grids and an occluding inner lip."""

    _base: c.Scenario

    def __call__(self) -> _Cases:
        cases = _Bend(self._base, (6.6, 0.9, 1.2), (0.4, 2.4, 0))("late")
        for width, speed in product((1.2, 2.0), (0.2, 0.4)):
            bend = _Bend(self._base, (5, width, 2), (speed, 2.4, 0))
            cases.update(bend(f"w{width}_v{speed:.2f}"))
        name = "w1.2_v0.20_lead0.5"
        for label, offset in (("_plus", 0.001), ("_minus", -0.001)):
            settings = records.wire(cases[name])
            settings["scene"]["grid"]["origin"] = {
                "x": -1.5 + offset,
                "y": -3.5 + offset,
            }
            cases[name + label] = records.scenario(settings)
        layout = _Layout(
            self._base,
            ((-1, -0.6), (6, -0.6), (6, 4), (4.7, 4), (4.7, 0.3), (-1, 0.3)),
            0,
        )
        return cases | {
            "lip_clear": _Variants(layout, 0.2, 2.4)("lip", 5, 1.3)["lip_clear"]
        }


@final
@dataclass(frozen=True, slots=True)
class _Controls:
    """Indistinguishable stop and fork pairs plus a visible reversal."""

    _base: c.Scenario

    def __call__(self) -> _Cases:
        advance = c.Instruction(0, c.Command(0.2, 0))
        reverse = (
            advance,
            c.Instruction(20, c.Command(0, pi)),
            c.Instruction(21, c.Command(0.2, 0)),
            c.Instruction(21.5, c.Command(0, 0)),
        )
        cases: _Cases = {}
        for name, end, stop in (
            ("straight", 9, 32),
            ("stop", 9, 20),
            ("dead", 5.5, 20),
            ("reverse", 5.5, 20),
        ):
            layout = _Layout(
                self._base, ((-1, -0.7), (end, -0.7), (end, 0.7), (-1, 0.7)), 0
            )
            script = (advance, c.Instruction(stop, c.Command(0, 0)))
            full = layout(reverse if name == "reverse" else script, ())
            cases[name + "_clear"] = full
            cases[name] = (
                _Gap(0.5)(full, 21.4)
                if name == "reverse"
                else _Gap(3)(full, 19.5)
            )
        return cases


@final
@dataclass(frozen=True, slots=True)
class _Holdout:
    """New corner locations, widths, lengths and starting headings."""

    _base: c.Scenario

    def __call__(self) -> _Cases:
        challenge = _Controls(self._base)()
        for name, dimensions, motion in (
            ("left1", (4.4, 1.4, 1.8), (0.2, 2.6, 0.12)),
            ("left2", (5.8, 0.9, 1.6), (0.4, 2.8, -0.18)),
            ("right1", (4.8, 1.6, 2.2), (0.2, -2.8, -0.1)),
            ("right2", (5.4, 1.0, 1.4), (0.4, -2.0, 0.16)),
        ):
            challenge.update(_Bend(self._base, dimensions, motion)(name))
        fork = _Layout(
            self._base,
            (
                (-1, -0.6),
                (4, -0.6),
                (4, -3.3),
                (6, -3.3),
                (6, 4),
                (4, 4),
                (4, 0.6),
                (-1, 0.6),
            ),
            0,
        )
        for name, length in (("fork_left", 2.4), ("fork_right", -2.4)):
            cases = _Variants(fork, 0.2, length)(name, 5, 2)
            challenge[name] = cases[name + "_lead1"]
            challenge[name + "_clear"] = cases[name + "_clear"]
        return challenge


@final
@dataclass(frozen=True, slots=True)
class _Chain:
    """A second independent mask at the exit of a dogleg."""

    _base: c.Scenario

    def __call__(self) -> _Cases:
        layout = _Layout(
            self._base,
            (
                (-1, -0.8),
                (4.8, -0.8),
                (4.8, 2.2),
                (8, 2.2),
                (8, 3.8),
                (3.2, 3.8),
                (3.2, 0.8),
                (-1, 0.8),
            ),
            0,
        )
        full = layout(
            (
                c.Instruction(0, c.Command(0.2, 0)),
                c.Instruction(15, c.Command(0, _QUARTER)),
                c.Instruction(16, c.Command(0.2, 0)),
                c.Instruction(31, c.Command(0, -_QUARTER)),
                c.Instruction(32, c.Command(0.2, 0)),
                c.Instruction(44, c.Command(0, 0)),
            ),
            (
                c.Bend(c.Pose(4, 1.5, _QUARTER), 1.6, c.Point(4, 1.9)),
                c.Bend(c.Pose(5.5, 3, 0), 1.6, c.Point(5.9, 3)),
            ),
        )
        return {"two_clear": full, "two_lead1": _Gap(5)(full, 14, 30)}


@final
@dataclass(frozen=True, slots=True)
class _Split:
    """Resolve a single experimental split without running a controller."""

    _template: Path

    def __call__(self, split: str) -> _Cases:
        base = scenario.load(self._template)
        cases: dict[str, Callable[[], _Cases]] = {
            "dev": _Pilot(base),
            "holdout": _Holdout(base),
            "chain": _Chain(base),
        }
        return cases[split]()


scenes = _Split(Path(__file__).resolve().parents[2] / "scenarios/bend.yaml")
