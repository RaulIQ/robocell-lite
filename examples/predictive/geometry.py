"""Orthogonal corridor inference from a delivered occupancy snapshot."""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise, product
from typing import Protocol, final

from robocell_lite.contracts import Forecast, Grid, Map, Point, Prediction
from robocell_lite.geometry import cell, center

_Sample = tuple[float, Point]
_History = tuple[_Sample, _Sample]
_Path = tuple[complex, ...]
_Axis = tuple[int, int]


class _Rule(Protocol):
    """Estimate a path and positions at absolute times from two sightings."""

    def __call__(
        self,
        history: _History,
        grid: Map,
        times: tuple[float, ...],
        *,
        geometric: bool,
    ) -> tuple[Prediction, str]: ...


@final
@dataclass(frozen=True, slots=True)
class _Plane:
    """Quarter turns in the plane are multiplication by i."""

    _point: type[Point]

    def __call__(self, value: complex) -> Point:
        return self._point(value.real, value.imag)


@final
@dataclass(frozen=True, slots=True)
class _Section:
    """Access cells by signed offsets along and across the current heading."""

    _map: Map
    _origin: _Axis
    _heading: _Axis

    def __call__(self, forward: int, left: int) -> int:
        dx, dy = self._heading
        column = self._origin[0] + dx * forward - dy * left
        row = self._origin[1] + dy * forward + dx * left
        grid = self._map()["grid"]()
        if 0 <= column < grid["width"] and 0 <= row < grid["height"]:
            return self._map()["cells"][row * grid["width"] + column]
        return -1


@final
@dataclass(frozen=True, slots=True)
class _Edge:
    """First cell without free evidence along an axis."""

    _section: _Section

    def __call__(self, origin: int, direction: _Axis) -> int:
        index = 0
        while (
            self._section(origin + index * direction[0], index * direction[1])
            == 0
        ):
            index += 1
        return index


@final
@dataclass(frozen=True, slots=True)
class _Opening:
    """Identify the last observed side wall before the frontal obstruction."""

    _section: _Section
    _front: int
    _scale: float

    def __call__(self, sign: int) -> _Axis:
        along = range(self._front - 1, self._front - round(4 / self._scale), -1)
        across = range(round(0.3 / self._scale), round(1.5 / self._scale))
        for index, height in product(along, across):
            if self._section(index, sign * height) == _OCCUPIED:
                return index, height
        return self._front, 0


@final
@dataclass(frozen=True, slots=True)
class _Exit:
    """A centred continuation must cross the former side wall in known space."""

    _section: _Section
    _front: int
    _scale: float

    def __call__(self, side: int, wall: _Axis) -> _Axis:
        index = (self._front + wall[0] + 1) // 2
        extent = _Edge(self._section)(index, (0, side))
        if (
            0 < index < self._front
            and (self._front - wall[0]) * self._scale >= _WIDTH
            and (extent - 1 - wall[1]) * self._scale >= _DEPTH
        ):
            return index, side
        return 0, 0


@final
@dataclass(frozen=True, slots=True)
class _Junction:
    """Reject forks and require a physical barrier opposite a unique exit."""

    _section: _Section
    _front: int
    _scale: float

    def __call__(self) -> tuple[int, int, str]:
        walls = _Opening(self._section, self._front, self._scale)
        opening = _Exit(self._section, self._front, self._scale)
        candidates = tuple(
            elbow
            for sign in (-1, 1)
            if (elbow := opening(sign, walls(sign)))[1]
        )
        if len(candidates) == 1:
            return _Choice(self._section, self._scale)(*candidates[0])
        return self._front - 1, 0, "fork" if candidates else "blocked"


@final
@dataclass(frozen=True, slots=True)
class _Choice:
    """A missing opposite boundary cannot disambiguate a possible fork."""

    _section: _Section
    _scale: float

    def __call__(self, index: int, side: int) -> tuple[int, int, str]:
        blocked = any(
            self._section(index + delta, -side * height) == _OCCUPIED
            for delta in (-1, 0, 1)
            for height in range(1, round(1.5 / self._scale))
        )
        return (index, side, "bend") if blocked else (index, 0, "unknown")


@final
@dataclass(frozen=True, slots=True)
class _Leg:
    """Follow a verified straight segment before considering either exit."""

    _map: Map

    def __call__(
        self, start: complex, heading: complex
    ) -> tuple[complex, int, str]:
        grid = self._map()["grid"]
        try:
            address = cell(grid, _point(start))
        except IndexError:
            return start, 0, "unknown"
        section = _Section(
            self._map,
            address,
            (round(heading.real), round(heading.imag)),
        )
        front = _Edge(section)(0, (1, 0))
        length, side, state = max(0, front - 1), 0, "straight"
        if section(front, 0) == _OCCUPIED and front:
            length, side, state = _Junction(
                section, front, grid()["resolution"]
            )()
        shift = _Shift(grid, address)(start, heading) if length else 0
        return (
            start + (length * grid()["resolution"] + shift) * heading,
            side,
            state,
        )


@final
@dataclass(frozen=True, slots=True)
class _Shift:
    """Align path endpoints with cell centres across successive estimates."""

    _grid: Grid
    _address: _Axis

    def __call__(self, start: complex, heading: complex) -> float:
        point = center(self._grid, *self._address)()
        offset = complex(point["x"], point["y"]) - start
        return (offset / heading).real


@final
@dataclass(frozen=True, slots=True)
class _Route:
    """Reconstruct up to four observed elbows from the same capture origin."""

    _legs: int

    def __call__(
        self, grid: Map, start: complex, heading: complex
    ) -> tuple[_Path, str]:
        path = [start]
        for _ in range(self._legs):
            end, side, state = _Leg(grid)(path[-1], heading)
            if end != path[-1]:
                path.append(end)
            if not side:
                break
            heading *= side * 1j
        directed = len(path) > _PAIR and state != "fork"
        return tuple(path), "bend" if directed else state


@final
@dataclass(frozen=True, slots=True)
class _Travel:
    """Interpolate arc length with one dwell per completed leg before a turn."""

    _path: _Path
    _speed: float
    _dwell: float

    def __call__(self, elapsed: float) -> Iterator[complex]:
        for start, end in pairwise(self._path):
            duration = abs(end - start) / self._speed
            if elapsed <= duration + _EPSILON:
                yield start + (end - start) * min(1.0, elapsed / duration)
                return
            elapsed = max(0.0, elapsed - duration - self._dwell)


@final
@dataclass(frozen=True, slots=True)
class _Motion:
    """Extrapolate the last two measurements taken at distinct capture times."""

    _history: _History

    def __call__(self) -> tuple[complex, complex]:
        (previous, a), (last, b) = self._history
        start = complex(b()["x"], b()["y"])
        return start, (start - complex(a()["x"], a()["y"])) / (last - previous)


@final
@dataclass(frozen=True, slots=True)
class _Estimate:
    """Keep extrapolated coordinates separate from validated map evidence."""

    _route: _Route
    _dwell: float

    def __call__(
        self,
        history: _History,
        grid: Map,
        times: tuple[float, ...],
        *,
        geometric: bool,
    ) -> tuple[Prediction, str]:
        start, velocity = _Motion(history)()
        last = history[1][0]
        state = "straight"
        supported = (
            abs(velocity) >= _EPSILON
            and min(abs(velocity.real), abs(velocity.imag)) <= _EPSILON
        )
        if supported:
            heading = complex(
                round(velocity.real / abs(velocity)),
                round(velocity.imag / abs(velocity)),
            )
            path, state = self._route(grid, start, heading)
        if supported and geometric:
            travel = _Travel(path, abs(velocity), self._dwell)
            forecasts = tuple(
                Forecast(time, _point(position))
                for time in times
                for position in travel(time - last)
            )
            return Prediction(
                tuple(map(_point, path)),
                forecasts,
                len(path) > 1,
                not forecasts,
            ), state
        return _Linear(start, velocity, last)(
            times
        ), "fork" if state == "fork" else "straight"


@final
@dataclass(frozen=True, slots=True)
class _Linear:
    """Reference extrapolation without any map constraints."""

    _start: complex
    _velocity: complex
    _last: float

    def __call__(self, times: tuple[float, ...]) -> Prediction:
        forecasts = tuple(
            Forecast(
                time, _point(self._start + self._velocity * (time - self._last))
            )
            for time in times
        )
        return Prediction(
            (_point(self._start), forecasts[-1]()["position"]),
            forecasts,
            _validated=False,
            _exhausted=False,
        )


_OCCUPIED = 100
_WIDTH = 0.8
_DEPTH = 0.3
_PAIR = 2
_EPSILON = 1e-10
_point = _Plane(Point)
predict: _Rule = _Estimate(_Route(5), 1.0)
