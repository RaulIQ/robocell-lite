"""One observation-only pursuit policy with paired forecast ablations."""

from contextvars import Context, ContextVar
from dataclasses import dataclass, field
from math import atan2, cos, floor, hypot, remainder, sin, tau
from typing import final, override

from robocell_lite import contracts as c

from examples.predictive.geometry import predict

_History = tuple[tuple[float, c.Point], ...]
_Loss = tuple[c.Map, ...]
_Sweep = tuple[float, ...]
_Memory = tuple[_History, _Loss, _Sweep]
_STATE: ContextVar[_Memory] = ContextVar("pursuit")
_LIMIT = 0.22
_GUARD = 0.20 + _LIMIT * 0.1 + _LIMIT**2 / (2 * 2)
_TIMEOUT = 16
_ALIGNMENT = 0.45
_STANDOFF = 0.40
_STOP = c.Command(0, 0)
_WAIT = c.Action(_STOP, c.Diagnostics("Wait", "blue"))


@final
@dataclass(frozen=True, slots=True)
class _Range:
    """Distance from an observed position in metres."""

    _origin: c.Pose | c.Point

    def __call__(self, point: c.Point) -> float:
        origin, goal = self._origin(), point()
        return hypot(goal["x"] - origin["x"], goal["y"] - origin["y"])


@final
@dataclass(frozen=True, slots=True)
class _Clearance:
    """Reject occupied cells in stopping reach and unseen space ahead."""

    _map: c.Map
    _pose: c.Pose

    def __call__(self) -> bool:
        grid = self._map()["grid"]()
        pose, origin = self._pose(), grid["origin"]()
        step = grid["resolution"]
        x = pose["x"] - origin["x"]
        y = pose["y"] - origin["y"]
        return all(
            _Cell(self._map, pose["yaw"])(i, j, (x, y))
            for i in range(
                floor((x - _GUARD) / step), floor((x + _GUARD) / step) + 1
            )
            for j in range(
                floor((y - _GUARD) / step), floor((y + _GUARD) / step) + 1
            )
        )


@final
@dataclass(frozen=True, slots=True)
class _Cell:
    """Measure distance to the nearest point of each closed grid box."""

    _map: c.Map
    _yaw: float

    def __call__(self, i: int, j: int, position: tuple[float, float]) -> bool:
        grid = self._map()["grid"]()
        if not (0 <= i < grid["width"] and 0 <= j < grid["height"]):
            return False
        value = self._map()["cells"][j * grid["width"] + i]
        step = grid["resolution"]
        dx = (i + 0.5) * step - position[0]
        dy = (j + 0.5) * step - position[1]
        distance = hypot(max(0, abs(dx) - step / 2), max(0, abs(dy) - step / 2))
        rear = dx * cos(self._yaw) + dy * sin(self._yaw) <= 0
        return not value or distance > _GUARD or (value < 0 and rear)


@final
@dataclass(frozen=True, slots=True)
class _Steering:
    """Aim along the delivered trail with a bounded forward speed."""

    _view: c.Observation
    _lookahead: float = 0.3

    def __call__(self, trail: tuple[c.Point, ...], speed: float) -> c.Command:
        pose = self._view()["pose"]
        distance = _Range(pose)
        nearest = min(trail, key=distance)
        ahead = trail[trail.index(nearest) + 1 :]
        goal = next(
            (p for p in ahead if distance(p) >= self._lookahead), trail[-1]
        )
        bearing = atan2(goal()["y"] - pose()["y"], goal()["x"] - pose()["x"])
        error = remainder(bearing - pose()["yaw"], tau)
        safe = (
            abs(error) <= _ALIGNMENT and _Clearance(self._view()["map"], pose)()
        )
        return c.Command(
            min(_LIMIT, max(0, speed)) if safe else 0,
            max(-1, min(1, 3 * error)),
        )


@final
@dataclass(frozen=True, slots=True)
class _Track:
    """Retain capture order and the map delivered at the first missed frame."""

    _view: c.Observation

    def __call__(self, memory: _Memory) -> _Memory:
        history, loss, sweep = memory
        for frame in self._view()["samples"]()["frames"]:
            stamp = frame()["stamp"]()["captured"]
            if history and stamp <= history[-1][0]:
                continue
            sightings = tuple(
                (stamp, d()["position"])
                for d in frame()["detections"]
                if d()["id"] == "blue"
            )
            if sightings:
                history, loss, sweep = (*history, sightings[0]), (), ()
            elif history and not loss:
                loss = (self._view()["map"],)
        return history, loss, sweep


@final
@dataclass(frozen=True, slots=True)
class _Follow:
    """Maintain a one-metre gap with observed target speed feedforward."""

    _view: c.Observation

    def __call__(self, history: _History) -> c.Action:
        time, last = history[-1]
        speed = 0.0
        if len(history) > 1:
            stamp, previous = history[-2]
            speed = _Range(previous)(last) / (time - stamp)
        gap = _Range(self._view()["pose"])(last) - 1
        command = _Steering(self._view)(
            tuple(p for _, p in history), speed + gap
        )
        return c.Action(command, c.Diagnostics("Follow", "blue"))


@final
@dataclass(frozen=True, slots=True)
class _Recovery:
    """Use one supported waypoint or approach the end of the mapped path."""

    _view: c.Observation
    _variant: str

    def __call__(self, history: _History, prediction: c.Prediction) -> c.Action:
        data = prediction()
        estimates = data["forecasts"]
        route = data["path"] or (history[-1][1],)
        if not estimates and self._variant == "passive":
            return c.Action(_STOP, c.Diagnostics("Wait", "blue", (prediction,)))
        goal = estimates[0]()["position"] if estimates else route[-1]
        distance = _Range(self._view()["pose"])(goal)
        trail = tuple(p for _, p in history) + route[1:-1] + (goal,)
        command = _Steering(self._view)(trail, distance - _STANDOFF)
        mode = "Predict" if estimates else "Approach"
        return c.Action(command, c.Diagnostics(mode, "blue", (prediction,)))


@final
@dataclass(frozen=True, slots=True)
class _LossResponse:
    """Reconsider each delivered map, latching a single scan at a fork."""

    _view: c.Observation
    _variant: str

    def __call__(self, memory: _Memory) -> tuple[c.Action, _Sweep]:
        history, loss, sweep = memory
        grid = loss[0] if self._variant == "frozen" else self._view()["map"]
        times = tuple(
            round(self._view()["time"] + h, 8) for h in (0.1, 0.5, 1, 2, 3)
        )
        prediction, state = predict(
            (history[-2], history[-1]),
            grid,
            times,
            geometric=self._variant != "cv",
        )
        if state == "fork" or sweep:
            yaw = self._view()["pose"]()["yaw"]
            sweep = sweep or (yaw,)
            moving = yaw - sweep[0] < tau - 0.125
            mode = "Scan" if moving else "Wait"
            return c.Action(
                c.Command(0, int(moving)),
                c.Diagnostics(
                    mode, "blue", (prediction,) if self._variant == "cv" else ()
                ),
            ), sweep
        return _Recovery(self._view, self._variant)(history, prediction), sweep


@final
@dataclass(frozen=True, slots=True)
class _Advance:
    """Test reachability by driving straight until the guard brakes."""

    _view: c.Observation

    def __call__(self, history: _History) -> c.Action:
        pose = self._view()["pose"]
        safe = _Clearance(self._view()["map"], pose)()
        last = history[-1][1]
        stationary = len(history) == 1 or history[-2][1] == last
        speed = (
            min(_LIMIT, max(0, _Range(pose)(last) - _STANDOFF))
            if stationary
            else _LIMIT
        )
        return c.Action(
            c.Command(speed if safe else 0, 0), c.Diagnostics("Advance", "blue")
        )


@final
@dataclass(frozen=True, slots=True)
class _Search:
    """Bound blind travel and support stationary and straight controls."""

    _view: c.Observation
    _variant: str

    def __call__(self, memory: _Memory) -> tuple[c.Action, _Sweep]:
        history, _, sweep = memory
        decision = _WAIT
        if self._view()["time"] - history[-1][0] < _TIMEOUT:
            if self._variant == "advance":
                decision = _Advance(self._view)(history)
            elif self._variant != "wait" and len(history) > 1:
                decision, sweep = _LossResponse(self._view, self._variant)(
                    memory
                )
        return decision, sweep


@final
@dataclass(frozen=True, slots=True)
class Pursuit(c.Policy):
    """Keep immutable trial snapshots in an isolated policy context."""

    _variant: str
    _context: Context = field(default_factory=Context, init=False)

    @override
    def reset(self) -> None:
        self._context.run(_STATE.set, ((), (), ()))

    @override
    def step(self, observation: c.Observation) -> c.Action:
        memory = _Track(observation)(self._context[_STATE])
        history, loss, sweep = memory
        decision = _WAIT
        if loss:
            decision, sweep = _Search(observation, self._variant)(memory)
        elif history:
            decision = _Follow(observation)(history)
        self._context.run(_STATE.set, (history, loss, sweep))
        return decision
