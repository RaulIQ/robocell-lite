"""Private offline evaluation, independent of both predictors and motion."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise, starmap
from math import atan2, cos, degrees, dist, inf, pi, sin
from statistics import fmean
from typing import Literal, final

from robocell_lite import contracts as c
from robocell_lite import geometry, metrics, trace

Row = dict[str, str | float | None]
_Decisions = Mapping[float, c.Diagnostics]
_Worlds = Mapping[float, c.World]
_Views = Mapping[float, c.Observation]
_XY = tuple[float, float]
_Path = tuple[c.Point, ...]
_Turn = tuple[float, c.Pose, float, tuple[float, ...]]
_LIMIT = 16
_STEP = 0.1
_OCCUPIED = 100
_EPS = 1e-8


@final
@dataclass(frozen=True, slots=True)
class _Coordinates:
    """Compare planar poses and points without orientation."""

    _axes: tuple[Literal["x"], Literal["y"]]

    def __call__(self, value: c.Point | c.Pose) -> _XY:
        return value()[self._axes[0]], value()[self._axes[1]]


_xy = _Coordinates(("x", "y"))


@final
@dataclass(frozen=True, slots=True)
class _Follow:
    """Count only fresh detections accompanied by accepted tracking."""

    _marker: str

    def __call__(self, events: tuple[c.Event, ...]) -> frozenset[float]:
        seen = {
            event()["time"]
            for event in events
            if c.observation(view := event()["data"])
            for frame in view()["samples"]()["frames"]
            for detection in frame()["detections"]
            if detection()["id"] == self._marker
        }
        accepted = {
            event()["time"]
            for event in events
            if c.diagnostics(action := event()["data"])
            and action()["mode"] == "Follow"
            and action()["id"] == self._marker
        }
        return frozenset(seen & accepted)


@final
@dataclass(frozen=True, slots=True)
class _Retention:
    """Require the full interval including both endpoints at 10 Hz."""

    _accepted: frozenset[float]
    _rate: int

    def __call__(self, start: float) -> Row:
        return {
            f"retained{seconds}": all(
                round(start + offset / self._rate, 1) in self._accepted
                for offset in range(seconds * self._rate + 1)
            )
            for seconds in (1, 2, 3)
        }


@final
@dataclass(frozen=True, slots=True)
class _Return:
    """Identify the first loss and preserve the physical cause behind a mask."""

    _recording: trace.Trace
    _accepted: frozenset[float]

    def __call__(
        self, episodes: tuple[metrics.Episode, ...], contacts: int
    ) -> Row:
        last, lost, fresh, follow = (
            episodes[0].timing() if episodes else (None, None, None, None)
        )
        causes = [
            cause()
            for event in self._recording()["events"]
            if c.capture(cause := event()["data"])
            and c.frame(cause()["sample"])
            and cause()["sample"]()["stamp"]()["delivered"] == lost
        ]
        retained = _Retention(self._accepted, 10)(
            follow if follow is not None else -1
        )
        timely = (
            follow is not None
            and last is not None
            and round(follow - last, 1) <= _LIMIT
        )
        return retained | {
            "last": last,
            "lost": lost,
            "fresh": fresh,
            "follow": follow,
            "reason": causes[0]["reason"] if causes else None,
            "masked": causes[0]["dropout"] if causes else None,
            "delay": round(fresh - lost, 1)
            if fresh is not None and lost is not None
            else None,
            "losses": len(episodes),
            "contacts": contacts,
            "timely": timely,
            "success": timely and retained["retained2"] and not contacts,
            "hidden_travel": sum(episodes[0].travel()[:2])
            if episodes
            else None,
        }


@final
@dataclass(frozen=True, slots=True)
class _Recovery:
    """Measure robot travel and following distance after reacquisition."""

    _distance: float

    def __call__(self, recording: trace.Trace) -> Row:
        episodes, contacts, _ = metrics.score(recording)
        marker = recording()["scenario"]()["scene"]()["target"]()["marker"]()[
            "id"
        ]
        accepted = _Follow(marker)(recording()["events"])
        result = _Return(recording, accepted)(episodes, contacts)
        worlds = _Truth(recording)()
        path = [_xy(w()["robot"]) for w in worlds.values()]
        first = episodes[0].timing()[3] if episodes else None
        errors = [
            abs(dist(_xy(w()["robot"]), _xy(w()["target"])) - self._distance)
            for t, w in worlds.items()
            if first is not None and t >= first and t in accepted
        ]
        return result | {
            "travel": sum(starmap(dist, pairwise(path))),
            "distance_error": fmean(errors) if errors else None,
        }


@final
@dataclass(frozen=True, slots=True)
class _Truth:
    """Index the hidden trajectory by exact tick time."""

    _recording: trace.Trace

    def __call__(self) -> _Worlds:
        return {
            event()["time"]: world
            for event in self._recording()["events"]
            if c.world(world := event()["data"])
        }


recovery = _Recovery(1.0)


@final
@dataclass(frozen=True, slots=True)
class _Probe:
    """Cells with centres in the registered tolerance around a landmark."""

    _grid: c.Grid
    _tolerance: float

    def __call__(self, point: c.Point) -> tuple[int, ...]:
        grid = self._grid()
        try:
            column, row = geometry.cell(self._grid, point)
        except IndexError:
            return ()
        return tuple(
            y * grid["width"] + x
            for y in range(max(row - 2, 0), min(row + 3, grid["height"]))
            for x in range(max(column - 2, 0), min(column + 3, grid["width"]))
            if dist(_xy(geometry.center(self._grid, x, y)), _xy(point))
            <= self._tolerance + _EPS
        )


@final
@dataclass(frozen=True, slots=True)
class _Offset:
    """Place a probe at a signed distance along the desired bearing."""

    _origin: c.Pose

    def __call__(self, angle: float, distance: float) -> c.Point:
        return c.Point(
            self._origin()["x"] + distance * cos(angle),
            self._origin()["y"] + distance * sin(angle),
        )


@final
@dataclass(frozen=True, slots=True)
class _Visibility:
    """Locate independent probes, then read only delivered map cells."""

    _scene: c.Scene
    _views: _Views

    def __call__(self, origin: c.Pose, heading: float) -> tuple[float, ...]:
        walls = self._scene()["walls"]
        front = geometry.cast(origin, origin()["yaw"], 9, walls)
        side = geometry.cast(origin, heading + pi, 9, walls)
        point = _Offset(origin)
        probe = _Probe(self._scene()["grid"], 0.15)
        occupied = (
            probe(point(origin()["yaw"], front)),
            probe(point(heading, -side)),
        )
        free = tuple(
            probe(point(heading, distance))
            for distance in (0.1, 0.2, 0.3, 0.4, side + 0.3)
        )
        return tuple(
            t
            for t, view in self._views.items()
            if all(
                any(view()["map"]()["cells"][i] == _OCCUPIED for i in group)
                for group in occupied
            )
            and all(
                any(view()["map"]()["cells"][i] == 0 for i in group)
                for group in free
            )
        )[:1]


@final
@dataclass(frozen=True, slots=True)
class _Turns:
    """Time the one-second rotations from the private target script."""

    _scene: c.Scene
    _worlds: _Worlds
    _views: _Views

    def __call__(
        self,
    ) -> tuple[tuple[float, c.Pose, float, tuple[float, ...]], ...]:
        visible = _Visibility(self._scene, self._views)
        return tuple(
            (time, origin, heading, visible(origin, heading))
            for move in self._scene()["target"]()["script"]
            if abs(move()["command"]()["angular"]) == pi / 2
            for time in (move()["time"],)
            for origin in (self._worlds[time]()["target"],)
            for heading in (origin()["yaw"] + move()["command"]()["angular"],)
        )


@final
@dataclass(frozen=True, slots=True)
class _Segment:
    """Intersect a rectilinear segment with all covered map cells."""

    _map: c.Map

    def __call__(self, start: c.Point, end: c.Point) -> bool:
        grid = self._map()["grid"]
        locate = _Clipped(grid)
        a, b = locate(start), locate(end)
        x1, x2 = sorted((a[0], b[0]))
        y1, y2 = sorted((a[1], b[1]))
        return any(
            self._map()["cells"][y * grid()["width"] + x] == _OCCUPIED
            for x in range(x1, x2 + 1)
            for y in range(y1, y2 + 1)
        )


@final
@dataclass(frozen=True, slots=True)
class _Crossing:
    """Stop testing the polyline at the current forecast endpoint."""

    _map: c.Map

    def __call__(self, path: _Path, endpoint: c.Point) -> bool:
        crosses = _Segment(self._map)
        blocked = False
        for start, end in pairwise(path):
            leg = c.Wall(start, end)
            if geometry.distance(endpoint, leg) < _EPS:
                blocked = crosses(start, endpoint)
                break
            if crosses(start, end):
                blocked = True
                break
        return blocked


@final
@dataclass(frozen=True, slots=True)
class _Forecast:
    """One method at an exact issue time and absolute target tick."""

    _name: str
    _map: c.Map
    _prediction: c.Prediction

    def __call__(self, time: float, truth: c.Pose) -> Row:
        path = self._prediction()["path"]
        result: Row = {
            "x": None,
            "y": None,
            "error": None,
            "wall": None,
            "validated": self._prediction()["validated"],
        }
        for sample in self._prediction()["forecasts"]:
            if sample()["time"] == time:
                point = sample()["position"]
                result.update(
                    x=point()["x"],
                    y=point()["y"],
                    error=dist(_xy(point), _xy(truth)),
                    wall=_Crossing(self._map)(path, point),
                )
        return {self._name + "_" + k: v for k, v in result.items()}


@final
@dataclass(frozen=True, slots=True)
class _Decision:
    """Only same-ID evidence from this tick can count toward coverage."""

    _marker: str

    def __call__(self, decisions: _Decisions, issue: float) -> c.Prediction:
        action = decisions.get(issue)
        if (
            action
            and action()["id"] == self._marker
            and action()["predictions"]
        ):
            return action()["predictions"][0]
        return c.Prediction((), (), _validated=False, _exhausted=True)


@final
@dataclass(frozen=True, slots=True)
class _Direction:
    """Judge the first proposed elbow without selecting a better successor."""

    _distance: float
    _tolerance: float
    _length: float

    def __call__(
        self,
        prediction: c.Prediction,
        turns: tuple[_Turn, ...],
        last: float,
    ) -> Row:
        turn, origin, heading, _ = turns[-1]
        previous = sum(t > last for t, *_ in turns[:-1])
        path = prediction()["path"][previous:]
        if len(path) < _TRIPLE:
            return {
                "directed": False,
                "corner_error": None,
                "angle_error": None,
                "length": None,
                "valid": False,
            }
        vertex, end = path[1:3]
        delta = (
            atan2(end()["y"] - vertex()["y"], end()["x"] - vertex()["x"])
            - heading
        )
        angle = abs(degrees(atan2(sin(delta), cos(delta))))
        length = dist(_xy(vertex), _xy(end))
        error = dist(_xy(vertex), _xy(origin))
        valid = (
            turn < inf
            and prediction()["validated"]
            and error <= self._distance + _EPS
            and angle <= self._tolerance + _EPS
            and length >= self._length - _EPS
        )
        return {
            "directed": True,
            "corner_error": error,
            "angle_error": angle,
            "length": length,
            "valid": valid,
        }


_TRIPLE = 3
_direction = _Direction(0.25, 15, 0.3)


@final
@dataclass(frozen=True, slots=True)
class _Clipped:
    """Trace CV beyond the map only as far as the nearest grid edge."""

    _grid: c.Grid

    def __call__(self, point: c.Point) -> tuple[int, int]:
        grid = self._grid()
        origin = grid["origin"]()
        x = min(
            max(point()["x"], origin["x"]),
            origin["x"] + (grid["width"] - 0.5) * grid["resolution"],
        )
        y = min(
            max(point()["y"], origin["y"]),
            origin["y"] + (grid["height"] - 0.5) * grid["resolution"],
        )
        return geometry.cell(self._grid, c.Point(x, y))


@final
@dataclass(frozen=True, slots=True)
class _Pair:
    """Record all issues, including missing estimates and secondary horizons."""

    _worlds: _Worlds
    _turn: float
    _fresh: float
    _horizons: tuple[float, ...]

    def __call__(
        self, issue: float, cv: _Forecast, predictive: _Forecast
    ) -> Iterator[Row]:
        for horizon in self._horizons:
            time = round(issue + horizon, 1)
            if time not in self._worlds:
                continue
            truth = self._worlds[time]()["target"]
            eligible = (
                issue < self._turn and self._turn + 1 < time < self._fresh
            )
            yield (
                {
                    "issue": issue,
                    "time": time,
                    "horizon": horizon,
                    "eligible": eligible,
                    "hidden": time < self._fresh,
                    "truth_x": truth()["x"],
                    "truth_y": truth()["y"],
                }
                | cv(time, truth)
                | predictive(time, truth)
            )


@final
@dataclass(frozen=True, slots=True)
class _Issues:
    """Replay each loss against one map history."""

    _methods: tuple[_Decisions, _Decisions]
    _decision: _Decision
    _worlds: _Worlds
    _views: _Views

    def __call__(
        self, episode: metrics.Episode, turns: tuple[_Turn, ...], bounds: _XY
    ) -> Iterator[Row]:
        last, lost, fresh, _ = episode.timing()
        stop = fresh if fresh is not None else inf
        pair = _Pair(self._worlds, turns[-1][0], stop, (0.1, 0.5, 1, 2, 3))
        for issue, view in self._views.items():
            if not (lost <= issue < stop and bounds[0] <= issue < bounds[1]):
                continue
            cv, pred = (
                self._decision(method, issue) for method in self._methods
            )
            judgement = _direction(pred, turns, last)
            linear = _Forecast("cv", view()["map"], cv)
            geometric = _Forecast("predictive", view()["map"], pred)
            for row in pair(issue, linear, geometric):
                yield {
                    "last": last,
                    "lost": lost,
                    "fresh": fresh,
                    **row,
                    **judgement,
                }


@final
@dataclass(frozen=True, slots=True)
class _Common:
    """Estimate paired errors only when both forecasts were issued."""

    _horizon: float
    _step: float

    def __call__(self, rows: Sequence[Row]) -> Row:
        selected = [
            r for r in rows if r["eligible"] and r["horizon"] == self._horizon
        ]
        common = [
            r
            for r in selected
            if r["cv_error"] is not None and r["predictive_error"] is not None
        ]
        times = [float(t) for r in common if (t := r["issue"]) is not None]
        return {
            "opportunities": len(selected),
            "common": len(common),
            "intervals": int(bool(times))
            + sum(b - a > self._step + _EPS for a, b in pairwise(times)),
            "seconds": round(len(common) * self._step, 1),
            **_Error("cv")(selected, common),
            **_Error("predictive")(selected, common),
        }


@final
@dataclass(frozen=True, slots=True)
class _Error:
    """Separate individual method coverage from paired error."""

    _method: str

    def __call__(self, selected: Sequence[Row], common: Sequence[Row]) -> Row:
        key = self._method + "_error"
        count = sum(r[key] is not None for r in selected)
        errors = [float(e) for r in common if (e := r[key]) is not None]
        return {
            key: fmean(errors) if errors else None,
            self._method + "_count": count,
            self._method + "_missing": len(selected) - count,
            self._method + "_coverage": count / len(selected)
            if selected
            else None,
            self._method + "_walls": sum(
                bool(r[self._method + "_wall"]) for r in selected
            ),
        }


@final
@dataclass(frozen=True, slots=True)
class _Evidence:
    """Keep the first hypothesis, corrections and abstentions separate."""

    _turn: _Turn

    def __call__(self, rows: Sequence[Row]) -> Row:
        turn, _, _, visible = self._turn
        decisions = [r for r in rows if r["horizon"] == _STEP]
        directed = [r for r in decisions if r["directed"]]
        first = directed[0]["issue"] if directed else None
        correct = bool(directed and directed[0]["valid"])
        corrected = [r["issue"] for r in directed if r["valid"] and not correct]
        early = bool(visible and visible[0] < turn)
        lead = (
            round(turn - float(first), 1)
            if turn < inf and first is not None
            else None
        )
        return {
            "turn": turn if turn < inf else None,
            "end": turn + 1 if turn < inf else None,
            "available": visible[0] if visible else None,
            "early": early,
            "first": first,
            "correct": correct,
            "corrected": corrected[0] if corrected else None,
            "lead": lead,
            "anticipated": early and correct and lead is not None and lead > 0,
            "wrong": sum(not r["valid"] for r in directed),
            "refusals": len(decisions) - len(directed),
        }


@final
@dataclass(frozen=True, slots=True)
class _Assessment:
    """Partition chain evidence halfway between successive turns."""

    _turns: tuple[_Turn, ...]
    _issues: _Issues
    _episodes: tuple[metrics.Episode, ...]

    def __call__(self) -> tuple[Row, list[Row]]:
        rows: list[Row] = []
        summary: Row = {}
        edges = [
            0.0,
            *((a[0] + b[0]) / 2 for a, b in pairwise(self._turns)),
            inf,
        ]
        for index, turn in enumerate(self._turns):
            bounds = edges[index], edges[index + 1]
            block = [
                dict(r, bend=index + 1)
                for episode in self._episodes
                for r in self._issues(episode, self._turns[: index + 1], bounds)
            ]
            rows.extend(block)
            result = _Evidence(turn)(block) | _Common(3, 0.1)(block)
            suffix = f"_{index + 1}" if index else ""
            summary.update(
                {key + suffix: value for key, value in result.items()}
            )
        return summary, rows


@final
@dataclass(frozen=True, slots=True)
class _Comparison:
    """Evaluate simultaneous forecasts and retain matched timing evidence."""

    _straight: _Turn

    def __call__(
        self, recording: trace.Trace, cv: _Decisions, predictive: _Decisions
    ) -> tuple[Row, list[Row]]:
        scene = recording()["scenario"]()["scene"]
        worlds = _Truth(recording)()
        views = {
            event()["time"]: view
            for event in recording()["events"]
            if c.observation(view := event()["data"])
        }
        turns = _Turns(scene, worlds, views)() or (self._straight,)
        decision = _Decision(scene()["target"]()["marker"]()["id"])
        issues = _Issues((cv, predictive), decision, worlds, views)
        episodes = metrics.score(recording)[0]
        summary, rows = _Assessment(turns, issues, episodes)()
        timing = episodes[0].timing() if episodes else (None, None, None, None)
        return summary | {
            "last": timing[0],
            "lost": timing[1],
            "fresh": timing[2],
        }, rows


forecasts = _Comparison((inf, c.Pose(0, 0, 0), 0, ()))
