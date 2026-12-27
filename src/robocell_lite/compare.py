"""Compare paired v1 recordings using the protocol in docs/transfer.md."""

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from math import hypot, sqrt
from pathlib import Path
from statistics import fmean, stdev
from typing import Protocol, final, override

from robocell_lite import clock, metrics, records, trace
from robocell_lite import contracts as c

_Row = dict[str, object]
_Fields = Mapping[str, object]
_Policy = tuple[str, str]
_Identity = tuple[_Policy, str, str]
_Design = tuple[c.Scenario, str, str]
_Group = tuple[str, str, str]
_State = tuple[set[c.Scenario], dict[str, _Design]]
_Sides = tuple[_Row, _Row]
_Source = tuple[trace.Trace, Path]
_Views = tuple[tuple[float, int, c.Observation], ...]
_Actions = tuple[c.Command, ...]
_CONTACT_EPSILON = 1e-12
_COMMAND_EPSILON = 1e-9
_ROBOT = 0.2
_TARGET = 0.1
_VISIBILITY = 0.05
_MAP = 0.05
_COSTS = ("cpu_s", "wall_s", "peak_bytes")
_SIDES = ("lite", "robocell")
_MISMATCH = "Scenarios, seeds, controller settings or revisions differ"
_DUPLICATE = "A pair cannot compare duplicate recordings"
_ALIAS = "A pair cannot use the same file twice"
_UNCHECKED = "No matching command check"
_HOST = "Expected complete process tree and host"
_REVISION = "controller_revision"
_LABELS = ("verdict", "contacts", "recovery")
_ERRORS = (OSError, ValueError, TypeError, KeyError, ArithmeticError)


@final
@dataclass(frozen=True, slots=True)
class _Object:
    """Require a JSON object at a named manifest boundary."""

    _name: str

    def __call__(self, value: object) -> _Row:
        match value:
            case {**entries}:
                return {records.text(k): v for k, v in entries.items()}
        message = f"Expected an object for {self._name}"
        raise ValueError(message)


@final
@dataclass(frozen=True, slots=True)
class _Entries:
    """Require a nonempty array of command checks or trial pairs."""

    _message: str

    def __call__(self, value: object) -> list[object]:
        match value:
            case [*entries] if entries:
                return entries
        raise ValueError(self._message)


@final
@dataclass(frozen=True, slots=True)
class _PolicyKey:
    """Identify a controller independently of parameter ordering."""

    _side: _Fields

    def __call__(self) -> _Policy:
        return (
            json.dumps(self._side["controller"], sort_keys=True),
            records.text(self._side[_REVISION]),
        )


@final
@dataclass(frozen=True, slots=True)
class _Provenance:
    """Bind the policy to both simulator revisions."""

    _row: _Fields

    def __call__(self) -> _Identity:
        lite, full = (_Object(s)(self._row[s]) for s in _SIDES)
        return (
            _PolicyKey(lite)(),
            records.text(lite["revision"]),
            records.text(full["revision"]),
        )


class _Log(Protocol):
    """Select time-ordered evidence without exposing truth to the policy."""

    def views(self) -> _Views: ...
    def commands(self) -> _Actions: ...
    def worlds(self) -> Iterator[c.World]: ...
    def contacts(self) -> Iterator[tuple[float, c.Contact]]: ...


@final
@dataclass(frozen=True, slots=True)
class _Stream(_Log):
    """Extract aligned observations, decisions and evaluator events."""

    _events: tuple[c.Event, ...]

    @override
    def views(self) -> _Views:
        return tuple(
            (e()["time"], e()["sequence"], data)
            for e in self._events
            if c.observation(data := e()["data"])
        )

    @override
    def commands(self) -> _Actions:
        views = self.views()
        actions = [
            (e()["time"], e()["sequence"], data)
            for e in self._events
            if c.command(data := e()["data"])
        ]
        if len(actions) != len(views) - 1 or any(
            t != stamp or sequence <= index
            for (t, sequence, _), (stamp, index, _) in zip(
                actions,
                views[:-1],
                strict=True,
            )
        ):
            message = "Missing or mistimed commands"
            raise ValueError(message)
        return tuple(action for _, _, action in actions)

    @override
    def worlds(self) -> Iterator[c.World]:
        return (data for e in self._events if c.world(data := e()["data"]))

    @override
    def contacts(self) -> Iterator[tuple[float, c.Contact]]:
        for event in self._events:
            data = event()["data"]
            if not c.contact(data):
                continue
            if not data()["repeated"]:
                yield event()["time"], data


@final
@dataclass(frozen=True, slots=True)
class _Timeline:
    """Check all deliveries and the finish event against the virtual clock."""

    _trace: trace.Trace

    def __call__(self, views: _Views) -> None:
        scenario = self._trace()["scenario"]
        ticks = clock.reset(scenario()["run"], scenario()["camera"])[0]
        for (time, _, _), tick in zip(views, ticks, strict=True):
            if time != tick[0]:
                message = "Observation outside the tick grid"
                raise ValueError(message)
        last = self._trace()["events"][-1]
        if (
            last()["data"] != "finished"
            or last()["time"] != scenario()["run"]()["duration"]
        ):
            message = "Missing or mistimed finish"
            raise ValueError(message)


@final
@dataclass(frozen=True, slots=True)
class _Preflight:
    """Demand the same public observations and numerically equal requests."""

    _lite: _Log
    _full: _Log

    def __call__(self, layouts: set[c.Scenario], layout: c.Scenario) -> None:
        views = zip(self._lite.views(), self._full.views(), strict=True)
        if any((t, a) != (s, b) for (t, _, a), (s, _, b) in views):
            message = "Controller inputs differ during preflight"
            raise ValueError(message)
        commands = zip(
            self._lite.commands(),
            self._full.commands(),
            strict=True,
        )
        for a, b in commands:
            error = max(
                abs(a()["linear"] - b()["linear"]),
                abs(a()["angular"] - b()["angular"]),
            )
            if error > _COMMAND_EPSILON:
                message = "Commands differ during preflight"
                raise ValueError(message)
        layouts.add(layout)


@final
@dataclass(frozen=True, slots=True)
class _Visibility:
    """Distinguish a missing frame from a delivered miss."""

    _marker: str

    def __call__(self, view: c.Observation) -> tuple[bool, ...]:
        return tuple(
            any(d()["id"] == self._marker for d in frame()["detections"])
            for frame in view()["samples"]()["frames"]
        )


@final
@dataclass(frozen=True, slots=True)
class _Disagreement:
    """Measure disagreement between the two delivered streams."""

    _visible: _Visibility

    def __call__(self, lite: _Log, full: _Log) -> tuple[float, float]:
        visibility = []
        gaps = []
        views = zip(lite.views(), full.views(), strict=True)
        for (_, _, a), (_, _, b) in views:
            visibility.append(self._visible(a) != self._visible(b))
            difference = a()["map"]()["cells"].count(-1) - b()["map"]()[
                "cells"
            ].count(-1)
            gaps.append(abs(difference) / len(a()["map"]()["cells"]))
        return fmean(visibility), max(gaps)


@final
@dataclass(frozen=True, slots=True)
class _Misses:
    """Match each contact onset once within one simulation step."""

    _step: float

    def __call__(self, lite: _Log, full: _Log) -> int:
        contacts = list(lite.contacts())
        missed = 0
        for time, other in full.contacts():
            match = next(
                (
                    pair
                    for pair in contacts
                    if pair[1]()["body"] == other()["body"]
                    and pair[1]()["index"] == other()["index"]
                    and abs(pair[0] - time) <= self._step + _CONTACT_EPSILON
                ),
                (),
            )
            if match:
                contacts.remove(match)
            else:
                missed += 1
        return missed


@final
@dataclass(frozen=True, slots=True)
class _Deviation:
    """Compute planar root mean square error for each body."""

    _lite: _Log
    _full: _Log

    def __call__(self) -> tuple[float, float]:
        robot = []
        target = []
        worlds = zip(self._lite.worlds(), self._full.worlds(), strict=True)
        for a, b in worlds:
            r, s = a()["robot"], b()["robot"]
            t, u = a()["target"], b()["target"]
            robot.append(hypot(r()["x"] - s()["x"], r()["y"] - s()["y"]) ** 2)
            target.append(hypot(t()["x"] - u()["x"], t()["y"] - u()["y"]) ** 2)
        return sqrt(fmean(robot)), sqrt(fmean(target))


@final
@dataclass(frozen=True, slots=True)
class _Measures:
    """Apply the preregistered limits to a closed-loop pair."""

    _lite: _Log
    _full: _Log
    _scene: c.Scenario

    def __call__(self, lite: _Fields, full: _Fields) -> _Row:
        visible = _Visibility(
            self._scene()["scene"]()["target"]()["marker"]()["id"]
        )
        robot, target = _Deviation(self._lite, self._full)()
        visibility, gap = _Disagreement(visible)(self._lite, self._full)
        missed = _Misses(self._scene()["run"]()["step"])(self._lite, self._full)
        equal = all(lite[key] == full[key] for key in _LABELS)
        return {
            "robot_rmse_m": robot,
            "target_rmse_m": target,
            "visibility_disagreement": visibility,
            "map_gap": gap,
            "missed_contacts": missed,
            "within_tolerances": all(
                (
                    robot <= _ROBOT,
                    target <= _TARGET,
                    visibility <= _VISIBILITY,
                    gap <= _MAP,
                    not missed,
                    equal,
                )
            ),
        }


@final
@dataclass(frozen=True, slots=True)
class _Cost:
    """Normalize positive tree measurements to a simulated minute."""

    _duration: float

    def __call__(self, sample: _Fields) -> dict[str, float]:
        host = records.text(sample["host"])
        if sample["scope"] != "tree" or not host.strip():
            raise ValueError(_HOST)
        values = {}
        for key in _COSTS:
            value = records.number(sample[key])
            if value <= 0:
                message = f"Expected positive {key}"
                raise ValueError(message)
            values[key] = value
            values[key + "_per_min"] = records.number(
                value * 60 / self._duration,
            )
        return values


@final
@dataclass(frozen=True, slots=True)
class _Resources:
    """Report ratios only for measurements on a common host."""

    _cost: _Cost

    def __call__(self, resources: _Fields, row: _Row, sides: _Sides) -> None:
        left, right = (_Object(s)(resources[s]) for s in _SIDES)
        if left["host"] != right["host"]:
            message = "Resource measurements need the same host"
            raise ValueError(message)
        row["host"] = left["host"]
        lite = self._cost(left)
        sides[0].update(lite)
        full = self._cost(right)
        sides[1].update(full)
        for key in _COSTS:
            row[key + "_ratio"] = records.number(full[key] / lite[key])


@final
@dataclass(frozen=True, slots=True)
class _Outcomes:
    """Classify each loss using the evaluator's measured follow distance."""

    _report: metrics.Report

    def __call__(self) -> list[str]:
        return [
            "unresolved"
            if e.timing()[2] is None
            else "detected"
            if e.timing()[3] is None
            else "predictive"
            if e.travel()[0] > 0
            else "observation"
            for e in self._report[0]
        ]


@final
@dataclass(frozen=True, slots=True)
class _Result:
    """Retain a trial's available scores even when it fails validation."""

    _trace: trace.Trace

    def __call__(self, data: _Row) -> None:
        result = metrics.score(self._trace)
        data.update(
            contacts=result[1],
            verdict=result[2],
            recovery=_Outcomes(result)(),
        )
        if result[2] == "invalid":
            message = "Invalid trial"
            raise ValueError(message)


@final
@dataclass(frozen=True, slots=True)
class _Revisions:
    """Prevent unversioned or synthetic runs from validating live trials."""

    _synthetic: bool

    def __call__(self, revisions: trace.Revisions) -> None:
        for value in (revisions()["controller"], revisions()["simulator"]):
            if value.strip() in {"", "unknown"}:
                message = "Missing source revision"
                raise ValueError(message)
            if not self._synthetic and value.startswith("synthetic"):
                message = "Synthetic revisions cannot be used as live evidence"
                raise ValueError(message)


@final
@dataclass(frozen=True, slots=True)
class _Recording:
    """Collect all valid evidence from one side of an attempted pair."""

    _root: Path
    _revisions: _Revisions
    _trial: bool

    def __call__(
        self,
        pair: object,
        side: str,
    ) -> tuple[_Source | tuple[()], _Row]:
        data: _Row = {}
        try:
            name = records.text(_Object("pair")(pair)[side])
            data["path"] = name
            path = self._root / name
            recording = trace.read(path)
            _Evidence(recording, self._trial, self._revisions)(data)
        except _ERRORS as error:
            data["error"] = str(error)
            return (), data
        return (recording, path), data


@final
@dataclass(frozen=True, slots=True)
class _Evidence:
    """Validate trial provenance and command order after reading a trace."""

    _trace: trace.Trace
    _trial: bool
    _revisions: _Revisions

    def __call__(self, data: _Row) -> None:
        data.update(
            seed=self._trace()["scenario"]()["run"]()["seed"],
            controller=self._trace()["controller"],
            revision=self._trace()["revisions"]()["simulator"],
            controller_revision=self._trace()["revisions"]()["controller"],
        )
        if self._trial:
            _Result(self._trace)(data)
        self._revisions(self._trace()["revisions"])
        stream = _Stream(self._trace()["events"])
        if not self._trial:
            _Timeline(self._trace)(stream.views())
        count = len(stream.commands())
        if not self._trial:
            data.update(observations=count + 1, commands=count)


@final
@dataclass(frozen=True, slots=True)
class _DesignCheck:
    """Reject self-comparisons and changed settings before measuring."""

    _lite: trace.Trace
    _full: trace.Trace

    def __call__(self, paths: tuple[Path, Path], sides: _Sides) -> _Design:
        if paths[0].samefile(paths[1]):
            raise ValueError(_ALIAS)
        if self._lite == self._full:
            raise ValueError(_DUPLICATE)
        first, second = (_PolicyKey(side)() for side in sides)
        scene = self._lite()["scenario"]
        if scene != self._full()["scenario"] or first != second:
            raise ValueError(_MISMATCH)
        layout = replace(scene, _run=replace(scene()["run"], _seed=0))
        return (
            layout,
            self._lite()["revisions"]()["simulator"],
            self._full()["revisions"]()["simulator"],
        )


@final
@dataclass(frozen=True, slots=True)
class _Approval:
    """Enforce calibration, provenance and case consistency for trials."""

    _synthetic: bool
    _approved: frozenset[_Identity]

    def __call__(
        self,
        row: _Row,
        design: _Design,
        state: _State,
    ) -> str:
        layouts, cases = state
        if not self._synthetic and design[0] in layouts:
            message = "Live evaluation cannot reuse a preflight scenario"
            raise ValueError(message)
        case = records.text(row["case"])
        if _Provenance(row)() not in self._approved:
            raise ValueError(_UNCHECKED)
        if cases.get(case, design) != design:
            message = "A case cannot mix scenarios or simulator revisions"
            raise ValueError(message)
        return case


@final
@dataclass(frozen=True, slots=True)
class _Evaluation:
    """Compare calibration commands or measure two held-out trajectories."""

    _trial: bool
    _approval: _Approval
    _entry: object
    _sources: tuple[_Source, _Source]

    def __call__(self, state: _State, row: _Row, sides: _Sides) -> None:
        (lite, path), (full, other) = self._sources
        a, b = _Stream(lite()["events"]), _Stream(full()["events"])
        try:
            design = _DesignCheck(lite, full)((path, other), sides)
            if self._trial:
                _Measurement(
                    self._approval,
                    _Object("pair")(self._entry),
                    design,
                    _Measures(a, b, lite()["scenario"]),
                )(row, sides, state)
            else:
                _Preflight(a, b)(state[0], design[0])
        except _ERRORS as error:
            row["error"] = str(error)


@final
@dataclass(frozen=True, slots=True)
class _Measurement:
    """Record a case only after all of its measurements are valid."""

    _approval: _Approval
    _entry: _Fields
    _design: _Design
    _measures: _Measures

    def __call__(self, row: _Row, sides: _Sides, state: _State) -> None:
        case = self._approval(row, self._design, state)
        row.update(self._measures(*sides))
        resources = self._entry.get("resources")
        if resources is not None:
            sample = _Object("resources")(resources)
            _Resources(_Cost(self._design[0]()["run"]()["duration"]))(
                sample, row, sides
            )
        state[1][case] = self._design


@final
@dataclass(frozen=True, slots=True)
class _Pair:
    """Preserve both independent recording attempts and any pair failure."""

    _read: _Recording
    _trial: bool
    _approval: _Approval

    def __call__(self, pair: object, state: _State) -> _Row:
        row: _Row = {}
        match pair:
            case {"case": label}:
                row["case"] = label
        (left, lite), (right, full) = (self._read(pair, s) for s in _SIDES)
        row.update(lite=lite, robocell=full)
        if left and right:
            _Evaluation(self._trial, self._approval, pair, (left, right))(
                state,
                row,
                (lite, full),
            )
        else:
            row["error"] = "Incomplete or invalid recording"
        return row


@final
@dataclass(frozen=True, slots=True)
class _Groups:
    """Group accepted trials without inflating the sample with reused seeds."""

    _rows: Sequence[_Row]

    def __call__(self) -> dict[_Group, list[_Row]]:
        groups: defaultdict[_Group, list[_Row]] = defaultdict(list)
        seen = set()
        for row in (item for item in self._rows if "error" not in item):
            lite = _Object("lite")(row["lite"])
            key = records.text(row["case"]), *_PolicyKey(lite)()
            sample = key, lite["seed"]
            if sample in seen:
                row["error"] = "Repeated case, policy and seed"
            else:
                seen.add(sample)
                groups[key].append(row)
        return groups


@final
@dataclass(frozen=True, slots=True)
class _Statistics:
    """Summarize only measurements present in each trial."""

    _trials: Sequence[_Row]

    def __call__(self, item: _Row) -> None:
        for key in (
            "robot_rmse_m",
            "target_rmse_m",
            "visibility_disagreement",
            "map_gap",
            "cpu_s_ratio",
            "wall_s_ratio",
            "peak_bytes_ratio",
        ):
            values = [records.number(t[key]) for t in self._trials if key in t]
            if values:
                item[key] = {
                    "n": len(values),
                    "mean": fmean(values),
                    "sd": stdev(values) if len(values) > 1 else None,
                }


@final
@dataclass(frozen=True, slots=True)
class _Summary:
    """Compute pass fractions only for fully scored cases."""

    _trials: Sequence[_Row]

    def __call__(self, key: _Group) -> _Row:
        case, policy, revision = key
        item: _Row = {
            "case": case,
            "controller": json.loads(policy),
            "controller_revision": revision,
            "n": len(self._trials),
        }
        _Statistics(self._trials)(item)
        sides = {s: [_Object(s)(t[s]) for t in self._trials] for s in _SIDES}
        seeds = (records.integer(t["seed"]) for t in sides["lite"])
        item["seeds"] = sorted(seeds)
        if all(
            t["verdict"] in {"pass", "fail"}
            for trials in sides.values()
            for t in trials
        ):
            for side, trials in sides.items():
                item[side] = fmean(t["verdict"] == "pass" for t in trials)
        return item


@final
@dataclass(frozen=True, slots=True)
class _Ranking:
    """Check that changing simulator preserves a pair of policy rankings."""

    _first: _Fields
    _second: _Fields

    def __call__(self) -> _Row:
        row: _Row = {"case": self._first["case"]}
        if self._first[_REVISION] != self._second[_REVISION]:
            row["error"] = "Unequal controller revisions"
        elif self._first["seeds"] != self._second["seeds"]:
            row["error"] = "Unequal paired seeds"
        else:
            row["controllers"] = [
                self._first["controller"],
                self._second["controller"],
            ]
            for side in _SIDES:
                left, right = (
                    records.number(self._first[side]),
                    records.number(self._second[side]),
                )
                row[side] = (left > right) - (left < right)
            row["changed"] = row["lite"] != row["robocell"]
        return row


@final
@dataclass(frozen=True, slots=True)
class _Trials:
    """Require successful calibration before aggregating any trial."""

    _root: Path
    _synthetic: bool
    _entries: Sequence[object]

    def __call__(self, state: _State, checks: Sequence[_Row]) -> _Row:
        approved = (
            frozenset()
            if any("error" in row for row in checks)
            else frozenset(_Provenance(row)() for row in checks)
        )
        read = _Recording(self._root, _Revisions(self._synthetic), _trial=True)
        pair = _Pair(
            read,
            _trial=True,
            _approval=_Approval(self._synthetic, approved),
        )
        rows = [pair(entry, state) for entry in self._entries]
        groups = _Groups(rows)()
        summary = [_Summary(trials)(key) for key, trials in groups.items()]
        rankings = [
            _Ranking(a, b)()
            for a, b in combinations(summary, 2)
            if a["case"] == b["case"] and "lite" in a and "lite" in b
        ]
        return {"trials": rows, "summary": summary, "rankings": rankings}


_CHECKS = _Entries("Expected a nonempty list of command checks")
_TRIALS = _Entries("Expected command checks and trial pairs")


@final
@dataclass(frozen=True, slots=True)
class _Checks:
    """Validate the calibration entries before accepting trial data."""

    _root: Path
    _synthetic: bool

    def __call__(
        self,
        data: _Fields,
        state: _State,
        *,
        preflight: bool,
    ) -> list[_Row]:
        entries = _CHECKS(data["checks"])
        if preflight and data.get("trials", []) != []:
            message = "Standalone preflight cannot include trials"
            raise ValueError(message)
        read = _Recording(self._root, _Revisions(self._synthetic), _trial=False)
        pair = _Pair(
            read,
            _trial=False,
            _approval=_Approval(self._synthetic, frozenset()),
        )
        return [pair(entry, state) for entry in entries]


@final
@dataclass(frozen=True, slots=True)
class _Report:
    """Retain all attempted comparisons, including invalid runs."""

    _read: Callable[[Path], object]

    def __call__(self, path: Path, *, preflight: bool = False) -> _Row:
        data = _Object("manifest")(self._read(path))
        synthetic = records.flag(data["synthetic"])
        state: _State = set(), {}
        checks = _Checks(path.parent, synthetic)(
            data,
            state,
            preflight=preflight,
        )
        result: _Row = {"synthetic": synthetic, "checks": checks}
        if not preflight:
            trials = _TRIALS(data["trials"])
            comparison = _Trials(path.parent, synthetic, trials)
            result.update(comparison(state, checks))
        return result


report = _Report(records.read)


@final
@dataclass(frozen=True, slots=True)
class _Failures:
    """Identify rejected command checks, trials and policy rankings."""

    _report: _Fields

    def __call__(self) -> bool:
        for key in ("checks", "trials", "rankings"):
            match self._report.get(key):
                case [*rows] if any("error" in _Object(key)(r) for r in rows):
                    return True
        return False


def main() -> int:
    """Compare the supplied manifest and print the complete JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="compare commands without trials",
    )
    args = parser.parse_args()
    try:
        result = report(args.manifest, preflight=args.preflight)
        sys.stdout.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    return int(_Failures(result)())


if __name__ == "__main__":
    raise SystemExit(main())
