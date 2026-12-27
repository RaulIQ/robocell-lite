"""Recorded evidence must stay ordered and private."""

import json
from collections.abc import Iterator
from dataclasses import replace
from itertools import count
from math import pi
from pathlib import Path

import pytest
from hamcrest import assert_that, equal_to

from robocell_lite import contracts as c
from robocell_lite import evidence, records
from robocell_lite.trace import Revisions, Trace, observations, read, write


def scene() -> c.Scene:
    limits = c.Limits(1, 2, 3)
    target = c.Target(
        c.Pose(1.5, 0.5, 0.0),
        0.1,
        c.Marker("amber", round(pi, 2), 1),
        (c.Instruction(0, c.Command(0, 0)),),
    )
    return c.Scene(
        c.Grid(c.Point(0, 0), 3, 2, 1),
        (c.Wall(c.Point(2.4, 0), c.Point(2.4, 2)),),
        c.Robot(c.Pose(0.5, 0.5, 0.0), 0.2, limits, limits),
        target,
    )


def deliveries(
    world: c.Scene,
    time: float,
    tick: int,
) -> Iterator[c.Observation | c.Capture]:
    stamp = c.Stamp(time, time, world()["robot"]()["pose"])
    detection = c.Detection("amber", c.Point(1.5, 0.5))
    frame = c.Frame(stamp, () if tick == 1 else (detection,))
    yield c.Capture(frame, "visible", _dropout=tick == 1)
    scans: tuple[c.Scan, ...] = ()
    if tick in {0, 2}:
        scans = (c.Scan(stamp, (c.Ray(0, 1.9, "hit"),)),)
        yield c.Capture(scans[0], "depth")
    yield c.Observation(
        time,
        world()["robot"]()["pose"],
        c.Map(world()["grid"], (0, 0, 100, -1, -1, -1)),
        c.Samples((frame,), scans),
    )


def diagnostics(tick: int) -> c.Diagnostics:
    if tick != 1:
        return c.Diagnostics("Follow", "amber")
    point = c.Point(1.5, 0.5)
    path = c.Prediction(
        (point,),
        (c.Forecast(1, point),),
        _validated=True,
        _exhausted=False,
    )
    return c.Diagnostics("Predict", "amber", (path,))


def history(world: c.Scene) -> Iterator[c.Event]:
    sequence = count()
    stop = c.Command(0, 0)
    for tick, time in enumerate((0, 0.5, 1, 1.5)):
        truth = c.World(world()["robot"]()["pose"], world()["target"]()["pose"], stop)
        yield c.Event(time, next(sequence), truth)
        for sample in deliveries(world, time, tick):
            yield c.Event(time, next(sequence), sample)
        if tick == 3:
            yield c.Event(time, next(sequence), "finished")
        else:
            yield c.Event(time, next(sequence), stop)
            yield c.Event(time, next(sequence), diagnostics(tick))


def trial() -> Trace:
    camera = c.Camera(
        c.Pose(0, 0, 0),
        c.Optics(1, 0.1, 3, 1),
        c.Schedule(2, 0),
        c.Schedule(1, 0),
    )
    experiment = c.Experiment((c.Dropout(0.5, 1),))
    scenario = c.Scenario(c.Run(0.5, 1.5, 284, experiment), scene(), camera)
    return Trace(
        scenario,
        tuple(history(scenario()["scene"])),
        {"name": "wait", "settings": {"speed": 0.0}},
    )


def test_trace_fixture_reproduces_the_recorded_loss() -> None:
    saved = read(Path(__file__).parent / "fixtures" / "trace.json")
    assert_that(
        saved,
        equal_to(trial()),
        "The saved loss did not match the contract",
    )


def changed(trace: Trace) -> Trace:
    first = observations(trace, until=0)[0]
    observed = replace(first, _map=c.Map(first()["map"]()["grid"], (-1,) * 6))
    events = list(trace()["events"])
    events[3] = replace(events[3], _data=observed)
    contact = c.Contact("wall", 0, first()["pose"], _repeated=False)
    events[5] = c.Event(0.35, 5, contact)
    return replace(
        trace,
        _events=tuple(events),
        _revisions=Revisions("f1ca", "de7b"),
    )


def test_revisions_contacts_and_changing_maps_survive_round_trip(
    tmp_path: Path,
) -> None:
    trace = changed(trial())
    path = tmp_path / "run.json"
    write(path, trace)
    assert_that(
        read(path),
        equal_to(trace),
        "The trace did not preserve event data or revisions",
    )


def test_controller_replay_excludes_private_and_future_events(
    tmp_path: Path,
) -> None:
    trace = trial()
    path = tmp_path / "run.json"
    write(path, trace)
    assert_that(
        observations(read(path), 0.5),
        equal_to((trace()["events"][3]()["data"], trace()["events"][8]()["data"])),
        "Replay did not return exactly the two public deliveries",
    )


def test_unknown_revisions_are_explicit_and_runs_are_byte_stable(
    tmp_path: Path,
) -> None:
    path = tmp_path / "run.json"
    write(path, trial())
    fixture = Path(__file__).parent / "fixtures" / "trace.json"
    assert_that(
        path.read_bytes(),
        equal_to(fixture.read_bytes()),
        "The recording did not retain the original bytes",
    )


@pytest.mark.parametrize(
    ("keys", "value", "message"),
    [
        (("version",), 2, "version"),
        (("scenario", "version"), 5, "version"),
        (("scenario", "run", "seed"), True, "seed"),
        (("scenario", "scene", "robot", "radius"), "big", "radius"),
        (("events", 0, "version"), 7, "version"),
        (("events", 1, "sequence"), 0, "sequence"),
        (("events", 8, "time"), 0.4, "time"),
        (("events", 3, "data", "observation", "time"), 1, "time"),
        (
            (
                "events",
                3,
                "data",
                "observation",
                "samples",
                "frames",
                0,
                "stamp",
                "delivered",
            ),
            1,
            "deliver",
        ),
        (("events", 3, "data", "observation", "pose"), {"target": 7}, "pose"),
        (("events", 3, "data", "observation", "map"), "?x", "map"),
        (("events", 3, "data", "observation", "map"), "=", "map"),
        (("events", 3, "data"), {"hidden": 1}, "data"),
        (("controller", "settings", "speed"), float("inf"), "finite"),
    ],
)
def test_corrupt_evidence_cannot_be_read(
    tmp_path: Path,
    keys: tuple[str | int, ...],
    value: object,
    message: str,
) -> None:
    path = tmp_path / "run.json"
    write(path, trial())
    raw = json.loads(path.read_text())
    field = raw
    for key in keys[:-1]:
        field = field[key]
    field[keys[-1]] = value
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=message):
        read(path)


def test_invalid_order_cannot_replace_a_recording(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    trace = trial()
    write(path, trace)
    with pytest.raises(ValueError, match="sequence"):
        write(path, replace(trace, _events=trace()["events"] * 2))
    assert_that(
        read(path),
        equal_to(trace),
        "The rejected write did not preserve the original trace",
    )


def test_invalid_replay_time_cannot_reveal_later_events() -> None:
    with pytest.raises(ValueError, match="finite"):
        observations(trial(), float("nan"))


def test_repeated_json_fields_cannot_replace_the_version(
    tmp_path: Path,
) -> None:
    path = tmp_path / "run.json"
    write(path, trial())
    path.write_text('{"version":42,' + path.read_text()[1:])
    with pytest.raises(ValueError, match="version"):
        read(path)


def test_finish_stops_the_event_stream(tmp_path: Path) -> None:
    trace = trial()
    events = (*trace()["events"], c.Event(1.5, len(trace()["events"]), c.Command(1, 0)))
    with pytest.raises(ValueError, match="finished"):
        write(tmp_path / "run.json", replace(trace, _events=events))


def test_a_boolean_cell_cannot_replace_a_recording(tmp_path: Path) -> None:
    trace = trial()
    path = tmp_path / "run.json"
    write(path, trace)
    view = observations(trace, until=0)[0]
    occupancy = replace(view()["map"], _cells=(False, *view()["map"]()["cells"][1:]))
    event = replace(trace()["events"][3], _data=replace(view, _map=occupancy))
    events = (*trace()["events"][:3], event, *trace()["events"][4:])
    with pytest.raises(ValueError, match="map cell"):
        write(path, replace(trace, _events=events))
    assert_that(
        read(path),
        equal_to(trace),
        "The original recording did not survive rejection",
    )


def test_uncompressed_replay_frame_preserves_measurements() -> None:
    view = observations(trial(), until=0)[0]
    assert_that(
        evidence.observation(json.loads(json.dumps(records.wire(view)))),
        equal_to(view),
        "The replay exchange did not preserve the delivered observation",
    )
