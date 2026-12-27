"""Recorded evidence must stay ordered and private."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from robocell_lite import contracts as c
from robocell_lite.trace import Revisions, Trace, observations, read, write


def trial():
    pose = c.Pose(0.5, 0.5, 0.0)
    target = c.Pose(1.5, 0.5, 0.0)
    point = c.Point(1.5, 0.5)
    grid = c.Grid(c.Point(0, 0), 3, 2, 1)
    limits = c.Limits(1, 2, 3)
    stop = c.Command(0, 0)
    scene = c.Scene(
        grid,
        (c.Wall(c.Point(2.4, 0), c.Point(2.4, 2)),),
        c.Robot(pose, 0.2, limits, limits),
        c.Target(target, 0.1, c.Marker("amber", 3.14, 1), (c.Instruction(0, stop),)),
    )
    camera = c.Camera(
        c.Pose(0, 0, 0), c.Optics(1, 0.1, 3, 1), c.Schedule(2, 0), c.Schedule(1, 0)
    )
    experiment = c.Experiment((c.Dropout(0.5, 1),))
    scenario = c.Scenario(c.Run(0.5, 1.5, 284, experiment), scene, camera)
    events = []
    for time in (0, 0.5, 1, 1.5):
        stamp = c.Stamp(time, time, pose)
        lost = time == 0.5
        frame = c.Frame(stamp, () if lost else (c.Detection("amber", point),))
        scan = c.Scan(stamp, (c.Ray(0, 1.9, "hit"),))
        data = [c.World(pose, target, stop), c.Capture(frame, "visible", lost)]
        if time in (0, 1):
            data.append(c.Capture(scan, "depth"))
        samples = c.Samples((frame,), (scan,) if time in (0, 1) else ())
        data.append(
            c.Observation(time, pose, c.Map(grid, (0, 0, 100, -1, -1, -1)), samples)
        )
        if time == 1.5:
            data.append("finished")
        elif lost:
            path = c.Prediction((point,), (c.Forecast(1, point),), True, False)
            data.extend([stop, c.Diagnostics("Predict", "amber", (path,))])
        else:
            data.extend([stop, c.Diagnostics("Follow", "amber")])
        for item in data:
            events.append(c.Event(time, len(events), item))
    return Trace(scenario, tuple(events), {"name": "wait", "settings": {"speed": 0.0}})


def test_trace_fixture_reproduces_the_recorded_loss():
    saved = read(Path(__file__).parent / "fixtures" / "trace.json")
    assert saved == trial(), "The saved loss diverged from the contract"


def test_revisions_contacts_and_changing_maps_survive_round_trip(tmp_path):
    trace = trial()
    pose = trace.scenario.scene.robot.pose
    contact = c.Contact("wall", 0, pose, False)
    first = trace.events[3].data
    observed = replace(first, map=c.Map(first.map.grid, (-1,) * 6))
    events = list(trace.events)
    events[3] = replace(events[3], data=observed)
    events[5] = c.Event(0.35, 5, contact)
    trace = replace(trace, events=tuple(events), revisions=Revisions("f1ca", "de7b"))
    path = tmp_path / "run.json"
    write(path, trace)
    assert read(path) == trace, "Event data or provenance changed during serialization"


def test_controller_replay_excludes_private_and_future_events(tmp_path):
    trace = trial()
    path = tmp_path / "run.json"
    write(path, trace)
    assert observations(read(path), 0.5) == (
        trace.events[3].data,
        trace.events[8].data,
    ), "Replay exposed privileged data"


def test_unknown_revisions_are_explicit_and_runs_are_byte_stable(tmp_path):
    path = tmp_path / "run.json"
    write(path, trial())
    assert (
        path.read_bytes()
        == (Path(__file__).parent / "fixtures" / "trace.json").read_bytes()
    ), "The recording contained run-specific data"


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
        (("events", 3, "data"), {"hidden": 1}, "data"),
        (("controller", "settings", "speed"), float("inf"), "finite"),
    ],
)
def test_corrupt_evidence_cannot_be_read(tmp_path, keys, value, message):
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


def test_invalid_order_cannot_replace_a_recording(tmp_path):
    path = tmp_path / "run.json"
    trace = trial()
    write(path, trace)
    with pytest.raises(ValueError, match="sequence"):
        write(path, replace(trace, events=trace.events * 2))
    assert read(path) == trace, "A rejected write damaged the original trace"


def test_invalid_replay_time_cannot_reveal_later_events():
    with pytest.raises(ValueError, match="finite"):
        observations(trial(), float("nan"))


def test_repeated_json_fields_cannot_replace_the_version(tmp_path):
    path = tmp_path / "run.json"
    write(path, trial())
    path.write_text('{"version":42,' + path.read_text()[1:])
    with pytest.raises(ValueError, match="version"):
        read(path)


def test_finish_stops_the_event_stream(tmp_path):
    trace = trial()
    events = trace.events + (c.Event(1.5, len(trace.events), c.Command(1, 0)),)
    with pytest.raises(ValueError, match="finished"):
        write(tmp_path / "run.json", replace(trace, events=events))
