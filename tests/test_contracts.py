"""Policy and event contracts without robotics middleware."""

from dataclasses import FrozenInstanceError, replace
from typing import final

import pytest
from hamcrest import assert_that, equal_to
from robocell_core import contracts as core

from robocell_lite.contracts import (
    Capture,
    Command,
    Detection,
    Event,
    Frame,
    Grid,
    Map,
    Observation,
    Point,
    Policy,
    Pose,
    Samples,
    Stamp,
    World,
)
from robocell_lite.records import wire


@final
class Approach:
    """Advance only on fresh detections."""

    def reset(self) -> None:
        pass

    def step(self, observation: Observation) -> Command:
        for sample in observation()["samples"]()["frames"]:
            if sample()["detections"]:
                return Command(0.31, 0.0)
        return Command(0.0, 0.0)


def snapshot(*frames: Frame) -> Observation:
    grid = Grid(Point(-1.3, 0.4), 2, 1, 0.25)
    return Observation(2.4, Pose(-1.2, 0.5, 0.7), Map(grid, (-1, 0)), Samples(frames))


def test_controller_can_act_on_a_delivered_measurement():
    policy: Policy = Approach()
    policy.reset()
    frame = Frame(
        Stamp(2.2, 2.4, Pose(-1.1, 0.6, 0.8)),
        (Detection("blue", Point(-0.9, 0.6)),),
    )
    assert policy.step(snapshot(frame)) == Command(0.31, 0.0), "Detection was ignored"


def test_public_snapshot_contains_only_estimates_map_and_samples():
    assert wire(snapshot()) == {
        "time": 2.4,
        "pose": {"x": -1.2, "y": 0.5, "yaw": 0.7},
        "map": {
            "grid": {
                "origin": {"x": -1.3, "y": 0.4},
                "width": 2,
                "height": 1,
                "resolution": 0.25,
            },
            "cells": (-1, 0),
        },
        "samples": {"frames": (), "scans": ()},
    }, "Private scenario or world data leaked into the observation"


def test_missing_detection_is_distinct_from_no_delivered_frame():
    frame = Frame(Stamp(2.2, 2.4, Pose(-1.1, 0.6, 0.8)), ())
    assert snapshot(frame) != snapshot(), "A missed detection disappeared"


def test_a_retained_pose_cannot_move_the_robot():
    world = World(snapshot()()["pose"], Pose(2.1, 3.2, 0.4), Command(0.0, 0.0))
    observation = replace(snapshot(), _pose=world()["robot"])
    with pytest.raises(FrozenInstanceError):
        observation()["pose"]._x = 7.8
    assert world()["robot"]()["x"] == -1.2, "A controller moved the robot"


def test_a_retained_map_cannot_change_observed_cells():
    observation = snapshot()
    with pytest.raises(TypeError):
        observation()["map"]()["cells"][1] = 100
    assert observation()["map"]()["cells"] == (-1, 0), "A controller overwrote the map"


def test_capture_and_delivery_keep_their_own_timestamps():
    frame = Frame(Stamp(2.2, 2.4, Pose(-1.1, 0.6, 0.8)), ())
    capture = Event(2.2, 4, Capture(frame, "occluded"))
    delivery = Event(2.4, 5, snapshot(frame))
    assert (
        capture()["version"],
        capture()["time"],
        delivery()["data"]()["samples"]()["frames"][0]()["stamp"]()["delivered"],
    ) == (1, 2.2, 2.4), "Event version or latency was lost"


def test_event_kind_cannot_change_the_recorded_schema() -> None:
    command = Command(0.13, -0.07)
    assert (command.kind(), command()) == (
        "command",
        {"linear": 0.13, "angular": -0.07},
    ), "Event dispatch did not preserve the v1 command fields"


def test_a_core_policy_can_compare_a_lite_snapshot_without_conversion() -> None:
    grid = core.Grid(core.Point(-1.3, 0.4), 2, 1, 0.25)
    assert_that(
        snapshot(),
        equal_to(
            core.Observation(
                2.4,
                core.Pose(-1.2, 0.5, 0.7),
                core.Map(grid, (-1, 0)),
                core.Samples(()),
            )
        ),
        "Lite did not deliver the shared observation",
    )
