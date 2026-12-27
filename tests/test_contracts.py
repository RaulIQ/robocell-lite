"""Controller and event contracts without robotics middleware."""

import json
from dataclasses import FrozenInstanceError, asdict, dataclass, replace
from pathlib import Path
from typing import final, override

import pytest
from hamcrest import assert_that, equal_to, is_not

from robocell_lite.contracts import (
    Capture,
    Command,
    Controller,
    Detection,
    Event,
    Frame,
    Grid,
    Map,
    Marker,
    Observation,
    Point,
    Pose,
    Samples,
    Stamp,
    World,
)
from robocell_lite.scenario import load
from robocell_lite.simulation import Simulation, run_trial


@final
@dataclass(frozen=True, slots=True)
class Approach(Controller):
    """Advance only on fresh detections."""

    _speed: float

    @override
    def reset(self) -> None:
        pass

    @override
    def step(self, observation: Observation) -> Command:
        for sample in observation.samples.frames:
            if sample.detections:
                return Command(self._speed, 0.0)
        return Command(0.0, 0.0)


def snapshot(*frames: Frame) -> Observation:
    grid = Grid(Point(-1.3, 0.4), 2, 1, 0.25)
    return Observation(
        2.4,
        Pose(-1.2, 0.5, 0.7),
        Map(grid, (-1, 0)),
        Samples(frames),
    )


def test_controller_can_act_on_a_delivered_measurement() -> None:
    policy: Controller = Approach(0.31)
    policy.reset()
    frame = Frame(
        Stamp(2.2, 2.4, Pose(-1.1, 0.6, 0.8)),
        (Detection("blue", Point(-0.9, 0.6)),),
    )
    assert_that(
        policy.step(snapshot(frame)),
        equal_to(Command(0.31, 0.0)),
        "The controller did not respond to a detection",
    )


def test_public_snapshot_contains_only_estimates_map_and_samples() -> None:
    expected = {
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
    }
    assert_that(
        asdict(snapshot()),
        equal_to(expected),
        "The observation did not contain exactly the public fields",
    )


def test_missing_detection_is_distinct_from_no_delivered_frame() -> None:
    frame = Frame(Stamp(2.2, 2.4, Pose(-1.1, 0.6, 0.8)), ())
    assert_that(
        snapshot(frame),
        is_not(equal_to(snapshot())),
        "A missed detection was not distinguishable from an absent frame",
    )


def test_a_retained_pose_cannot_move_the_robot() -> None:
    world = World(snapshot().pose, Pose(2.1, 3.2, 0.4), Command(0.0, 0.0))
    observation = replace(snapshot(), pose=world.robot)
    with pytest.raises(FrozenInstanceError):
        observation.pose.x = 7.8
    assert_that(
        world.robot.x,
        equal_to(-1.2),
        "The robot did not retain its position",
    )


def test_a_retained_map_cannot_change_observed_cells() -> None:
    observation = snapshot()
    with pytest.raises(TypeError):
        observation.map.cells[1] = 100
    assert_that(
        observation.map.cells,
        equal_to((-1, 0)),
        "The retained map did not keep its original cells",
    )


def test_capture_and_delivery_keep_their_own_timestamps() -> None:
    frame = Frame(Stamp(2.2, 2.4, Pose(-1.1, 0.6, 0.8)), ())
    capture = Event(2.2, 4, Capture(frame, "occluded"))
    received = snapshot(frame)
    delivery = Event(2.4, 5, received)
    assert_that(
        (
            capture.version,
            capture.time,
            delivery.time,
            delivery.data,
            received.samples.frames[0].stamp.delivered,
        ),
        equal_to((1, 2.2, 2.4, received, 2.4)),
        "The capture and delivery did not retain their version and timestamps",
    )


def test_keyword_replacement_preserves_the_original_pose() -> None:
    pose = Pose(x=1.2, y=0.4, yaw=-0.3)
    shifted = replace(pose, x=0.8)
    assert_that(
        (pose.x, asdict(shifted)),
        equal_to((1.2, {"x": 0.8, "y": 0.4, "yaw": -0.3})),
        "Replacing x did not preserve the original pose and v1 field names",
    )


def test_a_marker_round_trips_through_its_public_fields() -> None:
    marker = Marker(id="violet", yaw=-0.13, fov=1.7)
    assert_that(
        Marker(**json.loads(json.dumps(asdict(marker)))),
        equal_to(marker),
        "The v1 marker did not survive a JSON round trip",
    )


def test_contract_names_stay_resolvable_in_the_original_module() -> None:
    assert_that(
        (Pose.__module__, Marker.__module__, Controller.__module__),
        equal_to(("robocell_lite.contracts",) * 3),
        "The public v1 types did not retain their original module",
    )


def test_the_runner_accepts_the_v1_keyword_arguments() -> None:
    simulation = Simulation(
        load(Path(__file__).parents[1] / "examples" / "corner.yaml"),
    )
    run_trial(simulation=simulation, controller=Approach(0.31), seed=512)
    assert_that(
        simulation.trace({"name": "approach"}).scenario.run.seed,
        equal_to(512),
        "The public runner did not apply the requested seed",
    )
