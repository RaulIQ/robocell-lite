"""Sensor captures respect visibility, deadlines and private evidence."""

from math import pi, tau
from typing import Literal

import pytest
from hamcrest import assert_that, equal_to

from robocell_lite import clock
from robocell_lite import contracts as c
from robocell_lite.sensors import capture


def wall(x: float) -> c.Wall:
    return c.Wall(c.Point(x, -1), c.Point(x, 1))


def rig(
    *,
    mount: tuple[float, float, float] = (0, 0, 0),
    robot: tuple[float, float, float] = (0, 0, 0),
    rays: int = 1,
    maximum: float = 4,
) -> tuple[c.Pose, c.Camera]:
    return c.Pose(*robot), c.Camera(
        c.Pose(*mount),
        c.Optics(pi / 2, 0.2, maximum, rays),
        c.Schedule(5, 0.13),
        c.Schedule(2.5, 0),
    )


def samples(
    target: c.Pose,
    setup: tuple[c.Pose, c.Camera],
    *,
    walls: tuple[c.Wall, ...] = (),
    gaps: tuple[c.Dropout, ...] = (),
) -> list[tuple[c.Capture, ...]]:
    robot, camera = setup
    limits = c.Limits(1.7, 2, 3)
    origin = c.Pose(-3, -4, 1)
    scene = c.Scene(
        c.Grid(c.Point(-5, -5), 100, 100, 0.1),
        walls,
        c.Robot(origin, 0.2, limits, limits),
        c.Target(origin, 0.12, c.Marker("indigo", pi, pi / 2), ()),
    )
    run = c.Run(0.1, 0.4, 284, c.Experiment(gaps))
    scenario = c.Scenario(run, scene, camera)
    world = c.World(robot, target, c.Command(0, 0))
    ticks = clock.reset(run, camera)[0]
    return [capture(scenario, world, tick) for tick in ticks]


def test_translated_rotated_mount_reports_the_current_world_position() -> None:
    frame, scan = samples(
        c.Pose(-1.5, 1, pi),
        rig(robot=(1, 0.5, pi / 2), mount=(0.5, 0, pi / 2)),
        walls=(wall(-2),),
    )[0]
    assert_that(
        (frame()["sample"], scan()["sample"]),
        equal_to(
            (
                c.Frame(
                    c.Stamp(0, 0.2, c.Pose(1, 1, pi)),
                    (c.Detection("indigo", c.Point(-1.5, 1)),),
                ),
                c.Scan(c.Stamp(0, 0, c.Pose(1, 1, pi)), (c.Ray(0, 3, "hit"),)),
            )
        ),
        "The samples did not preserve the pose, latency and marker position",
    )


def test_capture_respects_independent_deadlines_and_sample_order() -> None:
    timeline = samples(c.Pose(1, 0, 0), rig())
    assert_that(
        [[event()["reason"] for event in events] for events in timeline],
        equal_to(
            [["visible", "depth"], [], ["visible"], [], ["visible", "depth"]],
        ),
        "The sensors did not follow their independent deadlines",
    )


@pytest.mark.parametrize(
    "target",
    [c.Pose(1, 1, 0), c.Pose(1, -1, 0), c.Pose(0.2, 0, tau), c.Pose(4, 0, 0)],
)
def test_both_apertures_and_range_include_their_edges(target: c.Pose) -> None:
    detection = c.Detection("indigo", c.Point(target()["x"], target()["y"]))
    assert_that(
        samples(target, rig())[0][0]()["sample"],
        equal_to(c.Frame(c.Stamp(0, 0.2, c.Pose(0, 0, 0)), (detection,))),
        "The sensor did not detect the marker on an inclusive boundary",
    )


@pytest.mark.parametrize(
    ("target", "reason"),
    [
        (c.Pose(1, 1.00001, pi / 4), "fov"),
        (c.Pose(1, -1.00001, -pi / 4), "fov"),
        (c.Pose(1, 0, pi), "facing"),
        (c.Pose(0.1999, 0, 0), "range"),
        (c.Pose(4.0001, 0, 0), "range"),
    ],
)
def test_hidden_markers_leave_an_empty_frame(
    target: c.Pose,
    reason: Literal["fov", "facing", "range"],
) -> None:
    empty = c.Frame(c.Stamp(0, 0.2, c.Pose(0, 0, 0)), ())
    assert_that(
        samples(target, rig())[0][0],
        equal_to(c.Capture(empty, reason)),
        "The hidden marker did not yield an empty frame and a private reason",
    )


@pytest.mark.parametrize(
    ("walls", "expected"),
    [
        ((), c.Ray(0, 4, "miss")),
        ((wall(4.1),), c.Ray(0, 4, "miss")),
        ((wall(4),), c.Ray(0, 4, "hit")),
        ((wall(0.2),), c.Ray(0, 0.2, "hit")),
        ((wall(2), wall(0.125)), c.Ray(0, 0.2, "blind")),
    ],
)
def test_depth_exposes_only_the_first_usable_return(
    walls: tuple[c.Wall, ...],
    expected: c.Ray,
) -> None:
    assert_that(
        samples(c.Pose(1, 0, 0), rig(), walls=walls)[0][1]()["sample"],
        equal_to(c.Scan(c.Stamp(0, 0, c.Pose(0, 0, 0)), (expected,))),
        "Depth did not respect range and occlusion",
    )


def test_depth_samples_the_entire_aperture_from_right_to_left() -> None:
    rays = (
        c.Ray(-pi / 4, 4, "miss"),
        c.Ray(0, 4, "miss"),
        c.Ray(pi / 4, 4, "miss"),
    )
    assert_that(
        samples(c.Pose(1, 0, 0), rig(rays=3))[0][1]()["sample"],
        equal_to(c.Scan(c.Stamp(0, 0, c.Pose(0, 0, 0)), rays)),
        "Ray angles did not span the aperture",
    )


@pytest.mark.parametrize(
    ("walls", "reason"),
    [((), "visible"), ((wall(0.7),), "occluded")],
)
def test_private_dropout_and_physical_visibility_are_independent(
    walls: tuple[c.Wall, ...],
    reason: Literal["visible", "occluded"],
) -> None:
    target = c.Pose(1, 0, 0)
    empty = c.Frame(c.Stamp(0, 0.2, c.Pose(0, 0, 0)), ())
    frame, scan = samples(
        target,
        rig(),
        walls=walls,
        gaps=(c.Dropout(0, 0.2),),
    )[0]
    assert_that(
        (frame, scan),
        equal_to(
            (
                c.Capture(empty, reason, _dropout=True),
                samples(target, rig(), walls=walls)[0][1],
            )
        ),
        "The dropout did not preserve depth and physical visibility",
    )


def test_a_dropout_stops_at_its_exclusive_capture_boundary() -> None:
    frames = samples(c.Pose(1, 0, 0), rig(), gaps=(c.Dropout(0.2, 0.4),))
    detected = (c.Detection("indigo", c.Point(1, 0)),)
    pose = c.Pose(0, 0, 0)
    assert_that(
        [events[0]()["sample"] for events in frames if events],
        equal_to(
            [
                c.Frame(c.Stamp(0, 0.2, pose), detected),
                c.Frame(c.Stamp(0.2, 0.4, pose), ()),
                c.Frame(c.Stamp(0.4, 0.6, pose), detected),
            ]
        ),
        "The dropout did not use a half-open interval of capture times",
    )


def test_a_wall_blocks_only_markers_at_or_behind_it() -> None:
    stamp = c.Stamp(0, 0.2, c.Pose(0, 0, 0))
    assert_that(
        [
            samples(c.Pose(x, 0, 0), rig(), walls=(wall(1),))[0][0]()["sample"]
            for x in (0.5, 1, 2)
        ],
        equal_to(
            [
                c.Frame(stamp, (c.Detection("indigo", c.Point(0.5, 0)),)),
                c.Frame(stamp, ()),
                c.Frame(stamp, ()),
            ]
        ),
        "The sensor did not isolate the visible marker in front of the wall",
    )


def test_translating_the_near_limit_preserves_inclusive_returns() -> None:
    setup = rig(robot=(1, 0, 0))
    stamp = c.Stamp(0, 0, c.Pose(1, 0, 0))
    frame, scan = samples(c.Pose(1.2, 0, 0), setup, walls=(wall(1.3),))[0]
    edge = samples(c.Pose(2, 0, 0), setup, walls=(wall(1.2),))[0][1]
    assert_that(
        (frame()["reason"], scan()["sample"], edge()["sample"]),
        equal_to(
            (
                "visible",
                c.Scan(stamp, (c.Ray(0, 1.3 - 1, "hit"),)),
                c.Scan(stamp, (c.Ray(0, 0.2, "hit"),)),
            )
        ),
        "Translation did not preserve the minimum-range returns",
    )


def test_translated_maximum_range_is_a_depth_hit() -> None:
    scan = samples(
        c.Pose(10.3, 0, 0),
        rig(mount=(10.1, 0, 0), maximum=0.3),
        walls=(wall(10.4),),
    )[0][1]
    stamp = c.Stamp(0, 0, c.Pose(10.1, 0, 0))
    assert_that(
        scan()["sample"],
        equal_to(c.Scan(stamp, (c.Ray(0, 0.3, "hit"),))),
        "The translated wall did not return a maximum-range hit",
    )


@pytest.mark.parametrize(
    ("camera", "marker", "reason"),
    [
        (11 * tau, 0, "visible"),
        (0, 7 * tau, "visible"),
        (11 * tau - 1e-10, 0, "fov"),
        (0, 7 * tau - 1e-10, "facing"),
    ],
)
def test_full_turns_preserve_the_aperture_boundaries(
    camera: float,
    marker: float,
    reason: str,
) -> None:
    frame = samples(c.Pose(1, 1, marker), rig(robot=(0, 0, camera)))[0][0]
    assert_that(
        frame()["reason"],
        equal_to(reason),
        "Full turns did not preserve the aperture boundaries",
    )
