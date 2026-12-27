"""Sensor captures respect visibility, schedule and the public evidence boundary."""

from math import pi, tau

import pytest

from robocell_lite import clock
from robocell_lite import contracts as c
from robocell_lite.sensors import capture


def wall(x):
    return c.Wall(c.Point(x, -1), c.Point(x, 1))


def samples(
    target, *, walls=(), mount=(0, 0, 0), robot=(0, 0, 0), rays=1, gaps=(), maximum=4
):
    limits = c.Limits(1.7, 2, 3)
    origin = c.Pose(-3, -4, 1)
    scene = c.Scene(
        c.Grid(c.Point(-5, -5), 100, 100, 0.1),
        walls,
        c.Robot(origin, 0.2, limits, limits),
        c.Target(origin, 0.12, c.Marker("indigo", pi, pi / 2), ()),
    )
    camera = c.Camera(
        c.Pose(*mount),
        c.Optics(pi / 2, 0.2, maximum, rays),
        c.Schedule(5, 0.13),
        c.Schedule(2.5, 0),
    )
    run = c.Run(0.1, 0.4, 284, c.Experiment(gaps))
    scenario = c.Scenario(run, scene, camera)
    world = c.World(c.Pose(*robot), target, c.Command(0, 0))
    return [capture(scenario, world, tick) for tick in clock.reset(run, camera).ticks]


def test_translated_rotated_mount_reports_the_current_world_position():
    frame, scan = samples(
        c.Pose(-1.5, 1, pi),
        robot=(1, 0.5, pi / 2),
        mount=(0.5, 0, pi / 2),
        walls=(wall(-2),),
    )[0]
    assert (frame.sample, scan.sample) == (
        c.Frame(
            c.Stamp(0, 0.2, c.Pose(1, 1, pi)),
            (c.Detection("indigo", c.Point(-1.5, 1)),),
        ),
        c.Scan(c.Stamp(0, 0, c.Pose(1, 1, pi)), (c.Ray(0, 3, "hit"),)),
    ), "Mount, capture pose, latency or marker position was ignored"


def test_capture_respects_independent_deadlines_and_sample_order():
    assert [
        [event.reason for event in events] for events in samples(c.Pose(1, 0, 0))
    ] == [["visible", "depth"], [], ["visible"], [], ["visible", "depth"]], (
        "A sensor was sampled outside its deadline"
    )


@pytest.mark.parametrize(
    "target", [c.Pose(1, 1, 0), c.Pose(1, -1, 0), c.Pose(0.2, 0, tau), c.Pose(4, 0, 0)]
)
def test_both_apertures_and_range_include_their_edges(target):
    assert samples(target)[0][0].sample.detections == (
        c.Detection("indigo", c.Point(target.x, target.y)),
    ), "An edge detection disappeared"


@pytest.mark.parametrize(
    "target, reason",
    [
        (c.Pose(1, 1.00001, pi / 4), "fov"),
        (c.Pose(1, -1.00001, -pi / 4), "fov"),
        (c.Pose(1, 0, pi), "facing"),
        (c.Pose(0.1999, 0, 0), "range"),
        (c.Pose(4.0001, 0, 0), "range"),
    ],
)
def test_hidden_markers_leave_an_empty_frame(target, reason):
    assert samples(target)[0][0] == c.Capture(
        c.Frame(c.Stamp(0, 0.2, c.Pose(0, 0, 0)), ()), reason
    ), "A hidden marker leaked into public evidence or had the wrong private reason"


@pytest.mark.parametrize(
    "walls, expected",
    [
        ((), c.Ray(0, 4, "miss")),
        ((wall(4.1),), c.Ray(0, 4, "miss")),
        ((wall(4),), c.Ray(0, 4, "hit")),
        ((wall(0.2),), c.Ray(0, 0.2, "hit")),
        ((wall(2), wall(0.125)), c.Ray(0, 0.2, "blind")),
    ],
)
def test_depth_exposes_only_the_first_usable_return(walls, expected):
    assert samples(c.Pose(1, 0, 0), walls=walls)[0][1].sample.rays == (expected,), (
        "Depth exposed geometry outside the usable interval or behind a near wall"
    )


def test_depth_samples_the_entire_aperture_from_right_to_left():
    assert samples(c.Pose(1, 0, 0), rays=3)[0][1].sample.rays == (
        c.Ray(-pi / 4, 4, "miss"),
        c.Ray(0, 4, "miss"),
        c.Ray(pi / 4, 4, "miss"),
    ), "Ray angles did not span the aperture"


@pytest.mark.parametrize("walls,reason", [((), "visible"), ((wall(0.7),), "occluded")])
def test_private_dropout_and_physical_visibility_are_independent(walls, reason):
    target = c.Pose(1, 0, 0)
    frame, scan = samples(target, walls=walls, gaps=(c.Dropout(0, 0.2),))[0]
    assert (frame, scan) == (
        c.Capture(c.Frame(c.Stamp(0, 0.2, c.Pose(0, 0, 0)), ()), reason, True),
        samples(target, walls=walls)[0][1],
    ), "A dropout changed depth or hid the physical cause"


def test_a_dropout_stops_at_its_exclusive_capture_boundary():
    frames = samples(c.Pose(1, 0, 0), gaps=(c.Dropout(0.2, 0.4),))
    assert [bool(events[0].sample.detections) for events in frames if events] == [
        True,
        False,
        True,
    ], "Dropout used delivery time or included its endpoint"


def test_a_wall_blocks_only_markers_at_or_behind_it():
    assert [
        samples(c.Pose(x, 0, 0), walls=(wall(1),))[0][0].sample.detections
        for x in (0.5, 1, 2)
    ] == [(c.Detection("indigo", c.Point(0.5, 0)),), (), ()], (
        "An occluded position leaked"
    )


def test_translating_the_near_limit_preserves_inclusive_returns():
    frame, scan = samples(c.Pose(1.2, 0, 0), robot=(1, 0, 0), walls=(wall(1.3),))[0]
    edge = samples(c.Pose(2, 0, 0), robot=(1, 0, 0), walls=(wall(1.2),))[0][1]
    assert (frame.reason, scan.sample.rays[0].status, edge.sample.rays) == (
        "visible",
        "hit",
        (c.Ray(0, 0.2, "hit"),),
    ), "Translated minimum-range evidence disappeared"


def test_translated_maximum_range_is_a_depth_hit():
    scan = samples(
        c.Pose(10.3, 0, 0), mount=(10.1, 0, 0), walls=(wall(10.4),), maximum=0.3
    )[0][1]
    assert scan.sample.rays == (c.Ray(0, 0.3, "hit"),), (
        "A translated wall vanished at maximum range"
    )


@pytest.mark.parametrize(
    "camera, marker, reason",
    [
        (11 * tau, 0, "visible"),
        (0, 7 * tau, "visible"),
        (11 * tau - 1e-10, 0, "fov"),
        (0, 7 * tau - 1e-10, "facing"),
    ],
)
def test_full_turns_preserve_the_aperture_boundaries(camera, marker, reason):
    frame = samples(c.Pose(1, 1, marker), robot=(0, 0, camera))[0][0]
    assert frame.reason == reason, "Full turns moved an aperture edge"
