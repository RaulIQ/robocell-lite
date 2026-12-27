"""Continuous contact checks for the circular footprints."""

from math import hypot, pi

import pytest
from hamcrest import all_of, assert_that, equal_to, greater_than, is_, less_than

from robocell_lite.collision import sweep
from robocell_lite.contracts import (
    Command,
    Contact,
    Grid,
    Limits,
    Marker,
    Point,
    Pose,
    Robot,
    Scene,
    Target,
    Wall,
    World,
)
from robocell_lite.motion import Motion


def path(x: float, y: float, speed: float, turn: float = 0) -> Motion:
    velocity = Command(speed, turn)
    return Motion(Pose(x, y, 0), velocity, velocity)


def wall(x: float) -> Wall:
    return Wall(Point(x, -2), Point(x, 2))


def scene(*walls: Wall, radius: float = 0) -> Scene:
    limits = Limits(31, 5, 7)
    return Scene(
        Grid(Point(-4, -4), 80, 80, 0.1),
        walls,
        Robot(Pose(0, 0, 0), 0.25, limits, limits),
        Target(Pose(3, 0, 0), radius, Marker("red", 0, pi), ()),
    )


def test_a_fast_robot_stops_before_the_first_thin_wall() -> None:
    world, elapsed, contacts = sweep(
        scene(wall(2.4), wall(1.7)),
        (path(0, 0, 21), path(3, 0, 0)),
        0.2,
    )()
    assert_that(
        (elapsed, contacts, world()["velocity"]),
        equal_to(
            (
                pytest.approx(1.45 / 21, abs=1e-8),
                (Contact("wall", 1, world()["robot"], _repeated=False),),
                Command(0, 0),
            )
        ),
        "The robot did not stop at the first wall",
    )


def test_last_pose_is_clear_and_close_to_impact() -> None:
    world, _, _ = sweep(
        scene(wall(1.7)),
        (path(0, 0, 21), path(3, 0, 0)),
        0.2,
    )()
    assert_that(
        world()["robot"]()["x"],
        all_of(greater_than(1.45 - 1e-8), less_than(1.45)),
        "The robot did not stop just short of the wall",
    )


def test_a_blocked_robot_can_reverse_away() -> None:
    room = scene(wall(1.7))
    target = path(3, 0, 0)
    initial, _, previous = sweep(room, (path(0, 0, 21), target), 0.2)()
    reverse = path(initial()["robot"]()["x"], 0, -0.5)
    world, _, _ = sweep(room, (reverse, target), 0.2, previous)()
    assert_that(
        world()["robot"],
        equal_to(reverse.at(0.2)),
        "The robot could not back away from the wall",
    )


def test_pushing_against_the_same_wall_does_not_count_as_a_new_impact() -> None:
    room = scene(wall(1.7))
    target = path(3, 0, 0)
    initial, _, previous = sweep(room, (path(0, 0, 21), target), 0.2)()
    _, _, contacts = sweep(
        room,
        (path(initial()["robot"]()["x"], 0, 1), target),
        0.2,
        previous,
    )()
    assert_that(
        contacts[0]()["repeated"],
        is_(True),
        "Continued contact was not marked as repeated",
    )


def test_initial_overlap_has_zero_elapsed_time() -> None:
    _, elapsed, _ = sweep(
        scene(wall(0.2)),
        (path(0, 0, 0, pi), path(3, 0, 0)),
        1,
    )()
    assert_that(
        elapsed,
        equal_to(0),
        "Initial overlap did not stop motion immediately",
    )


def test_rotation_does_not_expand_a_circular_footprint() -> None:
    robot = path(0, 0, 0, 2.4)
    target = path(3, 0, 0)
    world, _, _ = sweep(scene(wall(0.2500001)), (robot, target), 1.3)()
    assert_that(
        world,
        equal_to(World(robot.at(1.3), target.at(1.3), robot()[2])),
        "Rotation did not leave the circular footprint clear",
    )


def test_a_close_parallel_pass_is_clear() -> None:
    floor = Wall(Point(-2, -0.2500001), Point(5, -0.2500001))
    _, _, contacts = sweep(scene(floor), (path(0, 0, 3.5), path(3, 0, 0)), 1)()
    assert_that(
        contacts,
        equal_to(()),
        "The parallel pass did not clear the wall",
    )


def test_a_grazing_corner_counts_as_contact() -> None:
    edge = Wall(Point(1.123, 0.25), Point(1.123, 1.4))
    _, elapsed, _ = sweep(scene(edge), (path(0, 0, 2), path(3, 0, 0)), 1)()
    assert_that(
        elapsed,
        equal_to(pytest.approx(1.123 / 2, abs=1e-6)),
        "The tangent contact was not detected at the corner",
    )


def test_arc_impact_matches_a_fine_reference_despite_clear_endpoints() -> None:
    robot = path(0, 0, pi, pi)
    times = (i / 100000 for i in range(100001))
    expected = next(time for time in times if robot.at(time)()["x"] >= 0.72)
    _, elapsed, _ = sweep(scene(wall(0.97)), (robot, path(3, 0, 0)), 1)()
    assert_that(
        elapsed,
        equal_to(pytest.approx(expected, abs=1e-5)),
        "The arc impact did not agree with the fine reference",
    )


def test_a_clear_arc_keeps_the_exact_motion_model() -> None:
    robot = path(0, 0, pi, pi)
    world, _, _ = sweep(scene(wall(1.26)), (robot, path(3, 0, 0)), 1)()
    assert_that(
        world()["robot"],
        equal_to(robot.at(1)),
        "The clear arc did not preserve the motion model",
    )


def test_a_moving_target_advances_even_when_it_hits_the_robot() -> None:
    target = path(3, 0, -3)
    world, elapsed, contacts = sweep(
        scene(wall(2), radius=0.15), (path(0, 0, 2), target), 1
    )()
    assert_that(
        (elapsed, contacts, world()["target"]),
        equal_to(
            (
                pytest.approx(2.6 / 5, abs=1e-8),
                (Contact("target", 0, world()["robot"], _repeated=False),),
                target.at(1),
            )
        ),
        "The target did not advance through the relative impact",
    )


def test_a_curving_target_cannot_sweep_through_a_stationary_robot() -> None:
    target = path(0, 0, pi, pi)
    robot = path(1, 1, 0)
    _, elapsed, _ = sweep(scene(radius=0.05), (robot, target), 1)()
    pose = target.at(elapsed)
    assert_that(
        hypot(pose()["x"] - 1, pose()["y"] - 1),
        equal_to(pytest.approx(0.3, abs=1e-8)),
        "The turning target did not touch the robot at the combined radius",
    )


def test_zero_target_radius_disables_contact() -> None:
    _, _, contacts = sweep(scene(), (path(0, 0, 2), path(3, 0, -3)), 1)()
    assert_that(
        contacts,
        equal_to(()),
        "Zero radius did not disable target contact",
    )


def test_simultaneous_contacts_follow_wall_order() -> None:
    world, _, contacts = sweep(
        scene(wall(1), wall(1), radius=0.1),
        (path(0, 0, 2), path(1.1, 0, 0)),
        1,
    )()
    assert_that(
        contacts,
        equal_to((Contact("wall", 0, world()["robot"], _repeated=False),)),
        "The first wall did not win the tie",
    )


def test_a_moving_target_tie_does_not_change_wall_priority() -> None:
    _, _, contacts = sweep(
        scene(wall(0.55), radius=0.1),
        (path(0, 0, 2), path(1.25, 0, -4)),
        1,
    )()
    assert_that(
        contacts[0]()["body"],
        equal_to("wall"),
        "The wall did not take priority over the faster target",
    )


@pytest.mark.parametrize("duration", [-0.1, 0, float("nan"), float("inf")])
def test_invalid_duration_cannot_start_a_sweep(duration: float) -> None:
    with pytest.raises(ValueError, match="step"):
        sweep(scene(wall(1)), (path(0, 0, 1), path(3, 0, 0)), duration)


def test_a_target_returning_after_it_passes_causes_a_new_collision() -> None:
    room = scene(radius=0.15)
    robot = path(0, 0, 0)
    _, _, previous = sweep(room, (robot, path(3, 0, -6)), 1)()
    _, _, contacts = sweep(room, (robot, path(-3, 0, 6)), 1, previous)()
    assert_that(
        contacts[0]()["repeated"],
        is_(False),
        "The return crossing was not counted as a new collision",
    )
