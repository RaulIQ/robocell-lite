"""Analytic reference cases for one step and private target scripts."""

from dataclasses import astuple
from math import inf, nan, pi, sqrt

import pytest
from hamcrest import assert_that, equal_to

from robocell_lite.contracts import (
    Command,
    Instruction,
    Limits,
    Marker,
    Pose,
    Robot,
    Target,
)
from robocell_lite.motion import drive, script


def robot() -> Robot:
    return Robot(Pose(0.1, -0.3, 0), 0.19, Limits(2, 1, 2), Limits(3, 2, 4))


@pytest.mark.parametrize(
    ("velocity", "expected"),
    [
        (Command(-1.3, 0), (-1.2, -0.3, 0)),
        (Command(0, -2.2), (0.1, -0.3, -2.2)),
        (Command(pi / 2, pi / 2), (1.1, 0.7, pi / 2)),
        (Command(1.7, 1e-14), (1.8, -0.3, 1e-14)),
    ],
)
def test_constant_motion_matches_the_analytic_pose(
    velocity: Command, expected: tuple[float, float, float]
) -> None:
    move = drive(robot(), (robot()()["pose"], velocity), velocity, 1)
    assert_that(
        astuple(move.at(1)),
        equal_to(pytest.approx(expected, abs=1e-12)),
        "The endpoint did not match the analytic pose",
    )


def test_a_sweep_follows_the_arc_between_ticks() -> None:
    velocity = Command(pi / 2, -pi / 2)
    move = drive(robot(), (Pose(0, 0, pi / 2), velocity), velocity, 1)
    assert_that(
        astuple(move.at(0.5)),
        equal_to(pytest.approx((1 - sqrt(0.5), sqrt(0.5), pi / 4), abs=1e-12)),
        "The intermediate pose did not follow the arc",
    )


def test_both_axes_accelerate_from_rest_at_their_own_rates() -> None:
    _, _, velocity = drive(
        robot(), (robot()()["pose"], Command(0, 0)), Command(-5, 6), 0.25
    )()
    assert_that(
        velocity,
        equal_to(Command(-0.25, 0.5)),
        "The axes did not accelerate at their own rates",
    )


def test_saturation_holds_the_limit_for_the_rest_of_the_tick() -> None:
    move = drive(robot(), (robot()()["pose"], Command(1.5, -2)), Command(4, -7), 1)
    assert_that(
        move()[1:],
        equal_to((Command(1.875, -2.75), Command(2, -3))),
        "The saturated motion did not integrate the capped speeds",
    )


def test_braking_to_rest_mid_tick_covers_the_stopping_distance() -> None:
    move = drive(robot(), (robot()()["pose"], Command(1.4, 0)), Command(0, 0), 1)
    assert_that(
        (move.at(1)()["x"], move()[2]()["linear"]),
        equal_to(pytest.approx((0.1 + 1.4**2 / 4, 0), abs=1e-12)),
        "The braking distance or final velocity was not correct",
    )


def test_a_reversal_brakes_before_accelerating_in_the_new_direction() -> None:
    command = Command(-1, 1)
    stop = drive(robot(), (robot()()["pose"], Command(1, -2)), command, 0.7)
    reverse = drive(robot(), (stop.at(0.7), stop()[2]), command, 0.5)
    assert_that(
        (stop()[2], reverse()[2]),
        equal_to((Command(0, 0), Command(-0.5, 1))),
        "The robot did not stop before reversing",
    )


@pytest.mark.parametrize("command", [Command(nan, 1), Command(0, inf)])
def test_nonfinite_commands_cannot_enter_the_world(command: Command) -> None:
    with pytest.raises(ValueError, match="command"):
        drive(robot(), (robot()()["pose"], Command(0, 0)), command, 0.5)


def trial(command: Command) -> tuple[Pose, list[Pose]]:
    target = Target(
        Pose(-1, 2, 0),
        0.1,
        Marker("orange", pi, pi),
        (
            Instruction(0.5, Command(0, pi)),
            Instruction(1, Command(1, 0)),
            Instruction(2, Command(0, 0)),
        ),
    )
    pose, velocity = robot()()["pose"], Command(0, 0)
    route = [target()["pose"]]
    for time in (0, 0.5, 1, 1.5, 2):
        move = drive(robot(), (pose, velocity), command, 0.5)
        pose, velocity = move.at(0.5), move()[2]
        route.append(script(target, route[-1], time).at(0.5))
    return pose, route


def test_script_turns_in_place_then_keeps_its_heading_and_stops() -> None:
    assert_that(
        trial(Command(1, -0.3))[1],
        equal_to(
            [
                Pose(-1, 2, 0),
                Pose(-1, 2, 0),
                Pose(-1, 2, pi / 2),
                Pose(-1, 2.5, pi / 2),
                Pose(-1, 3, pi / 2),
                Pose(-1, 3, pi / 2),
            ]
        ),
        "The target did not follow the timed turn and stop",
    )


def test_reset_replays_motion_and_target_ignores_robot_commands() -> None:
    first = trial(Command(1, 0.4))
    waiting = trial(Command(0, 0))
    assert_that(
        (trial(Command(1, 0.4)), waiting[1]),
        equal_to((first, first[1])),
        "Reset did not preserve the original target route",
    )


def test_decimal_braking_steps_dont_delay_a_reversal() -> None:
    velocity = Command(2, 0)
    for _ in range(11):
        velocity = drive(
            robot(),
            (robot()()["pose"], velocity),
            Command(-1, 0),
            0.1,
        )()[2]
    assert_that(
        velocity,
        equal_to(Command(-0.1, 0)),
        "The robot did not reverse on the tick after stopping",
    )


@pytest.mark.parametrize("duration", [-0.1, 0, nan, inf])
def test_invalid_duration_cannot_start_a_drive(duration: float) -> None:
    with pytest.raises(ValueError, match="step"):
        drive(robot(), (robot()()["pose"], Command(0, 0)), Command(1, 0), duration)
