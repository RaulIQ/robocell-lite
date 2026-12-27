"""Analytic reference cases for one step and private target scripts."""

from dataclasses import astuple
from math import inf, nan, pi, sqrt

import pytest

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


def robot():
    return Robot(Pose(0.1, -0.3, 0), 0.19, Limits(2, 1, 2), Limits(3, 2, 4))


@pytest.mark.parametrize(
    "velocity,expected",
    [
        (Command(-1.3, 0), (-1.2, -0.3, 0)),
        (Command(0, -2.2), (0.1, -0.3, -2.2)),
        (Command(pi / 2, pi / 2), (1.1, 0.7, pi / 2)),
        (Command(1.7, 1e-14), (1.8, -0.3, 1e-14)),
    ],
)
def test_constant_motion_matches_the_analytic_pose(velocity, expected):
    move = drive(robot(), robot().pose, velocity, velocity, 1)
    assert astuple(move.at(1)) == pytest.approx(expected, abs=1e-12), (
        "The endpoint drifted from the analytic trajectory"
    )


def test_a_sweep_follows_the_arc_between_ticks():
    velocity = Command(pi / 2, -pi / 2)
    move = drive(robot(), Pose(0, 0, pi / 2), velocity, velocity, 1)
    assert astuple(move.at(0.5)) == pytest.approx(
        (1 - sqrt(0.5), sqrt(0.5), pi / 4), abs=1e-12
    ), "The intermediate pose left the arc"


def test_both_axes_accelerate_from_rest_at_their_own_rates():
    move = drive(robot(), robot().pose, Command(0, 0), Command(-5, 6), 0.25)
    assert move.velocity == Command(-0.25, 0.5), "An acceleration limit failed"


def test_saturation_holds_the_limit_for_the_rest_of_the_tick():
    move = drive(robot(), robot().pose, Command(1.5, -2), Command(4, -7), 1)
    assert (move.twist, move.velocity) == (Command(1.875, -2.75), Command(2, -3)), (
        "The saturated speeds or their integrals were incorrect"
    )


def test_braking_to_rest_mid_tick_covers_the_stopping_distance():
    move = drive(robot(), robot().pose, Command(1.4, 0), Command(0, 0), 1)
    assert (move.at(1).x, move.velocity.linear) == pytest.approx(
        (0.1 + 1.4**2 / 4, 0), abs=1e-12
    ), "The robot slid after stopping"


def test_a_reversal_brakes_before_accelerating_in_the_new_direction():
    command = Command(-1, 1)
    stop = drive(robot(), robot().pose, Command(1, -2), command, 0.7)
    reverse = drive(robot(), stop.at(0.7), stop.velocity, command, 0.5)
    assert (stop.velocity, reverse.velocity) == (Command(0, 0), Command(-0.5, 1)), (
        "A reversal skipped the stop"
    )


@pytest.mark.parametrize("command", [Command(nan, 1), Command(0, inf)])
def test_nonfinite_commands_cannot_enter_the_world(command):
    with pytest.raises(ValueError, match="command"):
        drive(robot(), robot().pose, Command(0, 0), command, 0.5)


def trial(command):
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
    pose, velocity = robot().pose, Command(0, 0)
    route = [target.pose]
    for time in (0, 0.5, 1, 1.5, 2):
        move = drive(robot(), pose, velocity, command, 0.5)
        pose, velocity = move.at(0.5), move.velocity
        route.append(script(target, route[-1], time).at(0.5))
    return pose, route


def test_script_turns_in_place_then_keeps_its_heading_and_stops():
    assert trial(Command(1, -0.3))[1] == [
        Pose(-1, 2, 0),
        Pose(-1, 2, 0),
        Pose(-1, 2, pi / 2),
        Pose(-1, 2.5, pi / 2),
        Pose(-1, 3, pi / 2),
        Pose(-1, 3, pi / 2),
    ], "A script boundary or heading was lost"


def test_reset_reproduces_the_trial_and_the_target_ignores_robot_commands():
    first = trial(Command(1, 0.4))
    waiting = trial(Command(0, 0))
    assert (trial(Command(1, 0.4)), waiting[1]) == (first, first[1]), (
        "Motion leaked between episodes or changed the target route"
    )


def test_decimal_braking_steps_dont_delay_a_reversal():
    velocity = Command(2, 0)
    for _ in range(11):
        velocity = drive(robot(), robot().pose, velocity, Command(-1, 0), 0.1).velocity
    assert velocity == Command(-0.1, 0), "Roundoff cost a tick at the stop"
