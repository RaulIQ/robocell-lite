"""Virtual simulation time and sensor scheduling."""

from dataclasses import replace
from itertools import islice
from time import sleep

import pytest
from hamcrest import assert_that, equal_to, is_not

from robocell_lite.clock import reset
from robocell_lite.contracts import Camera, Optics, Pose, Run, Schedule


def camera(detection: Schedule, depth: Schedule) -> Camera:
    return Camera(
        Pose(0.13, 0.02, 0.4),
        Optics(1.7, 0.08, 4.7, 13),
        detection,
        depth,
    )


def test_duration_includes_final_captures_but_no_extra_tick() -> None:
    episode = reset(
        Run(0.1, 0.3, 73),
        camera(Schedule(5, 0.1), Schedule(10, 0)),
    )
    assert_that(
        list(episode[0]),
        equal_to(
            [
                (
                    0.0,
                    (("detection", 0.1), ("depth", 0.0)),
                    False,
                ),
                (0.1, (("depth", 0.1),), False),
                (
                    0.2,
                    (("detection", 0.3), ("depth", 0.2)),
                    False,
                ),
                (0.3, (("depth", 0.3),), True),
            ]
        ),
        "Boundary captures are not in tick order",
    )


def test_latency_rounds_up_from_capture_after_a_fractional_deadline() -> None:
    episode = reset(Run(0.1, 1, 47), camera(Schedule(3, 0.14), Schedule(7, 0)))
    assert_that(
        [
            (tick[0], due[1])
            for tick in episode[0]
            for due in tick[1]
            if due[0] == "detection"
        ],
        equal_to([(0, 0.2), (0.4, 0.6), (0.7, 0.9), (1, 1.2)]),
        "Delivery did not round up from capture",
    )


def test_many_steps_preserve_exact_sensor_deadlines() -> None:
    episode = reset(
        Run(0.01, 1000, 23),
        camera(Schedule(2.5, 0.03), Schedule(7, 0.12)),
    )
    assert_that(
        next(islice(episode[0], 100000, 100001)),
        equal_to(
            (
                1000.0,
                (("detection", 1000.03), ("depth", 1000.12)),
                True,
            )
        ),
        "The clock did not preserve the final deadline",
    )


def test_reset_rewinds_ticks_and_random_draws_even_when_interleaved() -> None:
    run = Run(0.1, 0.6, 284)
    setup = camera(Schedule(2, 0.1), Schedule(4, 0))
    first = reset(run, setup)
    start = next(first[0]), next(first[1])
    other = reset(replace(run, _seed=827), setup)
    next(other[0])
    next(other[1])
    second = reset(run, setup)
    replay = next(second[0]), next(second[1])
    assert_that(
        (start, next(first[0]), next(first[1])),
        equal_to(
            (
                replay,
                next(second[0]),
                next(second[1]),
            )
        ),
        "Reset did not isolate the clocks and random streams",
    )


def test_seed_changes_random_draws() -> None:
    run = Run(0.1, 0.6, 284)
    setup = camera(Schedule(2, 0.1), Schedule(4, 0))
    assert_that(
        next(reset(run, setup)[1]),
        is_not(equal_to(next(reset(replace(run, _seed=827), setup)[1]))),
        "The random stream did not depend on the seed",
    )


def test_wall_time_does_not_change_the_schedule() -> None:
    run = Run(0.001, 0.009, 97)
    setup = camera(Schedule(781, 0.003), Schedule(431, 0))
    delayed = reset(run, setup)
    initial = next(delayed[0])
    sleep(0.004)
    assert_that(
        [initial, *delayed[0]],
        equal_to(list(reset(run, setup)[0])),
        "Wall time did not leave the tick sequence intact",
    )


@pytest.mark.parametrize(
    ("run", "schedule", "field"),
    [
        (Run(0, 1, 7), Schedule(1, 0), "step"),
        (Run(0.1, 0.35, 7), Schedule(1, 0), "duration"),
        (Run(0.1, 1, 7), Schedule(11, 0), "detection.rate"),
        (Run(0.1, 1, 7), Schedule(1, -0.02), "detection.latency"),
    ],
)
def test_invalid_timing_cannot_start_an_episode(
    run: Run, schedule: Schedule, field: str
) -> None:
    with pytest.raises(ValueError, match=field):
        reset(run, camera(schedule, Schedule(5, 0)))
