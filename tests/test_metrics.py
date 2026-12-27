"""Loss scoring against controlled deliveries, decisions and private poses."""

import csv
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from math import pi
from pathlib import Path
from typing import assert_type

import pytest
from hamcrest import assert_that, equal_to

from robocell_lite import contracts as c
from robocell_lite.metrics import _crosses, _verdict, score, write
from robocell_lite.trace import Trace, observations, read


def sample() -> Trace:
    return read(Path(__file__).parent / "fixtures" / "trace.json")


def trial(
    *,
    fresh: int = 3,
    follow: int = 3,
    marker: str = "amber",
    mode: str = "Predict",
    distance: float = 0.2,
    endpoint: float = 1.2,
    known: int = 2,
    exhausted: bool = False,
    validated: bool = True,
    collision: bool = False,
    latency: int = 0,
    repeat: bool = False,
    diagnostic: str = "amber",
    truth: bool = True,
) -> Trace:
    scenario = sample()()["scenario"]
    scenario = replace(
        scenario,
        _camera=replace(scenario()["camera"], _detection=c.Schedule(1, latency)),
    )
    gate = c.Bend(c.Pose(1, 0.5, 0), 0.75, c.Point(1.5, 0.5))
    run = c.Run(1, 19, 284, c.Experiment(_bends=(gate,)))
    events: list[c.Event] = []

    def emit(
        tick: int,
        data: c.World | c.Observation | c.Diagnostics | c.Contact,
    ) -> None:
        events.append(c.Event(tick, len(events), data))

    for tick in range(20):
        robot = c.Pose(0.9 + (distance if tick >= 2 else 0), 0.5, 0)
        target = c.Pose(1.3 if tick >= 2 else 0.8, 0.5, 0)
        if truth:
            emit(tick, c.World(robot, target, c.Command(0, 0)))
        samples = c.Samples()
        if tick in {latency, 1 + latency, fresh} or (repeat and tick in {5, 6}):
            detections: tuple[c.Detection, ...] = ()
            if tick in {latency, fresh, 6}:
                detections = (
                    c.Detection(
                        marker if tick == fresh else "amber",
                        c.Point(target()["x"], target()["y"]),
                    ),
                )
            samples = c.Samples(
                (c.Frame(c.Stamp(tick - latency, tick, robot), detections),)
            )
        grid = c.Map(
            scenario()["scene"]()["grid"],
            (0, 0 if tick >= known else -1, -1, -1, -1, -1),
        )
        emit(tick, c.Observation(tick, robot, grid, samples))
        if tick == 1 + latency and mode:
            prediction = c.Prediction(
                (c.Point(0.8, 0.5), c.Point(endpoint, 0.5)),
                (c.Forecast(tick + 1, c.Point(1.2, 0.5)),),
                validated,
                exhausted,
            )
            emit(tick, c.Diagnostics(mode, diagnostic, (prediction,)))
        if tick == follow:
            emit(tick, c.Diagnostics("Follow", diagnostic))
        if tick == 2 and collision:
            emit(tick, c.Contact("wall", 0, robot, _repeated=False))
    events.append(c.Event(19, len(events), "finished"))
    return Trace(
        replace(scenario, _run=run),
        tuple(events),
        {"name": "synthetic"},
    )


def test_the_first_hidden_bend_accepts_both_exact_thresholds() -> None:
    assert_that(
        score(trial(follow=16))[2],
        equal_to("pass"),
        "The exact benchmark thresholds did not pass",
    )


def test_map_and_gate_evidence_remain_separate_from_recovery() -> None:
    episode = score(trial())[0][0]
    bend = episode.bends()[0]
    assert_that(
        (
            *episode.timing(),
            episode.evidence()[0],
            *bend,
        ),
        equal_to((0, 1, 3, 3, pytest.approx(1 / 6), 2, 1, 2, 2, True)),
        "Loss evidence did not match the recorded samples",
    )


@pytest.mark.parametrize(
    "build",
    [
        partial(trial, marker="other"),
        partial(trial, diagnostic="other"),
        partial(trial, follow=30),
        partial(trial, mode="Observe"),
        partial(trial, mode=""),
        partial(trial, endpoint=0.95),
        partial(trial, endpoint=1.0),
        partial(trial, follow=17),
        partial(trial, distance=0.19999),
        partial(trial, exhausted=True),
        partial(trial, validated=False),
        partial(trial, collision=True),
    ],
)
def test_insufficient_evidence_cannot_earn_predictive_credit(
    build: Callable[[], Trace],
) -> None:
    assert_that(
        score(build())[2],
        equal_to("fail"),
        "Incomplete recovery did not fail",
    )


@pytest.mark.parametrize(
    "build", [partial(trial, known=1), partial(trial, truth=False)]
)
def test_missing_benchmark_preconditions_are_invalid(
    build: Callable[[], Trace],
) -> None:
    assert_that(
        score(build())[2],
        equal_to("invalid"),
        "The trial did not report invalid evidence",
    )


def test_missing_predictions_have_no_error_value() -> None:
    loss = score(trial(mode=""))[0][0]
    error, coverage, clamped, _ = loss.accuracy()
    assert_that(
        (error, clamped, coverage, loss.travel()[1]),
        equal_to((None, None, 0, pytest.approx(0.2))),
        "Missing forecasts did not retain blank errors",
    )


def test_forecast_clamping_covers_only_the_expired_horizon() -> None:
    loss = score(trial())[0][0]
    error, coverage, clamped, full = loss.accuracy()
    assert_that(
        (coverage, error, full, clamped),
        equal_to(pytest.approx((0.5, 0.1, 1, 0.1))),
        "Clamping did not preserve the unclamped score",
    )


def test_stationary_holds_do_not_count_as_predictive_distance() -> None:
    loss = score(trial(distance=0, exhausted=True))[0][0]
    assert_that(
        (loss.travel()[0], loss.travel()[2]),
        equal_to((0, 1)),
        "Endpoint holding did not stay separate from distance",
    )


def test_delivery_latency_does_not_move_the_last_capture() -> None:
    loss = score(trial(latency=1, fresh=4, follow=4))[0][0]
    assert_that(
        loss.timing(),
        equal_to((0, 2, 4, 4)),
        "Latency did not preserve the original capture time",
    )


def test_follow_cannot_recover_an_earlier_loss() -> None:
    result = score(trial(repeat=True, follow=6))
    assert_that(
        [
            (last, fresh, follow)
            for last, _, fresh, follow in (loss.timing() for loss in result[0])
        ],
        equal_to([(0, 3, None), (3, 6, 6)]),
        "Follow did not respect episode boundaries",
    )


def test_the_generic_fixture_has_no_robocell_verdict() -> None:
    report = score(sample())
    assert_that(
        (report[2], report[0][0].accuracy()[0]),
        equal_to(("unscored", 0)),
        "The generic trial did not retain its unscored verdict",
    )


def test_each_loss_has_a_csv_row_even_without_a_forecast(
    tmp_path: Path,
) -> None:
    path = tmp_path / "episodes.csv"
    write(path, score(trial(repeat=True)))
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert_that(
        [(float(row["lost"]), not row["error"]) for row in rows],
        equal_to([(1, False), (5, True)]),
        "The CSV did not include both loss episodes",
    )


def test_premature_terminal_evidence_cannot_pass() -> None:
    source = trial()
    shortened = (*source()["events"][:-3], replace(source()["events"][-1], _time=18))
    assert_that(
        score(replace(source, _events=shortened))[2],
        equal_to("invalid"),
        "The incomplete trial did not report invalid evidence",
    )


def test_an_unseen_probe_cannot_replace_the_required_gate_crossing() -> None:
    source = trial()
    gate = c.Bend(c.Pose(1, 1.5, 0), 0.1, c.Point(1.5, 1.5))
    run = replace(
        source()["scenario"]()["run"], _experiment=c.Experiment(_bends=(gate,))
    )
    invalid = replace(source, _scenario=replace(source()["scenario"], _run=run))
    assert_that(
        score(invalid)[2],
        equal_to("invalid"),
        "The absent gate crossing did not invalidate the trial",
    )


def test_robot_crossing_is_reported_but_not_required() -> None:
    source = trial()
    gate = c.Bend(c.Pose(1.15, 0.5, 0), 0.75, c.Point(1.5, 0.5))
    run = replace(
        source()["scenario"]()["run"], _experiment=c.Experiment(_bends=(gate,))
    )
    result = score(replace(source, _scenario=replace(source()["scenario"], _run=run)))
    assert_that(
        (result[2], result[0][0].bends()[0][-1]),
        equal_to(("pass", False)),
        "The benchmark did not allow recovery before a crossing",
    )


def test_stale_delivery_cannot_end_a_loss() -> None:
    source = trial()
    events = list(source()["events"])
    view = observations(source, until=3)[-1]
    frame = view()["samples"]()["frames"][0]
    stale = replace(frame, _stamp=replace(frame()["stamp"], _captured=0))
    index = next(i for i, event in enumerate(events) if event()["data"] is view)
    events[index] = replace(
        events[index],
        _data=replace(view, _samples=c.Samples((stale,))),
    )
    assert_that(
        score(replace(source, _events=tuple(events)))[0][0].timing()[2],
        equal_to(None),
        "The stale frame did not leave the loss unresolved",
    )


def test_a_missing_world_and_observation_pair_invalidates_the_trial() -> None:
    source = trial()
    events = tuple(event for event in source()["events"] if event()["time"] != 2)
    assert_that(
        score(replace(source, _events=events))[2],
        equal_to("invalid"),
        "The missing tick did not invalidate the trial",
    )


@pytest.mark.parametrize(
    ("follow", "expected"), [(18.01, "pass"), (18.010000000001, "fail")]
)
def test_the_follow_deadline_is_exact_for_decimal_timestamps(
    follow: float, expected: str
) -> None:
    base = score(trial())[0][0]
    _, lost, fresh, _ = base.timing()
    loss = replace(
        base,
        _start=(2.01, lost, base.evidence()[0]),
        _end=(fresh, follow, base.bends()),
    )
    verdict = _verdict((loss,), ())
    assert_type(verdict, str)
    assert_that(
        verdict,
        equal_to(expected),
        "The follow deadline did not use decimal timestamps",
    )


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [(1.0, False), (1.0000000001, True)],
)
def test_a_rotated_gate_requires_motion_beyond_the_plane(
    endpoint: float, *, expected: bool
) -> None:
    gate = c.Bend(c.Pose(1, 1, pi / 2), 1, c.Point(1, 1.1))
    crossed = _crosses(gate, c.Point(1.1, 0.7), c.Point(1.1, endpoint))
    assert_type(crossed, bool)
    assert_that(
        crossed,
        equal_to(expected),
        "The projected endpoint did not respect the gate plane",
    )
