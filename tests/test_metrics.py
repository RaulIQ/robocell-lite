"""Loss scoring against controlled deliveries, decisions and private poses."""

import csv
from dataclasses import replace
from math import pi
from pathlib import Path

import pytest

from robocell_lite import contracts as c
from robocell_lite.metrics import _crosses, _verdict, score, write
from robocell_lite.trace import Trace, read


def sample():
    return read(Path(__file__).parent / "fixtures" / "trace.json")


def trial(
    *,
    fresh=3,
    follow=3,
    marker="amber",
    mode="Predict",
    distance=0.2,
    endpoint=1.2,
    known=2,
    exhausted=False,
    validated=True,
    collision=False,
    latency=0,
    repeat=False,
    diagnostic="amber",
    truth=True,
):
    scenario = sample().scenario
    scenario = replace(
        scenario, camera=replace(scenario.camera, detection=c.Schedule(1, latency))
    )
    gate = c.Bend(c.Pose(1, 0.5, 0), 0.75, c.Point(1.5, 0.5))
    run = c.Run(1, 19, 284, c.Experiment(bends=(gate,)))
    events = []

    def emit(tick, data):
        events.append(c.Event(tick, len(events), data))

    for tick in range(20):
        robot = c.Pose(0.9 + (distance if tick >= 2 else 0), 0.5, 0)
        target = c.Pose(1.3 if tick >= 2 else 0.8, 0.5, 0)
        if truth:
            emit(tick, c.World(robot, target, c.Command(0, 0)))
        samples = c.Samples()
        if (
            tick == latency
            or tick == 1 + latency
            or tick == fresh
            or (repeat and tick in (5, 6))
        ):
            detections = ()
            if tick == latency or tick == fresh or tick == 6:
                detections = (
                    c.Detection(
                        marker if tick == fresh else "amber",
                        c.Point(target.x, target.y),
                    ),
                )
            samples = c.Samples(
                (c.Frame(c.Stamp(tick - latency, tick, robot), detections),)
            )
        grid = c.Map(
            scenario.scene.grid, (0, 0 if tick >= known else -1, -1, -1, -1, -1)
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
            emit(tick, c.Contact("wall", 0, robot, False))
    emit(19, "finished")
    return Trace(replace(scenario, run=run), tuple(events), {"name": "synthetic"})


def test_the_first_hidden_bend_accepts_both_exact_thresholds():
    assert score(trial(follow=16)).verdict == "pass", (
        "An exact benchmark threshold failed"
    )


def test_map_and_gate_evidence_remain_separate_from_recovery():
    episode = score(trial()).episodes[0]
    bend = episode.bends[0]
    assert (
        episode.last,
        episode.lost,
        episode.fresh,
        episode.follow,
        episode.mapped,
        bend.discovered,
        bend.extended,
        bend.target,
        bend.robot,
        bend.hidden,
    ) == (0, 1, 3, 3, pytest.approx(1 / 6), 2, 1, 2, 2, True), (
        "Loss evidence was misaligned"
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"marker": "other"},
        {"diagnostic": "other"},
        {"follow": 30},
        {"mode": "Observe"},
        {"mode": ""},
        {"endpoint": 0.95},
        {"endpoint": 1.0},
        {"follow": 17},
        {"distance": 0.19999},
        {"exhausted": True},
        {"validated": False},
        {"collision": True},
    ],
)
def test_insufficient_evidence_cannot_earn_predictive_credit(changes):
    assert score(trial(**changes)).verdict == "fail", "A requirement was ignored"


@pytest.mark.parametrize("changes", [{"known": 1}, {"truth": False}])
def test_missing_benchmark_preconditions_are_invalid(changes):
    assert score(trial(**changes)).verdict == "invalid", (
        "An invalid trial earned credit"
    )


def test_missing_predictions_have_no_error_value():
    loss = score(trial(mode="")).episodes[0]
    assert (loss.error, loss.clamped_error, loss.coverage, loss.observation) == (
        None,
        None,
        0,
        pytest.approx(0.2),
    ), "Missing predictions were imputed"


def test_forecast_clamping_covers_only_the_expired_horizon():
    loss = score(trial()).episodes[0]
    assert (
        loss.coverage,
        loss.error,
        loss.clamped_coverage,
        loss.clamped_error,
    ) == pytest.approx((0.5, 0.1, 1, 0.1)), "Clamping changed the original coverage"


def test_stationary_endpoint_time_is_separate_from_predictive_distance():
    loss = score(trial(distance=0, exhausted=True)).episodes[0]
    assert (loss.predictive, loss.hold) == (0, 1), "Endpoint holding earned distance"


def test_delivery_latency_does_not_move_the_last_capture():
    loss = score(trial(latency=1, fresh=4, follow=4)).episodes[0]
    assert (loss.last, loss.lost, loss.fresh, loss.follow) == (0, 2, 4, 4), (
        "Capture and delivery were conflated"
    )


def test_follow_after_another_loss_cannot_recover_the_previous_episode():
    result = score(trial(repeat=True, follow=6))
    assert [(loss.last, loss.fresh, loss.follow) for loss in result.episodes] == [
        (0, 3, None),
        (3, 6, 6),
    ], "Follow crossed an episode boundary"


def test_the_generic_fixture_has_no_robocell_verdict():
    report = score(sample())
    assert (report.verdict, report.episodes[0].error) == ("unscored", 0), (
        "Generic results were misclassified"
    )


def test_each_loss_has_a_csv_row_even_without_a_forecast(tmp_path):
    path = tmp_path / "episodes.csv"
    write(path, score(trial(repeat=True)))
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(float(row["lost"]), row["error"] == "") for row in rows] == [
        (1, False),
        (5, True),
    ], "CSV omitted missing estimates"


def test_premature_terminal_evidence_cannot_pass():
    source = trial()
    shortened = source.events[:-3] + (replace(source.events[-1], time=18),)
    assert score(replace(source, events=shortened)).verdict == "invalid", (
        "An incomplete trial passed"
    )


def test_an_unseen_probe_cannot_replace_the_required_gate_crossing():
    source = trial()
    gate = c.Bend(c.Pose(1, 1.5, 0), 0.1, c.Point(1.5, 1.5))
    run = replace(source.scenario.run, experiment=c.Experiment(bends=(gate,)))
    invalid = replace(source, scenario=replace(source.scenario, run=run))
    assert score(invalid).verdict == "invalid", (
        "A target outside the gate counted as crossing"
    )


def test_first_gate_crossing_by_the_robot_is_reported_but_not_required():
    source = trial()
    gate = c.Bend(c.Pose(1.15, 0.5, 0), 0.75, c.Point(1.5, 0.5))
    run = replace(source.scenario.run, experiment=c.Experiment(bends=(gate,)))
    result = score(replace(source, scenario=replace(source.scenario, run=run)))
    assert (result.verdict, result.episodes[0].bends[0].hidden) == ("pass", False), (
        "Robot crossing became a requirement"
    )


def test_stale_delivery_cannot_end_a_loss():
    source = trial()
    events = list(source.events)
    i = next(
        i
        for i, e in enumerate(events)
        if e.time == 3 and isinstance(e.data, c.Observation)
    )
    frame = events[i].data.samples.frames[0]
    stale = replace(frame, stamp=replace(frame.stamp, captured=0))
    events[i] = replace(
        events[i], data=replace(events[i].data, samples=c.Samples((stale,)))
    )
    assert score(replace(source, events=tuple(events))).episodes[0].fresh is None, (
        "A stale delivery ended the loss"
    )


def test_a_missing_world_and_observation_pair_invalidates_the_trial():
    source = trial()
    events = tuple(event for event in source.events if event.time != 2)
    assert score(replace(source, events=events)).verdict == "invalid", (
        "A missing tick inflated predictive travel"
    )


@pytest.mark.parametrize(
    "follow, expected", [(18.01, "pass"), (18.010000000001, "fail")]
)
def test_the_follow_deadline_is_exact_for_decimal_timestamps(follow, expected):
    loss = replace(score(trial()).episodes[0], last=2.01, follow=follow)
    assert _verdict((loss,), ()) == expected, "The deadline moved due to rounding"


@pytest.mark.parametrize("endpoint, expected", [(1.0, False), (1.0000000001, True)])
def test_a_rotated_gate_requires_motion_beyond_the_plane(endpoint, expected):
    gate = c.Bend(c.Pose(1, 1, pi / 2), 1, c.Point(1, 1.1))
    assert _crosses(gate, c.Point(1.1, 0.7), c.Point(1.1, endpoint)) == expected, (
        "Projection error changed the crossing"
    )
