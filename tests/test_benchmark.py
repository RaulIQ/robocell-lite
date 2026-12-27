"""Physical preconditions of the released scenarios under reference policies."""

from dataclasses import replace
from pathlib import Path

import pytest

from robocell_lite import contracts as c
from robocell_lite import metrics, trace
from robocell_lite.benchmark import clearance
from robocell_lite.scenario import load
from robocell_lite.simulation import Advance, Simulation, Wait, run_trial


def fixture(name):
    return load(Path(__file__).parents[1] / "scenarios" / f"{name}.yaml")


def trial(scenario, policy):
    simulation = Simulation(scenario)
    run_trial(simulation, policy, scenario()["run"]()["seed"])
    return simulation.trace({"name": "reference"})


def frames(recording):
    return [
        event()["data"]
        for event in recording()["events"]
        if isinstance(event()["data"], c.Capture)
        and isinstance(event()["data"]()["sample"], c.Frame)
    ]


def views(recording):
    return trace.observations(recording, recording()["scenario"]()["run"]()["duration"])


def test_the_corridor_keeps_the_marker_in_sight():
    recording = trial(fixture("corridor"), Advance(0.5))
    assert all(f()["sample"]()["detections"] for f in frames(recording)), (
        "Straight following lost the marker"
    )


def test_controlled_loss_suppresses_only_the_marker():
    baseline = views(trial(fixture("corridor"), Advance(0.5)))
    recording = trial(fixture("dropout"), Advance(0.5))
    interrupted = views(recording)
    (loss,) = metrics.score(recording)[0]
    assert (
        loss.timing()[1],
        loss.timing()[2],
        all(f()["reason"] == "visible" for f in frames(recording)),
        [(v()["map"], v()["samples"]()["scans"]) for v in interrupted]
        == [(v()["map"], v()["samples"]()["scans"]) for v in baseline],
        interrupted[10]()["map"] != interrupted[20]()["map"],
    ) == (1, 2, True, True, True), (
        "Dropout altered depth or failed to hide a visible marker"
    )


@pytest.mark.parametrize("name,count", [("bend", 1), ("double-bend", 2)])
def test_bends_are_hidden_until_the_viewpoint_changes(name, count):
    recording = trial(fixture(name), Wait())
    result = metrics.score(recording)
    (loss,) = result[0]
    assert (
        result[2],
        result[1],
        [f()["reason"] for f in frames(recording) if not f()["sample"]()["detections"]][
            :1
        ],
        [(b[0], b[2] is not None) for b in loss.bends()],
    ) == ("fail", 0, ["occluded"], [(None, True)] * count), (
        "The fixture was invalid or a policy without predictions earned credit"
    )


@pytest.mark.parametrize("name,sign", [("junction-left", 1), ("junction-right", -1)])
def test_the_last_detection_identifies_the_entered_branch(name, sign):
    recording = trial(fixture(name), Wait())
    cameras = frames(recording)
    last = next(f for f in reversed(cameras) if f()["sample"]()["detections"])
    assert (
        recording()["scenario"]()["scene"]()["walls"]
        == fixture("junction-hidden")()["scene"]()["walls"]
        and sign * last()["sample"]()["detections"][0]()["position"]()["y"] > 1
        and cameras[-1]()["reason"] == "occluded"
    ), "Observed entry did not identify a branch before occlusion"


def test_neither_hidden_choice_reaches_the_controller():
    hidden = fixture("junction-hidden")
    opposite = replace(
        hidden,
        _scene=replace(
            hidden()["scene"], _target=fixture("junction-right")()["scene"]()["target"]
        ),
    )
    left = trial(hidden, Wait())
    right = trial(opposite, Wait())
    (loss,) = metrics.score(left)[0]
    assert (
        loss.timing()[1] < hidden()["scene"]()["target"]()["script"][1]()["time"],
        loss.timing()[2],
        views(left) == views(right),
        hidden()["scene"]()["target"]()["script"]
        != opposite()["scene"]()["target"]()["script"],
        frames(left)[-1]()["reason"],
    ) == (True, None, True, True, "occluded"), (
        "The concealed choice leaked through observations"
    )


@pytest.mark.parametrize(
    "name",
    [
        "corridor",
        "dropout",
        "bend",
        "double-bend",
        "junction-left",
        "junction-right",
        "junction-hidden",
    ],
)
def test_benchmark_routes_are_clear_at_the_example_seed(name):
    scenario = fixture(name)
    clearance(scenario)
    assert scenario()["run"]()["seed"] == 284, "The documented seed changed"


@pytest.mark.parametrize("x,y", [(1, 0), (0, 0.8)])
def test_colliding_spawns_are_invalid(x, y):
    scenario = fixture("corridor")
    robot = replace(scenario()["scene"]()["robot"], _pose=c.Pose(x, y, 0))
    with pytest.raises(ValueError, match="spawn"):
        clearance(replace(scenario, _scene=replace(scenario()["scene"], _robot=robot)))


def test_a_target_crossing_a_wall_between_ticks_is_invalid():
    scenario = fixture("corridor")
    target = replace(
        scenario()["scene"]()["target"], _script=(c.Instruction(0, c.Command(80, 0)),)
    )
    with pytest.raises(ValueError, match="target"):
        clearance(
            replace(scenario, _scene=replace(scenario()["scene"], _target=target))
        )


def test_a_route_can_cross_the_robot_spawn_later():
    scenario = fixture("corridor")
    robot = replace(scenario()["scene"]()["robot"], _pose=c.Pose(2, 0, 0))
    crossing = replace(scenario, _scene=replace(scenario()["scene"], _robot=robot))
    clearance(crossing)
    assert metrics.score(trial(crossing, Wait()))[1] > 0, (
        "The later collision did not reach the evaluator"
    )


def test_moving_discovers_the_bend_only_after_loss():
    result = metrics.score(trial(fixture("bend"), Advance(0.5)))
    (loss,) = result[0]
    assert (loss.timing()[1], loss.bends()[0][0]) == (5.2, 6.2), (
        "The bend was already known or never revealed"
    )


def test_an_initially_known_bend_is_invalid():
    scenario = fixture("bend")
    (gate,) = scenario()["run"]()["experiment"]()["bends"]
    experiment = replace(
        scenario()["run"]()["experiment"],
        _bends=(replace(gate, _probe=c.Point(0.5, 0)),),
    )
    known = replace(scenario, _run=replace(scenario()["run"], _experiment=experiment))
    assert metrics.score(trial(known, Wait()))[2] == "invalid", (
        "An already known gate counted as a hidden bend"
    )


def test_physical_losses_never_suppress_detections():
    assert not any(
        load(path)()["run"]()["experiment"]()["dropouts"]
        for path in (Path(__file__).parents[1] / "scenarios").glob("*.yaml")
        if path.stem != "dropout"
    ), "A physical case used artificial suppression"
