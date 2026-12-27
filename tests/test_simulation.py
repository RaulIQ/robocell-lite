"""One external policy loop exercises the headless simulator."""

from dataclasses import replace
from math import inf, nan
from pathlib import Path
from typing import final

import pytest

from robocell_lite import contracts as c
from robocell_lite import metrics, trace
from robocell_lite.geometry import cell
from robocell_lite.scenario import load
from robocell_lite.simulation import Advance, Simulation, Wait, run_trial


def corner():
    return load(Path(__file__).parents[1] / "examples" / "corner.yaml")


def trial(policy):
    simulation = Simulation(corner())
    run_trial(simulation, policy, 931)
    return simulation.trace({"name": "test"})


@pytest.mark.parametrize("policy,visible", [(Wait(), False), (Advance(0.5), True)])
def test_only_moving_reveals_the_hidden_marker(policy, visible):
    recording = trial(policy)
    views = trace.observations(recording, recording.scenario.run.duration)
    assert (
        recording.events[1].data.reason,
        any(f.detections for o in views for f in o.samples.frames),
        metrics.score(recording).contacts,
    ) == ("occluded", visible, 0), "Visibility did not depend on viewpoint"


def test_only_advancing_reveals_the_hidden_passage():
    grid = corner().scene.grid
    column, row = cell(grid, c.Point(1.7, 0.9))
    index = row * grid.width + column
    assert [
        trace.observations(trial(policy), 3)[-1].map.cells[index]
        for policy in (Wait(), Advance(0.5))
    ] == [-1, 0], "The passage did not change from unknown to free"


def test_another_trial_cannot_change_retained_evidence():
    simulation = Simulation(corner())
    run_trial(simulation, Advance(0.45), 384)
    first = simulation.trace({"speed": 0.45})
    run_trial(simulation, Wait(), 123)
    run_trial(simulation, Advance(0.45), 384)
    assert simulation.trace({"speed": 0.45}) == first, "A reset retained trial state"


@final
class Probe:
    """Collect every input since controller reset."""

    def reset(self):
        self.inputs = []

    def step(self, observation):
        self.inputs.append(observation)
        return c.Action(c.Command(0, 0), c.Diagnostics("Wait", "blue"))


def test_the_controller_receives_only_nonterminal_observations_after_reset():
    simulation = Simulation(corner())
    policy = Probe()
    run_trial(simulation, policy, 12)
    run_trial(simulation, policy, 873)
    recording = simulation.trace({"name": "probe"})
    assert (
        tuple(policy.inputs)
        == trace.observations(recording, corner().run.duration)[:-1]
    ), "Private or stale evidence reached the policy"


def test_delayed_depth_is_mapped_before_publishing_the_delivery():
    scenario = corner()
    camera = replace(
        scenario.camera, depth=c.Schedule(5, 0.2), detection=c.Schedule(10, 0.1)
    )
    simulation = Simulation(replace(scenario, camera=camera))
    first = simulation.reset(seed=11)
    second = simulation.step(c.Command(1, 0))
    third = simulation.step(c.Command(1, 0))
    assert (
        first.samples,
        second.samples.frames[0].stamp.captured,
        first.map == second.map,
        third.samples.scans[0].stamp.captured,
        third.samples.scans[0].stamp.pose,
        third.map == first.map,
    ) == (c.Samples(), 0, True, 0, first.pose, False), (
        "Delivery or mapping ignored latency"
    )


def test_a_swept_contact_precedes_capture_from_the_stopped_pose():
    scenario = corner()
    wall = c.Wall(c.Point(0.201, -1), c.Point(0.201, 1))
    simulation = Simulation(
        replace(scenario, scene=replace(scenario.scene, walls=(wall,)))
    )
    simulation.reset(seed=13)
    observation = simulation.step(
        c.Action(c.Command(1, 0), c.Diagnostics("Go", "blue"))
    )
    events = simulation.trace({"name": "go"}).events
    assert (
        tuple(type(event.data) for event in events),
        0 < events[6].time < observation.time,
        events[6].data.pose
        == events[7].data.robot
        == observation.pose
        == events[8].data.sample.stamp.pose,
        events[7].data.velocity,
    ) == (
        (
            c.World,
            c.Capture,
            c.Capture,
            c.Observation,
            c.Command,
            c.Diagnostics,
            c.Contact,
            c.World,
            c.Capture,
            c.Capture,
            c.Observation,
        ),
        True,
        True,
        c.Command(0, 0),
    ), "A blocked step sampled the proposed pose or misordered its events"


@pytest.mark.parametrize(
    "decision",
    [
        c.Command(nan, 0),
        c.Command(0, inf),
        c.Command(True, 0),
        42,
        c.Action(c.Command(1, 0), "bad"),
    ],
)
def test_bad_commands_cannot_advance_the_tick(decision):
    simulation = Simulation(corner())
    simulation.reset(234)
    with pytest.raises(ValueError):
        simulation.step(decision)
    assert simulation.step(c.Command(0, 0)).time == 0.1, (
        "An invalid action consumed time"
    )


def test_a_terminal_state_cannot_accept_another_decision():
    simulation = Simulation(corner())
    run_trial(simulation, Wait(), 23)
    with pytest.raises(RuntimeError, match="finished"):
        simulation.step(c.Command(1, 0))
    assert simulation.trace({"name": "wait"}).events[-1].data == "finished", (
        "A command followed termination"
    )


def test_an_uninitialized_simulation_cannot_step():
    with pytest.raises(RuntimeError, match="reset"):
        Simulation(corner()).step(c.Command(1, 0))


def test_exported_loss_metrics_match_offline_scoring(tmp_path):
    scenario = corner()
    run = replace(scenario.run, experiment=c.Experiment((c.Dropout(2.2, 2.5),)))
    simulation = Simulation(replace(scenario, run=run))
    report = run_trial(simulation, Advance(0.5), 472)
    path = tmp_path / "trace.json"
    revisions = trace.Revisions("abc", "def")
    trace.write(path, simulation.trace({"speed": 0.5}, revisions))
    saved = trace.read(path)
    assert (
        saved.scenario.run.seed,
        saved.controller,
        saved.revisions,
        metrics.score(saved),
        len(report.episodes),
    ) == (472, {"speed": 0.5}, revisions, report, 1), (
        "Trace export lost provenance or episode evidence"
    )


@pytest.mark.parametrize(
    "diagnostics",
    [
        c.Diagnostics(
            "Predict",
            "blue",
            (c.Prediction((c.Point(0, 0), c.Point(nan, 1)), (), True, False),),
        ),
        c.Diagnostics(
            "Predict",
            "blue",
            (c.Prediction((), (c.Forecast(inf, c.Point(0, 0)),), True, False),),
        ),
        c.Diagnostics("Predict", "blue", (c.Prediction((), (), True, False),) * 2),
        c.Diagnostics("Predict", "blue", ("bad",)),
        c.Diagnostics("Predict", 42),
    ],
)
def test_invalid_diagnostics_cannot_corrupt_evidence_or_consume_time(
    diagnostics, tmp_path
):
    simulation = Simulation(corner())
    simulation.reset(304)
    before = simulation.trace({"name": "external"})
    with pytest.raises(ValueError):
        simulation.step(c.Action(c.Command(1, 0), diagnostics))
    path = tmp_path / "trace.json"
    trace.write(path, simulation.trace(before.controller))
    assert (trace.read(path), simulation.step(c.Command(0, 0)).time) == (before, 0.1), (
        "A rejected decision altered the trial"
    )
