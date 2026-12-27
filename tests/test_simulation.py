"""One external policy loop exercises the headless simulator."""

from dataclasses import dataclass, replace
from decimal import Decimal
from math import inf, nan
from pathlib import Path
from typing import final, override

import pytest
from hamcrest import assert_that, equal_to

from robocell_lite import contracts as c
from robocell_lite import metrics, trace
from robocell_lite.geometry import cell
from robocell_lite.scenario import load
from robocell_lite.simulation import Advance, Simulation, Wait, run_trial


def corner() -> c.Scenario:
    return load(Path(__file__).parents[1] / "examples" / "corner.yaml")


def trial(policy: c.Policy) -> trace.Trace:
    simulation = Simulation(corner())
    run_trial(simulation, policy, 931)
    return simulation.trace({"name": "test"})


@pytest.mark.parametrize(
    ("policy", "visible"),
    [(Wait(), False), (Advance(0.5), True)],
)
def test_only_moving_reveals_the_hidden_marker(
    policy: c.Policy,
    *,
    visible: bool,
) -> None:
    recording = trial(policy)
    views = trace.observations(
        recording, recording()["scenario"]()["run"]()["duration"]
    )
    assert_that(
        (
            recording()["events"][1]()["data"],
            any(f()["detections"] for o in views for f in o()["samples"]()["frames"]),
            metrics.score(recording)[1],
        ),
        equal_to(
            (
                c.Capture(views[0]()["samples"]()["frames"][0], "occluded"),
                visible,
                0,
            )
        ),
        "Visibility did not depend on viewpoint",
    )


def test_only_advancing_reveals_the_hidden_passage() -> None:
    grid = corner()()["scene"]()["grid"]
    column, row = cell(grid, c.Point(1.7, 0.9))
    index = row * grid()["width"] + column
    assert_that(
        [
            trace.observations(trial(policy), 3)[-1]()["map"]()["cells"][index]
            for policy in (Wait(), Advance(0.5))
        ],
        equal_to([-1, 0]),
        "The passage did not change from unknown to free",
    )


def test_another_trial_cannot_change_retained_evidence() -> None:
    simulation = Simulation(corner())
    run_trial(simulation, Advance(0.45), 384)
    first = simulation.trace({"speed": 0.45})
    run_trial(simulation, Wait(), 123)
    run_trial(simulation, Advance(0.45), 384)
    assert_that(
        simulation.trace({"speed": 0.45}),
        equal_to(first),
        "The repeated trial did not reproduce the original trace",
    )


@final
@dataclass(frozen=True)
class Probe(c.Policy):
    """Collect every input since controller reset."""

    _inputs: list[c.Observation]

    @override
    def reset(self) -> None:
        self._inputs.clear()

    @override
    def step(self, observation: c.Observation) -> c.Action:
        self._inputs.append(observation)
        return c.Action(c.Command(0, 0), c.Diagnostics("Wait", "blue"))


def test_only_nonterminal_observations_reach_the_reset_policy() -> None:
    simulation = Simulation(corner())
    inputs: list[c.Observation] = []
    policy = Probe(inputs)
    run_trial(simulation, policy, 12)
    run_trial(simulation, policy, 873)
    recording = simulation.trace({"name": "probe"})
    assert_that(
        tuple(inputs),
        equal_to(trace.observations(recording, corner()()["run"]()["duration"])[:-1]),
        "The policy did not receive exactly the current nonterminal inputs",
    )


def test_delayed_depth_is_mapped_before_publishing_the_delivery() -> None:
    scenario = corner()
    camera = replace(
        scenario()["camera"], _depth=c.Schedule(5, 0.2), _detection=c.Schedule(10, 0.1)
    )
    simulation = Simulation(replace(scenario, _camera=camera))
    first = simulation.reset(seed=11)
    second = simulation.step(c.Command(1, 0))
    third = simulation.step(c.Command(1, 0))
    assert_that(
        (
            first()["samples"],
            second()["samples"]()["frames"][0]()["stamp"]()["captured"],
            first()["map"] == second()["map"],
            third()["samples"]()["scans"][0]()["stamp"]()["captured"],
            third()["samples"]()["scans"][0]()["stamp"]()["pose"],
            third()["map"] == first()["map"],
        ),
        equal_to((c.Samples(), 0, True, 0, first()["pose"], False)),
        "Delivery or mapping did not respect latency",
    )


def test_a_swept_contact_precedes_capture_from_the_stopped_pose() -> None:
    scenario = corner()
    wall = c.Wall(c.Point(0.201, -1), c.Point(0.201, 1))
    simulation = Simulation(
        replace(scenario, _scene=replace(scenario()["scene"], _walls=(wall,)))
    )
    first = simulation.reset(seed=13)
    action = c.Action(c.Command(1, 0), c.Diagnostics("Go", "blue"))
    observation = simulation.step(action)
    events = simulation.trace({"name": "go"})()["events"]
    stamp = c.Stamp(observation()["time"], observation()["time"], observation()["pose"])
    stop = c.Command(0, 0)
    assert_that(
        (
            tuple(event()["data"] for event in events),
            0 < events[6]()["time"] < observation()["time"],
        ),
        equal_to(
            (
                (
                    c.World(
                        first()["pose"], scenario()["scene"]()["target"]()["pose"], stop
                    ),
                    c.Capture(first()["samples"]()["frames"][0], "occluded"),
                    c.Capture(first()["samples"]()["scans"][0], "depth"),
                    first,
                    action()["command"],
                    action()["diagnostics"],
                    c.Contact("wall", 0, observation()["pose"], _repeated=False),
                    c.World(observation()["pose"], c.Pose(2.01, 1.2, 0), stop),
                    c.Capture(c.Frame(stamp, ()), "occluded"),
                    c.Capture(observation()["samples"]()["scans"][0], "depth"),
                    observation,
                ),
                True,
            ),
        ),
        "A blocked step did not sample the stopped pose in event order",
    )


@pytest.mark.parametrize(
    "decision",
    [
        c.Command(nan, 0),
        c.Command(Decimal("0.1"), 0),
        c.Command(0, inf),
        c.Command(_linear=True, _angular=0),
        42,
        c.Action(c.Command(1, 0), "bad"),
    ],
)
def test_bad_commands_cannot_advance_the_tick(
    decision: c.Command | c.Action,
) -> None:
    simulation = Simulation(corner())
    simulation.reset(234)
    with pytest.raises(ValueError, match=r"finite number|velocity command"):
        simulation.step(decision)
    assert_that(
        simulation.step(c.Command(0, 0))()["time"],
        equal_to(0.1),
        "The clock did not start at the first valid command",
    )


def test_a_terminal_state_cannot_accept_another_decision() -> None:
    simulation = Simulation(corner())
    run_trial(simulation, Wait(), 23)
    with pytest.raises(RuntimeError, match="finished"):
        simulation.step(c.Command(1, 0))
    assert_that(
        simulation.trace({"name": "wait"})()["events"][-1]()["data"],
        equal_to("finished"),
        "The recording did not end at termination",
    )


def test_an_uninitialized_simulation_cannot_step() -> None:
    with pytest.raises(RuntimeError, match="reset"):
        Simulation(corner()).step(c.Command(1, 0))


def test_exported_loss_metrics_match_offline_scoring(tmp_path: Path) -> None:
    scenario = corner()
    run = replace(scenario()["run"], _experiment=c.Experiment((c.Dropout(2.2, 2.5),)))
    simulation = Simulation(replace(scenario, _run=run))
    report = run_trial(simulation, Advance(0.5), 472)
    path = tmp_path / "trace.json"
    revisions = trace.Revisions("abc", "def")
    trace.write(path, simulation.trace({"speed": 0.5}, revisions))
    saved = trace.read(path)
    assert_that(
        (
            saved()["scenario"]()["run"]()["seed"],
            saved()["controller"],
            saved()["revisions"],
            metrics.score(saved),
            len(report[0]),
        ),
        equal_to((472, {"speed": 0.5}, revisions, report, 1)),
        "Trace export did not preserve provenance or episode evidence",
    )


@pytest.mark.parametrize(
    "diagnostics",
    [
        c.Diagnostics(
            "Predict",
            "blue",
            (
                c.Prediction(
                    (c.Point(0, 0), c.Point(nan, 1)),
                    (),
                    _validated=True,
                    _exhausted=False,
                ),
            ),
        ),
        c.Diagnostics(
            "Predict",
            "blue",
            (
                c.Prediction(
                    (),
                    (c.Forecast(inf, c.Point(0, 0)),),
                    _validated=True,
                    _exhausted=False,
                ),
            ),
        ),
        c.Diagnostics(
            "Predict",
            "blue",
            (c.Prediction((), (), _validated=True, _exhausted=False),) * 2,
        ),
        c.Diagnostics("Predict", "blue", ("bad",)),
        c.Diagnostics("Predict", 42),
    ],
)
def test_invalid_diagnostics_cannot_corrupt_evidence_or_consume_time(
    diagnostics: c.Diagnostics,
    tmp_path: Path,
) -> None:
    simulation = Simulation(corner())
    simulation.reset(304)
    before = simulation.trace({"name": "external"})
    with pytest.raises(ValueError, match="diagnostics"):
        simulation.step(c.Action(c.Command(1, 0), diagnostics))
    path = tmp_path / "trace.json"
    trace.write(path, simulation.trace(before()["controller"]))
    assert_that(
        (trace.read(path), simulation.step(c.Command(0, 0))()["time"]),
        equal_to((before, 0.1)),
        "A rejected decision did not leave the trial intact",
    )


def test_a_trace_cannot_change_with_the_policy_settings() -> None:
    simulation = Simulation(corner())
    simulation.reset(seed=284)
    settings = {"motion": {"speed": 0.41}}
    recording = simulation.trace(controller=settings)
    settings["motion"]["speed"] = 0.19
    assert_that(
        recording()["controller"],
        equal_to({"motion": {"speed": 0.41}}),
        "The trace did not preserve the original policy settings",
    )
