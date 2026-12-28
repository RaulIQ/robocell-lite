"""Evidence includes each command, diagnosis and prescribed revision."""

from dataclasses import replace

from hamcrest import assert_that, equal_to

from examples.predictive.trial import Trial
from robocell_lite import contracts as c
from robocell_lite import scenario, trace


def test_a_dropout_starts_the_waiting_control() -> None:
    trial = Trial(
        scenario.load("scenarios/dropout.yaml"), trace.Revisions("abc", "def")
    )
    modes = [
        d()["mode"]
        for e in trial("wait")()["events"]
        if c.diagnostics(d := e()["data"])
    ]
    assert_that(
        modes,
        equal_to(["Follow"] * 10 + ["Wait"] * 10 + ["Follow"] * 20),
        "Waiting did not match delivered misses",
    )


def test_recovery_keeps_clear_of_a_stationary_marker() -> None:
    base = scenario.load("scenarios/dropout.yaml")
    scene, run = base()["scene"], base()["run"]
    target = replace(scene()["target"], _script=(c.Instruction(0, c.Command(0, 0)),))
    experiment = replace(run()["experiment"], _dropouts=(c.Dropout(1, 8),))
    case = replace(
        base,
        _scene=replace(scene, _target=target),
        _run=replace(run, _duration=9, _experiment=experiment),
    )
    trial = Trial(case, trace.Revisions("abc", "def"))
    collisions = [
        variant
        for variant in ("cv", "predictive", "passive", "frozen", "advance")
        if any(c.contact(e()["data"]) for e in trial(variant)()["events"])
    ]
    assert_that(
        collisions, equal_to([]), "Recovery failed to clear the stationary marker"
    )
