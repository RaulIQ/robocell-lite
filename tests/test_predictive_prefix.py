from dataclasses import replace

from hamcrest import assert_that, equal_to

from examples.predictive.prefix import Prefix
from examples.predictive.trial import Trial
from robocell_lite import contracts as c
from robocell_lite import scenario, trace


def test_a_changed_command_before_loss_cannot_pass_pairing() -> None:
    inputs = scenario.load("scenarios/dropout.yaml")
    left = trace.Trace(inputs, (c.Event(0.7, 0, c.Command(0.17, 0)),), {})
    right = trace.Trace(inputs, (c.Event(0.7, 0, c.Command(0.11, 0)),), {})
    assert_that(
        Prefix(0.8)(left, right),
        equal_to(False),
        "The pairing check did not detect a command mismatch",
    )


def test_different_commands_at_loss_do_not_break_pairing() -> None:
    inputs = scenario.load("scenarios/dropout.yaml")
    left = trace.Trace(inputs, (c.Event(0.7, 0, c.Command(0.17, 0)),), {})
    right = trace.Trace(inputs, (c.Event(0.7, 0, c.Command(0.11, 0)),), {})
    assert_that(
        Prefix(0.7)(left, right),
        equal_to(True),
        "The comparison did not allow the first recovery action",
    )


def test_a_hidden_stop_cannot_change_predictions_or_actions_before_delivery() -> None:
    inputs = scenario.load("scenarios/dropout.yaml")
    target = inputs()["scene"]()["target"]
    stop = c.Instruction(1.0, c.Command(0, 0))
    stopped = replace(target, _script=(*target()["script"], stop))
    twin = replace(inputs, _scene=replace(inputs()["scene"], _target=stopped))
    streams = [
        tuple(
            data
            for event in Trial(case, trace.Revisions("simulation", "policy"))(
                "predictive"
            )()["events"]
            if event()["time"] < 2
            and (
                c.observation(data := event()["data"])
                or c.command(data)
                or c.diagnostics(data)
            )
        )
        for case in (inputs, twin)
    ]
    assert_that(
        streams[0],
        equal_to(streams[1]),
        "Unobservable motion did not leave the decision history unchanged",
    )
