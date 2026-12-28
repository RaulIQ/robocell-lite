"""The offline display separates evaluator truth from public evidence."""

from pathlib import Path

from hamcrest import assert_that, contains_string

from examples.predictive.replay import Replay
from examples.predictive.trial import Trial
from robocell_lite import scenario, trace


def test_the_replay_opens_before_rotation(tmp_path: Path) -> None:
    trial = Trial(
        scenario.load("scenarios/dropout.yaml"), trace.Revisions("abc", "def")
    )
    page = tmp_path / "example.html"
    Replay(trial("cv"), 1.4)(page)
    assert_that(
        page.read_text(),
        contains_string('value="13"'),
        "Replay did not open a step early",
    )
