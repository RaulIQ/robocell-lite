"""Public headless trials and optional comparisons with Bench."""

from pathlib import Path

import pytest
from hamcrest import assert_that, calling, equal_to, raises
from robocell_core.contracts import Command

from robocell_lite.scenario import load
from robocell_lite.simulation import Simulation, run_trial
from robocell_lite.trial import opened


def test_a_trial_returns_only_delivered_observations_until_completion() -> None:
    trial = opened(load(Path(__file__).parents[1] / "examples/minimal.yaml"))
    first = trial.reset(573)
    last = first
    for _ in range(40):
        last = trial.step(Command(0, 0))
    assert_that(
        (
            first()["samples"]()["frames"],
            last()["time"],
            trial.finished(),
            trial.metrics(),
        ),
        equal_to(((), 4, True, ((), 0, "unscored"))),
        "The trial did not respect sensor latency, duration or scoring",
    )


def test_a_trial_cannot_open_an_overlapping_spawn(tmp_path: Path) -> None:
    source = Path(__file__).parents[1] / "examples/minimal.yaml"
    path = tmp_path / "overlap.yaml"
    path.write_text(source.read_text("utf-8").replace("y: 1.5", "y: 0.1"), "utf-8")
    assert_that(
        calling(opened).with_args(load(path)),
        raises(ValueError, "spawn"),
        "The trial did not reject the overlapping spawn",
    )


@pytest.mark.parametrize("predictive", [False, True], ids=["Search", "Predictive"])
def test_bench_reproduces_the_original_decisions_and_score(predictive: bool) -> None:
    bench = pytest.importorskip("robocell_bench.trial")
    policy = pytest.importorskip("robocell_algorithms.lite").Lite("blue", predictive)
    scenario = load(Path(__file__).parents[1] / "scenarios/bend.yaml")
    original = Simulation(scenario)
    expected = run_trial(original, policy, seed=728)
    trial = opened(scenario)
    public, report = bench.Trial(trial, 728, 65).run(policy)
    assert_that(
        (trial.trace({}), report, report[0][0].accuracy(), public.compare(policy)),
        equal_to((original.trace({}), expected, (None, 0, None, 0), ())),
        "Bench changed a decision, missing forecast or outcome",
    )


@pytest.mark.parametrize("predictive", [False, True], ids=["Search", "Predictive"])
def test_bench_cannot_score_a_trial_beyond_its_decision_limit(predictive: bool) -> None:
    bench = pytest.importorskip("robocell_bench.trial")
    policy = pytest.importorskip("robocell_algorithms.lite").Lite("blue", predictive)
    trial = opened(load(Path(__file__).parents[1] / "scenarios/bend.yaml"))
    assert_that(
        calling(bench.Trial(trial, 417, 64).run).with_args(policy),
        raises(RuntimeError, "decision limit"),
        "Bench did not stop at the decision limit",
    )
