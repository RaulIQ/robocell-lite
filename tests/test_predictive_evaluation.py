"""Analytical checks on paired times, refusals and follow windows."""

from hamcrest import assert_that, equal_to

from examples.predictive.evaluation import _Crossing, _Retention, forecasts, recovery
from examples.predictive.scenes import scenes
from robocell_lite import contracts as c
from robocell_lite import records
from robocell_lite.simulation import Simulation, Wait, run_trial
from robocell_lite.trace import Trace


def hidden() -> Trace:
    simulation = Simulation(scenes("dev")["w1.2_v0.20_lead0.5"])
    run_trial(simulation, Wait(), 284)
    return simulation.trace({"name": "wait"})


def estimate(side: int) -> c.Diagnostics:
    end = c.Point(5, 0.3 * side)
    return c.Diagnostics(
        "Predict",
        "blue",
        (
            c.Prediction(
                (c.Point(4.88, 0), c.Point(5, 0), end),
                (c.Forecast(22.5, end),),
                True,
                False,
            ),
        ),
    )


def test_a_refusal_cannot_be_scored_as_perfect() -> None:
    result, _ = forecasts(hidden(), {19.5: estimate(1)}, {})
    assert_that(
        (result["opportunities"], result["common"], result["predictive_error"]),
        equal_to((5, 0, None)),
        "An empty forecast did not stay missing",
    )


def test_a_wrong_first_turn_cannot_be_replaced_by_a_later_correction() -> None:
    result, _ = forecasts(hidden(), {}, {19.5: estimate(-1), 19.6: estimate(1)})
    assert_that(
        (result["first"], result["correct"], result["corrected"]),
        equal_to((19.5, False, 19.6)),
        "The first wrong hypothesis did not survive correction",
    )


def test_a_correct_diagnosis_without_follow_cannot_earn_recovery() -> None:
    assert_that(
        recovery(hidden())["success"],
        equal_to(False),
        "Waiting without Follow did not fail",
    )


def test_a_truncated_window_cannot_earn_two_seconds_of_follow() -> None:
    observed = frozenset(tick / 10 for tick in range(13, 33))
    assert_that(
        _Retention(observed, 10)(1.3)["retained2"],
        equal_to(False),
        "The truncated two-second follow did not fail",
    )


def test_known_walls_still_count_when_cv_leaves_the_map() -> None:
    grid = c.Map(c.Grid(c.Point(0, 0), 4, 1, 0.1), (0, 0, 100, -1))
    path = (c.Point(0.1, 0), c.Point(2.6, 0))
    assert_that(
        _Crossing(grid)(path, path[-1]),
        equal_to(True),
        "The forecast did not count the known wall before leaving the map",
    )


def test_repeating_the_first_corner_cannot_count_as_a_second_turn() -> None:
    inputs = records.wire(scenes("chain")["two_lead1"])
    inputs["run"]["experiment"]["dropouts"] = [{"start": 14, "end": 35}]
    simulation = Simulation(records.scenario(inputs))
    run_trial(simulation, Wait(), 284)
    recorded = simulation.trace({"name": "wait"})
    result, _ = forecasts(recorded, {}, {23.0: estimate(1)})
    assert_that(
        result["first_2"],
        equal_to(None),
        "The second corner did not remain unobserved",
    )
