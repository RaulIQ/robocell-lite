"""Public v2 views and v1 storage compatibility."""

from pathlib import Path

from hamcrest import assert_that, equal_to

from robocell_lite import contracts as c
from robocell_lite.scenario import load
from robocell_lite.simulation import Advance, Simulation, run_trial
from robocell_lite.v2 import Bridge, Cruise, Replay, View


def test_a_migrated_policy_reproduces_the_original_trial() -> None:
    scenario = load(Path(__file__).parents[1] / "examples" / "corner.yaml")
    original, migrated = Simulation(scenario), Simulation(scenario)
    run_trial(original, Advance(0.37), seed=793)
    run_trial(migrated, Bridge(Cruise(0.37)), seed=793)
    assert_that(
        migrated.trace({"speed": 0.37}),
        equal_to(original.trace({"speed": 0.37})),
        "The v2 policy did not reproduce the original events",
    )


def test_a_saved_trace_stops_at_the_requested_delivery() -> None:
    views = Replay(Path(__file__).parent / "fixtures" / "trace.json")(0.5)
    assert_that(
        [view.frames() for view in views],
        equal_to(
            [
                (((0, 0, (0.5, 0.5, 0)), (("amber", 1.5, 0.5),)),),
                (((0.5, 0.5, (0.5, 0.5, 0)), ()),),
            ],
        ),
        "Replay did not preserve the detection and sampled miss",
    )


def test_a_saved_scan_retains_the_observed_grid_and_pose() -> None:
    (view,) = Replay(Path(__file__).parent / "fixtures" / "trace.json")(0)
    assert_that(
        (view.pose(), view.grid(), view.scans()),
        equal_to(
            (
                (0, (0.5, 0.5, 0)),
                ((0, 0), 3, 2, 1, (0, 0, 100, -1, -1, -1)),
                (((0, 0, (0.5, 0.5, 0)), ((0, 1.9, "hit"),)),),
            ),
        ),
        "The public projection did not preserve map and range evidence",
    )


def test_no_delivery_doesnt_invent_a_camera_exposure() -> None:
    grid = c.Grid(c.Point(0, 0), 1, 1, 0.2)
    observation = c.Observation(
        0.3,
        c.Pose(1, 2, 0.2),
        c.Map(grid, (-1,)),
        c.Samples(),
    )
    assert_that(
        View(observation).frames(),
        equal_to(()),
        "The empty delivery did not remain empty",
    )
