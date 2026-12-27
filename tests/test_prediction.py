"""Known solutions and information boundaries for the prediction example."""

import csv
from pathlib import Path
from xml.etree import ElementTree

import pytest
from hamcrest import assert_that, equal_to

from examples.prediction import Tracking, compare, velocity
from robocell_lite import contracts as c
from robocell_lite import scenario, trace


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("research") / "results"
    compare(output)
    return output


def test_the_errors_match_both_analytical_solutions(results: Path) -> None:
    with (results / "comparison.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert_that(
        [
            (
                row["condition"],
                row["method"],
                int(row["seed"]),
                int(row["samples"]),
                float(row["coverage"]),
                float(row["mean_error_m"]),
            )
            for row in rows
        ],
        equal_to(
            [
                ("steady", "position", 284, 10, 1, pytest.approx(0.325, abs=1e-12)),
                ("steady", "velocity", 284, 10, 1, pytest.approx(0, abs=1e-12)),
                ("stop", "position", 284, 10, 1, pytest.approx(0.05, abs=1e-12)),
                ("stop", "velocity", 284, 10, 1, pytest.approx(0.275, abs=1e-12)),
            ]
        ),
        "A comparison did not match the analytical mean over all ten endpoints",
    )


@pytest.mark.parametrize("condition", ["steady", "stop"])
def test_both_policies_receive_identical_observations(
    results: Path, condition: str
) -> None:
    inputs = scenario.load(results / f"{condition}.yaml")
    left, right = (
        trace.read(results / f"{condition}-{name}.json")
        for name in ("position", "velocity")
    )
    assert_that(
        (
            left()["scenario"],
            right()["scenario"],
            trace.observations(left, inputs()["run"]()["duration"]),
        ),
        equal_to(
            (inputs, inputs, trace.observations(right, inputs()["run"]()["duration"]))
        ),
        "Changing the forecast did not preserve the scene and delivered observations",
    )


@pytest.mark.parametrize("method", ["position", "velocity"])
def test_a_hidden_stop_cannot_change_forecasts_before_reacquisition(
    results: Path, method: str
) -> None:
    def forecasts(condition: str) -> list[c.Diagnostics]:
        recording = trace.read(results / f"{condition}-{method}.json")
        return [
            event()["data"]
            for event in recording()["events"]
            if 1 <= event()["time"] < 2 and isinstance(event()["data"], c.Diagnostics)
        ]

    assert_that(
        forecasts("stop"),
        equal_to(forecasts("steady")),
        "A private target command affected the predictions before the next detection",
    )


def history() -> tuple[Tracking, c.Observation]:
    policy = Tracking("amber", 0.1, velocity)
    pose = c.Pose(-3, 1, 0)
    grid = c.Map(c.Grid(c.Point(-4, 0), 1, 1, 2), (-1,))
    for capture, delivery, marker, point in (
        (0.25, 0.5, "amber", c.Point(1, -3)),
        (0.75, 1.1, "amber", c.Point(3, -4)),
        (0.75, 1.2, "amber", c.Point(0, 0)),
        (1.2, 1.4, "other", c.Point(20, 10)),
    ):
        frame = c.Frame(c.Stamp(capture, delivery, pose), (c.Detection(marker, point),))
        policy.step(c.Observation(delivery, pose, grid, c.Samples((frame,), ())))
    return policy, c.Observation(1.9, pose, grid, c.Samples((), ()))


def test_velocity_uses_distinct_capture_times_in_both_dimensions() -> None:
    policy, gap = history()
    endpoint = c.Point(8, -6.5)
    forecast = c.Prediction(
        (c.Point(3, -4), endpoint), (c.Forecast(2, endpoint),), False, False
    )
    assert_that(
        policy.step(gap),
        equal_to(
            c.Action(c.Command(0, 0), c.Diagnostics("Predict", "amber", (forecast,)))
        ),
        "The forecast did not use both coordinates and the original capture times",
    )


def test_reset_cannot_reuse_sightings_from_an_earlier_trial() -> None:
    policy, gap = history()
    policy.reset()
    assert_that(
        policy.step(gap),
        equal_to(c.Command(0, 0)),
        "Reset did not discard target sightings before a new trial",
    )


def test_the_chart_reports_each_mean_in_metres(results: Path) -> None:
    image = ElementTree.parse(results / "comparison.svg")
    labels = [node.text for node in image.iter("{http://www.w3.org/2000/svg}text")]
    assert_that(
        [label for label in labels if label and label.endswith(" m")],
        equal_to(["0.325 m", "0.000 m", "0.050 m", "0.275 m"]),
        "The chart did not show all four means in metres",
    )


def test_repeated_runs_preserve_every_exported_byte(
    results: Path, tmp_path: Path
) -> None:
    repeat = tmp_path / "rerun"
    compare(repeat)
    assert_that(
        {path.name: path.read_bytes() for path in repeat.iterdir()},
        equal_to({path.name: path.read_bytes() for path in results.iterdir()}),
        "Identical experiments did not reproduce every file",
    )


def test_an_existing_directory_cannot_be_overwritten(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        compare(tmp_path)
