"""Compare two forecasts through one outage in two controlled conditions."""

import argparse
import csv
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import ceil
from pathlib import Path
from typing import final

from robocell_lite import benchmark, scenario, trace
from robocell_lite import contracts as c
from robocell_lite.simulation import Simulation, run_trial

type Sample = tuple[float, c.Point]


def position(previous: Sample, last: Sample, time: float) -> c.Point:
    return last[1]


def velocity(previous: Sample, last: Sample, time: float) -> c.Point:
    start, a = previous
    end, b = last
    ratio = (time - end) / (end - start)
    return c.Point(
        b()["x"] + ratio * (b()["x"] - a()["x"]),
        b()["y"] + ratio * (b()["y"] - a()["y"]),
    )


@final
@dataclass(frozen=True, slots=True)
class Tracking:
    """Stationary observation policy with two recent sightings of one marker."""

    _marker: str
    _interval: float
    _method: Callable[[Sample, Sample, float], c.Point]
    _history: deque[Sample] = field(default_factory=lambda: deque(maxlen=2), init=False)

    def reset(self) -> None:
        self._history.clear()

    def step(self, observation: c.Observation) -> c.Command | c.Action:
        wait = c.Command(0, 0)
        for frame in observation()["samples"]()["frames"]:
            captured = frame()["stamp"]()["captured"]
            for detection in frame()["detections"]:
                if detection()["id"] == self._marker and (
                    not self._history or captured > self._history[-1][0]
                ):
                    self._history.append((captured, detection()["position"]))
        if len(self._history) < 2:
            return wait
        previous, last = self._history
        time = float(
            Fraction(str(observation()["time"])) + Fraction(str(self._interval))
        )
        point = self._method(previous, last, time)
        prediction = c.Prediction(
            (last[1], point),
            (c.Forecast(time, point),),
            _validated=False,
            _exhausted=False,
        )
        return c.Action(wait, c.Diagnostics("Predict", self._marker, (prediction,)))


def _plot(path: Path, errors: list[tuple[str, str, float]]) -> None:
    limit = max(1, ceil(10 * max(error for _, _, error in errors))) / 10
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 244" role="img">',
        "<title>Mean Euclidean forecast error during detection loss in metres</title>",
        '<rect width="680" height="244" fill="white"/>',
        '<g fill="#15263e" font-family="sans-serif" font-size="14">',
        '<text x="20" y="30" font-size="20" font-weight="bold">Mean forecast error (m)</text>',
    ]
    for tick in range(5):
        x = 220 + tick * 90
        parts.append(
            f'<path d="M{x} 64v164" stroke="#cfdae2"/>'
            f'<text x="{x}" y="57" text-anchor="middle">{tick * limit / 4:g}</text>'
        )
    for index, (condition, method, error) in enumerate(errors):
        y = 84 + 38 * index + 10 * (index // 2)
        width = 360 * error / limit
        label = "Steady" if condition == "steady" else "Hidden stop"
        color = "#1961a8" if method == "position" else "#ac4715"
        parts.append(
            f'<text x="20" y="{y + 5}">{label} / {method}</text>'
            f'<rect x="220" y="{y - 10}" width="{width:.2f}" height="20" fill="{color}"/>'
            f'<text x="{230 + width:.2f}" y="{y + 5}">{error:.3f} m</text>'
        )
    path.write_text("\n".join([*parts, "</g></svg>"]), encoding="utf-8")


def compare(output: Path) -> None:
    output.mkdir(parents=True)
    steady = scenario.load(
        Path(__file__).resolve().parents[1] / "scenarios/dropout.yaml"
    )
    target = steady()["scene"]()["target"]
    stop = c.Instruction(
        steady()["run"]()["experiment"]()["dropouts"][0]()["start"], c.Command(0, 0)
    )
    stopped = replace(target, _script=(*target()["script"], stop))
    hidden = replace(steady, _scene=replace(steady()["scene"], _target=stopped))
    errors = []
    with (output / "comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(
            ("condition", "method", "seed", "samples", "coverage", "mean_error_m")
        )
        for condition, inputs in (("steady", steady), ("stop", hidden)):
            scenario.dump(output / f"{condition}.yaml", inputs)
            benchmark.clearance(inputs)
            for name, method in (("position", position), ("velocity", velocity)):
                policy = Tracking(
                    target()["marker"]()["id"], inputs()["run"]()["step"], method
                )
                simulation = Simulation(inputs)
                report = run_trial(simulation, policy, inputs()["run"]()["seed"])
                recording = simulation.trace(
                    {"name": name, "marker": target()["marker"]()["id"]}
                )
                trace.write(output / f"{condition}-{name}.json", recording)
                (loss,) = report[0]
                _, lost, fresh, _ = loss.timing()
                error, coverage, _, _ = loss.accuracy()
                if fresh is None or error is None or coverage != 1:
                    raise ValueError(
                        f"Incomplete forecast evidence for {condition}/{name}"
                    )
                samples = round((fresh - lost) / inputs()["run"]()["step"])
                table.writerow(
                    (
                        condition,
                        name,
                        inputs()["run"]()["seed"],
                        samples,
                        coverage,
                        error,
                    )
                )
                errors.append((condition, name, error))
    _plot(output / "comparison.svg", errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new results directory")
    compare(parser.parse_args().output)
