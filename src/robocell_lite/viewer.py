"""Render recorded observations as a standalone timeline or an SVG frame."""

import argparse
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from html import escape
from itertools import groupby
from math import cos, degrees, isfinite, sin
from pathlib import Path
from typing import Literal, final, override

from robocell_lite import contracts as c
from robocell_lite.geometry import world
from robocell_lite.trace import Trace, read

_Source = str | Path
_Predictions = tuple[c.Prediction, ...]
_Truth = tuple[c.World, ...]
_View = tuple[c.Observation, str, _Predictions, _Truth]
_WIDTH = 912
_HEIGHT = 512


@final
@dataclass(frozen=True, slots=True)
class _Time:
    """Group events at a shared virtual instant."""

    _key: Literal["time"]

    def __call__(self, event: c.Event) -> float:
        return event()[self._key]


@final
@dataclass(frozen=True, slots=True)
class _Occupancy:
    """Combine horizontal runs of observed cells into SVG paths."""

    _map: c.Map

    def __call__(self) -> str:
        grid = self._map()["grid"]
        paths: dict[int, list[str]] = {0: [], 100: []}
        for y in range(grid()["height"]):
            x = 0
            row = self._map()["cells"][
                y * grid()["width"] : (y + 1) * grid()["width"]
            ]
            for value, cells in groupby(row):
                size = sum(1 for _ in cells)
                paths.get(value, []).append(f"M{x} {y}h{size}v1h-{size}Z")
                x += size
        return (
            '<g class="occupancy" transform="translate('
            f"{grid()['origin']()['x']} {grid()['origin']()['y']}) "
            f'scale({grid()["resolution"]})" '
            'shape-rendering="crispEdges">'
            f'<rect width="{grid()["width"]}" height="{grid()["height"]}" '
            'fill="#9baec1"/>'
            f'<path fill="#f3f6fa" d="{"".join(paths[0])}"/>'
            f'<path fill="#20354b" d="{"".join(paths[100])}"/></g>'
        )


@final
@dataclass(frozen=True, slots=True)
class _Camera:
    """Project the camera aperture into the robot's coordinate frame."""

    _camera: c.Camera

    def __call__(self, robot: c.Pose) -> str:
        pose = world(robot, self._camera()["mount"])
        optics = self._camera()["optics"]
        angles = [optics()["fov"] * (i / 64 - 0.5) for i in range(65)]
        points = " ".join(
            f"{radius * cos(a):g},{radius * sin(a):g}"
            for radius, arc in (
                (optics()["maximum"], angles),
                (optics()["minimum"], reversed(angles)),
            )
            for a in arc
        )
        return (
            f'<polygon class="camera" transform="'
            f"translate({pose()['x']} {pose()['y']}) "
            f'rotate({degrees(pose()["yaw"])})" '
            f'points="{points}" fill="#009dba" '
            'fill-opacity=".18" stroke="#00758c" stroke-width="2" '
            'vector-effect="non-scaling-stroke"/>'
        )


@final
@dataclass(frozen=True, slots=True)
class _Robot:
    """Draw the robot footprint and heading."""

    _unit: float
    _radius: float

    def __call__(self, robot: c.Pose) -> str:
        return (
            f'<g class="robot" transform="'
            f"translate({robot()['x']} {robot()['y']}) "
            f'rotate({degrees(robot()["yaw"])})">'
            f'<circle r="{self._radius}" fill="#165bc3" stroke="white" '
            f'stroke-width="{2 * self._unit}"/>'
            f'<path d="M0 0H{self._radius}" stroke="white" '
            f'stroke-width="{3 * self._unit}"/></g>'
        )


@final
@dataclass(frozen=True, slots=True)
class _Paths:
    """Show only the predictions issued at the current decision."""

    _unit: float

    def __call__(self, predictions: _Predictions) -> Iterator[str]:
        for prediction in predictions:
            if prediction()["path"]:
                points = " ".join(
                    f"{p()['x']},{p()['y']}" for p in prediction()["path"]
                )
                end = prediction()["path"][-1]
                yield (
                    f'<g class="prediction"><polyline points="{points}" '
                    f'stroke="#9c3fc2" stroke-width="{4 * self._unit}" '
                    'fill="none"/>'
                    f'<circle cx="{end()["x"]}" cy="{end()["y"]}" '
                    f'r="{7 * self._unit}" fill="#9c3fc2"/></g>'
                )


@final
@dataclass(frozen=True, slots=True)
class _Sight:
    """Distinguish no frame, an empty delivery and a detection."""

    _unit: float

    def __call__(self, samples: c.Samples) -> tuple[str, str]:
        status = "No frame"
        marks: list[str] = []
        for frame in samples()["frames"]:
            status = "Miss"
            for detection in frame()["detections"]:
                status = f"Seen {detection()['id']}"
                point = detection()["position"]
                marks.append(
                    f'<circle class="detection" '
                    f'cx="{point()["x"]}" cy="{point()["y"]}" '
                    f'r="{8 * self._unit}" fill="#008560" stroke="white" '
                    f'stroke-width="{2 * self._unit}"/>'
                )
        return status, "".join(marks)


@final
@dataclass(frozen=True, slots=True)
class _Overlay:
    """Add labelled evaluator evidence only when explicitly selected."""

    _unit: float
    _walls: tuple[c.Wall, ...]

    def __call__(self, truth: _Truth) -> tuple[str, str]:
        if not truth:
            return "", ""
        warning = (
            '<text class="truth" x="936" y="46" text-anchor="end" '
            'fill="#ffb57d">Evaluator ground truth</text>'
        )
        walls = "".join(
            f'<path d="M{w()["start"]()["x"]} {w()["start"]()["y"]}'
            f'L{w()["end"]()["x"]} {w()["end"]()["y"]}"/>'
            for w in self._walls
        )
        targets = "".join(
            f'<circle cx="{state()["target"]()["x"]}" '
            f'cy="{state()["target"]()["y"]}" '
            f'r="{13 * self._unit}"/>'
            for state in truth
        )
        return warning, (
            '<g class="truth" fill="none" stroke="#e65e18" '
            f'stroke-width="{3 * self._unit}">{walls}{targets}</g>'
        )


@final
@dataclass(frozen=True, slots=True)
class _Frame:
    """Compose the visible layers in the order of the v1 trace viewer."""

    _scenario: c.Scenario

    def __call__(self, view: _View) -> str:
        observation, mode, predictions, truth = view
        scene = self._scenario()["scene"]
        grid = scene()["grid"]
        width = grid()["width"] * grid()["resolution"]
        height = grid()["height"] * grid()["resolution"]
        unit = max(width / _WIDTH, height / _HEIGHT)
        status, detections = _Sight(unit)(observation()["samples"])
        warning, overlay = _Overlay(unit, scene()["walls"])(truth)
        layers = (
            _Occupancy(observation()["map"])(),
            _Camera(self._scenario()["camera"])(observation()["pose"]),
            _Robot(unit, scene()["robot"]()["radius"])(observation()["pose"]),
            *_Paths(unit)(predictions),
            detections,
            overlay,
        )
        title = escape(f"{observation()['time']} s · {mode} · {status}")
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 660" '
            'role="img"\n'
            f'    aria-label="{title}" font-family="system-ui,sans-serif" '
            'fill="#edf5ff" font-size="18">\n'
            f"    <title>{title}</title>\n"
            '    <rect width="960" height="660" rx="14" fill="#0d1d32"/>\n'
            '    <text x="24" y="46" font-weight="600" font-size="23">'
            f"{title}</text>{warning}\n"
            f'    <svg x="24" y="80" width="{_WIDTH}" height="{_HEIGHT}" '
            f'viewBox="{grid()["origin"]()["x"]} '
            f"{-grid()['origin']()['y'] - height} "
            f'{width} {height}">\n'
            f'    <g transform="scale(1 -1)">{"".join(layers)}</g></svg>\n'
            '    <text x="24" y="632" font-size="16">'
            '<tspan fill="#7fb5ff">● Robot</tspan>\n'
            '    <tspan x="144" fill="#6ddcea">◢ Camera</tspan>'
            '<tspan x="292" fill="#58e8b3">● Detection</tspan>\n'
            '    <tspan x="452" fill="#dc99ff">━ Prediction</tspan>'
            '<tspan x="620">Dark obstacle</tspan>\n'
            '    <tspan x="778" fill="#bdcddd">Grey unknown</tspan></text>\n'
            "    </svg>"
        )


@final
@dataclass(frozen=True, slots=True)
class _Frames(Iterable[tuple[float, _View]]):
    """Preserve mode across ticks and clear expired predictions."""

    _trace: Trace
    _overlay: bool

    @override
    def __iter__(self) -> Iterator[tuple[float, _View]]:
        mode = "No mode"
        for time, events in groupby(self._trace()["events"], key=_Time("time")):
            data = tuple(
                e()["data"] for e in events if e()["data"] != "finished"
            )
            observations = [d for d in data if c.observation(d)]
            truth = (
                tuple(state for state in data if c.world(state))
                if self._overlay
                else ()
            )
            diagnostics = [d for d in data if c.diagnostics(d)]
            predictions: _Predictions = ()
            if diagnostics:
                mode = diagnostics[-1]()["mode"]
                predictions = diagnostics[-1]()["predictions"]
            for observation in observations:
                yield time, (observation, mode, predictions, truth)


@final
@dataclass(frozen=True, slots=True)
class _Page:
    """Embed the full timeline in a standalone document."""

    _truth: bool

    def __call__(self, frames: list[str]) -> str:
        if not frames:
            message = "Trace contains no observations"
            raise ValueError(message)
        toggle = (
            '<input id="overlay" type="checkbox" checked>'
            '<label for="overlay">Evaluator ground truth</label>'
            if self._truth
            else ""
        )
        return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>RoboCell Lite · Trace</title>
<style>
body{{margin:3vh auto;padding:0 12px;max-width:960px;\
background:#edf2f7;color:#10243a;font:16px system-ui}}
nav{{display:flex;align-items:center;gap:12px;margin:12px 0}}
button{{padding:8px 16px;font:inherit}}nav input{{flex:1;min-width:0}}
#overlay:not(:checked) ~ svg .truth{{display:none}}
body > svg{{display:none;width:100%;max-height:76vh}}
</style>
<h1>RoboCell Lite · Trace</h1>
<nav><button id="prev">Previous</button>
<input aria-label="Observation" type="range" min="0" \
max="{len(frames) - 1}" value="0">
<button id="next">Next</button><output aria-live="polite"></output></nav>
{toggle}
{"".join(frames)}
<script>
const frames = document.querySelectorAll('body > svg');
const slider = document.querySelector('nav input');
const prev = document.querySelector('#prev'), \
next = document.querySelector('#next');
let current = 0;
function show() {{
  frames[current].style.display = 'none';
  current = Number(slider.value);
  frames[current].style.display = 'block';
  prev.disabled = current === 0;
  next.disabled = current === frames.length - 1;
  document.querySelector('output').value = (current + 1) + ' / ' + \
frames.length;
}}
prev.onclick = () => {{ slider.stepDown(); show(); }};
next.onclick = () => {{ slider.stepUp(); show(); }};
slider.oninput = show;
show();
</script></html>"""


@final
@dataclass(frozen=True, slots=True)
class _Snapshot:
    """Choose the last observation through a finite cutoff."""

    _time: float

    def __call__(self, frames: _Frames) -> _View:
        if not isfinite(self._time):
            message = "Time must be finite"
            raise ValueError(message)
        selected: tuple[()] | _View = ()
        for stamp, data in frames:
            if stamp > self._time:
                break
            selected = data
        if not selected:
            message = "No observation at or before the requested time"
            raise ValueError(message)
        return selected


@final
@dataclass(frozen=True, slots=True)
class _Export:
    """Export a timeline by default or one frame at a selected time."""

    _read: Callable[[_Source], Trace]

    def __call__(
        self,
        source: _Source,
        output: _Source,
        *,
        time: float | Literal["all"] = "all",
        truth: bool = False,
    ) -> None:
        recording = self._read(source)
        frames = _Frames(recording, truth)
        render = _Frame(recording()["scenario"])
        content = (
            _Page(truth)([render(data) for _, data in frames])
            if time == "all" or time is None
            else render(_Snapshot(time)(frames))
        )
        with Path(output).open("x", encoding="utf-8") as stream:
            stream.write(content)


export = _Export(read)


def main() -> None:
    """Render a saved trace as HTML or SVG."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument(
        "--time",
        type=float,
        default=argparse.SUPPRESS,
        help="export one SVG at this simulation second",
    )
    parser.add_argument(
        "--truth", action="store_true", help="include evaluator ground truth"
    )
    try:
        export(**vars(parser.parse_args()))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
