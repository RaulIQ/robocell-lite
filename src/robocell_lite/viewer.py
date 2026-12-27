"""Render recorded observations as a standalone HTML timeline or an SVG frame."""

import argparse
from html import escape
from itertools import groupby
from math import cos, degrees, isfinite, sin
from operator import attrgetter
from pathlib import Path

from . import contracts as c
from .geometry import world
from .trace import read


def _occupancy(occupancy):
    grid = occupancy.grid
    paths = {0: [], 100: []}
    for y in range(grid.height):
        x = 0
        row = occupancy.cells[y * grid.width : (y + 1) * grid.width]
        for value, cells in groupby(row):
            size = sum(1 for _ in cells)
            if value in paths:
                paths[value].append(f"M{x} {y}h{size}v1h-{size}Z")
            x += size
    return (
        f'<g class="occupancy" transform="translate({grid.origin.x} {grid.origin.y}) '
        f'scale({grid.resolution})" shape-rendering="crispEdges">'
        f'<rect width="{grid.width}" height="{grid.height}" fill="#9baec1"/>'
        f'<path fill="#f3f6fa" d="{"".join(paths[0])}"/>'
        f'<path fill="#20354b" d="{"".join(paths[100])}"/></g>'
    )


def _camera(camera, robot):
    pose = world(robot, camera.mount)
    optics = camera.optics
    angles = [optics.fov * (i / 64 - 0.5) for i in range(65)]
    points = " ".join(
        f"{radius * cos(a):g},{radius * sin(a):g}"
        for radius, arc in (
            (optics.maximum, angles),
            (optics.minimum, reversed(angles)),
        )
        for a in arc
    )
    return (
        f'<polygon class="camera" transform="translate({pose.x} {pose.y}) '
        f'rotate({degrees(pose.yaw)})" points="{points}" fill="#009dba" '
        'fill-opacity=".18" stroke="#00758c" stroke-width="2" vector-effect="non-scaling-stroke"/>'
    )


def _frame(scenario, observation, mode, predictions, truth):
    scene = scenario.scene
    grid = scene.grid
    width, height = grid.width * grid.resolution, grid.height * grid.resolution
    unit = max(width / 912, height / 512)
    robot = observation.pose
    radius = scene.robot.radius
    layers = [
        _occupancy(observation.map),
        _camera(scenario.camera, robot),
        (
            f'<g class="robot" transform="translate({robot.x} {robot.y}) rotate({degrees(robot.yaw)})">'
            f'<circle r="{radius}" fill="#165bc3" stroke="white" stroke-width="{2 * unit}"/>'
            f'<path d="M0 0H{radius}" stroke="white" stroke-width="{3 * unit}"/></g>'
        ),
    ]
    for prediction in predictions:
        if prediction.path:
            points = " ".join(f"{p.x},{p.y}" for p in prediction.path)
            end = prediction.path[-1]
            layers.append(
                f'<g class="prediction"><polyline points="{points}" stroke="#9c3fc2" '
                f'stroke-width="{4 * unit}" fill="none"/>'
                f'<circle cx="{end.x}" cy="{end.y}" r="{7 * unit}" fill="#9c3fc2"/></g>'
            )
    status = "No frame"
    for frame in observation.samples.frames:
        status = "Miss"
        for detection in frame.detections:
            status = f"Seen {detection.id}"
            point = detection.position
            layers.append(
                f'<circle class="detection" cx="{point.x}" cy="{point.y}" r="{8 * unit}" '
                f'fill="#008560" stroke="white" stroke-width="{2 * unit}"/>'
            )
    warning = ""
    if truth:
        warning = '<text class="truth" x="936" y="46" text-anchor="end" fill="#ffb57d">Evaluator ground truth</text>'
        layers.append(
            f'<g class="truth" fill="none" stroke="#e65e18" stroke-width="{3 * unit}">'
        )
        for wall in scene.walls:
            layers.append(
                f'<path d="M{wall.start.x} {wall.start.y}L{wall.end.x} {wall.end.y}"/>'
            )
        for state in truth:
            layers.append(
                f'<circle cx="{state.target.x}" cy="{state.target.y}" r="{13 * unit}"/>'
            )
        layers.append("</g>")
    title = escape(f"{observation.time} s · {mode} · {status}")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 660" role="img"
    aria-label="{title}" font-family="system-ui,sans-serif" fill="#edf5ff" font-size="18">
    <title>{title}</title>
    <rect width="960" height="660" rx="14" fill="#0d1d32"/>
    <text x="24" y="46" font-weight="600" font-size="23">{title}</text>{warning}
    <svg x="24" y="80" width="912" height="512" viewBox="{grid.origin.x} {-grid.origin.y - height} {width} {height}">
    <g transform="scale(1 -1)">{"".join(layers)}</g></svg>
    <text x="24" y="632" font-size="16"><tspan fill="#7fb5ff">● Robot</tspan>
    <tspan x="144" fill="#6ddcea">◢ Camera</tspan><tspan x="292" fill="#58e8b3">● Detection</tspan>
    <tspan x="452" fill="#dc99ff">━ Prediction</tspan><tspan x="620">Dark obstacle</tspan>
    <tspan x="778" fill="#bdcddd">Grey unknown</tspan></text>
    </svg>"""


def _frames(trace, overlay):
    mode = "No mode"
    for time, events in groupby(trace.events, key=attrgetter("time")):
        observations, truth, predictions = [], [], ()
        for event in events:
            match event.data:
                case c.Observation() as observation:
                    observations.append(observation)
                case c.World() as state if overlay:
                    truth.append(state)
                case c.Diagnostics() as diagnostics:
                    mode = diagnostics.mode
                    predictions = diagnostics.predictions
        for observation in observations:
            yield time, (trace.scenario, observation, mode, predictions, truth)


def _page(frames, truth):
    toggle = (
        '<input id="overlay" type="checkbox" checked><label for="overlay">Evaluator ground truth</label>'
        if truth
        else ""
    )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>RoboCell Lite · Trace</title>
<style>
body{{margin:3vh auto;padding:0 12px;max-width:960px;background:#edf2f7;color:#10243a;font:16px system-ui}}
nav{{display:flex;align-items:center;gap:12px;margin:12px 0}}
button{{padding:8px 16px;font:inherit}}nav input{{flex:1;min-width:0}}
#overlay:not(:checked) ~ svg .truth{{display:none}}
body > svg{{display:none;width:100%;max-height:76vh}}
</style>
<h1>RoboCell Lite · Trace</h1>
<nav><button id="prev">Previous</button>
<input aria-label="Observation" type="range" min="0" max="{len(frames) - 1}" value="0">
<button id="next">Next</button><output aria-live="polite"></output></nav>
{toggle}
{"".join(frames)}
<script>
const frames = document.querySelectorAll('body > svg');
const slider = document.querySelector('nav input');
const prev = document.querySelector('#prev'), next = document.querySelector('#next');
let current = 0;
function show() {{
  frames[current].style.display = 'none';
  current = Number(slider.value);
  frames[current].style.display = 'block';
  prev.disabled = current === 0;
  next.disabled = current === frames.length - 1;
  document.querySelector('output').value = (current + 1) + ' / ' + frames.length;
}}
prev.onclick = () => {{ slider.stepDown(); show(); }};
next.onclick = () => {{ slider.stepUp(); show(); }};
slider.oninput = show;
show();
</script></html>"""


def export(source, output, *, time=None, truth=False):
    """Create a timeline, or export the last observation through time in seconds."""
    frames = _frames(read(source), truth)
    if time is None:
        images = [_frame(*data) for _, data in frames]
        if not images:
            raise ValueError("Trace contains no observations")
        content = _page(images, truth)
    else:
        if not isfinite(time):
            raise ValueError("Time must be finite")
        selected = ()
        for stamp, data in frames:
            if stamp > time:
                break
            selected = data
        if not selected:
            raise ValueError("No observation at or before the requested time")
        content = _frame(*selected)
    with Path(output).open("x", encoding="utf-8") as stream:
        stream.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument(
        "--time", type=float, help="export one SVG at this simulation second"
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
