# RoboCell Lite

RoboCell Lite is a general-purpose, headless 2D environment for studying
mobile robotics algorithms. Use [Gymnasium Recovery-v0](docs/recovery.md) to run a
headless target recovery experiment with a velocity controller.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[gym]'
python examples/recovery.py robocell_lite.environment:RoboCellLite-Recovery-v0
```

The same client runs on RoboCell by changing the environment ID. Lite needs
no ROS 2, Nav2, RTAB-Map, MuJoCo, Docker or display server. The existing
Python v1 interface, predictors and replay tools work without Gymnasium.

The first example asks how a robot can predict a moving target's trajectory
and find it again after losing sight of it.
A robot that waits at a corner may never see the target. Moving changes its
view and the map it can build. Use a closed-loop trial to study that feedback.
To isolate prediction error, compare forecasts from the same observations.

## Try a hidden corner

From the repository root with Python 3.12 or later, install Lite and compare two controllers in the [same scene](examples/corner.yaml).

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
from robocell_lite import metrics, trace
from robocell_lite.scenario import load
from robocell_lite.simulation import Advance, Simulation, Wait, run_trial

scenario = load("examples/corner.yaml")
simulation = Simulation(scenario)
Path("runs").mkdir(exist_ok=True)
output = Path(mkdtemp(dir="runs"))
print(output)
for name, policy, speed in (("wait", Wait(), 0), ("advance", Advance(0.5), 0.5)):
    report = run_trial(simulation, policy, seed=284)
    recording = simulation.trace({"name": name, "speed": speed})
    views = trace.observations(recording, until=scenario.run.duration)
    seen = [o.time for o in views if any(f.detections for f in o.samples.frames)]
    print(name, seen[:1], report.contacts)
    trace.write(output / f"{name}.json", recording)
    metrics.write(output / f"{name}.csv", report)
PY
```

The wall hides the marker initially. Waiting produces `wait [] 0`. Moving at a requested 0.5 m/s reveals the passage and produces `advance [1.2] 0`. The list shows the first detection time in seconds. Neither run has a contact. The episode CSVs have only headers because neither controller loses a previously seen marker.

## Compare two predictors

Run the [prediction example](docs/prediction.md) with a fresh output directory.

```sh
python examples/prediction.py runs/prediction
python -m robocell_lite.viewer runs/prediction/stop-velocity.json runs/stop.html --truth
```

Compare holding the last detected position with extrapolating at constant
velocity. The target either keeps moving or stops while hidden. Inspect
`comparison.csv`, `comparison.svg` and the four recorded trials. The
[offline viewer](docs/viewer.md) can show the hidden stop to the evaluator.
Keep this truth layer away from predictors.

## Python v1 interface

The stable [version 1 contract](docs/contracts.md) separates controller inputs
from evaluator evidence. An external controller implements `reset()` and
`step(observation)`. Return a `Command` with forward velocity in m/s and yaw
rate in rad/s, or an `Action` with a command and diagnostics for scoring.
Only the command affects motion. These types live in `robocell_lite.contracts`.

```python
# Equivalent to the run_trial helper above.
def run_trial(simulation, controller, seed):
    controller.reset()
    observation = simulation.reset(seed=seed)
    while not simulation.finished:
        command = controller.step(observation)
        observation = simulation.step(command)
    return simulation.metrics()
```

At reset, the clock starts at zero with fresh queues, map and trace.
Each immutable `Observation` contains time, robot pose, the accumulated map
and newly delivered frames and scans. A frame without detections means a
sampled miss. No frame means no new delivery. Use capture times to estimate
velocity and delivery times to decide when evidence becomes available.

Each command advances one fixed step. Lite resolves contacts, captures due
samples and integrates delivered depth before publishing the next observation.
The terminal observation is recorded without requesting another command.

Only the experiment owner should call `simulation.trace(settings, revisions)`.
Supply JSON controller settings and `trace.Revisions(simulator_sha, controller_sha)`
when available. The corner example leaves revisions explicitly unknown.
For [replay](docs/trace.md), pass only individual observations through the
current delivery time. The scenario, true target poses, unseen walls, future
commands and reasons for misses are private. The API assumes cooperative code.

## Model and adjustable inputs

Use [YAML scenarios](docs/scenarios.md) in metres, seconds and radians.
World +x points right and +y up. Yaw increases counterclockwise from +x.

Define each wall in `scene.walls` by its `start` and `end` coordinates. In
the [straight corridor](scenarios/corridor.yaml), parallel walls at y = −1 m
and y = 1 m set a width of 2 m. Join endpoints to form a [turn](scenarios/bend.yaml)
or leave openings for side passages at a [junction](scenarios/junction-hidden.yaml).
Add interior segments to outline obstacles.

| Model | What you can vary | Assumptions |
| --- | --- | --- |
| Geometry | Static wall segments, initial poses, footprint radii | The robot sweeps a disc and stops at first contact. A zero target radius disables target contacts. |
| Motion | Robot speed, acceleration and braking limits on both axes, timed target commands | Constant forward and angular speeds give a line or circular arc. During ramps the model uses mean speeds within each tick. The target follows its own script even after contact. |
| Sensing | Mount, range, field of view, marker orientation and aperture, ray count, rates, latencies, detection outages | The camera reports a visible marker's ID and position at capture. Walls block sight. Suppressing detections leaves depth active. |
| Map | Grid origin, size and resolution | Static wall hits mark occupied cells. Visible ray segments mark free space. All cells start unknown before the first delivered scan. Grid edges do not act as walls. |
| Time | Step, duration and seed | Simulation time advances independently of elapsed time. Changing the seed alone adds no variation to these deterministic models. |

Version 1 uses exact localization and noiseless measurements. It has no
configurable noise, initial map knowledge, image processing, SLAM drift
or wheel dynamics. The [headless validation checks](docs/validation.md)
test these abstractions. Transfer to another simulator or hardware needs
separate evidence. See the [archived transfer protocol](docs/transfer.md).

## Design a recovery experiment

Use the [benchmark scenes](docs/benchmarks.md) to separate a controlled
detection outage from a wall occluding a single bend, double bend or
T-junction. At the junction, compare visible left or right entry with an
ambiguous turn. Check spawn and route clearance before scoring a new scene.

Report [forecast error and coverage](docs/metrics.md) together. An absent
forecast has no error value. Distinguish reacquisition from accepted following,
and record contacts, travel under prediction, observation-only travel and
time at an exhausted endpoint. The hidden-bend verdict has its own thresholds
and applies only to that benchmark.

Use [batch experiments](docs/batch.md) to repeat the built-in policies,
save invalid and failed trials and replay a result from its manifest.
See [development checks](CONTRIBUTING.md) to run the test suite.
