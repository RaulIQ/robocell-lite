# RoboCell Lite

RoboCell Lite is a general-purpose, headless 2D environment for studying
mobile robotics algorithms. Use [Gymnasium Recovery-v0](docs/recovery.md) to run a
headless target recovery experiment with a velocity controller.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-gym.txt -e '.[gym]'
python examples/recovery.py robocell_lite.environment:RoboCellLite-Recovery-v0
```

The [base](requirements.txt) and [Gym](requirements-gym.txt) requirements
select the tested Git revisions. Use Python 3.12 or later and Git. For a local
wheel installation, install the matching Core and Bench wheels first and
omit the requirements file.

Lite implements the corner, dynamics and sensor delivery. RoboCell Core
provides the shared observation, command and simulator contracts. The
optional `gym` extra installs RoboCell Bench with Gymnasium. Bench handles
action validation, spaces, rewards and episode termination. To use the
headless simulator alone, run `python -m pip install -r requirements.txt .`.
Only Core is required among RoboCell packages.

The same client runs on RoboCell by changing the environment ID. Lite needs
no ROS 2, Nav2, RTAB-Map, MuJoCo, Docker or display server. Gymnasium is the
default API for Recovery-v0. The headless trial adapter, batch, prediction
and replay tools also work with the base installation.

The first example asks how a robot can predict a moving target's trajectory
and find it again after losing sight of it.
A robot that waits at a corner may never see the target. Moving changes its
view and the map it can build. Use a closed-loop trial to study that feedback.
To isolate prediction error, compare forecasts from the same observations.

## Try a hidden corner

Run the two built-in policies in the [same scene](examples/corner.yaml)
using Python 3.12 or later and a fresh output directory.

```sh
python -m robocell_lite.batch run runs/corner examples/corner.yaml \
  --controller wait --controller advance:0.5 --seed 284
cat runs/corner/summary.csv
```

The wall hides the marker initially. Waiting keeps it hidden. Moving at a
requested 0.5 m/s reveals the passage at 1.2 s. Neither robot makes contact.
Both episode CSVs have only headers because neither controller loses a
previously seen marker.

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

## Move an existing policy to Gymnasium

Lite 0.2 changes the Python API. Install the `gym` extra and see the
[Recovery-v0 contract](docs/recovery.md) for action limits, observation
shapes, identity checks and episode end conditions. The [example
client](examples/recovery.py) runs unchanged on both simulators.

```python
import gymnasium as gym
import numpy as np

with gym.make("robocell_lite.environment:RoboCellLite-Recovery-v0") as env:
    view, info = env.reset(seed=284)
    while True:
        action = np.array([0.04, 0.0], dtype=np.float32)
        view, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
```

Replace `pose.x` with `view["pose"][0]` and return a velocity array in m/s
and rad/s. Use `view["frame"][0]` to distinguish no delivery (0), a sampled
miss (1) and a fresh detection (2). The map keeps unknown cells at −1.
Recovery-v0 uses a fixed scene. For configurable YAML scenarios, use
the [batch commands](docs/batch.md) or the headless trial adapter below.

## Run a configured headless trial

Lite 0.2.1 supports `robocell_lite.trial.opened(scenario)` for a configured
Core policy loop. Load a version 1 scenario with `robocell_lite.scenario.load`
and pass the result directly to `opened`. It checks spawn and target
clearance before returning an independent trial. An invalid fixture raises
`ValueError` before the first decision.

```python
from robocell_core.contracts import Command
from robocell_lite.scenario import load
from robocell_lite.trial import opened

trial = opened(load("scenarios/bend.yaml"))
view = trial.reset(seed=284)
while not trial.finished():
    view = trial.step(Command(0.0, 0.0))
episodes, contacts, verdict = trial.metrics()
```

Reset starts a fresh episode at time zero. Each step applies a Core
`Command` or `Action` for one virtual tick and returns a Core `Observation`.
Pass only that observation to the policy. The final observation ends the
trial. Stepping before reset or after completion raises `RuntimeError`.
The evaluator can read the [score](docs/metrics.md) and save a private
[recording](docs/trace.md) with `trial.trace(settings, revisions)`.
Waiting in this bend produces a valid failed trial with no forecast.

With RoboCell Bench installed, use `Trial(trial, 284, 65).run(policy)`
from `robocell_bench.trial` on this fixture. Bench resets both participants
and returns public replay evidence and the same evaluator score. A smaller
decision budget raises `RuntimeError` before completion. Keep the scenario,
trial, recording and score outside the policy.

The old Python record constructors, public fields, `dataclasses.replace`
keywords and `Simulation` loop are outside the supported interface.
Existing [scenario files](docs/scenarios.md), [recordings](docs/trace.md)
and metric CSVs retain their original formats. See the [internal simulation
contract](docs/contracts.md) for the separation between observations and
private scoring evidence.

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
