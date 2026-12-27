# RoboCell Lite

RoboCell Lite is a lightweight 2D simulator for developing and comparing mobile robot algorithms. Its first use case is following a moving target through partially mapped rooms after the camera loses sight of it.

**Project status — design stage.** This README defines the first release and its acceptance tests. The simulator and Python API are planned.

## Why build it?

Imagine a target disappearing around a corner. The robot can wait, turn its camera, or move to a better viewpoint. Each decision changes what the robot sees next. A recording can tell us what the original robot saw. To test a different decision, we need a world that responds to it.

Lite will run that feedback loop in a Python process with a virtual clock. This lets developers repeat failures, compare algorithms on the same scenarios and run headless tests in CI without starting ROS 2, Nav2, RTAB-Map, MuJoCo, Docker or a display server.

| Experiment | Question it answers |
| --- | --- |
| Replay recorded observations | What would each algorithm decide given identical evidence? |
| Run a closed-loop trial in Lite | How do those decisions change motion, visibility and the map? |
| Run [RoboCell](https://github.com/RaulIQ/robocell) with ROS 2 and MuJoCo | Does the result hold with rendered sensors, SLAM, navigation and simulated dynamics? |
| Test on a physical robot | Does the integrated system work under real sensing and motion constraints? |

## One algorithm across environments

Lite owns the world, clock, sensors, motion model and scoring. An external controller owns the decisions. The adapter that connects RoboCell to Lite belongs in RoboCell, where it can reuse the same prediction and recovery code as the ROS 2 integration. Lite must remain usable with an unrelated Python controller.

```mermaid
flowchart LR
    W["2D world"] --> S["Sensors and map"]
    S -->|Observation| C["External controller"]
    C -->|Velocity command| W
    W -->|Ground truth| E["Evaluator"]
    C -->|Diagnostics| E
```

The simulator knows the walls and the target's route. The evaluator uses this ground truth to score the run. The controller receives time-stamped sensor observations, estimated robot pose and the partial map built from observations so far. Hidden target coordinates, future waypoints and unseen walls stay private.

## First release

A YAML scenario describes the geometry, initial poses, target motion, robot limits, sensor settings, time step and duration. Use metres, seconds and radians. Define the map origin, grid resolution and frame conventions explicitly.

| Component | Required behaviour |
| --- | --- |
| World | Represent static walls and obstacles, one differential-drive robot and one moving target. Check the robot footprint for contact throughout each motion step. |
| Motion | Integrate linear and angular velocity with configurable speed, acceleration and braking limits. Move the target independently of the controller. |
| Camera | Apply the camera offset, field of view, range, marker orientation and wall occlusion. Report the observed target ID and position only when detected. |
| Mapping | Cast depth rays from the sensor pose. Mark traversed cells free and obstacle hits occupied. Preserve unseen cells as unknown and retain prior observations. |
| Runner | Advance fixed simulation steps without waiting for wall time. Reset all episode state between runs. Record the scenario, seed, controller configuration and code revisions. |
| Evaluation | Write a time-ordered JSON trace and a CSV summary. Keep ground truth separate from the controller input. Support headless execution by default. |

### Proposed Python interface

```python
# Illustrative API. The caller supplies the controller.
def run_trial(simulation, controller, seed):
    controller.reset()
    observation = simulation.reset(seed=seed)
    while not simulation.finished:
        command = controller.step(observation)
        observation = simulation.step(command)
    return simulation.metrics()
```

A command contains forward velocity in m/s and yaw rate in rad/s. A step applies the command, advances the world, samples sensors when due and returns the next observation. Optional controller diagnostics expose predictions and mode changes to the evaluator.

## First benchmark — following through occlusion

Use a straight corridor, a single bend, two consecutive bends and a T-junction. At the junction, test observed left entry, observed right entry and loss before either choice is visible. Keep wall occlusion and deliberately suppressed observations as separate experiments.

The RoboCell controller should follow a uniquely supported route, seek a safe view when coverage is insufficient, and stop translating when multiple routes remain plausible. In the ambiguous case it should scan once, resume following on a fresh detection of the same ID, or wait passively. Other controllers may use different policies.

For each loss, record the last detection, when each bend enters the map and the predicted path, when the target and robot traverse it, the first fresh detection and the return to following. Report contacts, prediction error and coverage, travel under prediction, observation-only travel and time spent at an exhausted path endpoint. A missing prediction has no error value.

**A successful reacquisition alone does not establish predictive following.** For the first hidden-bend benchmark, require an initially unknown bend, a validated path through it before reacquisition, at least 0.20 m of travel under a non-exhausted prediction, same-ID Follow resumption within 16 simulated seconds of the last detection, and zero contacts. Record separately whether the robot crossed the bend while the target was hidden. These thresholds belong to the RoboCell benchmark.

## Implementation milestones

| ID | Deliverable | Depends on | Acceptance check |
| --- | --- | --- | --- |
| M1 | Python package, scenario schema, clock and controller contract | — | A minimal scenario loads headlessly. Invalid parameters fail with a useful message. Reset restores the initial state. |
| M2 | Geometry, motion and collision detection | M1 | Straight motion, a turn and braking match reference cases. A thin wall cannot be skipped in one step. |
| M3 | Visibility and incremental occupancy grid | M1, M2 | A wall hides the target and keeps previously unseen cells behind it unknown. Moving to a clear viewpoint reveals both without exposing the rest of the world. |
| M4 | Closed-loop runner, trace and metrics | M1, M2, M3 | A wait policy and a move policy produce different observations at the same corner. Repeating either with the same seed and configuration reproduces its simulation trace. |
| M5 | Benchmark scenarios and batch experiments | M4 | Run all layouts headlessly, export per-episode results and reproduce a failed case from its recorded inputs. |
| M6 | Cross-simulator validation | M5 and a RoboCell adapter | Publish paired results, resource measurements and discrepancies on held-out scenarios. |

A small reference controller in the test suite should exercise the interface independently of RoboCell. An optional 2D viewer can consume the trace after M4. Rendering must leave simulation results unchanged.

## How to validate transfer

Calibrate motion, detection gaps and sensing delays from RoboCell recordings. Reserve different layouts or trajectories for validation. For each controller, match initial conditions, target commands, sensor settings and evaluation rules across simulators. Allow observations to diverge as the robots move.

Compare trajectories, visibility changes, map growth, recovery outcomes and algorithm rankings over repeated runs. Report CPU time, elapsed time and peak memory per simulated minute on the same host. Publish cases where the ranking changes or Lite misses a collision. Use those discrepancies to limit which conclusions can be drawn from Lite.

The initial model omits image processing, SLAM drift, ROS scheduling and detailed wheel dynamics. Claims about those effects require full-system tests. Hardware validation remains a separate step.
