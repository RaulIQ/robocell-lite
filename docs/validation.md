# Validate the Lite model

These checks test the documented 2D model and the information available to
a controller. They establish no equivalence to another simulator or a robot.
The optional [transfer protocol and synthetic comparison](transfer.md) are
archived separately.

## Run the checks headlessly

Use the [development installation](../CONTRIBUTING.md) from the repository
root. Record the revision and Python version alongside the results.

```sh
git rev-parse HEAD
python --version
python -m pytest -q tests/test_motion.py tests/test_geometry.py tests/test_collision.py \
  tests/test_sensors.py tests/test_mapping.py tests/test_clock.py tests/test_contracts.py \
  tests/test_simulation.py tests/test_benchmark.py tests/test_trace.py tests/test_metrics.py \
  tests/test_batch.py
```

All tests should pass. To isolate one failure, run the corresponding file
with `python -m pytest -q`. The examples below are reference cases in those
tests. Tolerances apply to the stated cases.

| Property | Expected evidence |
| --- | --- |
| [Motion](../tests/test_motion.py) | Starting at (0.1, −0.3, 0), constant speeds of π/2 m/s and π/2 rad/s produce (1.1, 0.7, π/2) after 1 s within 10⁻¹² m and rad. Braking from 1.4 m/s at 2 m/s² takes 0.49 m. Reversal requires a stop. |
| [Geometry](../tests/test_geometry.py) | Inverting a rotated mount restores its local pose. Grid edges belong to the positive side. A ray from (0, 0) at π/4 hits a shared corner at (1, 1) at its maximum range of √2 m. |
| [Contact](../tests/test_collision.py) | A disc of radius 0.25 m moving at 21 m/s toward a wall 1.7 m from its center hits at (1.7 − 0.25)/21 s within 10⁻⁸ s. An arc with clear endpoints hits between ticks within 10⁻⁵ s of a sampled reference. |
| [Visibility](../tests/test_sensors.py) and [mapping](../tests/test_mapping.py) | Range and aperture edges are inclusive. A wall hides a marker on or behind it. A depth hit preserves unknown cells in the blind zone and behind the wall. |
| [Clock](../tests/test_clock.py) and [delivery](../tests/test_simulation.py) | With 0.1 s ticks and a 3 Hz camera, the 1/3 s deadline gives a 0.4 s capture and 0.6 s delivery at 0.14 s latency. Delayed depth first changes the map on delivery. |
| [Controller boundary](../tests/test_contracts.py) and [scenes](../tests/test_benchmark.py) | Waiting at the hidden junction yields identical observations for opposite private turns. Suppressing detections in [1, 2) leaves scans and maps equal to the uninterrupted corridor under the same commands. |
| [Scoring](../tests/test_metrics.py) and [trace](../tests/test_trace.py) | Missing forecasts have no error. Observation replay excludes private events and deliveries after the cutoff. |
| [Reset](../tests/test_simulation.py) and [batch replay](../tests/test_batch.py) | Repeating a trial after a different policy and seed reproduces the first trace. Replay detects a changed command even when metrics agree. |

## Reproduce a failed recovery

On Linux or macOS choose fresh paths. A waiting robot in the bend loses sight
of the target and supplies no prediction. The [benchmark](benchmarks.md)
should return `fail` even though the simulation and replay succeed.

```sh
python -m robocell_lite.batch run runs/bend scenarios/bend.yaml --controller wait --seed 284
python -m robocell_lite.batch replay runs/replay runs/bend/0001/manifest.json
```

Expect `Replay matched`. Keep the resolved YAML, manifest, trace and episode
CSV together. [Batch measurements](batch.md) of CPU time, elapsed time and
peak memory can vary between identical simulations.

For the [two-predictor experiment](prediction.md), check that each pair sees
identical observations. Compare error and coverage separately for steady
motion and a hidden stop. A ranking under one motion script need not carry
over to the other.
