# Predictive · map-conditioned target recovery

Use a fresh checkout of this revision with Python 3.12 or later. Run this
single command from the root with a new output directory. Only the base Lite
dependencies are needed. The versions below reproduce the recorded run.

```sh
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt . PyYAML==6.0.5 msgspec==0.23.0 && .venv/bin/python -m examples.predictive runs/replication holdout
```

Replace `holdout` with `dev`, `chain`, `three` or `four` and change the
destination each time. The latter three study sequences of two to four
bends. The first run of the 24 held-out configurations was blind. Repeating
them checks reproducibility only. See the [prospective protocol](protocol.md)
for eligibility, tolerances, denominators and decision thresholds.

Open `runs/replication/left1_lead1/replay.html` in a browser. Use
**Before turn**, then step forward by 0.1 s. The map and the robot belong
to the CV run. The two overlays use observations delivered up to the
displayed time. The trajectory checkbox adds a separate evaluator layer.
Compare `right1_lead1` and `left2_lead1` for the other sign and a late map.
A polyline is a path hypothesis. A ring is a coordinate at +3 s.

## Experiment boundary

The configurable loop uses the same internal Lite records and simulator as
the prediction example. The supported Gymnasium interface stays unchanged.
The policy only receives delivered observations. It tracks blue detections
in capture order. It estimates velocity from two positions. For motion
parallel to a grid axis the geometric method follows free cells from the
last sighting up to the first gap. At a frontal wall it checks lateral
clearance beyond the incoming wall and requires an opposite barrier.
The estimated elbow is the midpoint of the opening. The method assumes
one second per quarter-turn and otherwise constant speed. It keeps elapsed
time since the last capture when the map changes. For stationary or diagonal
motion both rules use unvalidated linear extrapolation.

Both variants steer along the delivered trail or a forecast waypoint with
a 0.3 m lookahead and a 0.4 m recovery standoff. They limit speed and check
the forward map with a braking margin. A confirmed fork triggers one scan,
interrupted by a fresh blue ID. Search ends 16 s after the last sighting.
The map safety check cannot prevent every collision with a moving or
unexpectedly stopped hidden target. The experiment assumes exact localization,
static rectilinear walls and fixed sensors. It tests no real-world transfer.

## Audit the outputs

* `inputs.json` hashes sources, protocol and each resolved YAML before
  execution. The controller revision is the SHA-256 of that file. Resource
  measurements stay separate.
* To reproduce the simulator revision, hash each installed Python source
  file under `robocell_core` and `robocell_lite` recursively with SHA-256.
  Map each package-relative name including the package prefix and forward
  slashes (for example `robocell_lite/motion.py`) to its lowercase hex digest.
  The trace records the SHA-256 hex digest of
  `json.dumps(mapping, sort_keys=True).encode("utf-8")`. This identifies
  installed sources independently of their location. The base revision in
  the frozen protocol refers to the historical experiment.
* `scenes.csv` summarizes paired CV-stream forecasts for the +3 s primary
  comparison. `issues.csv` inside each scene gives every loss decision
  with a future truth sample. Use `eligible=True` and `horizon=3` on
  `left*` and `right*` masked bends. Average errors within each scene on
  shared times, then average the nonempty scene means equally. Include
  empty scenes in coverage. For straight controls use `hidden=True` at
  each shorter horizon. Forks are negative controls. Their direction-specific
  map probes cannot establish uniqueness. No loss means no issue rows.
* `paths.json` preserves both decision streams. In chains the evaluator
  partitions issues halfway between rotations and skips earlier elbows since
  the last sighting when judging a later turn. A continuous loss on the CV
  run can prevent acquisition of the next approach. The supplementary
  `own/` directory replays **both** methods on the Predictive run, separately
  from the preregistered CV stream. A new mask before each turn allows
  reacquisition along each intermediate leg.
* `loops.csv` includes every configuration. Select the same first losses
  with `paired=True`. A sampled miss can be physically visible but masked.
  Success requires timely accepted Follow, two continuous seconds and no
  contacts. Distance error is mean absolute deviation from 1 m on accepted
  frames after the first return. `losses` includes repeats. See the six
  trace JSON files and `scene.yaml` for the full tick history. Compare CV
  and Predictive, frozen prediction map, passive endpoint handling, waiting
  and a straight advance diagnostic. All retain current wall protection.

Run the normal [development checks](../../CONTRIBUTING.md) and this additional
audit of the example with the same locked profile, from the checkout root.

```sh
MYPYPATH="$PWD" PYTHONPATH="$PWD" .venv-eo/bin/python -m pytest --rootdir=examples/predictive examples/predictive --eo -o required_plugins=pytest-eo==0.7.0 -o python_files= -q --tb=short
```
