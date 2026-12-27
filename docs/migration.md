# Trial migration to the v2 controller interface

This branch is an opt-in prototype for [#42](https://github.com/RaulIQ/robocell-lite/issues/42).
It leaves v1 imports, records, executable scenarios and trace bytes intact.
Keep v1 installed for the simulator, evaluator and diagnostics. Releasing a
breaking change requires a separate decision.

## Why v1 cannot pass the current gate

Run this probe in an editable Lite installation.

```python
from dataclasses import asdict, replace
from robocell_lite.contracts import Pose

pose = Pose(x=1.2, y=0.4, yaw=-0.3)
assert pose.x == 1.2
assert asdict(replace(pose, x=0.8)) == {"x": 0.8, "y": 0.4, "yaw": -0.3}
```

The public dataclass field `x` is part of the constructor, replacement
operation and serialized schema. pytest-eo 0.7.0 rejects that field under
PEO301. Renaming it to `_x` breaks all three operations. A property cannot
restore the constructor, replacement or schema, and PEO500 rejects properties.

The following commands reproduce the compatibility checks in the isolated
tree at `d183e3edc310a9027556bbab8b4e35ecb83fdfac` (branch 42).
Use the two [development environments](../CONTRIBUTING.md).

```sh
.venv/bin/python -m pytest -q tests/test_contracts.py tests/test_trace.py
.venv-eo/bin/python -m pytest --eo -o required_plugins=pytest-eo==0.7.0 -o python_files= -q --tb=short
```

All 31 compatibility tests passed. Four EO checks failed and one passed.
In `contracts.py` alone the audit reported 103 public fields (PEO301),
35 excess public classes (FOC100) and two names ending in `er` (PEO300).
The audit still covers v1 on this branch. No exception was added.

## Move a policy

Keep `run_trial` and replace `Advance(0.37)` with `Bridge(Cruise(0.37))`.
This runs the same clock, collision model, sensors and evaluator.

```python
from pathlib import Path
from robocell_lite.scenario import load
from robocell_lite.simulation import Simulation, run_trial
from robocell_lite.v2 import Bridge, Cruise, Replay

simulation = Simulation(load("examples/corner.yaml"))
report = run_trial(simulation, Bridge(Cruise(0.37)), seed=793)
first, second = Replay(Path("tests/fixtures/trace.json"))(0.5)
print(first.frames(), second.frames())
```

Implement `Policy.reset()` and `Policy.step(view)`. Return a pair of linear
and angular velocity requests in m/s and rad/s. An optional third item is
the original frozen v1 `Diagnostics` for scoring. Keep the existing units,
coordinates and [delivery rules](contracts.md).

| Operation | Immutable result |
| --- | --- |
| `view.pose()` | Simulation time and a tuple of x, y and yaw |
| `view.grid()` | Origin pair, width, height, resolution and row-major cells |
| `view.frames()` | Each frame pairs a stamp with detections of ID, x and y |
| `view.scans()` | Each scan pairs a stamp with rays of angle, distance and status |

A stamp carries capture time, delivery time and sensor pose. An empty
sequence of frames means no delivery. An empty sequence of detections
inside a frame means a sampled miss. `Replay(path)(until)` uses the v1 JSON
decoder and includes only deliveries through the given time.

## Run the RoboCell policy

Use the companion RoboCell branch 313. Point `ROBOCELL` to its root, then
run from this Lite checkout in the development environment.

```sh
export PYTHONPATH="$PWD/src:$ROBOCELL/src/robocell_sim"
python -m pytest -q tests/test_v2.py "$ROBOCELL/src/robocell_sim/test/test_lite_v2.py"
python - <<'PY'
from robocell_lite.scenario import load
from robocell_lite.simulation import Simulation, run_trial
from robocell_lite.v2 import Bridge
from robocell_sim.lite import Lite
from robocell_sim.lite_v2 import Follow

for predictive in (False, True):
    scene = load("scenarios/bend.yaml")
    left, right = Simulation(scene), Simulation(scene)
    run_trial(left, Lite("blue", predictive), seed=284)
    run_trial(right, Bridge(Follow(Lite("blue", predictive))), seed=284)
    assert left.trace({}) == right.trace({}), "Trials did not agree"
PY
```

`Follow` delegates each delivered observation to the production Lite policy
and preserves its mode, predictions and tracking ID. This checks migration
on the Lite engine only. It does not evaluate MuJoCo or ROS 2 performance.
