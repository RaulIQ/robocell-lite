# Following through occlusion

Use the [development installation](../CONTRIBUTING.md) from the repository root.
Run `python -m pytest -q tests/test_benchmark.py` to validate the seven fixtures.
For a single trial, define this shell function once. Each invocation saves the
trace, episode CSV and verdict in a fresh directory, including failed attempts.

```sh
run_benchmark() {
  python - "$1" <<'PY'
from pathlib import Path
import sys
import tempfile

from robocell_lite import metrics, trace
from robocell_lite.benchmark import clearance
from robocell_lite.scenario import load
from robocell_lite.simulation import Simulation, Wait, run_trial

name = sys.argv[1]
scenario = load(Path("scenarios") / f"{name}.yaml")
clearance(scenario)
simulation = Simulation(scenario)
report = run_trial(simulation, Wait(), seed=284)
Path("runs").mkdir(exist_ok=True)
output = Path(tempfile.mkdtemp(prefix=f"{name}-", dir="runs"))
trace.write(output / "trace.json", simulation.trace({"name": "wait"}))
metrics.write(output / "episodes.csv", report)
(output / "verdict.txt").write_text(report.verdict + "\n", encoding="utf-8")
print(output, report.verdict, [episode.lost for episode in report.episodes])
PY
}
```

## Expected observations

Times are simulated seconds for the waiting robot. The camera samples at
10 Hz and depth at 5 Hz. The full-circle marker isolates geometric visibility.
Every layout uses seed 284. The scripts and sensors here are deterministic.

| Run | Evidence |
| --- | --- |
| `run_benchmark corridor` | Uninterrupted detections. Requesting 0.5 m/s with Advance also keeps the marker visible. |
| `run_benchmark dropout` | The same corridor with detections suppressed in [1, 2). The marker returns at 2. Depth and map updates match the uninterrupted case, including during motion. |
| `run_benchmark bend` | A wall hides the marker at 4.8. The outgoing probe at (5, 1.9) remains unknown. The target crosses the gate at tick 5.1. |
| `run_benchmark double-bend` | The first loss matches the single bend. The target then turns right and crosses the second gate at tick 9.1. Both probes stay unknown. |
| `run_benchmark junction-left` | The last detection at 4.7 has y = +1.2 m, beyond the left entrance. A wall hides the marker at 4.8. |
| `run_benchmark junction-right` | The same walls and timing, with y = −1.2 m at the right entrance. |
| `run_benchmark junction-hidden` | Starting at y = 0.7 m puts a short wall across the sightline at 0.2, before the turn starts at 2.5. Either choice produces identical public observations while waiting. |

The robot faces +x. At the junction the stem spans −1 to +1 m along y.
All three cases include a wall at x = 0.8 from y = 0.23 to 1 m.
The hidden script turns left. Only the evaluator can inspect this fact.
Moving changes the evidence. In the single bend, `Advance(0.5)` loses sight
at 5.2 and maps the probe at 6.2. At the hidden junction, advancing straight
instead drives into the short wall.

## Interpreting outcomes

`clearance` raises `ValueError` on an invalid spawn or infeasible target route.
It checks both footprints at spawn, then sweeps the target against walls
over every scripted step. The robot's subsequent motion belongs to the trial.
The tests also check the expected occlusions and observations. If those
preconditions fail, treat the fixture as invalid for the intended comparison.

The [scorer](metrics.md) flags a missing loss, a known probe at loss or
a missing target crossing as `invalid` for the hidden-bend benchmark.
Waiting in either bend produces a valid `fail` because Wait supplies no
prediction or Follow resumption. Corridor and junction trials are
`unscored` under that criterion. Use the saved events and episode rows
to study them. Keep evaluator-only records away from controllers.
