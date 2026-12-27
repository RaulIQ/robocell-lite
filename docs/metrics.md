# Loss and recovery metrics

Score a complete trace offline. Only the evaluator needs the private scenario,
target trajectory and contacts. Run this example from the repository root.

```python
from robocell_lite.metrics import score, write
from robocell_lite.trace import read

report = score(read("tests/fixtures/trace.json"))
write("episodes.csv", report)
episodes, contacts, verdict = report
print(verdict, contacts)
```

The example has one episode and an `unscored` trial verdict. The CSV contains a
header and one row per loss. The separate verdict belongs to the whole trial.
Times are absolute simulation seconds unless described as durations.
Distances and errors use metres. Missing times and errors are `None` in Python,
blank in CSV and `null` inside the JSON array of bends.

## Timing

- `last` is the capture time of the last delivered detection of the configured
  target ID before a miss. A run that never sees the target has no loss episode.
- `lost` is the delivery time of the first subsequent sampled frame without
  that ID. A tick without a frame leaves visibility unchanged. Ignore stale
  frames whose capture time does not advance.
- `fresh` is the first delivery of a newer detection of the same ID. The
  first matching `Follow` diagnostic from then until the next miss gives
  `follow`. Recognition and accepted recovery can happen on different ticks.
  Keep unresolved losses through the terminal observation.
- `mapped` is the fraction of all grid cells marked free or occupied at
  `lost`. The `bends` array follows scenario order. For each probe,
  `discovered` is its first known map time in the trial. During each loss,
  `extended` is the first same-ID validated prediction with a path segment
  crossing the finite gate into positive local x before `fresh`.
- `target` and `robot` are the first trial ticks after each body crosses that
  gate in the same direction. Test consecutive true positions and interpolate
  the lateral coordinate at the gate. The outgoing point must clear the
  plane by eight units of floating-point precision at the gate scale.
  `hidden` records a robot crossing
  strictly after `lost` and before `fresh`, including an unresolved loss.

## Travel and forecasting

Each interval starts at a decision from `lost` up to but excluding `fresh`.
Measure the robot's true displacement between tick endpoints. This chord
underestimates travel on tight arcs. Credit `predictive` only for `Predict`
diagnostics with the target ID and a validated, non-exhausted path of at
least two points on that tick. `observation` includes all other displacement
during loss, including motion without diagnostics. `hold` counts stationary
seconds with an exhausted prediction. Count each recorded contact event,
including continuations. Episode `contacts` include both boundary times.
Report-wide `contacts` include the entire trial.

Compare the latest same-ID forecast to target truth at each interval end,
including the tick that delivers a fresh detection. Forecast times are
absolute tick times. A new prediction replaces the previous forecast set.
Ignore points older than the issuing tick. `error` is mean Euclidean error
at exact matching times. `coverage` divides the number of matches by the
number of intervals. With endpoint clamping, also use the final forecast
position after its horizon expires. Report those results as `clamped_error`
and `clamped_coverage`. Neither method fills internal gaps or assigns error
to an absent forecast. An episode without intervals has zero coverage.

## RoboCell hidden-bend verdict

A recording requires a terminal event and observation at the configured
duration and one world and observation pair at every scheduled tick from
zero through the terminal tick. Incomplete evidence or a
probe outside the grid is `invalid`. Without gates, valid trials are
`unscored`. Use the first gate and first loss for the RoboCell benchmark.
A missing loss, a gate never crossed by the target, or a probe already known
at loss makes the benchmark `invalid`. Check physical occlusion, spawn
clearance and route feasibility separately when validating the layout.

A `pass` requires all of the following. Otherwise the verdict is `fail`.

- A validated path extends through that gate during loss before reacquisition.
- Predictive displacement reaches 0.20 m, with relative rounding tolerance
  of 1e-12 at the threshold.
- Same-ID Follow resumes no later than `last + 16` seconds, using decimal
  simulation timestamps.
- No contacts occur anywhere in the trial.

Robot crossing during loss is a separate observation. These thresholds
apply only to this benchmark. Use the individual episode fields to compare
other controllers.
