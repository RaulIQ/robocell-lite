# Does Lite agree with RoboCell?

**Historical transfer proposal.** This optional study is separate from
[Lite validation](validation.md) in [issue #16](https://github.com/RaulIQ/robocell-lite/issues/16).
The matrix and thresholds below describe a plan. The checked-in fixtures are
synthetic. Establishing agreement would require matched command checks and
independent paired recordings.

The [controller adapter](https://github.com/RaulIQ/robocell/pull/300)
and [ROS replay work](https://github.com/RaulIQ/robocell/issues/301)
live in RoboCell.
[The inspected RoboCell revision](https://github.com/RaulIQ/robocell/tree/04dc1c4cec5e8ac54f894e7611e95c7e3181cac4)
has a [within-system comparison](https://github.com/RaulIQ/robocell/blob/04dc1c4cec5e8ac54f894e7611e95c7e3181cac4/docs/following/protocol.md).
The fixtures here provide no measured calibration or resource savings.

## Exercise the comparison offline

From a [development installation](../CONTRIBUTING.md), run

```sh
python -m robocell_lite.compare tests/fixtures/validation/pairs.json
python -m pytest -q tests/test_compare.py
```

[The synthetic example](../tests/fixtures/validation/pairs.json) uses the
same two invented traces to exercise both stages. The public inputs and
commands agree. Private evidence differs. Lite misses one contact and the
verdict changes from pass to fail. The example reports one pair, 0.177 m
robot position RMSE and no estimate of variability. The timing and memory
numbers are invented to test units. No real adapter participated.

## Adapter and command check

Keep the ROS 2 adapter and production controller in RoboCell. Build both
entry points from the same controller revision, with identical settings.
Reset controller history, map and time before each trial. Record the
adapter revision in the full simulator revision string.

1. Subtract the initial simulation clock in integer nanoseconds before
   dividing by 1,000,000,000. Synchronize at the scenario tick boundaries.
   Preserve capture time and deliver on the first eligible tick. Keep a
   sampled miss distinct from an absent delivery.
2. Follow the [observation contract](contracts.md). Transform estimates
   into the common scenario frame using the fixed initial alignment.
   Use metres, +x forward, +y left and counterclockwise radians about +z.
   Transform sensor points using the estimated pose and mount at capture.
   Convert the grid to bottom-up rows from the lower-left origin with
   unknown, free and occupied values of −1, 0 and 100. Never send private
   state, suppressed detections, wall geometry or the script to the policy.
3. Map forward `linear.x` in m/s and yaw `angular.z` in rad/s to the
   requested command before saturation. Export mode, tracked ID and
   predictions separately for scoring. Keep true poses and contacts in
   evaluator events.
4. Replay identical public observations from the calibration cases through
   both interfaces, including missing frames and delivered misses. Save the
   actual consumed observations and issued commands on each side as
   [version 1 traces](trace.md). Require identical observations and exactly
   one command per nonterminal tick. The absolute tolerance on each command
   component is 10⁻⁹ in its own units. Fix any mismatch before running
   closed-loop trials.

### Check commands before running trials

Save a manifest beside the two recordings. For example, use the following
`checks.json` for one real calibration replay. Set `synthetic` to true for
invented fixtures. Supply at least one check and omit `trials` or leave it
empty.

```json
{
  "synthetic": false,
  "checks": [{"lite": "corridor.json", "robocell": "ros-corridor.json"}]
}
```

```sh
python -m robocell_lite.compare --preflight checks.json
```

Each recording needs the resolved scenario, seed, controller settings and
source revisions. Record every observation, followed at the same timestamp
by its command except on the terminal tick. End with the terminal observation
and `finished` at the scenario duration. The check accepts streams without
world measurements. It prints per-side observation and command counts for
valid streams and exits with a nonzero status on any error.

Matching commands establish agreement only for the recorded inputs and
interfaces. ROS replay of the same controller cannot establish Nav2
equivalence or closed-loop transfer. The ordinary report still requires
trial pairs with world measurements and rechecks the supplied command pairs.

## Freeze the experiment before looking at results

- **Calibration only**. Use the straight corridor and controlled dropout
  from [the suite](benchmarks.md) with seeds 284–288. Include separate
  scripted acceleration, stop and turn segments in this corridor. From
  RoboCell simulation truth, project successive displacements onto the
  forward axis and unwrap heading differences. Divide by elapsed simulation
  seconds. Estimate speed limits from steady plateaus and acceleration and
  braking from the median slope of the corresponding ramps. Measure each
  sensor's median delivery minus capture delay and its 95th percentile.
  Count missed frames among geometrically visible exposures outside
  interventions. Tabulate gap lengths, keeping occlusion and scheduled
  suppression separate. Lite supports constant delays and scripted outages.
  Archive the raw records, estimates and frozen YAML before validation.
- **Held out**. Reserve single and double bends and all three T-junction
  views. Compare Search and Predictive configurations with seeds 300–309,
  one paired repetition per controller, case and seed. This yields 100
  planned pairs. Repetition alone does not add stochastic variation to
  deterministic Lite. Report identical outcomes as such.
- Pin both simulator revisions, controller revision, settings and scoring
  code. For each pair copy the resolved scenario, including initial poses,
  walls, target commands, optics, rates, map, interventions and seed.
  Check [fixture clearance](benchmarks.md) and required visibility before
  interpreting results. Run the two feedback loops independently. Let
  trajectories, measurements, maps and policy decisions diverge.
- Save complete raw records. Export the full system on the same tick grid
  as Lite, interpolating truth positions between bracketing timestamps.
  Preserve actual contact times and stamp deliveries on their receiving
  ticks. Mark incomplete or unalignable recordings invalid. Never tune on
  held-out data or discard mismatches.

## Report paired evidence

Copy the example manifest. Set `synthetic` to false for real data only.
Paths are relative to the manifest. Each entry in `checks` or `trials`
points to a `lite` and a `robocell` trace. A trial also supplies a stable
`case` label. Use a [batch](batch.md) trial's `trace.json` or the trace
from a Python controller with explicit revisions. Store all controller
parameters in the trace. Unknown revisions invalidate a comparison.
Use distinct recordings for the two sides. A file alias or duplicate
recording cannot count as a pair. Live trials must use scenarios held out
from the command checks. Changing only the seed does not suffice.
Both controllers must issue one command on every nonterminal tick.
Closed-loop commands may diverge. When one trace fails validation the
other side retains its own result, path and available provenance.

```sh
python -m robocell_lite.compare runs/paired/pairs.json > runs/paired/report.json
```

An invalid pair remains in the output with an error and is excluded from
aggregates. Use each case, policy and seed once. Any failed command check blocks the experiment. Errors cause a
nonzero exit. A measured disagreement is a valid result. Inspect the JSON
even when the command succeeds. Reconcile every planned seed and preserve
the manifest, trace paths, invalid cases and report together.

Each trial uses the same [offline scorer](metrics.md) on both sides.
Predeclared screening limits for `within_tolerances` are

- Planar position root mean square error across ticks of at most 0.20 m
  for the robot and 0.10 m for the target.
- At most 5% of ticks with different delivered same-ID detection states,
  including the distinction between no frame and a sampled miss.
- At most 0.05 absolute difference in known grid fraction at any tick.
- Identical verdict, contact event count and sequence of loss outcomes.
  Each loss is unresolved, detected without accepted Follow, or followed
  after predictive or observation-only motion. Predictive motion here
  requires positive credited travel. The benchmark verdict separately
  enforces the full 0.20 m threshold.
- Zero missed contacts. Match each full-system contact onset once by body
  and index within one tick. Preserve the scenario's wall ordering.

Report pair count, seeds, means and sample standard deviations per case
and controller. A single pair gives a null standard deviation. Rank only
scored cases by pass fraction across matched seed lists. Pairwise ordering
is +1 when the first controller leads, −1 when the second leads, and 0
for a tie. A tie change also counts as a ranking change. Publish the exact
discrepant traces. A missed collision, changed ranking or failed tolerance
rules out a transfer claim for that case.

## Resource measurements

On the same idle host, use the same CPU allocation and headless settings.
Alternate execution order by seed. Warm up each system once. Enclose each
whole system and all descendants in a dedicated fresh process group with
resource accounting, for example a Linux cgroup v2 per run. Measure the
same interval from reset through scoring. Record elapsed monotonic time,
the difference in `cpu.stat` usage_usec divided by 10⁶, and the peak
`memory.peak` in bytes. Reset the peak counter at the interval start.
Archive host, load, limits and raw values. Batch-only process samples
cannot establish whole-stack savings.

Optional `resources` entries require the same host ID and `scope` of
`tree` on both sides. Supply `cpu_s`, `wall_s` and `peak_bytes`.
The report scales each value by 60 divided by simulated seconds.
The report retains raw peak bytes alongside this normalized figure since a
peak does not accumulate linearly. The full-system to Lite ratios have their own counts, means
and sample standard deviations across pairs with comparable measurements.

Lite omits rendering, image processing, wheel dynamics, SLAM drift and
ROS scheduling. Even successful simulator agreement would require
separate physical testing before drawing conclusions about hardware.
