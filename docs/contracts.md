# Internal simulation contracts and version 1 files

Use [Gymnasium](recovery.md) to run Python experiments. The following
interfaces are implementation details for the batch CLI and evaluator.
The [Lite contract module](../src/robocell_lite/contracts.py) imports
`Policy` and its values from `robocell_core.contracts`. New controllers
can use that module directly. The scenario, world, captures and evaluator
events remain private to Lite. Frozen values publish detached snapshots, for example
`observation()["pose"]()["x"]`. The wire codec retains the original JSON
and YAML field names. The [prediction example](../examples/prediction.py)
shows how the evaluator records diagnostics.

A controller returns a `Command` or an `Action` containing the command and
diagnostics. Only the command affects motion. Controllers receive an
`Observation` with simulation time, estimated robot pose, the accumulated map
and newly delivered samples. Build snapshots with frozen records and tuples,
copying mutable buffers before publication. A controller can keep an old
observation across steps and resets. The API assumes cooperative Python code.

## Frames and units

- Use metres, seconds of simulation time and radians. World +x points right
  and +y up. Yaw is counterclockwise from +x, equivalent modulo 2π.
  Robot and camera local +x point forward and +y left.
- For parent pose `(x, y, a)` and local pose `(u, v, b)`, world pose is
  `(x + u cos(a) - v sin(a), y + u sin(a) + v cos(a), a + b)`.
  Invert by subtracting the translation and rotating by `-a`.
  Apply this transform to the robot and camera mount at capture time.
  The first model uses exact localization.
- Walls are closed segments. Represent obstacle boundaries with segments.
  Robot and target footprints are discs centered at their poses. A zero
  target radius disables target contacts.
- The grid origin is the lower-left corner of cell (0, 0). Columns increase
  along +x, rows along +y. Divide the world offset from the origin by
  resolution and floor each component. The lower bounds are inclusive and
  upper bounds exclusive. The bounds define map coverage only.
  `cells[row * width + column]` is -1 for unknown, 0 for free or 100 for occupied.
- Linear and angular commands are signed m/s and rad/s. Clamp each magnitude
  to its axis speed. Limit increases in magnitude by acceleration and
  decreases by braking in m/s² or rad/s². Brake to zero before reversing.
  Start from rest. The target follows its own script independently of robot
  limits. Instructions take effect on tick boundaries and persist until
  replaced. Before the first instruction the target is stationary.

## Measurements

Camera and depth share a mount and optics. Field of view is the full aperture
centered on the optical axis. Both half-angle edges and both range limits
are inclusive. The marker is at the target center, facing along target yaw
plus marker yaw. Its full aperture is measured toward the camera. A detection
reports the marker ID and world position at capture.

`samples()["frames"] == ()` means no new camera frame was delivered. A delivered
`Frame` with `frame()["detections"] == ()` means a sampled miss. Only private `Capture`
events distinguish unsampled ticks from pending deliveries. They record the
physical visibility reason separately from controlled dropout. Suppress only
detections captured in `[start, end)`. Keep depth independent.

Depth ray angles are relative to the sensor yaw, ordered from right to left
across the aperture. A single ray points forward. Use the capture pose in
`Stamp` even for delayed scans.

| Ray status | Distance (m) | Evidence |
| --- | --- | --- |
| `hit` | First obstacle in usable range | Free up to an occupied endpoint |
| `miss` | Maximum range | Clear through maximum range, no obstacle returned |
| `blind` | Minimum range | Blocked below minimum range, no usable evidence |
| `invalid` | Zero | Measurement unavailable, no usable evidence |

Never expose geometry beyond maximum range or behind a blind obstruction.
Never infer free cells closer than minimum range.

## Tick and event order

1. Reset episode state, seed, queues and map. Start at time zero with the
   world, capture and delivery phases below.
2. On each nonterminal observation, record the controller's command and any
   diagnostics. Apply the command over the next fixed step. Advance the target,
   check the swept footprint and record contacts at impact time.
3. At the new tick record the true `World`. Capture due frames, then scans.
   Sensor deadlines are `n / rate` seconds for integer `n` starting at zero.
   Capture on the first tick at or after each deadline. Rates are positive
   and at most one sample per tick per sensor.
4. Deliver due frames, then scans, in capture order. The scheduled delivery
   tick is the first tick at or after actual capture time plus latency.
   Integrate delivered scans into the map before publishing one observation.
5. Duration spans a whole number of steps. Record the final observation and
   `"finished"` at that boundary. No further action is requested. Discard
   pending deliveries on reset.

`Event(time, sequence, data)` records version 1 and uses nondecreasing
simulation time and a strictly increasing sequence across the trial. Preserve
the payload type in serialized traces. The event payloads have these roles.

| Payload | Meaning |
| --- | --- |
| `World` | Evaluator poses and actual robot velocity |
| `Capture` | Private sample with capture and scheduled delivery times, physical reason and dropout flag |
| `Observation` | Public delivery and map snapshot. Trace storage may encode map deltas if replay reconstructs each snapshot |
| `Command` | Requested velocity before limiting |
| `Diagnostics` | Current mode, tracked ID and zero or one active prediction. Successive modes identify transitions |
| `Contact` | Robot contact with zero-based wall index or target index 0, last valid pose and continuation flag |
| `"finished"` | End of trial |

Use `Follow` for accepted following. A prediction carries an ordered world path,
time-stamped world forecasts, a validation flag and an endpoint exhaustion
flag. Missing predictions provide no forecast or predictive credit.
Each private bend defines a gate perpendicular to its center heading, spanning
half its width to each side. Cross from negative to positive local x along the
outgoing leg. The probe identifies the cell used to measure discovery.
Keep the scenario, script, interventions, gates, world and capture events out
of controller input and observation replay.
