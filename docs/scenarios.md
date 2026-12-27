# Scenario files

Use [minimal.yaml](../examples/minimal.yaml) as a complete version 1 input.
After [installation](../CONTRIBUTING.md), run this from the checkout to check
the file without starting a trial.

```sh
python -c 'from robocell_lite.scenario import load; print(load("examples/minimal.yaml")()["run"]())'
```

Use one UTF-8 YAML document with unique string keys. Keep the field names
and nesting in the example. Empty `walls` and `script` lists are valid.
Quote marker IDs that YAML might read as numbers, dates or booleans.
The loader raises `ValueError` on invalid inputs. A field path identifies
the offending setting. Geometry contacts and path feasibility are checked
separately by the world and benchmark code.

## Units and constraints

Version 1 fixes the [frames and conventions](contracts.md). All numbers must
be finite. Use metres, seconds and radians. Yaw increases counterclockwise
from +x. World poses describe initial robot and target positions. Camera
mount coordinates are relative to the robot with +x forward and +y left.
Marker yaw is relative to the target.

- `run.step` and `run.duration` are positive. Duration must span whole
  steps in decimal units. Supply an integer `run.seed`.
- `scene.grid` has positive integer width and height in cells and a positive
  resolution in metres per cell. The lower-left origin is inclusive. Upper
  edges are exclusive. The grid bounds limit map coverage. Define physical
  walls separately with distinct world endpoints.
- The robot has a positive radius. Its linear and angular speed,
  acceleration and braking limits are positive magnitudes in m/s, rad/s,
  m/s² and rad/s² as appropriate.
- The target radius defaults to zero, disabling target contacts. A positive
  radius enables them. Supply a nonblank marker ID. Target commands set
  signed linear and angular velocities on strictly increasing ticks from
  time zero up to but excluding duration. The target starts at rest and
  each command holds until replaced.
- Camera and marker fields of view are full angles in (0, 2π]. Depth has a
  positive integer ray count. Minimum range is nonnegative and below
  maximum range. Both schedules use positive rates in Hz up to one capture
  per tick. Latency is nonnegative and defaults to zero for each sensor.

## Optional evaluation settings

`run.experiment` and either of its lists may be omitted. Both lists default
to empty. For example, add this under `run` in block-style YAML.

```yaml
experiment:
  dropouts: [{start: 1.1, end: 1.6}]
  bends:
    - center: {x: 2, y: 0, yaw: 0}
      width: 0.8
      probe: {x: 2.4, y: 0}
```

Dropouts suppress marker captures in ordered, nonoverlapping intervals
`[start, end)` within the trial. Depth stays active. Each bend has a
positive-width gate, a center heading along its outgoing leg and an in-grid
probe for detecting map discovery. Keep these fields private.

## Repeat a trial

Apply a runner seed override before resetting the clock and recording
the trace. Export the resulting scenario to a fresh path. `dump` writes
all defaults explicitly and replaces any file at the chosen path.

```python
from robocell_lite import records
from robocell_lite.scenario import dump, load

original = load("examples/minimal.yaml")
settings = records.wire(original)
settings["run"]["seed"] = 827
effective = records.scenario(settings)
dump("resolved.yaml", effective)
assert load("resolved.yaml") == effective
```
