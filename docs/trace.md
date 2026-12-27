# Reading a recorded trial

The [sample trace](../tests/fixtures/trace.json) records a synthetic loss at
0.5 seconds and a fresh detection at 1 second. It contains evaluator truth.
Run this example from the repository root with the package installed.

```python
from robocell_lite.trace import observations, read

trace = read("tests/fixtures/trace.json")
for observation in observations(trace, until=0.5):
    print(observation()["time"], observation()["samples"]()["frames"])
```

Only pass individual observations to a controller. The inclusive cutoff
uses delivery time. The replay shows what the original robot saw. A new
command cannot change later recorded observations. Start a new closed-loop
trial to test how different decisions affect sensing and motion.

## Recording

Supply the effective seed in `scenario.run.seed`, including any override.
Keep the controller name and settings in a JSON object with string keys.
Supply source revisions from the experiment environment. Each missing
revision defaults to `"unknown"`. Store wall time, memory, CPU time and run
identifiers separately in the experiment report.

```python
from robocell_lite.trace import Revisions, Trace, write


def save(path, scenario, events, settings, simulator_sha, controller_sha):
    revisions = Revisions(simulator_sha, controller_sha)
    write(path, Trace(scenario, tuple(events), settings, revisions))
```

Choose a fresh output path. A successful write replaces an existing file.
Compare `trace()["events"]` to check deterministic simulation under the same inputs.

## Format

Version 1 JSON stores the fully resolved scenario, controller settings,
revisions and [ordered events](contracts.md#tick-and-event-order). The data
field holds a single named payload or the string `"finished"`. Private
captures use `frame` and `scan` tags. Public deliveries use `observation`.
Map cells use the scenario grid in row order, with `?` for unknown, `.` for
free and `#` for occupied. A single `=` repeats the preceding observation's map.

The reader checks record structure, versions, event order and delivery
timestamps. It accepts partial event streams for analysis. Scenario limits,
physical consistency and benchmark validity require separate checks.
