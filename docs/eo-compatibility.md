# Version 1 compatibility and the EO audit

[Issue #42](https://github.com/RaulIQ/robocell-lite/issues/42) tracks
conflicts between the [v1 interface](contracts.md) and pytest-eo 0.7.0.
Keep the full audit in [#38](https://github.com/RaulIQ/robocell-lite/issues/38)
separate from required CI checks until all five checks pass without exceptions.

## Reproduce the checks

Set up the two environments in [CONTRIBUTING.md](../CONTRIBUTING.md).
Run these commands from the repository root.

```sh
.venv/bin/python -m pytest -q tests/test_contracts.py tests/test_trace.py
.venv-eo/bin/python -m pytest --eo -o required_plugins=pytest-eo==0.7.0 -o python_files= -q --tb=short
```

The first command exercises keyword construction, frozen records, replacement,
a controller call, the saved v1 trace and byte-for-byte replay. The second
reports all findings, including unrelated implementation issues.

## What v1 consumers depend on

```python
from dataclasses import asdict, replace
from robocell_lite.contracts import Pose

pose = Pose(x=1.2, y=0.4, yaw=-0.3)
shifted = replace(pose, x=0.8)
assert pose.x == 1.2
assert asdict(shifted) == {"x": 0.8, "y": 0.4, "yaw": -0.3}
```

The contract audit after the compatible fixes on top of `3cbcaea` reports
these findings in `contracts.py` and `test_contracts.py`.

| Rule | Count | Consequence of changing v1 |
| --- | ---: | --- |
| PEO301 | 103 | Private field names would change constructor keywords, direct access, `replace` and the keys used by `asdict` and trace serialization. Properties alone cannot preserve all four. |
| PEO300 | 2 | Renaming `Controller` or `Marker` would change public type names used by adapters. |
| FOC100 | 35 | Moving the 36 types into individual modules would change their qualified identities. Re-exports preserve imports. New pickles refer to the defining modules. |
| mypy `misc` and `index` | 2 | The two mutation tests deliberately assign to a frozen pose and a tuple cell. Static checking rejects the writes that the tests verify raise `FrozenInstanceError` and `TypeError` at runtime. |

A local compatibility probe wrote the same `Pose` with the original v1
module and with the compatible patch. Both produced identical pickle bytes
and each read the other's record. Moving the class to `robocell_lite.pose`
and importing it back into `contracts` still read the old record. The
original installation raised `ModuleNotFoundError` on the new record.
Use [JSON traces](trace.md) to exchange experiment data.

The [runner](../README.md#python-interface) has related constraints.
ENC200 rejects module-level functions such as `simulation.run_trial`,
`scenario.load`, `trace.read`, `trace.write`, `trace.observations`,
`metrics.score` and `metrics.write`. Requiring a receiver changes existing
imports and calls. PEO500 flags the read-only `Simulation.finished` property.
A method there would make existing `while not simulation.finished` loops
stop before their first step.

## Tool compatibility

The development Ruff 0.17.8 targets Python 3.12. It reports UP046 and UP047
for generic classes and functions written with `Generic[T]` and `TypeVar`.
The plugin's locked Ruff 0.17.1 targets Python 3.11 and reports syntax errors
for Python 3.12 type parameters such as `class Box[T]` and
`def identity[T](value: T) -> T`. The same parser rejects the original
`type Sensor = ...` alias in `clock.py` at `3cbcaea`. This is a separate
tooling constraint on typed implementations. Keep both configurations
intact and recheck when the plugin supports the project's minimum Python
version.
