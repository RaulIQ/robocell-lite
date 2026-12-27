# Developing RoboCell Lite

Use Python 3.12 or later. From the repository root, create a virtual environment and install the package in editable mode.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
```

Run the checks and build both the source distribution and the wheel.

```sh
ruff check .
ruff format --check .
python -m pytest
python -m build
```

The tests run without a display or robotics middleware. CI installs the wheel from `dist/` and tests its import in a temporary directory outside the checkout. Save generated experiment output under `runs/` to keep it out of Git.

## Audit source and tests with pytest-eo

Use a separate environment because pytest-eo pins Ruff 0.17.1 and the dev extra pins 0.17.8. The `--group` option requires pip 25.1 or later.

```sh
python3 -m venv .venv-eo
.venv-eo/bin/python -m pip install --upgrade 'pip>=25.1'
.venv-eo/bin/python -m pip install --group eo -e '.[gym]'
.venv-eo/bin/python -m pytest --eo -o required_plugins=pytest-eo==0.7.0 -o python_files= -q --tb=short
```

The empty `python_files` setting skips regular test collection. The plugin
still audits `src`, `tests` and `examples` with its five locked checks.
The Gymnasium entry point is the only file excluded. Check it separately.

```sh
.venv/bin/python -m pip install -e '.[gym]'
.venv/bin/python -m pytest tests/test_boundary.py tests/test_environment.py
adapter=src/robocell_lite/environment.py
.venv-eo/bin/ruff check "$adapter"
.venv-eo/bin/ruff format --check "$adapter"
.venv-eo/bin/mypy --strict "$adapter"
```

CI runs the full audit and reports outstanding v1 failures, including the
[public record conflict](https://github.com/RaulIQ/robocell-lite/issues/42).
Do not suppress the findings or change the v1 wire format to make CI pass.
