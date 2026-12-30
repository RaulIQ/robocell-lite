# Developing RoboCell Lite

Use Python 3.12 or later. From the repository root, create a virtual environment and install the package in editable mode.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt -e '.[dev]'
```

[requirements.txt](requirements.txt) and [requirements-gym.txt](requirements-gym.txt)
pin the Core and optional Bench Git
revisions used by CI. Until those commits are available on GitHub, install
the corresponding wheels into each virtual environment first and omit
the `-r` argument. A base install needs only Core. For the Gymnasium
tests, install Bench too. Do not copy modules into the checkout.

Run the checks and build both the source distribution and the wheel.

```sh
ruff check .
ruff format --check .
python -m pytest
python -m build
```

The tests run without a display or robotics middleware. CI installs the wheel from `dist/` and tests its import in a temporary directory outside the checkout. Save generated experiment output under `runs/` to keep it out of Git.

## Check the optional trial integration

In a separate development environment install the compatible RoboCell
Bench and Algorithms wheels alongside Core and Lite. Run
`python -m pytest -q tests/test_trial.py`. All six tests must run in this
environment. Four optional cases compare Search and Predictive decisions,
missing forecasts, replay, scores and decision limits on the bend fixture.
They skip when Bench or Algorithms is absent.

## Audit the simulator package with pytest-eo

Use a separate environment because pytest-eo pins Ruff 0.17.1 and the dev extra pins 0.17.8. The `--group` option requires pip 25.1 or later.
The audit group also pins NumPy 2.5.5 because strict mypy 2.4.0 on the
Gymnasium adapter exceeded four minutes with NumPy 2.6.0 on Python 3.14.

```sh
python3 -m venv .venv-eo
.venv-eo/bin/python -m pip install --upgrade 'pip>=25.1'
.venv-eo/bin/python -m pip install -r requirements-gym.txt --group eo -e '.[gym]'
.venv-eo/bin/python -m pytest --eo -o required_plugins=pytest-eo==0.7.0 -o python_files= -q --tb=short
```

The empty `python_files` setting skips regular test collection. The plugin
still audits every module under `src/robocell_lite` with its five locked checks.
The Gymnasium entry point is the only file excluded. Check it separately.

```sh
.venv/bin/python -m pip install -r requirements-gym.txt -e '.[gym]'
export RECOVERY_ID=robocell_lite.environment:RoboCellLite-Recovery-v0
.venv/bin/python -m pytest tests/test_boundary.py tests/test_environment.py
adapter=src/robocell_lite/environment.py
.venv-eo/bin/ruff check "$adapter"
.venv-eo/bin/ruff format --check "$adapter"
.venv-eo/bin/mypy --strict "$adapter"
```

CI also checks the exact audit scope and import direction in
`tests/test_boundary.py`. Tests and examples run under ordinary pytest
and Ruff. Keep the wire format stable when changing the internal models.
The public-field conflict in [#42](https://github.com/RaulIQ/robocell-lite/issues/42)
is why Lite 0.2 exposes Gymnasium for experiments.
