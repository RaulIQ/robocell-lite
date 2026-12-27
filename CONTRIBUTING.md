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
.venv-eo/bin/python -m pip install --group eo -e .
.venv-eo/bin/python -m pytest --eo -o required_plugins=pytest-eo==0.7.0 -o python_files= -q --tb=short
```

The empty `python_files` setting skips regular test collection. The plugin still checks all of `src/` and `tests/` for Ruff violations, formatting, strict mypy errors, Flake8 violations and suppressions. The audit exits with a failure if it finds violations. CI checks that the plugin installs and collects its checks. Run the full audit locally to see outstanding findings.
