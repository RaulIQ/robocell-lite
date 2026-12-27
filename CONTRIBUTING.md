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
