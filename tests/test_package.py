import os
import subprocess
import sys


def test_installed_package_imports_without_a_display(tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", "-c", "import robocell_lite, yaml"],
        cwd=tmp_path,
        check=False,
        env={
            key: value
            for key, value in os.environ.items()
            if key not in {"DISPLAY", "WAYLAND_DISPLAY"}
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, f"Headless import failed with {result.stderr}"
