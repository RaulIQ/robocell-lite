"""Resolved simulation inputs, private to the simulator and evaluator."""

from dataclasses import dataclass
from typing import Literal, TypedDict, final

from robocell_lite.model.camera import Camera
from robocell_lite.model.run import Run
from robocell_lite.model.scene import Scene


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    run: Run
    scene: Scene
    camera: Camera
    version: Literal[1]


@final
@dataclass(frozen=True, slots=True)
class Scenario:
    """Resolved simulation inputs, private to the simulator and evaluator."""

    _run: Run
    _scene: Scene
    _camera: Camera
    _version: Literal[1] = 1

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {
            "run": self._run,
            "scene": self._scene,
            "camera": self._camera,
            "version": self._version,
        }
