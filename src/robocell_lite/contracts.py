"""Internal simulation values and the trial policy protocol."""

from dataclasses import dataclass
from typing import Literal, Protocol, TypeGuard, TypeVar, final, override

from robocell_core.contracts import (
    Action,
    Command,
    Detection,
    Diagnostics,
    Forecast,
    Frame,
    Grid,
    Map,
    Observation,
    Point,
    Policy,
    Pose,
    Prediction,
    Ray,
    Samples,
    Scan,
    Stamp,
    Tag,
)

from robocell_lite.model.bend import Bend
from robocell_lite.model.camera import Camera
from robocell_lite.model.capture import Capture
from robocell_lite.model.contact import Contact
from robocell_lite.model.dropout import Dropout
from robocell_lite.model.event import Event
from robocell_lite.model.experiment import Experiment
from robocell_lite.model.instruction import Instruction
from robocell_lite.model.limits import Limits
from robocell_lite.model.marker import Beacon as Marker
from robocell_lite.model.optics import Optics
from robocell_lite.model.robot import Robot
from robocell_lite.model.run import Run
from robocell_lite.model.scenario import Scenario
from robocell_lite.model.scene import Scene
from robocell_lite.model.schedule import Schedule
from robocell_lite.model.target import Target
from robocell_lite.model.wall import Wall
from robocell_lite.model.world import World

__all__ = [
    "Action",
    "Bend",
    "Camera",
    "Capture",
    "Command",
    "Contact",
    "Detection",
    "Diagnostics",
    "Dropout",
    "Event",
    "Experiment",
    "Forecast",
    "Frame",
    "Grid",
    "Instruction",
    "Limits",
    "Map",
    "Marker",
    "Observation",
    "Optics",
    "Point",
    "Policy",
    "Pose",
    "Prediction",
    "Ray",
    "Robot",
    "Run",
    "Samples",
    "Scan",
    "Scenario",
    "Scene",
    "Schedule",
    "Stamp",
    "Target",
    "Wall",
    "World",
    "action",
    "capture",
    "command",
    "contact",
    "diagnostics",
    "frame",
    "observation",
    "scan",
    "world",
]


_T = TypeVar("_T", bound=Tag)
_T_co = TypeVar("_T_co", bound=Tag, covariant=True)


class _Match(Protocol[_T_co]):
    """Identify a specific kind of event payload."""

    def __call__(
        self, value: Tag | Literal["finished"]
    ) -> TypeGuard[_T_co]: ...


@final
@dataclass(frozen=True, slots=True)
class _Variant(_Match[_T]):
    """Select the payload associated with one recorded domain event."""

    _kind: str

    @override
    def __call__(self, value: Tag | Literal["finished"]) -> TypeGuard[_T]:
        return value != "finished" and value.kind() == self._kind


action = _Variant[Action]("action")
command = _Variant[Command]("command")
capture = _Variant[Capture]("capture")
observation = _Variant[Observation]("observation")
diagnostics = _Variant[Diagnostics]("diagnostics")
world = _Variant[World]("world")
contact = _Variant[Contact]("contact")
frame = _Variant[Frame]("frame")
scan = _Variant[Scan]("scan")
