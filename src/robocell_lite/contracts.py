"""Version 1 records. See docs/contracts.md for units and ordering."""

from dataclasses import dataclass
from typing import Literal, Protocol, final


@final
@dataclass(frozen=True, slots=True)
class Point:
    """A planar position in metres."""

    x: float
    y: float


@final
@dataclass(frozen=True, slots=True)
class Pose:
    """A planar position and heading in radians."""

    x: float
    y: float
    yaw: float


@final
@dataclass(frozen=True, slots=True)
class Command:
    """Requested forward speed and yaw rate."""

    linear: float
    angular: float


@final
@dataclass(frozen=True, slots=True)
class Grid:
    """World-aligned map bounds in cells and metres per cell."""

    origin: Point
    width: int
    height: int
    resolution: float


@final
@dataclass(frozen=True, slots=True)
class Map:
    """Row-major occupancy snapshot at observation time."""

    grid: Grid
    cells: tuple[int, ...]


@final
@dataclass(frozen=True, slots=True)
class Stamp:
    """Simulation timestamps and estimated sensor pose at capture."""

    captured: float
    delivered: float
    pose: Pose


@final
@dataclass(frozen=True, slots=True)
class Detection:
    """An observed marker and its world position."""

    id: str
    position: Point


@final
@dataclass(frozen=True, slots=True)
class Frame:
    """One camera exposure, including exposures without detections."""

    stamp: Stamp
    detections: tuple[Detection, ...]


@final
@dataclass(frozen=True, slots=True)
class Ray:
    """Depth evidence along one sensor-relative bearing."""

    angle: float
    distance: float
    status: Literal["hit", "miss", "blind", "invalid"]


@final
@dataclass(frozen=True, slots=True)
class Scan:
    """Depth measurements captured together."""

    stamp: Stamp
    rays: tuple[Ray, ...]


@final
@dataclass(frozen=True, slots=True)
class Samples:
    """Only measurements newly delivered at a tick."""

    frames: tuple[Frame, ...] = ()
    scans: tuple[Scan, ...] = ()


@final
@dataclass(frozen=True, slots=True)
class Observation:
    """All information available to the controller at a tick."""

    time: float
    pose: Pose
    map: Map
    samples: Samples


@final
@dataclass(frozen=True, slots=True)
class Forecast:
    """Predicted target position at an absolute simulation time."""

    time: float
    position: Point


@final
@dataclass(frozen=True, slots=True)
class Prediction:
    """Predicted path and its support at the decision time."""

    path: tuple[Point, ...]
    forecasts: tuple[Forecast, ...]
    validated: bool
    exhausted: bool


@final
@dataclass(frozen=True, slots=True)
class Diagnostics:
    """Optional controller evidence for the evaluator."""

    mode: str
    id: str
    predictions: tuple[Prediction, ...] = ()


@final
@dataclass(frozen=True, slots=True)
class Action:
    """A command accompanied by controller diagnostics."""

    command: Command
    diagnostics: Diagnostics


class Controller(Protocol):
    """External decision policy operating on delivered observations."""

    def reset(self) -> None:
        """Clear controller state before a new trial."""
        ...

    def step(self, observation: Observation) -> Command | Action:
        """Choose the next command from a delivered observation."""
        ...


@final
@dataclass(frozen=True, slots=True)
class Wall:
    """A closed line segment in world coordinates."""

    start: Point
    end: Point


@final
@dataclass(frozen=True, slots=True)
class Limits:
    """Absolute speed, acceleration and braking bounds for one axis."""

    speed: float
    acceleration: float
    braking: float


@final
@dataclass(frozen=True, slots=True)
class Robot:
    """Initial circular robot and velocity limits."""

    pose: Pose
    radius: float
    linear: Limits
    angular: Limits


@final
@dataclass(frozen=True, slots=True)
class Marker:
    """Target identity and facing relative to target heading."""

    id: str
    yaw: float
    fov: float


@final
@dataclass(frozen=True, slots=True)
class Instruction:
    """A scripted target command beginning at a simulation time."""

    time: float
    command: Command


@final
@dataclass(frozen=True, slots=True)
class Target:
    """Initial target, optional physical footprint and private route."""

    pose: Pose
    radius: float
    marker: Marker
    script: tuple[Instruction, ...]


@final
@dataclass(frozen=True, slots=True)
class Scene:
    """Static geometry and initial bodies."""

    grid: Grid
    walls: tuple[Wall, ...]
    robot: Robot
    target: Target


@final
@dataclass(frozen=True, slots=True)
class Schedule:
    """Sampling frequency in hertz and latency in seconds."""

    rate: float
    latency: float


@final
@dataclass(frozen=True, slots=True)
class Optics:
    """Shared full field of view, usable range and depth ray count."""

    fov: float
    minimum: float
    maximum: float
    rays: int


@final
@dataclass(frozen=True, slots=True)
class Camera:
    """Robot-relative mount and independently scheduled measurements."""

    mount: Pose
    optics: Optics
    detection: Schedule
    depth: Schedule


@final
@dataclass(frozen=True, slots=True)
class Dropout:
    """A half-open interval of suppressed marker captures."""

    start: float
    end: float


@final
@dataclass(frozen=True, slots=True)
class Bend:
    """Directed crossing gate and map discovery probe on the outgoing leg."""

    center: Pose
    width: float
    probe: Point


@final
@dataclass(frozen=True, slots=True)
class Experiment:
    """Private measurement interventions and evaluation landmarks."""

    dropouts: tuple[Dropout, ...] = ()
    bends: tuple[Bend, ...] = ()


@final
@dataclass(frozen=True, slots=True)
class Run:
    """Fixed-step episode settings."""

    step: float
    duration: float
    seed: int
    experiment: Experiment = Experiment()


@final
@dataclass(frozen=True, slots=True)
class Scenario:
    """Resolved simulation inputs, private to the simulator and evaluator."""

    run: Run
    scene: Scene
    camera: Camera
    version: Literal[1] = 1


@final
@dataclass(frozen=True, slots=True)
class World:
    """Private true poses and actual robot velocity at a tick."""

    robot: Pose
    target: Pose
    velocity: Command


@final
@dataclass(frozen=True, slots=True)
class Capture:
    """Private sensor evidence before delivery."""

    sample: Frame | Scan
    reason: Literal["visible", "range", "fov", "facing", "occluded", "depth"]
    dropout: bool = False


@final
@dataclass(frozen=True, slots=True)
class Contact:
    """Contact partner and last valid robot pose."""

    body: Literal["wall", "target"]
    index: int
    pose: Pose
    repeated: bool


@final
@dataclass(frozen=True, slots=True)
class Event:
    """One ordered trace entry. Observation events carry deliveries."""

    time: float
    sequence: int
    data: (
        World
        | Capture
        | Observation
        | Command
        | Diagnostics
        | Contact
        | Literal["finished"]
    )
    version: Literal[1] = 1
