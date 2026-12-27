"""Fixed-step episode settings."""

from dataclasses import dataclass, field
from typing import TypedDict, final

from robocell_lite.model.experiment import Experiment


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    step: float
    duration: float
    seed: int
    experiment: Experiment


@final
@dataclass(frozen=True, slots=True)
class Run:
    """Fixed-step episode settings."""

    _step: float
    _duration: float
    _seed: int
    _experiment: Experiment = field(default_factory=Experiment)

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {
            "step": self._step,
            "duration": self._duration,
            "seed": self._seed,
            "experiment": self._experiment,
        }
