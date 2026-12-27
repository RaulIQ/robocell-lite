"""Private sensor evidence before delivery."""

from dataclasses import dataclass
from typing import Literal, TypedDict, final, override

from robocell_lite.model.frame import Frame
from robocell_lite.model.scan import Scan
from robocell_lite.model.tag import Tag


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    sample: Frame | Scan
    reason: Literal["visible", "range", "fov", "facing", "occluded", "depth"]
    dropout: bool


@final
@dataclass(frozen=True, slots=True)
class Capture(Tag):
    """Private sensor evidence before delivery."""

    _sample: Frame | Scan
    _reason: Literal["visible", "range", "fov", "facing", "occluded", "depth"]
    _dropout: bool = False

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {
            "sample": self._sample,
            "reason": self._reason,
            "dropout": self._dropout,
        }

    @override
    def kind(self) -> Literal["capture"]:
        """Identify the payload in the event stream."""
        return "capture"
