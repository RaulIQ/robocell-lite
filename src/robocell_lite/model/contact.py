"""Contact partner and last valid robot pose."""

from dataclasses import dataclass
from typing import Literal, TypedDict, final, override

from robocell_lite.model.pose import Pose
from robocell_lite.model.tag import Tag


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    body: Literal["wall", "target"]
    index: int
    pose: Pose
    repeated: bool


@final
@dataclass(frozen=True, slots=True)
class Contact(Tag):
    """Contact partner and last valid robot pose."""

    _body: Literal["wall", "target"]
    _index: int
    _pose: Pose
    _repeated: bool

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {
            "body": self._body,
            "index": self._index,
            "pose": self._pose,
            "repeated": self._repeated,
        }

    @override
    def kind(self) -> Literal["contact"]:
        """Identify the payload in the event stream."""
        return "contact"
