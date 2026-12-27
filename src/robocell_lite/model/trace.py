"""Simulation inputs and events, excluding resource measurements."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TypedDict, final

from robocell_lite.model.event import Event
from robocell_lite.model.revisions import Revisions
from robocell_lite.model.scenario import Scenario


@final
class _Snapshot(TypedDict):
    """Field names and types of the detached snapshot."""

    scenario: Scenario
    events: tuple[Event, ...]
    controller: Mapping[str, object]
    revisions: Revisions


@final
@dataclass(frozen=True, slots=True)
class Trace:
    """Simulation inputs and events, excluding resource measurements."""

    _scenario: Scenario
    _events: tuple[Event, ...]
    _controller: Mapping[str, object]
    _revisions: Revisions = field(default_factory=Revisions)

    def __call__(self) -> _Snapshot:
        """Publish a detached view of the value."""
        return {
            "scenario": self._scenario,
            "events": self._events,
            "controller": deepcopy(dict(self._controller)),
            "revisions": self._revisions,
        }
