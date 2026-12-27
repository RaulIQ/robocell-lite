"""Versioned JSON evidence for offline evaluation and observation replay."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import final

from robocell_lite import contracts as c
from robocell_lite import records
from robocell_lite.evidence import Evidence
from robocell_lite.model.revisions import Revisions
from robocell_lite.model.trace import Trace
from robocell_lite.records import (
    record,
    scenario,
    text,
    version,
)

__all__ = ["Revisions", "Trace", "observations", "read", "write"]

_revisions = record(Revisions, simulator=text, controller=text)


@final
@dataclass(frozen=True, slots=True)
class _Recording:
    """Read the fixed schema before exposing any evidence."""

    _raw: object

    def __call__(self) -> Trace:
        match self._raw:
            case {
                "version": v,
                "scenario": inputs,
                "events": values,
                "controller": {**policy},
                "revisions": revisions,
                **other,
            } if not other:
                version(v)
                resolved = scenario(inputs)
                events = Evidence(resolved()["scene"]()["grid"]).decode(values)
                return Trace(
                    resolved,
                    events,
                    records.Fields("Invalid policy key {key}")(policy.items()),
                    _revisions(revisions),
                )
        message = "Malformed trace header"
        raise ValueError(message)


@final
@dataclass(frozen=True, slots=True)
class _Write:
    """Persist a validated recording."""

    _validate: type[_Recording]

    def __call__(self, path: str | Path, trace: Trace) -> None:
        """Persist validated deterministic evidence as UTF-8 JSON."""
        evidence = Evidence(trace()["scenario"]()["scene"]()["grid"])
        raw = {
            "version": 1,
            "scenario": records.wire(trace()["scenario"]),
            "controller": trace()["controller"],
            "revisions": records.wire(trace()["revisions"]),
            "events": list(evidence.encode(trace()["events"])),
        }
        self._validate(raw)()
        encoded = json.dumps(
            raw,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        Path(path).write_text(encoded + "\n", encoding="utf-8")


write = _Write(_Recording)


@final
@dataclass(frozen=True, slots=True)
class _Read:
    """Decode a single recording."""

    _source: Callable[[str | Path], object]

    def __call__(self, path: str | Path) -> Trace:
        """Load evaluator data only from the fixed version 1 schema."""
        return _Recording(self._source(path))()


read = _Read(records.read)


@final
@dataclass(frozen=True, slots=True)
class _Observations:
    """Replay delivered observations."""

    _evidence: type[Evidence]

    def __call__(self, trace: Trace, until: float) -> tuple[c.Observation, ...]:
        """Replay only public deliveries through the inclusive time bound."""
        evidence = self._evidence(trace()["scenario"]()["scene"]()["grid"])
        return evidence.replay(trace()["events"], until)


observations = _Observations(Evidence)
