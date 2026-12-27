"""Versioned JSON evidence for offline evaluation and observation replay."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import final

from robocell_lite import contracts as c
from robocell_lite import records
from robocell_lite.evidence import Evidence
from robocell_lite.records import (
    record,
    scenario,
    text,
    version,
)


@final
@dataclass(frozen=True, slots=True)
class Revisions:
    """Source revisions supplied by the experiment owner."""

    simulator: str = "unknown"
    controller: str = "unknown"


@final
@dataclass(frozen=True, slots=True)
class Trace:
    """Simulation inputs and events, excluding resource measurements."""

    scenario: c.Scenario
    events: tuple[c.Event, ...]
    controller: dict[str, object]
    revisions: Revisions = Revisions()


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
                "controller": dict() as policy,
                "revisions": revisions,
                **other,
            } if not other:
                version(v)
                resolved = scenario(inputs)
                events = Evidence(resolved.scene.grid).decode(values)
                return Trace(resolved, events, policy, _revisions(revisions))
        message = "Malformed trace header"
        raise ValueError(message)


def write(path: str | Path, trace: Trace) -> None:
    """Persist validated deterministic evidence as UTF-8 JSON."""
    evidence = Evidence(trace.scenario.scene.grid)
    raw = {
        "version": 1,
        "scenario": asdict(trace.scenario),
        "controller": trace.controller,
        "revisions": asdict(trace.revisions),
        "events": list(evidence.encode(trace.events)),
    }
    _Recording(raw)()
    encoded = json.dumps(
        raw,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    Path(path).write_text(encoded + "\n", encoding="utf-8")


def read(path: str | Path) -> Trace:
    """Load evaluator data only from the fixed version 1 schema."""
    return _Recording(records.read(path))()


def observations(trace: Trace, until: float) -> tuple[c.Observation, ...]:
    """Replay only public deliveries through the inclusive time bound."""
    evidence = Evidence(trace.scenario.scene.grid)
    return evidence.replay(trace.events, until)
