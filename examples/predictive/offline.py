"""Pair predictors on public observation replay only."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import final

from robocell_lite import contracts as c
from robocell_lite import records, trace

from examples.predictive.control import Pursuit
from examples.predictive.evaluation import Row, forecasts
from examples.predictive.table import Table


@final
@dataclass(frozen=True, slots=True)
class _Policy:
    """Discard replay actions and preserve forecasts at issuance."""

    _method: str

    def __call__(
        self, views: tuple[c.Observation, ...]
    ) -> dict[float, c.Diagnostics]:
        policy = Pursuit(self._method)
        policy.reset()
        results = {}
        for view in views:
            action = policy.step(view)
            if c.action(action):
                results[view()["time"]] = action()["diagnostics"]
        return results


@final
@dataclass(frozen=True, slots=True)
class Offline:
    """Evaluate simultaneous forecasts against private events offline."""

    _folder: Path

    def __call__(self, recording: trace.Trace) -> Row:
        """Write paired forecasts without feeding commands back to Lite."""
        duration = recording()["scenario"]()["run"]()["duration"]
        views = trace.observations(recording, duration)[:-1]
        cv = _Policy("cv")(views)
        predictive = _Policy("predictive")(views)
        summary, rows = forecasts(recording, cv, predictive)
        Table(self._folder / "issues.csv")(rows)
        paths = {
            name: {str(t): records.wire(d) for t, d in decisions.items()}
            for name, decisions in (("cv", cv), ("predictive", predictive))
        }
        (self._folder / "paths.json").write_text(json.dumps(paths), "utf-8")
        return summary
