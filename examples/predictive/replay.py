"""Generate an offline, step-by-step comparison on identical observations."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import final

from robocell_lite import contracts as c
from robocell_lite import records, trace

from examples.predictive.control import Pursuit


@final
@dataclass(frozen=True, slots=True)
class _Decisions:
    """Replay only the current deliveries and skip the terminal decision."""

    _policy: Pursuit
    _end: float

    def __call__(self, view: c.Observation) -> dict[str, object]:
        if view()["time"] >= self._end:
            return {"mode": "Finished", "predictions": []}
        action = self._policy.step(view)
        return records.wire(action()["diagnostics"])


@final
@dataclass(frozen=True, slots=True)
class _Frame:
    """Capture the available map and both decisions at each issue time."""

    _cv: _Decisions
    _predictive: _Decisions

    def __call__(
        self, view: c.Observation, previous: tuple[int, ...]
    ) -> dict[str, object]:
        cells = view()["map"]()["cells"]
        symbols = {-1: "?", 0: ".", 100: "#"}
        return {
            "time": view()["time"],
            "pose": records.wire(view()["pose"]),
            "map": "".join(map(symbols.__getitem__, cells))
            if cells != previous
            else "",
            "frames": [records.wire(f) for f in view()["samples"]()["frames"]],
            "cv": self._cv(view),
            "predictive": self._predictive(view),
        }


@final
@dataclass(frozen=True, slots=True)
class _Timeline:
    """Separate public replay from the optional evaluator overlay."""

    _trace: trace.Trace

    def __call__(self) -> Iterator[dict[str, object]]:
        end = self._trace()["scenario"]()["run"]()["duration"]
        cv, predictive = Pursuit("cv"), Pursuit("predictive")
        cv.reset()
        predictive.reset()
        render = _Frame(_Decisions(cv, end), _Decisions(predictive, end))
        cells: tuple[int, ...] = ()
        for view in trace.observations(self._trace, end):
            yield render(view, cells)
            cells = view()["map"]()["cells"]


@final
@dataclass(frozen=True, slots=True)
class Replay:
    """Save a standalone viewer initially paused one tick before rotation."""

    _trace: trace.Trace
    _turn: float

    def __call__(self, path: Path) -> None:
        """Write the full timeline without overwriting existing evidence."""
        scene = self._trace()["scenario"]()["scene"]()
        data = {
            "grid": records.wire(scene["grid"]),
            "radius": scene["robot"]()["radius"],
            "turn": self._turn,
            "frames": list(_Timeline(self._trace)()),
            "truth": [
                records.wire(d()["target"])
                for e in self._trace()["events"]
                if c.world(d := e()["data"])
            ],
        }
        page = Template(Path(__file__).with_suffix(".html").read_text("utf-8"))
        payload = json.dumps(
            data, allow_nan=False, separators=(",", ":")
        ).replace("<", r"\u003c")
        with path.open("x", encoding="utf-8") as stream:
            stream.write(
                page.substitute(
                    data=payload, start=max(0, round(self._turn * 10) - 1)
                )
            )
