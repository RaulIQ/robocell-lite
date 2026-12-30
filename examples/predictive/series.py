"""Record closed loops and replay the CV observations for both forecasts."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import final

import robocell_core
import robocell_lite
from robocell_lite import benchmark, scenario, trace

from examples.predictive.evaluation import Row, recovery
from examples.predictive.extension import extension
from examples.predictive.offline import Offline
from examples.predictive.prefix import Prefix
from examples.predictive.replay import Replay
from examples.predictive.scenes import scenes
from examples.predictive.table import Table
from examples.predictive.trial import Trial

_METHODS = ("cv", "predictive", "frozen", "passive", "wait", "advance")
_ROOT = Path(__file__).resolve().parent
_PACKAGES = (
    Path(robocell_core.__file__).parent,
    Path(robocell_lite.__file__).parent,
)


@final
@dataclass(frozen=True, slots=True)
class _Save:
    """Keep feedback recordings and supplementary multi-turn replays."""

    _folder: Path

    def __call__(self, method: str, run: trace.Trace) -> None:
        trace.write(self._folder / f"{method}.json", run)
        bends = run()["scenario"]()["run"]()["experiment"]()["bends"]
        if method == "predictive" and len(bends) > 1:
            own = self._folder / "own"
            own.mkdir()
            Table(own / "scenes.csv")([Offline(own)(run)])


@final
@dataclass(frozen=True, slots=True)
class _Loops:
    """Pair every policy with the reference up to the loss decision."""

    _folder: Path
    _trial: Trial

    def __call__(self, reference: trace.Trace) -> list[Row]:
        baseline = recovery(reference)
        lost = baseline["lost"]
        end = reference()["scenario"]()["run"]()["duration"]
        check = Prefix(end if lost is None else float(lost))
        rows: list[Row] = [{"method": "cv", **baseline, "paired": True}]
        for method in _METHODS[1:]:
            run = self._trial(method)
            _Save(self._folder)(method, run)
            rows.append(
                {
                    "method": method,
                    **recovery(run),
                    "paired": check(reference, run),
                }
            )
        return rows


@final
@dataclass(frozen=True, slots=True)
class _Case:
    """Run one resolved scenario and retain the reference recording."""

    _root: Path
    _revisions: trace.Revisions

    def __call__(self, name: str) -> tuple[Row, list[Row]]:
        folder = self._root / name
        inputs = scenario.load(folder / "scene.yaml")
        benchmark.clearance(inputs)
        trial = Trial(inputs, self._revisions)
        reference = trial("cv")
        trace.write(folder / "cv.json", reference)
        summary = Offline(folder)(reference)
        Replay(reference, float(summary["turn"] or 0))(folder / "replay.html")
        rows = _Loops(folder, trial)(reference)
        return {"case": name, **summary}, [
            {"case": name, **row} for row in rows
        ]


@final
@dataclass(frozen=True, slots=True)
class _Inputs:
    """Fingerprint all resolved inputs before any policy runs."""

    _root: Path

    def __call__(self, names: tuple[str, ...]) -> trace.Revisions:
        sources = [
            *sorted(_ROOT.glob("*.py")),
            _ROOT / "protocol.md",
            _ROOT / "replay.html",
        ]
        hashes = {
            path.name: sha256(path.read_bytes()).hexdigest() for path in sources
        }
        for name in names:
            path = self._root / name / "scene.yaml"
            hashes[name] = sha256(path.read_bytes()).hexdigest()
        manifest = json.dumps(hashes, indent=2)
        (self._root / "inputs.json").write_text(manifest, "utf-8")
        modules = {
            path.relative_to(root.parent).as_posix(): sha256(
                path.read_bytes()
            ).hexdigest()
            for root in _PACKAGES
            for path in root.rglob("*.py")
        }
        simulator = json.dumps(modules, sort_keys=True)
        return trace.Revisions(
            sha256(simulator.encode()).hexdigest(),
            sha256(manifest.encode()).hexdigest(),
        )


@final
@dataclass(frozen=True, slots=True)
class Batch:
    """Execute a fresh split with independent per-scene processes."""

    _root: Path
    _split: str

    def __call__(self) -> None:
        """Create the inputs first, then run all paired conditions."""
        self._root.mkdir(parents=True)
        inputs = (
            extension(count)
            if (count := {"three": 3, "four": 4}.get(self._split))
            else scenes(self._split)
        )
        for name, item in inputs.items():
            (self._root / name).mkdir()
            scenario.dump(self._root / name / "scene.yaml", item)
        case = _Case(self._root, _Inputs(self._root)(tuple(inputs)))
        with ProcessPoolExecutor(max_workers=4) as pool:
            outcomes = list(pool.map(case, inputs, timeout=1800))
        Table(self._root / "scenes.csv")([row for row, _ in outcomes])
        Table(self._root / "loops.csv")(
            [row for _, rows in outcomes for row in rows]
        )
