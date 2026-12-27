"""Run a serial matrix of isolated trials or verify one saved trial."""

import argparse
import asyncio
import csv
import json
import resource
import shutil
import sys
from asyncio.subprocess import PIPE
from collections.abc import Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from time import perf_counter, process_time
from typing import TextIO, final

from robocell_lite import benchmark, metrics, records, scenario, trace
from robocell_lite.contracts import Scenario
from robocell_lite.simulation import Advance, Simulation, Wait, run_trial

_Row = dict[str, object]
_Case = tuple[Path, str, int | tuple[()]]
_MANIFEST = "manifest.json"
_TRACE = "trace.json"
_INPUT = "scenario.yaml"
_METRICS = "episodes.csv"


@final
@dataclass(frozen=True, slots=True)
class _Process:
    """Exchange one bounded request with an isolated executable."""

    _folder: Path
    _command: tuple[str, ...]
    _seconds: int

    async def __call__(self, payload: bytes = b"") -> str:
        child = await asyncio.create_subprocess_exec(
            *self._command,
            cwd=self._folder,
            stdin=PIPE,
            stdout=PIPE,
            stderr=PIPE,
        )
        try:
            output, error = await asyncio.wait_for(
                child.communicate(payload), self._seconds
            )
        except TimeoutError:
            with suppress(ProcessLookupError):
                child.kill()
            await asyncio.wait_for(child.wait(), 5)
            raise
        if child.returncode:
            raise RuntimeError(
                error.decode().strip() or f"Exit status {child.returncode}"
            )
        return output.decode()


@final
@dataclass(frozen=True, slots=True)
class _Revision:
    """Identify an editable checkout and its current Git revision."""

    _module: Path

    async def __call__(self) -> str:
        root = self._module.parents[2]
        git = shutil.which("git")
        if (
            git
            and (root / ".git").exists()
            and root / "src/robocell_lite/batch.py" == self._module
        ):
            with suppress(OSError, RuntimeError):
                head = await _Process(root, (git, "rev-parse", "HEAD"), 5)()
                return head.strip()
        return "unknown"


@final
@dataclass(frozen=True, slots=True)
class _Policy:
    """Resolve the only two policies accepted by the CLI."""

    _label: str

    def __call__(self) -> tuple[Advance | Wait, _Row]:
        match self._label.split(":"):
            case ["wait"]:
                return Wait(), {"name": "wait"}
            case ["advance", speed]:
                value = records.number(float(speed))
                return Advance(value), {"name": "advance", "speed": value}
        message = f"Unknown controller {self._label!r}"
        raise ValueError(message)


@final
@dataclass(frozen=True, slots=True)
class _Trial:
    """Measure one simulation and save its deterministic evidence."""

    _inputs: Scenario
    _revision: str

    def __call__(self, policy: Advance | Wait, settings: _Row) -> _Row:
        simulation = Simulation(self._inputs)
        wall, cpu = perf_counter(), process_time()
        report = run_trial(simulation, policy, self._inputs()["run"]()["seed"])
        elapsed, cost = perf_counter() - wall, process_time() - cpu
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        revisions = trace.Revisions(self._revision, self._revision)
        trace.write(_TRACE, simulation.trace(settings, revisions))
        metrics.write(_METRICS, report)
        return {
            "seed": self._inputs()["run"]()["seed"],
            "verdict": report[2],
            "contacts": report[1],
            "episodes": len(report[0]),
            "simulated_s": self._inputs()["run"]()["duration"],
            "wall_s": elapsed,
            "cpu_s": cost,
            "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
        }


@final
@dataclass(frozen=True, slots=True)
class _Request:
    """Preserve resolved inputs before checking benchmark validity."""

    _path: Path
    _label: str
    _revision: str

    def __call__(self, seed: object) -> _Row:
        try:
            inputs = _Inputs(self._path)(seed)
            seed = inputs()["run"]()["seed"]
            scenario.dump(_INPUT, inputs)
            benchmark.clearance(inputs)
            policy, settings = _Policy(self._label)()
        except (OSError, ValueError) as error:
            return {"seed": seed, "verdict": "invalid", "error": str(error)}
        return _Trial(inputs, self._revision)(policy, settings)


@final
@dataclass(frozen=True, slots=True)
class _Job:
    """Exchange JSON over standard streams in a fresh interpreter."""

    _source: TextIO

    def __call__(self) -> None:
        path, label, seed, revision = json.load(self._source)
        row = _Request(Path(path), label, revision)(seed)
        sys.stdout.write(json.dumps(row) + "\n")


@final
@dataclass(frozen=True, slots=True)
class _Inputs:
    """Resolve the requested seed or keep the one from the scenario."""

    _path: Path

    def __call__(self, seed: object) -> Scenario:
        inputs = scenario.load(self._path)
        if seed is None:
            return inputs
        run = replace(inputs()["run"], _seed=records.integer(seed))
        return replace(inputs, _run=run)


@final
@dataclass(frozen=True, slots=True)
class _Cell:
    """Retain a complete manifest even when a child process fails."""

    _folder: Path
    _case: _Case
    _revision: str

    async def __call__(self) -> _Row:
        path, label, seed = self._case
        self._folder.mkdir()
        row: _Row = {
            "version": 1,
            "trial": self._folder.name,
            "scenario": str(path),
            "controller": label,
            "seed": seed if seed != () else None,
            "revision": self._revision,
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "verdict": "error",
            "contacts": "",
            "episodes": "",
            "simulated_s": "",
            "wall_s": "",
            "cpu_s": "",
            "peak_rss_bytes": "",
            "error": "",
        }
        try:
            job = _Process(
                self._folder,
                (
                    sys.executable,
                    "-I",
                    "-c",
                    (
                        "import sys; from robocell_lite.batch import _Job; "
                        "_Job(sys.stdin)()"
                    ),
                ),
                300,
            )
            payload = (str(path.resolve()), label, row["seed"], self._revision)
            row.update(json.loads(await job(json.dumps(payload).encode())))
        except (OSError, ValueError, RuntimeError) as error:
            row["error"] = str(error) or "Trial timed out"
        (self._folder / _MANIFEST).write_text(
            json.dumps(row, indent=2) + "\n", encoding="utf-8"
        )
        return row


@final
@dataclass(frozen=True, slots=True)
class _Matrix:
    """Run each requested case in order and flush its result immediately."""

    _output: Path

    async def __call__(self, cases: Iterable[_Case]) -> int:
        self._output.mkdir(parents=True)
        revision = await _Revision(Path(__file__))()
        path = self._output / "summary.csv"
        with path.open("x", encoding="utf-8", newline="") as stream:
            return await _Summary(self._output, revision)(stream, cases)


@final
@dataclass(frozen=True, slots=True)
class _Summary:
    """Flush one row per trial and keep processing after failures."""

    _output: Path
    _revision: str

    async def __call__(self, stream: TextIO, cases: Iterable[_Case]) -> int:
        failed = False
        for index, case in enumerate(cases, 1):
            row = await _Cell(
                self._output / f"{index:04d}",
                case,
                self._revision,
            )()
            if index == 1:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            if row["error"]:
                failed = True
                sys.stderr.write(
                    f"{self._output}/{index:04d}: {row['error']}\n",
                )
        return int(failed)


@final
@dataclass(frozen=True, slots=True)
class _Saved:
    """Select a complete trial with a single unambiguous seed."""

    _manifest: Path

    def __call__(self) -> tuple[_Case, Mapping[object, object]]:
        match records.read(self._manifest):
            case {
                "version": version,
                "controller": controller,
                "seed": seed,
                "error": "",
                **results,
            }:
                records.version(version)
                label = records.text(controller)
                path = self._manifest.parent / _INPUT
                return (path, label, records.integer(seed)), results
            case _:
                message = "Expected a complete trial manifest"
                raise ValueError(message)


@final
@dataclass(frozen=True, slots=True)
class _Replay:
    """Compare preserved inputs and outputs apart from revision and costs."""

    _output: Path
    _manifest: Path

    async def __call__(self) -> int:
        original = self._manifest.parent
        trial, results = _Saved(self._manifest)()
        previous = trace.read(original / _TRACE)
        if await _Matrix(self._output)([trial]):
            return 1
        _Comparison(original, self._output / "0001")(previous, results)
        sys.stdout.write("Replay matched\n")
        return 0


@final
@dataclass(frozen=True, slots=True)
class _Comparison:
    """Reject any difference in replay evidence and reported outcomes."""

    _original: Path
    _folder: Path

    def __call__(
        self,
        previous: trace.Trace,
        results: Mapping[object, object],
    ) -> None:
        current = trace.read(self._folder / _TRACE)
        result = json.loads((self._folder / _MANIFEST).read_text("utf-8"))
        fields = ("verdict", "contacts", "episodes", "simulated_s")
        if (
            previous()["scenario"] != current()["scenario"]
            or previous()["controller"] != current()["controller"]
            or previous()["events"] != current()["events"]
            or any(results.get(field) != result[field] for field in fields)
            or (self._original / _METRICS).read_bytes()
            != (self._folder / _METRICS).read_bytes()
        ):
            message = "Replay inputs, events or metrics differ from recording"
            raise ValueError(message)


@final
@dataclass(frozen=True, slots=True)
class _Arguments:
    """Parse the two user-facing commands."""

    _parser: argparse.ArgumentParser

    def __call__(self) -> argparse.Namespace:
        modes = self._parser.add_subparsers(dest="mode", required=True)
        run = modes.add_parser("run")
        run.add_argument("output", type=Path)
        run.add_argument("scenarios", nargs="+", type=Path)
        run.add_argument(
            "--controller",
            action="append",
            metavar="wait|advance:SPEED",
        )
        run.add_argument("--seed", type=int, action="append")
        replay = modes.add_parser("replay")
        replay.add_argument("output", type=Path)
        replay.add_argument("manifest", type=Path)
        return self._parser.parse_args()


def main() -> int:
    """Run a batch, replay saved evidence or execute one isolated trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    args = _Arguments(parser)()
    try:
        if args.mode == "replay":
            return asyncio.run(_Replay(args.output, args.manifest)())
        cases = product(
            args.scenarios,
            args.controller or ["wait"],
            args.seed or [()],
        )
        return asyncio.run(_Matrix(args.output)(cases))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
