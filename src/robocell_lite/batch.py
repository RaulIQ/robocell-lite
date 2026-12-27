"""Run a serial matrix of isolated trials or verify one saved trial."""

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from time import perf_counter, process_time

from . import benchmark, metrics, records, scenario, trace
from .simulation import Advance, Simulation, Wait, run_trial


def _revision():
    module = Path(__file__).resolve()
    root = module.parents[2]
    if (root / ".git").exists() and root / "src/robocell_lite/batch.py" == module:
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                text=True,
                timeout=5,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return "unknown"
    return "unknown"


def _policy(label):
    match label.split(":"):
        case ["wait"]:
            return Wait()
        case ["advance", speed]:
            return Advance(records.number(float(speed)))
    raise ValueError(f"Unknown controller {label!r}")


def _trial():
    """Run in a fresh interpreter whose working directory is the trial folder."""
    import resource

    path, label, seed, revision = json.load(sys.stdin)
    try:
        inputs = scenario.load(path)
        if seed is not None:
            inputs = replace(
                inputs, run=replace(inputs.run, seed=records.integer(seed))
            )
        seed = inputs.run.seed
        scenario.dump("scenario.yaml", inputs)
        benchmark.clearance(inputs)
        policy = _policy(label)
    except (OSError, ValueError) as error:
        print(json.dumps({"seed": seed, "verdict": "invalid", "error": str(error)}))
        return
    simulation = Simulation(inputs)
    wall, cpu = perf_counter(), process_time()
    report = run_trial(simulation, policy, inputs.run.seed)
    elapsed, cost = perf_counter() - wall, process_time() - cpu
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    settings = {"name": label.split(":")[0], **asdict(policy)}
    recording = simulation.trace(settings, trace.Revisions(revision, revision))
    trace.write("trace.json", recording)
    metrics.write("episodes.csv", report)
    print(
        json.dumps(
            {
                "seed": inputs.run.seed,
                "verdict": report.verdict,
                "contacts": report.contacts,
                "episodes": len(report.episodes),
                "simulated_s": inputs.run.duration,
                "wall_s": elapsed,
                "cpu_s": cost,
                "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
            }
        )
    )


def _run(output, cases):
    output.mkdir(parents=True)
    revision = _revision()
    failed = False
    with (output / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
        for index, (path, label, seed) in enumerate(cases, 1):
            folder = output / f"{index:04d}"
            folder.mkdir()
            row = {
                "version": 1,
                "trial": folder.name,
                "scenario": str(path),
                "controller": label,
                "seed": seed,
                "revision": revision,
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
                result = subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-c",
                        "from robocell_lite.batch import _trial; _trial()",
                    ],
                    check=False,
                    input=json.dumps([str(path.resolve()), label, seed, revision]),
                    cwd=folder,
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                if result.returncode:
                    row["error"] = (
                        result.stderr.strip()
                        or f"Trial exited with status {result.returncode}"
                    )
                else:
                    row.update(json.loads(result.stdout))
            except (
                OSError,
                subprocess.TimeoutExpired,
                ValueError,
                RuntimeError,
            ) as error:
                row["error"] = str(error)
            (folder / "manifest.json").write_text(
                json.dumps(row, indent=2) + "\n", encoding="utf-8"
            )
            if index == 1:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            if row["error"]:
                failed = True
                print(f"{folder}: {row['error']}", file=sys.stderr)
    return int(failed)


def _replay(output, manifest):
    original = manifest.parent
    row = json.loads(manifest.read_text(encoding="utf-8"))
    match row:
        case {
            "version": version,
            "controller": str() as label,
            "seed": seed,
            "error": "",
        }:
            records.version(version)
            records.integer(seed)
        case _:
            raise ValueError("Expected a complete trial manifest")
    previous = trace.read(original / "trace.json")
    if _run(output, [(original / "scenario.yaml", label, seed)]):
        return 1
    folder = output / "0001"
    current = trace.read(folder / "trace.json")
    result = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (
        previous.scenario != current.scenario
        or previous.controller != current.controller
        or previous.events != current.events
        or any(
            row.get(field) != result[field]
            for field in ("verdict", "contacts", "episodes", "simulated_s")
        )
        or (original / "episodes.csv").read_bytes()
        != (folder / "episodes.csv").read_bytes()
    ):
        raise ValueError("Replay inputs, events or metrics differ from the recording")
    print("Replay matched")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("run")
    run.add_argument("output", type=Path)
    run.add_argument("scenarios", nargs="+", type=Path)
    run.add_argument("--controller", action="append", metavar="wait|advance:SPEED")
    run.add_argument("--seed", type=int, action="append")
    replay = modes.add_parser("replay")
    replay.add_argument("output", type=Path)
    replay.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "replay":
            return _replay(args.output, args.manifest)
        return _run(
            args.output,
            product(args.scenarios, args.controller or ["wait"], args.seed or [None]),
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
