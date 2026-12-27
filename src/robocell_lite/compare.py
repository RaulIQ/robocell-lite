"""Compare paired version 1 recordings using the protocol in docs/validation.md."""

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from itertools import combinations
from math import hypot, sqrt
from pathlib import Path
from statistics import fmean, stdev

from . import contracts as c
from . import metrics, records, trace


def _events(recording, kind):
    return [(e.time, e.data) for e in recording.events if isinstance(e.data, kind)]


def _policy(side):
    return json.dumps(side["controller"], sort_keys=True), side["controller_revision"]


def _identity(row):
    return _policy(row["lite"]), row["lite"]["revision"], row["robocell"]["revision"]


def _commands(recording):
    views = _events(recording, c.Observation)
    actions = _events(recording, c.Command)
    if not actions or [t for t, _ in actions] != [t for t, _ in views[:-1]]:
        raise ValueError("Missing or mistimed commands")
    return actions


def _check(lite, full):
    if _events(lite, c.Observation) != _events(full, c.Observation):
        raise ValueError("Controller inputs differ during preflight")
    for (_, a), (_, b) in zip(_commands(lite), _commands(full), strict=True):
        if max(abs(a.linear - b.linear), abs(a.angular - b.angular)) > 1e-9:
            raise ValueError("Commands differ during preflight")


def _visible(view, marker):
    return tuple(
        any(d.id == marker for d in frame.detections) for frame in view.samples.frames
    )


def _cost(sample, duration):
    if sample["scope"] != "tree" or not records.text(sample["host"]).strip():
        raise ValueError("Expected complete process tree and host")
    values = {}
    for key in ("cpu_s", "wall_s", "peak_bytes"):
        value = records.number(sample[key])
        if value <= 0:
            raise ValueError(f"Expected positive {key}")
        values[key] = value
        values[key + "_per_min"] = records.number(value * 60 / duration)
    return values


def _measure(row, lite, full, resources):
    marker = lite.scenario.scene.target.marker.id
    simulation = _events(lite, c.World)
    reference = _events(full, c.World)
    for name in ("robot", "target"):
        points = (
            (a.robot, b.robot) if name == "robot" else (a.target, b.target)
            for (_, a), (_, b) in zip(simulation, reference, strict=True)
        )
        row[name + "_rmse_m"] = sqrt(
            fmean(hypot(a.x - b.x, a.y - b.y) ** 2 for a, b in points)
        )
    views = zip(_events(lite, c.Observation), _events(full, c.Observation), strict=True)
    visibility = []
    gaps = []
    for (_, a), (_, b) in views:
        visibility.append(_visible(a, marker) != _visible(b, marker))
        gaps.append(
            abs(a.map.cells.count(-1) - b.map.cells.count(-1)) / len(a.map.cells)
        )
    row["visibility_disagreement"] = fmean(visibility)
    row["map_gap"] = max(gaps)
    missed = 0
    contacts = _events(lite, c.Contact)
    for t, other in _events(full, c.Contact):
        if other.repeated:
            continue
        for match in contacts:
            at, contact = match
            if (
                not contact.repeated
                and contact.body == other.body
                and contact.index == other.index
                and abs(at - t) <= lite.scenario.run.step + 1e-12
            ):
                contacts.remove(match)
                break
        else:
            missed += 1
    row["missed_contacts"] = missed
    row["within_tolerances"] = (
        row["robot_rmse_m"] <= 0.2
        and row["target_rmse_m"] <= 0.1
        and row["visibility_disagreement"] <= 0.05
        and row["map_gap"] <= 0.05
        and not missed
        and all(
            row["lite"][key] == row["robocell"][key]
            for key in ("verdict", "contacts", "recovery")
        )
    )
    if resources is not None:
        if resources["lite"]["host"] != resources["robocell"]["host"]:
            raise ValueError("Resource measurements need the same host")
        row["host"] = resources["lite"]["host"]
        for side in ("lite", "robocell"):
            row[side].update(_cost(resources[side], lite.scenario.run.duration))
        for key in ("cpu_s", "wall_s", "peak_bytes"):
            row[key + "_ratio"] = records.number(
                row["robocell"][key] / row["lite"][key]
            )


def _outcomes(result):
    return [
        "unresolved"
        if e.fresh is None
        else "detected"
        if e.follow is None
        else "predictive"
        if e.predictive > 0
        else "observation"
        for e in result.episodes
    ]


def _pair(root, pair, synthetic, approved=None, cases=None):
    row = {}
    try:
        for side in ("lite", "robocell"):
            row[side] = {"path": records.text(pair[side])}
        recordings = []
        for side in ("lite", "robocell"):
            recording = trace.read(root / row[side]["path"])
            recordings.append(recording)
            result = metrics.score(recording)
            row[side].update(
                seed=recording.scenario.run.seed,
                controller=recording.controller,
                revision=recording.revisions.simulator,
                controller_revision=recording.revisions.controller,
                contacts=result.contacts,
                verdict=result.verdict,
                recovery=_outcomes(result),
            )
        lite, full = recordings
        if any(data["verdict"] == "invalid" for data in row.values()):
            raise ValueError("Invalid trial")
        if any(
            data[key].strip() in {"", "unknown"}
            for data in row.values()
            for key in ("controller_revision", "revision")
        ):
            raise ValueError("Missing source revision")
        if not synthetic and any(
            data[key].startswith("synthetic")
            for data in row.values()
            for key in ("controller_revision", "revision")
        ):
            raise ValueError("Synthetic revisions cannot be used as live evidence")
        if lite.scenario != full.scenario or _policy(row["lite"]) != _policy(
            row["robocell"]
        ):
            raise ValueError(
                "Scenarios, seeds, controller settings or revisions differ"
            )
        if approved is None:
            _check(lite, full)
        else:
            row["case"] = records.text(pair["case"])
            if _identity(row) not in approved:
                raise ValueError("No matching command check")
            layout = replace(lite.scenario, run=replace(lite.scenario.run, seed=0))
            design = layout, lite.revisions.simulator, full.revisions.simulator
            if cases.get(row["case"], design) != design:
                raise ValueError("A case cannot mix scenarios or simulator revisions")
            _measure(row, lite, full, pair.get("resources"))
            cases[row["case"]] = design
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError) as error:
        row["error"] = str(error)
    return row


def _summary(rows):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        if "error" not in row:
            lite = row["lite"]
            key = row["case"], *_policy(lite)
            sample = key, lite["seed"]
            if sample in seen:
                row["error"] = "Repeated case, policy and seed"
                continue
            seen.add(sample)
            groups[key].append(row)
    summary = []
    rankings = []
    for (case, policy, revision), trials in groups.items():
        item = {
            "case": case,
            "controller": json.loads(policy),
            "controller_revision": revision,
            "n": len(trials),
        }
        for key in (
            "robot_rmse_m",
            "target_rmse_m",
            "visibility_disagreement",
            "map_gap",
            "cpu_s_ratio",
            "wall_s_ratio",
            "peak_bytes_ratio",
        ):
            values = [t[key] for t in trials if key in t]
            if not values:
                continue
            item[key] = {
                "n": len(values),
                "mean": fmean(values),
                "sd": stdev(values) if len(values) > 1 else None,
            }
        item["seeds"] = sorted(t["lite"]["seed"] for t in trials)
        if all(
            t[side]["verdict"] in ("pass", "fail")
            for t in trials
            for side in ("lite", "robocell")
        ):
            for side in ("lite", "robocell"):
                item[side] = fmean(t[side]["verdict"] == "pass" for t in trials)
        summary.append(item)
    for a, b in combinations(summary, 2):
        if a["case"] != b["case"] or "lite" not in a or "lite" not in b:
            continue
        if a["controller_revision"] != b["controller_revision"]:
            rankings.append(
                {"case": a["case"], "error": "Unequal controller revisions"}
            )
            continue
        if a["seeds"] != b["seeds"]:
            rankings.append({"case": a["case"], "error": "Unequal paired seeds"})
            continue

        order = {
            side: (a[side] > b[side]) - (a[side] < b[side])
            for side in ("lite", "robocell")
        }
        rankings.append(
            {
                "case": a["case"],
                "controllers": [a["controller"], b["controller"]],
                "lite": order["lite"],
                "robocell": order["robocell"],
                "changed": order["lite"] != order["robocell"],
            }
        )
    return summary, rankings


def report(path: Path):
    """Retain every attempted comparison, including unmatched or invalid runs."""
    data = json.loads(path.read_text(encoding="utf-8"))
    synthetic = records.flag(data["synthetic"])
    checks = [_pair(path.parent, pair, synthetic) for pair in data["checks"]]
    approved = (
        set()
        if any("error" in row for row in checks)
        else {_identity(row) for row in checks}
    )
    cases = {}
    trials = [
        _pair(path.parent, pair, synthetic, approved, cases) for pair in data["trials"]
    ]
    if not trials or not checks:
        raise ValueError("Expected command checks and trial pairs")
    summary, rankings = _summary(trials)
    return {
        "synthetic": synthetic,
        "checks": checks,
        "trials": trials,
        "summary": summary,
        "rankings": rankings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    try:
        result = report(parser.parse_args().manifest)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    return int(
        any(
            "error" in row
            for key in ("checks", "trials", "rankings")
            for row in result[key]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
