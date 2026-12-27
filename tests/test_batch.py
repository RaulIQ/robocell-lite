"""Matrix execution and deterministic replay from preserved evidence."""

import csv
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from hamcrest import assert_that, contains_string

from robocell_lite import contracts as c
from robocell_lite import scenario, trace


def invoke(*arguments, success=True):
    return subprocess.run(
        [sys.executable, "-I", "-m", "robocell_lite.batch", *arguments],
        timeout=30,
        check=success,
        capture_output=True,
        text=True,
    )


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def corner():
    return Path(__file__).parents[1] / "examples" / "corner.yaml"


def failure(folder):
    scene = scenario.load(corner())
    gate = c.Bend(c.Pose(2.2, 1.2, 0), 0.6, c.Point(2.4, 1.2))
    experiment = c.Experiment((c.Dropout(1.6, 2.6),), (gate,))
    camera = replace(
        scene()["camera"], _optics=replace(scene()["camera"]()["optics"], _rays=2)
    )
    path = folder / "loss.yaml"
    scenario.dump(
        path,
        replace(
            scene, _run=replace(scene()["run"], _experiment=experiment), _camera=camera
        ),
    )
    invoke(
        "run", folder / "original", path, "--controller", "advance:0.5", "--seed", "617"
    )
    path.unlink()
    return folder / "original" / "0001"


def test_matrix_keeps_each_seed_and_configuration_in_an_isolated_run(tmp_path):
    output = tmp_path / "matrix"
    invoke(
        "run",
        output,
        corner(),
        "--controller",
        "wait",
        "--controller",
        "advance:0.41",
        "--seed",
        "37",
        "--seed",
        "491",
    )
    recordings = [
        trace.read(output / row["trial"] / "trace.json")
        for row in rows(output / "summary.csv")
    ]
    assert [
        (r()["scenario"]()["run"]()["seed"], r()["controller"]) for r in recordings
    ] == [
        (seed, settings)
        for settings in ({"name": "wait"}, {"name": "advance", "speed": 0.41})
        for seed in (37, 491)
    ], "A matrix cell disappeared or inherited another controller's settings"


def test_measurements_are_separate_from_simulation_evidence(tmp_path):
    output = tmp_path / "run"
    invoke("run", output, corner())
    (row,) = rows(output / "summary.csv")
    assert (
        float(row["simulated_s"]),
        float(row["wall_s"]) > 0,
        float(row["cpu_s"]) > 0,
        int(row["peak_rss_bytes"]) > 0,
    ) == (3, True, True, True), "Run costs were missing or used the wrong units"


def test_a_failed_trial_replays_after_the_source_scenario_disappears(tmp_path):
    original = failure(tmp_path)
    output = tmp_path / "replay"
    invoke("replay", output, original / "manifest.json")
    replay = output / "0001"
    assert (
        rows(output / "summary.csv")[0]["verdict"],
        rows(replay / "episodes.csv")[0]["error"],
        trace.read(replay / "trace.json")()["events"],
    ) == ("fail", "", trace.read(original / "trace.json")()["events"]), (
        "Replaying a failed trial lost events or imputed a forecast"
    )


def test_replay_rejects_mismatched_metrics(tmp_path):
    original = failure(tmp_path)
    (original / "episodes.csv").write_text("incorrect")
    result = invoke(
        "replay", tmp_path / "replay", original / "manifest.json", success=False
    )
    assert result.returncode != 0, "Replay silently accepted different metrics"


def test_replay_rejects_a_changed_command_even_when_metrics_match(tmp_path):
    original = failure(tmp_path)
    path = original / "trace.json"
    data = json.loads(path.read_text())
    next(e["data"]["command"] for e in data["events"] if "command" in e["data"])[
        "angular"
    ] = 0.7
    path.write_text(json.dumps(data))
    result = invoke(
        "replay", tmp_path / "replay", original / "manifest.json", success=False
    )
    assert result.returncode != 0, "Replay silently accepted different events"


def test_an_invalid_scenario_does_not_hide_contact_in_the_next_trial(tmp_path):
    malformed = tmp_path / "bad.yaml"
    malformed.write_text("version: 9")
    original = scenario.load(corner())
    wall = c.Wall(c.Point(0.7, -1), c.Point(0.7, 1))
    blocked = tmp_path / "blocked.yaml"
    scenario.dump(
        blocked, replace(original, _scene=replace(original()["scene"], _walls=(wall,)))
    )
    output = tmp_path / "runs"
    result = invoke(
        "run", output, malformed, blocked, "--controller", "advance:0.71", success=False
    )
    bad, good = rows(output / "summary.csv")
    assert (
        result.returncode != 0,
        bad["verdict"],
        bool(bad["error"]),
        int(good["contacts"]) > 0,
    ) == (True, "invalid", True, True), "A bad scenario masked a later contact"


def test_existing_runs_cannot_be_replaced(tmp_path):
    path = tmp_path / "summary.csv"
    path.write_text("keep")
    result = invoke("run", tmp_path, corner(), success=False)
    assert (result.returncode != 0, path.read_text()) == (True, "keep"), (
        "An existing run was overwritten"
    )


@pytest.mark.parametrize(
    "field,value",
    [("verdict", "pass"), ("contacts", 77), ("episodes", 12), ("simulated_s", 99)],
)
def test_replay_rejects_mismatched_manifest_results(tmp_path, field, value):
    original = failure(tmp_path)
    path = original / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest[field] = value
    path.write_text(json.dumps(manifest))
    result = invoke("replay", tmp_path / "replay", path, success=False)
    assert result.returncode != 0, "Replay silently accepted a different trial result"


def test_invalid_benchmark_evidence_is_preserved_when_the_run_completes(tmp_path):
    original = scenario.load(corner())
    gate = c.Bend(c.Pose(1.7, 1.2, 0), 0.29, c.Point(1.7, 0.9))
    experiment = c.Experiment(_bends=(gate,))
    fixture = tmp_path / "invalid.yaml"
    scenario.dump(
        fixture,
        replace(original, _run=replace(original()["run"], _experiment=experiment)),
    )
    output = tmp_path / "runs"
    invoke("run", output, fixture)
    assert (
        rows(output / "summary.csv")[0]["verdict"],
        (output / "0001" / "trace.json").is_file(),
    ) == ("invalid", True), "An invalid benchmark was discarded"


@pytest.mark.parametrize("x,reason", [(0, "robot spawn"), (2.005, "target path")])
def test_bad_geometry_cannot_be_charged_to_a_controller(tmp_path, x, reason):
    original = scenario.load(corner())
    wall = c.Wall(c.Point(x, -1), c.Point(x, 2))
    broken = replace(original, _scene=replace(original()["scene"], _walls=(wall,)))
    path = tmp_path / "broken.yaml"
    scenario.dump(path, broken)
    output = tmp_path / "runs"
    result = invoke("run", output, path, corner(), success=False)
    bad, good = rows(output / "summary.csv")
    folder = output / bad["trial"]
    manifest = json.loads((folder / "manifest.json").read_text())
    assert (
        result.returncode,
        bad["verdict"],
        bad["contacts"],
        reason in bad["error"],
        manifest["error"] == bad["error"],
        manifest["seed"],
        scenario.load(folder / "scenario.yaml"),
        (folder / "trace.json").exists(),
        good["verdict"],
    ) == (
        1,
        "invalid",
        "",
        True,
        True,
        broken()["run"]()["seed"],
        broken,
        False,
        "unscored",
    ), "A broken fixture was scored, discarded or blocked the next trial"


def test_replay_cannot_accept_a_duplicate_seed(tmp_path: Path) -> None:
    original = failure(tmp_path)
    path = original / "manifest.json"
    path.write_text('{"seed": 900, ' + path.read_text()[1:])
    result = invoke("replay", tmp_path / "replay", path, success=False)
    assert_that(
        result.stderr,
        contains_string("Duplicate JSON field seed"),
        "Replay did not reject an ambiguous trial seed",
    )
