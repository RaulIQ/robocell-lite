"""Paired validation uses synthetic evidence only."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from hamcrest import assert_that, equal_to

from robocell_lite import compare, trace
from robocell_lite import contracts as c


def samples():
    return Path(__file__).parent / "fixtures" / "validation" / "pairs.json"


def bundle(folder):
    data = json.loads(samples().read_text())
    for name in ("lite", "full"):
        path = samples().parent / f"{name}.json"
        (folder / path.name).write_bytes(path.read_bytes())
    return data


def run(folder, data):
    path = folder / "pairs.json"
    path.write_text(json.dumps(data))
    return compare.report(path)


def test_synthetic_collision_and_costs_are_explicit():
    result = compare.report(samples())
    (row,) = result["trials"]
    assert (
        result["synthetic"],
        row["missed_contacts"],
        row["lite"]["verdict"],
        row["robocell"]["verdict"],
        row["lite"]["cpu_s_per_min"],
        row["robocell"]["peak_bytes_per_min"],
    ) == (True, 1, "pass", "fail", 4, 120000000), (
        "Synthetic disagreement or measurement units were lost"
    )


@pytest.mark.parametrize(
    "field", ["revision", "policy", "seed", "observations", "command", "empty"]
)
def test_failed_preflight_cannot_authorize_a_pair(tmp_path, field):
    data = bundle(tmp_path)
    full = trace.read(tmp_path / "full.json")
    events = list(full()["events"])
    if field == "revision":
        full = replace(
            full, _revisions=replace(full()["revisions"], _controller="other")
        )
    if field == "policy":
        full = replace(full, _controller={"name": "other"})
    if field == "seed":
        full = replace(
            full,
            _scenario=replace(
                full()["scenario"], _run=replace(full()["scenario"]()["run"], _seed=143)
            ),
        )
    if field == "observations":
        events[1] = replace(
            events[1], _data=replace(events[1]()["data"], _pose=c.Pose(0, 0, 0))
        )
    if field == "command":
        events[2] = replace(events[2], _data=c.Command(0, 1))
    if field == "empty":
        events = []
    trace.write(tmp_path / "full.json", replace(full, _events=tuple(events)))
    assert "error" in run(tmp_path, data)["trials"][0], (
        "A mismatched controller or observation passed preflight"
    )


def test_invalid_pairs_are_retained_without_changing_sample_size(tmp_path):
    data = bundle(tmp_path)
    data["trials"].append(
        {"case": "broken", "lite": "lite.json", "robocell": "absent.json"}
    )
    result = run(tmp_path, data)
    assert (result["trials"][1]["robocell"]["path"], result["summary"][0]["n"]) == (
        "absent.json",
        1,
    ), "Incomplete evidence entered the aggregate"


def test_a_different_host_cannot_supply_comparable_costs(tmp_path):
    data = bundle(tmp_path)
    data["trials"][0]["resources"]["lite"]["host"] = "other"
    assert "error" in run(tmp_path, data)["trials"][0], "The benchmark mixed hosts"


def test_closed_loop_observations_can_diverge_after_preflight(tmp_path):
    data = bundle(tmp_path)
    full = trace.read(tmp_path / "full.json")
    events = list(full()["events"])
    obs = events[1]()["data"]
    events[1] = replace(
        events[1], _data=replace(obs, _map=replace(obs()["map"], _cells=(-1,) * 6))
    )
    events[-2] = replace(
        events[-2], _data=replace(events[-2]()["data"], _samples=c.Samples())
    )
    trace.write(tmp_path / "changed.json", replace(full, _events=tuple(events)))
    data["trials"][0]["robocell"] = "changed.json"
    row = run(tmp_path, data)["trials"][0]
    assert (row["visibility_disagreement"], row["map_gap"]) == (0.25, 0.5), (
        "Diverging observations were ignored"
    )


def test_reversed_controller_order_is_flagged(tmp_path):
    data = bundle(tmp_path)
    for name in ("lite", "full"):
        old = trace.read(tmp_path / f"{name}.json")
        trace.write(
            tmp_path / f"other-{name}.json",
            replace(
                old,
                _controller={"name": "alternative"},
                _revisions=replace(
                    old()["revisions"],
                    _simulator="synthetic-" + ("full" if name == "lite" else "lite"),
                ),
            ),
        )
    other = {"lite": "other-full.json", "robocell": "other-lite.json"}
    data["checks"].append(other)
    data["trials"].append({"case": "synthetic-bend", **other})
    assert run(tmp_path, data)["rankings"][0]["changed"], (
        "A ranking reversal went unreported"
    )


def test_one_failed_check_blocks_even_a_second_successful_check(tmp_path):
    data = bundle(tmp_path)
    data["checks"].append({"lite": "lite.json", "robocell": "absent.json"})
    assert not run(tmp_path, data)["summary"], (
        "A failed command check allowed a comparison"
    )


def test_repeated_trials_report_sample_variability(tmp_path):
    data = bundle(tmp_path)
    for name in ("lite", "full"):
        old = trace.read(tmp_path / f"{name}.json")
        scenario = replace(
            old()["scenario"], _run=replace(old()["scenario"]()["run"], _seed=513)
        )
        trace.write(tmp_path / f"again-{name}.json", replace(old, _scenario=scenario))
    data["trials"].append(
        {
            "case": "synthetic-bend",
            "lite": "again-lite.json",
            "robocell": "again-full.json",
        }
    )
    summary = run(tmp_path, data)["summary"][0]
    assert (summary["seeds"], summary["robot_rmse_m"]["sd"]) == ([284, 513], 0), (
        "Repeated pairs were lost"
    )


def test_matching_paths_cannot_hide_a_changed_scenario(tmp_path):
    data = bundle(tmp_path)
    for name in ("lite", "full"):
        old = trace.read(tmp_path / f"{name}.json")
        scenario = replace(
            old()["scenario"],
            _camera=replace(old()["scenario"]()["camera"], _mount=c.Pose(1, 1, 1)),
        )
        trace.write(tmp_path / f"again-{name}.json", replace(old, _scenario=scenario))
    data["trials"].append(
        {
            "case": "synthetic-bend",
            "lite": "again-lite.json",
            "robocell": "again-full.json",
        }
    )
    assert "error" in run(tmp_path, data)["trials"][1], (
        "Different geometry entered a single summary"
    )


def test_synthetic_measurements_cannot_be_relabelled_as_live(tmp_path):
    data = bundle(tmp_path)
    data["synthetic"] = False
    assert "error" in run(tmp_path, data)["trials"][0], "A fixture became live evidence"


def test_cost_comparison_keeps_raw_peak_and_paired_ratios():
    result = compare.report(samples())
    (row,) = result["trials"]
    assert (
        row["lite"]["peak_bytes"],
        row["cpu_s_ratio"],
        result["summary"][0]["wall_s_ratio"]["mean"],
    ) == pytest.approx((1000000, 5, 3.5)), (
        "Whole-tree resource comparison lost the raw peak or the paired ratio"
    )


def test_repeated_seed_cannot_inflate_sample_size(tmp_path):
    data = bundle(tmp_path)
    data["trials"] *= 2
    result = run(tmp_path, data)
    assert ("error" in result["trials"][1], result["summary"][0]["n"]) == (True, 1), (
        "Duplicate pairs inflated the sample count"
    )


@pytest.mark.parametrize("stage", ["checks", "trials"])
@pytest.mark.parametrize("alias", ["direct", "hardlink", "symlink"])
def test_a_trace_cannot_validate_itself(tmp_path, stage, alias):
    data = bundle(tmp_path)
    source = tmp_path / "lite.json"
    link = tmp_path / "alias.json"
    if alias == "hardlink":
        link.hardlink_to(source)
    if alias == "symlink":
        link.symlink_to(source)
    data[stage][0]["robocell"] = source.name if alias == "direct" else link.name
    assert "same file" in run(tmp_path, data)[stage][0]["error"], (
        "One recording supplied both sides"
    )


def test_live_trials_cannot_reuse_preflight_evidence(tmp_path):
    data = bundle(tmp_path)
    data["synthetic"] = False
    for name in ("lite", "full"):
        path = tmp_path / f"{name}.json"
        old = trace.read(path)
        trace.write(path, replace(old, _revisions=trace.Revisions(name, "test")))
    assert "preflight" in run(tmp_path, data)["trials"][0]["error"], (
        "The preflight entered held-out results"
    )


@pytest.mark.parametrize("failure", ["absent", "corrupt"])
def test_bad_lite_trace_cannot_erase_the_full_system_result(tmp_path, failure):
    data = bundle(tmp_path)
    data["trials"][0]["lite"] = "bad.json"
    if failure == "corrupt":
        (tmp_path / "bad.json").write_text("bad")
    row = run(tmp_path, data)["trials"][0]
    full = row["robocell"]
    assert (
        row["case"],
        row["lite"]["path"],
        bool(row["lite"]["error"]),
        full["path"],
        full["seed"],
        full["revision"],
        full["contacts"],
    ) == ("synthetic-bend", "bad.json", True, "full.json", 284, "synthetic-full", 1), (
        "Partial trial lost valid evidence"
    )


@pytest.mark.parametrize("side", ["lite", "robocell"])
def test_a_missing_decision_invalidates_the_trial(tmp_path, side):
    data = bundle(tmp_path)
    path = tmp_path / data["trials"][0][side]
    old = trace.read(path)
    trace.write(
        tmp_path / "missing.json",
        replace(old, _events=old()["events"][:2] + old()["events"][3:]),
    )
    data["trials"][0][side] = "missing.json"
    result = run(tmp_path, data)
    assert ("commands" in result["trials"][0][side]["error"], result["summary"]) == (
        True,
        [],
    ), "An incomplete loop entered the summary"


def test_distinct_held_out_scenarios_allow_different_commands(tmp_path):
    data = bundle(tmp_path)
    data["synthetic"] = False
    for side in ("lite", "robocell"):
        path = tmp_path / data["checks"][0][side]
        recording = replace(trace.read(path), _revisions=trace.Revisions(side, "test"))
        trace.write(path, recording)
        camera = replace(recording()["scenario"]()["camera"], _mount=c.Pose(1, 1, 1))
        events = list(recording()["events"])
        if side == "robocell":
            events[2] = replace(events[2], _data=c.Command(0, 0.2))
        trial = replace(
            recording,
            _scenario=replace(recording()["scenario"], _camera=camera),
            _events=tuple(events),
        )
        data["trials"][0][side] = f"held-{side}.json"
        trace.write(tmp_path / f"held-{side}.json", trial)
    assert run(tmp_path, data)["summary"][0]["n"] == 1, (
        "Different commands prevented closed-loop comparison"
    )


def checks(folder):
    data = bundle(folder)
    del data["trials"]
    for path in folder.glob("*.json"):
        recording = trace.read(path)
        public = tuple(
            e
            for e in recording()["events"]
            if isinstance(e()["data"], (c.Observation, c.Command))
            or e()["data"] == "finished"
        )
        trace.write(path, replace(recording, _events=public))
    path = folder / "checks.json"
    path.write_text(json.dumps(data))
    return path


def preflight(path):
    return subprocess.run(
        [sys.executable, "-m", "robocell_lite.compare", "--preflight", path],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


@pytest.mark.parametrize(("delta", "status"), [(1e-9, 0), (1.01e-9, 1)])
def test_standalone_checks_compare_commands_without_truth(tmp_path, delta, status):
    manifest = checks(tmp_path)
    path = tmp_path / "full.json"
    full = trace.read(path)
    command = replace(full()["events"][1], _data=c.Command(delta, -delta))
    trace.write(
        path,
        replace(full, _events=(full()["events"][0], command, *full()["events"][2:])),
    )
    result = preflight(manifest)
    report = json.loads(result.stdout)
    row = report["checks"][0]
    assert (
        result.returncode,
        row["robocell"]["commands"],
        row["lite"]["observations"],
        "error" in row,
        "verdict" in row["lite"],
        "trials" in report,
    ) == (status, 3, 4, bool(status), False, False), (
        "The command check gave a wrong result"
    )


@pytest.mark.parametrize(
    "order",
    [
        (0, 1, 4, 5, 6, 7),
        (0, 1, 2, 3, 2, 3, 4, 5, 6, 7),
        (0, 1, 1, 2, 3, 4, 5, 6, 7),
        (1, 0, 2, 3, 4, 5, 6, 7),
        (0, 1, 2, 3, 4, 5, 7),
        (0, 1, 2, 3, 4, 5, 6),
    ],
)
def test_identical_broken_streams_cannot_agree(tmp_path, order):
    manifest = checks(tmp_path)
    for name in ("lite.json", "full.json"):
        path = tmp_path / name
        recording = trace.read(path)
        events = tuple(
            replace(recording()["events"][i], _sequence=j) for j, i in enumerate(order)
        )
        trace.write(path, replace(recording, _events=events))
    assert "error" in compare.report(manifest, preflight=True)["checks"][0], (
        "A broken exchange passed preflight"
    )


def test_standalone_checks_require_provenance(tmp_path):
    manifest = checks(tmp_path)
    path = tmp_path / "full.json"
    trace.write(path, replace(trace.read(path), _revisions=trace.Revisions()))
    assert "error" in compare.report(manifest, preflight=True)["checks"][0], (
        "Unknown revisions passed preflight"
    )


def test_preflight_cannot_silently_discard_trials():
    with pytest.raises(ValueError, match="trials"):
        compare.report(samples(), preflight=True)


def test_empty_checks_cannot_pass_preflight(tmp_path):
    path = tmp_path / "checks.json"
    path.write_text('{"synthetic": true, "checks": []}')
    with pytest.raises(ValueError, match="checks"):
        compare.report(path, preflight=True)


def test_command_recordings_cannot_replace_trial_evidence(tmp_path):
    checks(tmp_path)
    report = run(tmp_path, json.loads(samples().read_text()))
    assert ("error" in report["checks"][0], "error" in report["trials"][0]) == (
        False,
        True,
    ), "The evaluator did not distinguish commands from trial evidence"


def test_mistimed_commands_cannot_pass_preflight(tmp_path):
    manifest = checks(tmp_path)
    path = tmp_path / "full.json"
    full = trace.read(path)
    command = replace(full()["events"][1], _time=0.1)
    trace.write(
        path,
        replace(full, _events=(full()["events"][0], command, *full()["events"][2:])),
    )
    assert "error" in compare.report(manifest, preflight=True)["checks"][0], (
        "A delayed command passed preflight"
    )


def test_a_full_report_requires_trials(tmp_path):
    data = bundle(tmp_path)
    data["trials"] = []
    with pytest.raises(ValueError, match="trial"):
        run(tmp_path, data)


def test_standalone_preflight_accepts_empty_trials(tmp_path):
    path = checks(tmp_path)
    data = json.loads(path.read_text())
    path.write_text(json.dumps({**data, "trials": []}))
    assert "error" not in compare.report(path, preflight=True)["checks"][0], (
        "The standalone check rejected an empty trials list"
    )


@pytest.mark.parametrize(
    ("key", "duplicate"),
    [
        ("checks", '[{"lite":"missing.json","robocell":"full.json"}]'),
        ("trials", '[{"case":"hidden"}]'),
        ("lite", '"missing.json"'),
    ],
)
def test_duplicate_fields_cannot_hide_evidence(tmp_path, key, duplicate):
    path = checks(tmp_path)
    raw = (
        '{"synthetic":true,"checks":[{"lite":"lite.json","robocell":"full.json"}],'
        '"trials":[]}'
    )
    path.write_text(raw.replace(f'"{key}":', f'"{key}":{duplicate},"{key}":'))
    result = preflight(path)
    assert (result.returncode, "Duplicate" in result.stderr) == (2, True), (
        "Preflight accepted a repeated field"
    )


def test_malformed_trial_cannot_discard_completed_comparisons(tmp_path: Path) -> None:
    data = bundle(tmp_path)
    data["trials"].append([])
    result = run(tmp_path, data)
    assert_that(
        (result["summary"][0]["n"], "error" in result["trials"][1]),
        equal_to((1, True)),
        "The report did not retain both valid and malformed trials",
    )
