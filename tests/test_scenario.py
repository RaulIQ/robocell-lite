"""Loading and exporting versioned scenario files."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from hamcrest import assert_that, equal_to

from robocell_lite.contracts import Experiment, Pose
from robocell_lite.scenario import dump, load


def example() -> Path:
    return Path(__file__).parents[1] / "examples" / "minimal.yaml"


def test_minimal_scenario_resolves_optional_settings() -> None:
    scenario = load(example())
    assert_that(
        (
            scenario()["run"]()["experiment"],
            scenario()["scene"]()["target"]()["radius"],
            scenario()["camera"]()["depth"]()["latency"],
            scenario()["camera"]()["mount"],
        ),
        equal_to((Experiment(), 0, 0, Pose(0.13, -0.02, 0.1))),
        "Defaults or the mount frame did not match the scenario",
    )


def test_export_preserves_an_overridden_seed_and_resolved_inputs(
    tmp_path: Path,
) -> None:
    original = load(example())
    scenario = replace(original, _run=replace(original()["run"], _seed=827))
    path = tmp_path / "rerun.yaml"
    dump(path, scenario)
    assert_that(
        load(path),
        equal_to(scenario),
        "A rerun did not retain the seed and inputs",
    )


def test_export_includes_defaults_as_explicit_fields(tmp_path: Path) -> None:
    scenario = load(example())
    path = tmp_path / "resolved.yaml"
    dump(path, scenario)
    expected = yaml.safe_load(example().read_text())
    expected["run"]["experiment"] = {"bends": [], "dropouts": []}
    expected["scene"]["target"]["radius"] = 0
    expected["camera"]["depth"]["latency"] = 0
    assert_that(
        yaml.safe_load(path.read_text()),
        equal_to(expected),
        "The file did not include every resolved field",
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("version", 2),
        ("version", 1.0),
        ("run.step", True),
        ("run.experiment", None),
        ("scene.target.marker.id", 421),
        ("scene.target.script", "turn"),
        ("run.step", 0),
        ("run.duration", 0.31),
        ("run.seed", True),
        ("scene.grid.width", -7),
        ("scene.grid.height", 3.5),
        ("scene.grid.resolution", 0),
        ("scene.grid.frame", "camera"),
        ("scene.robot.radius", 0),
        ("scene.robot.pose.yaw", float("inf")),
        ("scene.robot.linear.acceleration", 0),
        ("scene.robot.angular.braking", -0.1),
        ("scene.robot.angular.speed", 0),
        ("scene.target.radius", -0.03),
        ("scene.target.marker.fov", 360),
        ("scene.target.marker.id", " "),
        (
            "scene.target.script",
            [{"time": -0.1, "command": {"linear": 1, "angular": 0}}],
        ),
        ("camera.mount.yaw", float("nan")),
        ("camera.mount.frame", "world"),
        ("camera.optics.minimum", -0.1),
        ("camera.optics.maximum", 0.01),
        ("camera.optics.fov", 0),
        ("camera.optics.rays", 0),
        ("camera.depth.rate", 11),
        ("camera.detection.latency", -0.2),
        ("run.experiment.dropouts", [{"start": 2, "end": 1}]),
        (
            "run.experiment.dropouts",
            [{"start": 0, "end": 2}, {"start": 1, "end": 3}],
        ),
        (
            "run.experiment.bends",
            [
                {
                    "center": {"x": 1, "y": 1, "yaw": 0},
                    "width": 0,
                    "probe": {"x": 2, "y": 1},
                }
            ],
        ),
    ],
)
def test_invalid_fields_report_their_path(
    tmp_path: Path, field: str, value: object
) -> None:
    data = yaml.safe_load(example().read_text())
    keys = field.split(".")
    parent = data
    for key in keys[:-1]:
        parent = parent.setdefault(key, {})
    parent[keys[-1]] = value
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=".*".join(keys)):
        load(path)


@pytest.mark.parametrize("time", [0.2, 0.1, 0.23, 4.0])
def test_commands_must_advance_to_another_nonterminal_tick(
    tmp_path: Path, time: float
) -> None:
    data = yaml.safe_load(example().read_text())
    script = data["scene"]["target"]["script"]
    script.append({"time": time, "command": {"linear": 0, "angular": 0}})
    path = tmp_path / "script.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=r"target.script\[1\].time"):
        load(path)


def test_zero_length_wall_cannot_define_an_obstacle(tmp_path: Path) -> None:
    data = yaml.safe_load(example().read_text())
    wall = data["scene"]["walls"][0]
    wall["end"] = wall["start"].copy()
    path = tmp_path / "point.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=r"scene.walls\[0\]"):
        load(path)


@pytest.mark.parametrize(
    "contents",
    [
        "run: [",
        "!!python/object:unknown {}",
        "",
        "\x00",
        "!!timestamp invalid",
        "!!bool maybe",
        '!!int ""',
        "!!map [1, 2]",
        "!!seq {x: 2}",
        "!!str [x]",
        "run: &run {experiment: *run}",
    ],
)
def test_malformed_yaml_cannot_start_a_trial(
    tmp_path: Path,
    contents: str,
) -> None:
    path = tmp_path / "malformed.yaml"
    path.write_text(contents)
    with pytest.raises(ValueError, match=r"malformed\.yaml"):
        load(path)


def test_repeated_keys_cannot_silently_change_a_setting(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.yaml"
    path.write_text(
        example().read_text().replace("rate: 5", "rate: 3, rate: 5"),
    )
    with pytest.raises(ValueError, match="rate"):
        load(path)


def test_bend_probe_must_fit_the_grid(tmp_path: Path) -> None:
    data = yaml.safe_load(example().read_text())
    data["run"]["experiment"] = {
        "bends": [
            {
                "center": {"x": 1, "y": 1, "yaw": 0},
                "width": 0.5,
                "probe": {"x": 6, "y": 1},
            }
        ]
    }
    path = tmp_path / "bend.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=r"bends\[0\].probe"):
        load(path)


def test_yaml_keys_must_be_strings_even_in_nested_mappings(
    tmp_path: Path,
) -> None:
    path = tmp_path / "setting.yaml"
    path.write_text("run:\n  7: wrong")
    with pytest.raises(
        ValueError,
        match="Invalid or duplicate key 7 at line 2",
    ):
        load(path)


def test_scenario_loading_cannot_change_other_safe_yaml_calls() -> None:
    load(example())
    assert_that(
        yaml.safe_load("{sensor: 5, sensor: 3}"),
        equal_to({"sensor": 3}),
        "The scenario constructor was not isolated from other YAML calls",
    )
