"""Strict decoding for resolved scenario fields."""

import json
from pathlib import Path
from typing import assert_type

import pytest
from hamcrest import assert_that, equal_to

from robocell_lite.contracts import Point
from robocell_lite.records import many, number, read, record, scenario, wire


def test_a_malformed_instruction_identifies_its_field() -> None:
    path = Path(__file__).parent / "fixtures" / "trace.json"
    data = json.loads(path.read_text())["scenario"]
    data["scene"]["target"]["script"][0]["command"]["angular"] = "clockwise"
    with pytest.raises(
        ValueError,
        match=r"scene.*target.*script.*\[0\].*command.*angular",
    ):
        scenario(data)


def test_a_number_beyond_machine_range_cannot_enter_the_simulation() -> None:
    path = Path(__file__).parent / "fixtures" / "trace.json"
    data = json.loads(path.read_text())["scenario"]
    data["run"]["step"] = 10**400
    with pytest.raises(ValueError, match="step"):
        scenario(data)


def test_an_array_preserves_the_record_type_and_numeric_encoding() -> None:
    points = many(record(Point, x=number, y=number))([{"y": 17.0, "x": 5}])
    assert_type(points, tuple[Point, ...])
    assert_that(
        json.dumps([(point()["x"], point()["y"]) for point in points]),
        equal_to("[[5, 17.0]]"),
        "The decoder did not preserve integer and floating point fields",
    )


@pytest.mark.parametrize("value", [True, False, "3", [11], {"value": 7}])
def test_an_array_rejects_non_numeric_elements_by_index(value: object) -> None:
    with pytest.raises(ValueError, match=r"\[1\]: expected a finite number"):
        many(number)((1, value))


@pytest.mark.parametrize("data", ["NaN", "Infinity", "-Infinity", "1e450"])
def test_a_nonfinite_json_scalar_cannot_hide_in_metadata(
    tmp_path: Path,
    data: str,
) -> None:
    path = tmp_path / "manifest.json"
    path.write_text('{"host": [' + data + "]}")
    with pytest.raises(ValueError, match="finite"):
        read(path)


def test_nested_json_fields_cannot_overwrite_each_other(tmp_path: Path) -> None:
    path = tmp_path / "evidence.json"
    path.write_text('{"run": {"seed": 284, "seed": 318}}')
    with pytest.raises(ValueError, match="Duplicate JSON field seed"):
        read(path)


def test_resolved_scenario_roundtrips_with_original_names_and_numbers() -> None:
    path = Path(__file__).parent / "fixtures" / "trace.json"
    data = json.loads(path.read_text())["scenario"]
    assert_that(
        json.dumps(wire(scenario(data)), sort_keys=True),
        equal_to(json.dumps(data, sort_keys=True)),
        "Nested field names or numeric encodings did not survive",
    )
