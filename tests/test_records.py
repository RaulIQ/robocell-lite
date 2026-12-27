"""Strict decoding for resolved scenario fields."""

import json
from pathlib import Path

import pytest

from robocell_lite.records import scenario


def test_a_malformed_instruction_identifies_its_field():
    data = json.loads((Path(__file__).parent / "fixtures" / "trace.json").read_text())[
        "scenario"
    ]
    data["scene"]["target"]["script"][0]["command"]["angular"] = "clockwise"
    with pytest.raises(
        ValueError, match=r"scene.*target.*script.*\[0\].*command.*angular"
    ):
        scenario(data)


def test_a_number_beyond_machine_range_cannot_enter_the_simulation():
    data = json.loads((Path(__file__).parent / "fixtures" / "trace.json").read_text())[
        "scenario"
    ]
    data["run"]["step"] = 10**400
    with pytest.raises(ValueError, match="step"):
        scenario(data)
