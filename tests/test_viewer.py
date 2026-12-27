"""Offline inspection of controller evidence and optional truth."""

from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

import pytest

from robocell_lite import contracts as c
from robocell_lite.trace import read, write
from robocell_lite.viewer import export


def sample():
    return Path(__file__).parent / "fixtures" / "trace.json"


def test_mid_loss_frame_contains_the_prediction_without_privileged_data(tmp_path):
    output = tmp_path / "loss.svg"
    export(sample(), output, time=0.7)
    frame = ElementTree.parse(output)
    assert (
        frame.findtext("{*}title"),
        [node.get("class") for node in frame.iter() if "class" in node.attrib],
    ) == (
        "0.5 s · Predict · Miss",
        ["occupancy", "camera", "robot", "prediction"],
    ), "Loss frame leaked truth, lost visible layers or used a future observation"


def test_ground_truth_is_explicitly_labelled_when_requested(tmp_path):
    output = tmp_path / "overlay.svg"
    export(sample(), output, time=1, truth=True)
    assert "Evaluator ground truth" in output.read_text(), "Truth lacked a warning"


def test_playback_tracks_multiple_losses_and_clears_old_predictions(tmp_path):
    trace = read(sample())
    source = tmp_path / "twice.json"
    output = tmp_path / "twice.html"
    events = list(trace()["events"])
    observation = events[-2]()["data"]
    frame = observation()["samples"]()["frames"][0]
    miss = c.Samples((replace(frame, _detections=()),))
    events[-2] = replace(events[-2], _data=replace(observation, _samples=miss))
    write(source, replace(trace, _events=tuple(events)))
    export(source, output)
    page = output.read_text()
    assert (
        page.count("<svg xmlns="),
        page.count(" · Miss</title>"),
        page.count('class="prediction"'),
        page.count('class="detection"'),
    ) == (4, 2, 1, 2), "Repeated loss retained stale evidence"


def test_playback_escapes_untrusted_mode_names(tmp_path):
    trace = read(sample())
    source = tmp_path / "input.json"
    output = tmp_path / "playback.html"
    events = list(trace()["events"])
    events[5] = replace(
        events[5], _data=c.Diagnostics("</title><script>bad()", "amber")
    )
    write(source, replace(trace, _events=tuple(events)))
    export(source, output)
    assert "<script>bad()" not in output.read_text(), "Trace supplied executable markup"


def test_export_cannot_overwrite_the_recording(tmp_path):
    path = tmp_path / "trace.json"
    path.write_bytes(sample().read_bytes())
    with pytest.raises(FileExistsError):
        export(path, path)
    assert path.read_bytes() == sample().read_bytes(), "Viewer changed the input"


def test_no_snapshot_before_the_requested_time_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="observation"):
        export(sample(), tmp_path / "early.svg", time=-0.1)


def test_truth_can_be_removed_from_interactive_playback(tmp_path):
    output = tmp_path / "page.html"
    export(sample(), output, truth=True)
    assert 'type="checkbox"' in output.read_text(), "Truth control is missing"


def test_html_frame_selector_keeps_the_inner_map_visible(tmp_path):
    output = tmp_path / "page.html"
    export(sample(), output)
    assert "body > svg{display:none" in output.read_text(), "Frame styling hid the map"
