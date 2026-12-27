"""Corner visibility and programmable marker timing in the Lite model."""

from hamcrest import assert_that, equal_to

from robocell_lite.recovery import Bend


def test_a_stationary_camera_misses_only_behind_the_corner() -> None:
    corner = Bend()
    corner.reset(843, swap=False)
    frames = [corner.step(0, 0)[3] for _ in range(64)]
    misses = [frame[0] for frame in frames if frame and not frame[1]]
    assert_that(
        misses,
        equal_to([tick / 10 for tick in range(20, 46, 2)]),
        "The misses did not match the sight line through the corner",
    )


def test_advancing_changes_the_occlusion_window() -> None:
    corner = Bend()
    corner.reset(713, swap=False)
    frames = [corner.step(0.04, 0)[3] for _ in range(64)]
    misses = [frame[0] for frame in frames if frame and not frame[1]]
    assert_that(
        misses,
        equal_to([tick / 10 for tick in range(22, 42, 2)]),
        "The moving camera did not reveal the return path earlier",
    )


def test_the_map_stops_at_the_visible_wall() -> None:
    _, _, cells, _ = Bend().reset(237, swap=False)
    assert_that(
        (cells[42 * 80 + 45], cells[43 * 80 + 45]),
        equal_to((100, -1)),
        "The visible wall did not hide the cell beyond it",
    )


def test_a_marker_switch_applies_at_capture_and_resets_independently() -> None:
    corner = Bend()
    codes: list[tuple[float, int]] = []
    for swap in (True, False):
        corner.reset(631, swap=swap)
        frames = [corner.step(0.22, 0)[3] for _ in range(32)]
        codes.extend((f[0], f[1][0]) for f in frames[29:] if f and f[1])
    assert_that(
        codes,
        equal_to([(3.0, 0), (3.2, 1), (3.0, 0), (3.2, 0)]),
        "The displayed ID did not follow this episode's switch time",
    )
