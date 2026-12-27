"""Partial occupancy from synthetic measurements only."""

from math import pi

import pytest

from robocell_lite.contracts import Grid, Optics, Point, Pose, Ray, Scan, Stamp
from robocell_lite.mapping import integrate, reset


def strip():
    return reset(Grid(Point(-1, -0.5), 6, 1, 0.5), Optics(pi, 0.75, 2.25, 1))


def scan(time, pose, *rays):
    return Scan(Stamp(time, time + 0.2, pose), rays)


def test_a_hit_leaves_the_blind_zone_and_shadow_unknown():
    view = integrate(strip(), scan(0.7, Pose(-0.75, -0.2, 0), Ray(0, 1.75, "hit")))
    assert view.map.cells == (-1, -1, 0, 0, 100, -1), "Free space leaked past the hit"


@pytest.mark.parametrize("ray", [Ray(0, 0.75, "blind"), Ray(0, 0, "invalid")])
def test_unusable_rays_cannot_reveal_free_space(ray):
    view = integrate(strip(), scan(1.2, Pose(-0.9, -0.2, 0), ray))
    assert view.map.cells == (-1,) * 6, "An unusable ray changed the map"


def test_a_miss_does_not_invent_an_obstacle_at_maximum_range():
    view = integrate(strip(), scan(0, Pose(-0.75, -0.2, 0), Ray(0, 2.25, "miss")))
    assert view.map.cells == (-1, -1, 0, 0, 0, -1), "A miss exceeded its range"


def test_a_hit_at_minimum_range_marks_only_its_endpoint():
    view = integrate(strip(), scan(0, Pose(1.75, -0.2, pi), Ray(0, 0.75, "hit")))
    assert view.map.cells == (-1, -1, -1, -1, 100, -1), "The endpoint changed cells"


def test_a_mounted_sensor_clips_both_edges_of_a_translated_grid():
    area = reset(Grid(Point(-1.3, 0.2), 3, 1, 0.1), Optics(pi, 0.2, 6, 1))
    view = integrate(area, scan(0, Pose(1, 0.23, pi / 2), Ray(pi / 2, 6, "hit")))
    assert view.map.cells == (0, 0, 0), "An external obstacle entered the map"


@pytest.mark.parametrize("y,expected", [(0, (0, 0)), (1, (-1, -1))])
def test_rays_along_the_map_edge_use_half_open_bounds(y, expected):
    area = reset(Grid(Point(0, 0), 2, 1, 1), Optics(pi, 0, 4, 1))
    view = integrate(area, scan(0, Pose(2, y, pi), Ray(0, 4, "miss")))
    assert view.map.cells == expected, "The boundary ray entered the wrong row"


def test_a_corner_crossing_does_not_reveal_side_cells():
    area = reset(Grid(Point(0, 0), 3, 3, 1), Optics(pi, 0, 4, 1))
    view = integrate(area, scan(0, Pose(2.5, 0.5, 3 * pi / 4), Ray(0, 4, "miss")))
    assert view.map.cells == (-1, -1, 0, -1, 0, -1, 0, -1, -1), "A corner leaked"


def test_a_second_viewpoint_extends_only_the_visible_corridor():
    area = reset(Grid(Point(0, 0), 4, 2, 1), Optics(pi, 0, 5, 2))
    first = integrate(
        area, scan(0, Pose(0.5, 0.5, 0), Ray(0, 1, "hit"), Ray(pi / 4, 1.5, "hit"))
    )
    second = integrate(first, scan(1, Pose(2.1, 0.5, 0), Ray(0, 5, "miss")))
    assert (first.map.cells, second.map.cells) == (
        (0, 100, -1, -1, -1, 100, -1, -1),
        (0, 100, 0, 0, -1, 100, -1, -1),
    ), "The new scan altered the previous observation or revealed a shadow"


def test_static_hits_survive_other_free_rays():
    first = integrate(strip(), scan(0, Pose(-0.75, -0.2, 0), Ray(0, 1, "hit")))
    second = integrate(first, scan(1, Pose(-0.75, -0.4, 0), Ray(0, 2.25, "miss")))
    assert second.map.cells[2] == 100, "A later ray erased a static obstacle"


@pytest.mark.parametrize("time", [0.2, 0.5])
def test_an_old_capture_cannot_update_the_map(time):
    view = integrate(strip(), scan(0.5, Pose(0, -0.2, 0), Ray(0, 1, "hit")))
    with pytest.raises(ValueError, match="capture"):
        integrate(view, scan(time, Pose(0, -0.2, 0), Ray(0, 2, "hit")))


def test_reset_discards_all_evidence_and_capture_times():
    view = integrate(strip(), scan(1, Pose(-1, -0.2, 0), Ray(0, 1, "hit")))
    restarted = reset(view.map.grid, view.optics)
    assert (
        integrate(restarted, scan(0, Pose(0, -0.2, 0), Ray(0, 0, "invalid"))).map.cells
        == (-1,) * 6
    ), "State leaked between trials"


@pytest.mark.parametrize("distance", [0.7, 2.26, float("nan")])
def test_out_of_range_hits_cannot_enter_the_map(distance):
    with pytest.raises(ValueError, match="range"):
        integrate(strip(), scan(0.2, Pose(0, -0.2, 0), Ray(0, distance, "hit")))


def test_a_decimal_hit_stays_on_its_boundary_after_translation():
    area = reset(Grid(Point(100, 0), 5, 1, 0.1), Optics(pi, 0, 0.2, 1))
    view = integrate(area, scan(0, Pose(100.1, 0.05, 0), Ray(0, 0.2, "hit")))
    assert view.map.cells == (-1, 0, 0, 100, -1), "Translation displaced a hit"


def test_repeated_evidence_reuses_the_existing_snapshot():
    first = integrate(strip(), scan(0, Pose(-1, -0.2, 0), Ray(0, 1, "hit")))
    second = integrate(first, scan(1, Pose(-1, -0.2, 0), Ray(0, 1, "hit")))
    assert second.map is first.map, "An unchanged grid was retained twice"
