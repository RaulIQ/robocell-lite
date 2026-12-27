"""Partial occupancy from synthetic measurements only."""

from math import pi

import pytest
from hamcrest import assert_that, equal_to, same_instance

from robocell_lite.contracts import Grid, Optics, Point, Pose, Ray, Scan, Stamp
from robocell_lite.mapping import Coverage, integrate, reset


def strip() -> Coverage:
    return reset(Grid(Point(-1, -0.5), 6, 1, 0.5), Optics(pi, 0.75, 2.25, 1))


def scan(time: float, pose: Pose, *rays: Ray) -> Scan:
    return Scan(Stamp(time, time + 0.2, pose), rays)


def test_a_hit_leaves_the_blind_zone_and_shadow_unknown() -> None:
    view = integrate(
        strip(),
        scan(0.7, Pose(-0.75, -0.2, 0), Ray(0, 1.75, "hit")),
    )
    assert_that(
        view()["map"]()["cells"],
        equal_to((-1, -1, 0, 0, 100, -1)),
        "The map did not preserve the blind zone and shadow",
    )


@pytest.mark.parametrize("ray", [Ray(0, 0.75, "blind"), Ray(0, 0, "invalid")])
def test_unusable_rays_cannot_reveal_free_space(ray: Ray) -> None:
    view = integrate(strip(), scan(1.2, Pose(-0.9, -0.2, 0), ray))
    assert_that(
        view()["map"]()["cells"],
        equal_to((-1,) * 6),
        "The unusable ray did not leave the grid unknown",
    )


def test_a_miss_does_not_invent_an_obstacle_at_maximum_range() -> None:
    view = integrate(
        strip(),
        scan(0, Pose(-0.75, -0.2, 0), Ray(0, 2.25, "miss")),
    )
    assert_that(
        view()["map"]()["cells"],
        equal_to((-1, -1, 0, 0, 0, -1)),
        "The miss did not stop at its range boundary",
    )


def test_a_hit_at_minimum_range_marks_only_its_endpoint() -> None:
    view = integrate(
        strip(),
        scan(0, Pose(1.75, -0.2, pi), Ray(0, 0.75, "hit")),
    )
    assert_that(
        view()["map"]()["cells"],
        equal_to((-1, -1, -1, -1, 100, -1)),
        "The hit did not mark only its endpoint",
    )


def test_a_mounted_sensor_clips_both_edges_of_a_translated_grid() -> None:
    area = reset(Grid(Point(-1.3, 0.2), 3, 1, 0.1), Optics(pi, 0.2, 6, 1))
    view = integrate(
        area,
        scan(0, Pose(1, 0.23, pi / 2), Ray(pi / 2, 6, "hit")),
    )
    assert_that(
        view()["map"]()["cells"],
        equal_to((0, 0, 0)),
        "The sensor did not clip its ray to the grid",
    )


@pytest.mark.parametrize(("y", "expected"), [(0, (0, 0)), (1, (-1, -1))])
def test_rays_along_the_map_edge_use_half_open_bounds(
    y: float, expected: tuple[int, int]
) -> None:
    area = reset(Grid(Point(0, 0), 2, 1, 1), Optics(pi, 0, 4, 1))
    view = integrate(area, scan(0, Pose(2, y, pi), Ray(0, 4, "miss")))
    assert_that(
        view()["map"]()["cells"],
        equal_to(expected),
        "The ray did not respect the half-open map bounds",
    )


def test_a_corner_crossing_does_not_reveal_side_cells() -> None:
    area = reset(Grid(Point(0, 0), 3, 3, 1), Optics(pi, 0, 4, 1))
    view = integrate(
        area,
        scan(0, Pose(2.5, 0.5, 3 * pi / 4), Ray(0, 4, "miss")),
    )
    assert_that(
        view()["map"]()["cells"],
        equal_to((-1, -1, 0, -1, 0, -1, 0, -1, -1)),
        "The diagonal did not leave side cells unknown",
    )


def test_a_second_viewpoint_extends_only_the_visible_corridor() -> None:
    area = reset(Grid(Point(0, 0), 4, 2, 1), Optics(pi, 0, 5, 2))
    first = integrate(
        area,
        scan(0, Pose(0.5, 0.5, 0), Ray(0, 1, "hit"), Ray(pi / 4, 1.5, "hit")),
    )
    second = integrate(first, scan(1, Pose(2.1, 0.5, 0), Ray(0, 5, "miss")))
    assert_that(
        (first()["map"]()["cells"], second()["map"]()["cells"]),
        equal_to(
            (
                (0, 100, -1, -1, -1, 100, -1, -1),
                (0, 100, 0, 0, -1, 100, -1, -1),
            )
        ),
        "The second view did not extend the map independently",
    )


def test_static_hits_survive_other_free_rays() -> None:
    first = integrate(strip(), scan(0, Pose(-0.75, -0.2, 0), Ray(0, 1, "hit")))
    second = integrate(
        first,
        scan(1, Pose(-0.75, -0.4, 0), Ray(0, 2.25, "miss")),
    )
    assert_that(
        second()["map"]()["cells"][2],
        equal_to(100),
        "The static obstacle did not survive the later ray",
    )


@pytest.mark.parametrize("time", [0.2, 0.5])
def test_an_old_capture_cannot_update_the_map(time: float) -> None:
    view = integrate(strip(), scan(0.5, Pose(0, -0.2, 0), Ray(0, 1, "hit")))
    with pytest.raises(ValueError, match="capture"):
        integrate(view, scan(time, Pose(0, -0.2, 0), Ray(0, 2, "hit")))


def test_reset_discards_all_evidence_and_capture_times() -> None:
    view = integrate(strip(), scan(1, Pose(-1, -0.2, 0), Ray(0, 1, "hit")))
    restarted = reset(view()["map"]()["grid"], view()["optics"])
    assert_that(
        integrate(
            restarted,
            scan(0, Pose(0, -0.2, 0), Ray(0, 0, "invalid")),
        )()["map"]()["cells"],
        equal_to((-1,) * 6),
        "Reset did not discard all map evidence",
    )


@pytest.mark.parametrize("distance", [0.7, 2.26, float("nan")])
def test_out_of_range_hits_cannot_enter_the_map(distance: float) -> None:
    with pytest.raises(ValueError, match="range"):
        integrate(strip(), scan(0.2, Pose(0, -0.2, 0), Ray(0, distance, "hit")))


def test_a_decimal_hit_stays_on_its_boundary_after_translation() -> None:
    area = reset(Grid(Point(100, 0), 5, 1, 0.1), Optics(pi, 0, 0.2, 1))
    view = integrate(area, scan(0, Pose(100.1, 0.05, 0), Ray(0, 0.2, "hit")))
    assert_that(
        view()["map"]()["cells"],
        equal_to((-1, 0, 0, 100, -1)),
        "The translated hit did not land on the decimal edge",
    )


def test_repeated_evidence_reuses_the_existing_snapshot() -> None:
    first = integrate(strip(), scan(0, Pose(-1, -0.2, 0), Ray(0, 1, "hit")))
    second = integrate(first, scan(1, Pose(-1, -0.2, 0), Ray(0, 1, "hit")))
    assert_that(
        second()["map"],
        same_instance(first()["map"]),
        "The unchanged grid was not reused",
    )


def test_snapshot_edits_cannot_overwrite_the_capture_time() -> None:
    view = integrate(strip(), scan(0.7, Pose(-1, -0.2, 0), Ray(0, 1, "hit")))
    snapshot = view()
    snapshot["captured"] = 1.3
    assert_that(
        view()["captured"],
        equal_to(0.7),
        "The original capture time was not preserved",
    )
