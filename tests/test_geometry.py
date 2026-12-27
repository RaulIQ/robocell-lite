"""Analytic fixtures for frames, grid boundaries and closed wall segments."""

from math import atan, hypot, inf, nextafter, pi

import pytest
from hamcrest import assert_that, equal_to

from robocell_lite import geometry
from robocell_lite.contracts import Grid, Point, Pose, Wall
from robocell_lite.geometry import cell, center, distance, local, world


def test_a_mount_rotates_with_its_parent() -> None:
    pose = world(Pose(-1.3, 0.5, pi / 2), Pose(0.7, -0.2, -0.6))
    assert_that(
        (pose()["x"], pose()["y"], pose()["yaw"]),
        equal_to(pytest.approx((-1.1, 1.2, pi / 2 - 0.6))),
        "The mount did not rotate with the parent",
    )


def test_inverse_transform_restores_the_local_pose() -> None:
    parent = Pose(0.3, -1.7, 2.8)
    pose = local(parent, world(parent, Pose(-2.1, 0.7, 2.3)))
    assert_that(
        (pose()["x"], pose()["y"], pose()["yaw"]),
        equal_to(pytest.approx((-2.1, 0.7, 2.3))),
        "The inverse transform did not restore the local pose",
    )


def test_cell_centers_round_trip_with_a_translated_origin() -> None:
    grid = Grid(Point(-1.72, -0.42), 23, 7, 0.13)
    indices = [(x, y) for y in range(grid()["height"]) for x in range(grid()["width"])]
    assert_that(
        [cell(grid, center(grid, *pair)) for pair in indices],
        equal_to(indices),
        "Cell centers did not map back to their cells",
    )


def test_cell_center_uses_half_a_resolution_of_offset() -> None:
    assert_that(
        center(Grid(Point(-2, -1), 5, 6, 0.25), 3, 4),
        equal_to(Point(-1.125, 0.125)),
        "The center did not account for the translated origin",
    )


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        (Point(-2, -1), (0, 0)),
        (Point(-1.75, -0.25), (1, 3)),
        (Point(nextafter(-0.75, -inf), nextafter(0.5, -inf)), (4, 5)),
    ],
)
def test_edges_belong_to_the_cell_on_their_positive_side(
    point: Point, expected: tuple[int, int]
) -> None:
    assert_that(
        cell(Grid(Point(-2, -1), 5, 6, 0.25), point),
        equal_to(expected),
        "The boundary did not belong to the positive side",
    )


@pytest.mark.parametrize(
    "point",
    [Point(-2.01, 0), Point(-1, -1.01), Point(-0.75, 0), Point(-2, 0.5)],
)
def test_outside_points_cannot_wrap_into_the_grid(point: Point) -> None:
    with pytest.raises(IndexError, match="outside"):
        cell(Grid(Point(-2, -1), 5, 6, 0.25), point)


@pytest.mark.parametrize(("column", "row"), [(-1, 0), (0, -1), (5, 3), (3, 6)])
def test_invalid_indices_have_no_cell_center(column: int, row: int) -> None:
    with pytest.raises(IndexError, match="outside"):
        center(Grid(Point(-2, -1), 5, 6, 0.25), column, row)


@pytest.mark.parametrize(
    ("point", "expected"),
    [(Point(-1, -3), 5), (Point(3, -2), 3), (Point(9, 1), 2)],
)
def test_distance_includes_both_endpoints(
    point: Point,
    expected: float,
) -> None:
    assert_that(
        distance(point, Wall(Point(2, 1), Point(7, 1))),
        equal_to(pytest.approx(expected)),
        "Distance did not stop at the wall endpoints",
    )


@pytest.mark.parametrize(
    "walls",
    [
        (),
        (Wall(Point(1, 0.1), Point(2, 0.1)),),
        (Wall(Point(-2, 0), Point(-1, 0)),),
        (Wall(Point(-1, -1), Point(-1, 1)),),
        (Wall(Point(1.00001, -1), Point(1.00001, 1)),),
    ],
)
def test_clear_rays_dont_report_a_hit(walls: tuple[Wall, ...]) -> None:
    assert_that(
        geometry.cast(Point(0, 0), 0, 1, walls),
        equal_to(inf),
        "The ray did not stay clear of all walls",
    )


def test_wall_order_does_not_change_the_closest_intersection() -> None:
    walls = (Wall(Point(3, 2), Point(3, -2)), Wall(Point(1, -1), Point(1, 1)))
    origin = Point(-0.4, 0)
    assert_that(
        [geometry.cast(origin, 0, 5, order) for order in (walls, walls[::-1])],
        equal_to([1.4, 1.4]),
        "The nearest hit was not independent of wall order",
    )


def test_a_ray_hits_a_shared_corner_at_maximum_range() -> None:
    corner = Point(1, 1)
    walls = (Wall(Point(1, 2), corner), Wall(corner, Point(2, 1)))
    assert_that(
        geometry.cast(Point(0, 0), pi / 4, 2**0.5, walls),
        equal_to(pytest.approx(2**0.5)),
        "The ray did not hit the corner at maximum range",
    )


def test_grazing_incidence_preserves_the_intersection() -> None:
    wall = Wall(Point(1, 1e-10), Point(3, 1e-10))
    assert_that(
        geometry.cast(Point(0, 0), atan(5e-11), 4, (wall,)),
        equal_to(pytest.approx(hypot(2, 1e-10))),
        "The shallow ray did not intersect the wall",
    )


@pytest.mark.parametrize(
    ("origin", "expected"), [(0, 1), (1, 0), (1.3, 0), (2, 0), (2.01, inf)]
)
def test_collinear_segments_return_the_start_of_overlap(
    origin: float, expected: float
) -> None:
    wall = Wall(Point(0, 2), Point(0, 1))
    assert_that(
        geometry.cast(Point(0, origin), pi / 2, 3, (wall,)),
        equal_to(expected),
        "The collinear ray did not report the first overlap",
    )


@pytest.mark.parametrize(
    ("origin", "expected"), [(-1e-10, 1e-10), (0, 0), (1e-10, inf)]
)
def test_the_ray_origin_is_inclusive_but_walls_behind_it_are_ignored(
    origin: float, expected: float
) -> None:
    wall = Wall(Point(0, -1), Point(0, 1))
    assert_that(
        geometry.cast(Point(origin, 0), 0, 3, (wall,)),
        equal_to(expected),
        "The ray did not distinguish its origin from points behind it",
    )


def test_a_decimal_grid_edge_is_included_in_the_next_cell() -> None:
    grid = Grid(Point(-1.3, -0.5), 10, 8, 0.1)
    assert_that(
        cell(grid, Point(-1.2, -0.4)),
        equal_to((1, 1)),
        "The translated decimal edge did not enter the next cell",
    )


def test_decimal_edge_does_not_round_down_to_the_preceding_cell() -> None:
    grid = Grid(Point(0, 0), 9, 8, 0.1)
    assert_that(
        cell(grid, Point(0.3, 0.7)),
        equal_to((3, 7)),
        "The decimal edge did not enter the next cell",
    )


def test_an_oblique_ray_starting_on_a_wall_hits_it_immediately() -> None:
    wall = Wall(Point(-1, -1), Point(3, 3))
    assert_that(
        geometry.cast(Point(0, 0), 2, 4, (wall,)),
        equal_to(0),
        "The ray did not hit the wall at its origin",
    )


@pytest.mark.parametrize(
    ("offset", "expected"), [(-1e-10, 1e-10), (0, 0), (1e-10, inf)]
)
def test_a_slanted_wall_at_the_ray_origin_survives_roundoff(
    offset: float, expected: float
) -> None:
    wall = Wall(Point(-1, -1), Point(2, 1))
    hit = geometry.cast(Point(-0.7 + offset, -0.8), 0, 4, (wall,))
    assert_that(
        hit,
        equal_to(pytest.approx(expected, abs=1e-15)),
        "The slanted wall did not retain the expected hit distance",
    )


@pytest.mark.parametrize("shift", [10, -31, 120, -500, 3000])
@pytest.mark.parametrize(
    ("angle", "offset", "expected"),
    [
        (0, -1e-10, 1e-10),
        (0, 0, 0),
        (0, 1e-10, inf),
        (atan(2 / 3), -1e-10, inf),
        (atan(2 / 3), 0, 0),
        (atan(2 / 3), 1e-10, inf),
    ],
)
def test_translating_the_world_preserves_hits_near_a_wall(
    shift: int, angle: float, offset: float, expected: float
) -> None:
    wall = Wall(Point(shift - 1, shift - 1), Point(shift + 2, shift + 1))
    hit = geometry.cast(
        Point(shift - 0.7 + offset, shift - 0.8),
        angle,
        4,
        (wall,),
    )
    assert_that(
        hit,
        equal_to(pytest.approx(expected, rel=0.01, abs=0)),
        "Translation did not preserve the near-wall intersection",
    )


@pytest.mark.parametrize(("x", "expected"), [(10.4, 0.3), (10.4 + 1e-10, inf)])
def test_translating_the_range_boundary_preserves_the_cutoff(
    x: float, expected: float
) -> None:
    wall = Wall(Point(x, -1), Point(x, 1))
    assert_that(
        geometry.cast(Point(10.1, 0), 0, 0.3, (wall,)),
        equal_to(expected),
        "The translated ray did not respect the range limit",
    )


def test_reversing_a_wall_preserves_zero_in_the_trace() -> None:
    start, end = Point(0, -1.7), Point(0, 0.9)
    hits = [
        geometry.cast(Point(0, 0), 0, 3.2, (wall,))
        for wall in (Wall(start, end), Wall(end, start))
    ]
    assert_that(
        [repr(hit) for hit in hits],
        equal_to(["0.0", "0.0"]),
        "The hit at the origin did not serialize as positive zero",
    )
