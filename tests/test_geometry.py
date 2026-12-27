"""Analytic fixtures for frames, grid boundaries and closed wall segments."""

from math import atan, hypot, inf, nextafter, pi

import pytest

from robocell_lite.contracts import Grid, Point, Pose, Wall
from robocell_lite.geometry import cast, cell, center, distance, local, world


def test_a_mount_rotates_with_its_parent():
    pose = world(Pose(-1.3, 0.5, pi / 2), Pose(0.7, -0.2, -0.6))
    assert (pose.x, pose.y, pose.yaw) == pytest.approx((-1.1, 1.2, pi / 2 - 0.6)), (
        "Parent rotation did not move the mount correctly"
    )


def test_inverse_transform_restores_the_local_pose():
    parent = Pose(0.3, -1.7, 2.8)
    pose = local(parent, world(parent, Pose(-2.1, 0.7, 2.3)))
    assert (pose.x, pose.y, pose.yaw) == pytest.approx((-2.1, 0.7, 2.3)), (
        "Relative pose changed during the round trip"
    )


def test_cell_centers_round_trip_with_a_translated_origin():
    grid = Grid(Point(-1.72, -0.42), 23, 7, 0.13)
    indices = [(x, y) for y in range(grid.height) for x in range(grid.width)]
    assert [cell(grid, center(grid, *pair)) for pair in indices] == indices, (
        "Cell centers mapped to other cells"
    )


def test_cell_center_uses_half_a_resolution_of_offset():
    assert center(Grid(Point(-2, -1), 5, 6, 0.25), 3, 4) == Point(-1.125, 0.125), (
        "Center did not respect translation and row order"
    )


@pytest.mark.parametrize(
    "point,expected",
    [
        (Point(-2, -1), (0, 0)),
        (Point(-1.75, -0.25), (1, 3)),
        (Point(nextafter(-0.75, -inf), nextafter(0.5, -inf)), (4, 5)),
    ],
)
def test_edges_belong_to_the_cell_on_their_positive_side(point, expected):
    assert cell(Grid(Point(-2, -1), 5, 6, 0.25), point) == expected, (
        "Boundary was assigned to the wrong cell"
    )


@pytest.mark.parametrize(
    "point", [Point(-2.01, 0), Point(-1, -1.01), Point(-0.75, 0), Point(-2, 0.5)]
)
def test_outside_points_cannot_wrap_into_the_grid(point):
    with pytest.raises(IndexError, match="outside"):
        cell(Grid(Point(-2, -1), 5, 6, 0.25), point)


@pytest.mark.parametrize("column,row", [(-1, 0), (0, -1), (5, 3), (3, 6)])
def test_invalid_indices_have_no_cell_center(column, row):
    with pytest.raises(IndexError, match="outside"):
        center(Grid(Point(-2, -1), 5, 6, 0.25), column, row)


@pytest.mark.parametrize(
    "point,expected", [(Point(-1, -3), 5), (Point(3, -2), 3), (Point(9, 1), 2)]
)
def test_distance_includes_both_endpoints(point, expected):
    assert distance(point, Wall(Point(2, 1), Point(7, 1))) == pytest.approx(expected), (
        "Distance was measured to an extension of the wall"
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
def test_clear_rays_dont_report_a_hit(walls):
    assert cast(Point(0, 0), 0, 1, walls) == inf, "A clear ray hit a wall"


def test_wall_order_does_not_change_the_closest_intersection():
    walls = (Wall(Point(3, 2), Point(3, -2)), Wall(Point(1, -1), Point(1, 1)))
    assert [cast(Point(-0.4, 0), 0, 5, order) for order in (walls, walls[::-1])] == (
        [1.4, 1.4]
    ), "A farther wall obscured the closest hit"


def test_a_ray_hits_a_shared_corner_at_maximum_range():
    corner = Point(1, 1)
    walls = (Wall(Point(1, 2), corner), Wall(corner, Point(2, 1)))
    assert cast(Point(0, 0), pi / 4, 2**0.5, walls) == pytest.approx(2**0.5), (
        "A corner at the range limit disappeared"
    )


def test_grazing_incidence_preserves_the_intersection():
    wall = Wall(Point(1, 1e-10), Point(3, 1e-10))
    assert cast(Point(0, 0), atan(5e-11), 4, (wall,)) == pytest.approx(
        hypot(2, 1e-10)
    ), "A shallow ray missed the wall"


@pytest.mark.parametrize(
    "origin,expected", [(0, 1), (1, 0), (1.3, 0), (2, 0), (2.01, inf)]
)
def test_collinear_segments_return_the_start_of_overlap(origin, expected):
    wall = Wall(Point(0, 2), Point(0, 1))
    assert cast(Point(0, origin), pi / 2, 3, (wall,)) == expected, (
        "A collinear segment returned the wrong distance"
    )


@pytest.mark.parametrize("origin,expected", [(-1e-10, 1e-10), (0, 0), (1e-10, inf)])
def test_the_ray_origin_is_inclusive_but_walls_behind_it_are_ignored(origin, expected):
    wall = Wall(Point(0, -1), Point(0, 1))
    assert cast(Point(origin, 0), 0, 3, (wall,)) == expected, (
        "Ray origin was misclassified near a wall"
    )


def test_a_decimal_grid_edge_is_included_in_the_next_cell():
    grid = Grid(Point(-1.3, -0.5), 10, 8, 0.1)
    assert cell(grid, Point(-1.2, -0.4)) == (1, 1), (
        "A decimal edge fell into the preceding cell"
    )


def test_decimal_edge_does_not_round_down_to_the_preceding_cell():
    grid = Grid(Point(0, 0), 9, 8, 0.1)
    assert cell(grid, Point(0.3, 0.7)) == (3, 7), "Decimal boundaries rounded down"


def test_an_oblique_ray_starting_on_a_wall_hits_it_immediately():
    wall = Wall(Point(-1, -1), Point(3, 3))
    assert cast(Point(0, 0), 2, 4, (wall,)) == 0, "A wall at the ray origin was missed"


@pytest.mark.parametrize("offset,expected", [(-1e-10, 1e-10), (0, 0), (1e-10, inf)])
def test_a_slanted_wall_at_the_ray_origin_survives_roundoff(offset, expected):
    wall = Wall(Point(-1, -1), Point(2, 1))
    hit = cast(Point(-0.7 + offset, -0.8), 0, 4, (wall,))
    assert hit == pytest.approx(expected, abs=1e-15), "Wall distance lost precision"


@pytest.mark.parametrize("shift", [10, -31, 120, -500, 3000])
@pytest.mark.parametrize(
    "angle,offset,expected",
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
    shift, angle, offset, expected
):
    wall = Wall(Point(shift - 1, shift - 1), Point(shift + 2, shift + 1))
    hit = cast(Point(shift - 0.7 + offset, shift - 0.8), angle, 4, (wall,))
    assert hit == pytest.approx(expected, rel=0.01, abs=0), (
        "Translation changed the hit"
    )


@pytest.mark.parametrize("x,expected", [(10.4, 0.3), (10.4 + 1e-10, inf)])
def test_translating_the_range_boundary_preserves_the_cutoff(x, expected):
    wall = Wall(Point(x, -1), Point(x, 1))
    assert cast(Point(10.1, 0), 0, 0.3, (wall,)) == expected, (
        "The translated range limit shifted"
    )
