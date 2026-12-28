"""Analytical corridors with one-cell footprints of their boundary walls."""

from dataclasses import dataclass
from math import hypot
from typing import final

from hamcrest import assert_that, close_to, empty, equal_to

from examples.predictive.geometry import predict
from robocell_lite.contracts import Forecast, Grid, Map, Point
from robocell_lite.geometry import cell


@final
@dataclass(frozen=True, slots=True)
class _Corridor:
    """A two metre wide entrance with a choice of open sides."""

    _exits: tuple[int, ...]

    def __call__(self) -> Map:
        return Map(
            Grid(Point(-2.05, -3.05), 51, 61, 0.1),
            tuple(
                100
                if x == 20 or (abs(y) == 10 and (x <= 0 or y not in self._exits))
                else 0
                for y in range(-30, 31)
                for x in range(-20, 31)
            ),
        )


def test_distance_accumulates_from_last_capture_through_a_left_bend() -> None:
    result, _ = predict(
        ((2, Point(-1, 0)), (3, Point(0, 0))),
        _Corridor((10,))(),
        (7,),
        geometric=True,
    )
    goal = result()["forecasts"][0]()["position"]()
    assert_that(
        hypot(goal["x"] - 1, goal["y"] - 2),
        close_to(0, 1e-10),
        "The distance after one second of turning was not preserved",
    )


def test_a_right_exit_cannot_be_confused_with_the_way_in() -> None:
    result, _ = predict(
        ((1, Point(-1, 0)), (2, Point(0, 0))),
        _Corridor((-10,))(),
        (5.7,),
        geometric=True,
    )
    assert_that(
        result()["forecasts"][0]()["position"]()["y"],
        close_to(-1.7, 1e-10),
        "The right exit was not followed",
    )


def test_a_known_fork_cannot_select_an_arbitrary_exit() -> None:
    _, state = predict(
        ((0, Point(-1, 0)), (1, Point(0, 0))),
        _Corridor((-10, 10))(),
        (6,),
        geometric=True,
    )
    assert_that(state, equal_to("fork"), "The two exits were not recognized")


def test_a_dead_end_cannot_have_a_forecast_past_its_wall() -> None:
    result, _ = predict(
        ((0, Point(-1, 0)), (1, Point(0, 0))),
        _Corridor(())(),
        (5,),
        geometric=True,
    )
    assert_that(result()["forecasts"], empty(), "The forecast did not stop")


def test_unknown_cells_cannot_confirm_a_passage() -> None:
    result, _ = predict(
        ((0, Point(-1, 0)), (1, Point(0, 0))),
        Map(Grid(Point(-1, -1), 40, 40, 0.1), (-1,) * 1600),
        (2,),
        geometric=True,
    )
    assert_that(result()["forecasts"], empty(), "The unknown path was not rejected")


def test_an_observed_reversal_changes_the_heading() -> None:
    result, _ = predict(
        ((0, Point(1, 0)), (1, Point(0, 0))),
        _Corridor((10,))(),
        (2,),
        geometric=True,
    )
    assert_that(
        result()["forecasts"],
        equal_to((Forecast(2, Point(-1, 0)),)),
        "The observed reversal was not respected",
    )


def test_cv_does_not_change_direction_at_a_visible_elbow() -> None:
    result, _ = predict(
        ((2, Point(-1, 0)), (3, Point(0, 0))),
        _Corridor((10,))(),
        (7,),
        geometric=False,
    )
    assert_that(
        result()["forecasts"],
        equal_to((Forecast(7, Point(4, 0)),)),
        "The reference was not linear",
    )


def test_an_elbow_does_not_move_with_a_subcell_capture_offset() -> None:
    result, _ = predict(
        ((2, Point(-0.94, 0)), (3, Point(0.06, 0))),
        _Corridor((10,))(),
        (7,),
        geometric=True,
    )
    assert_that(
        result()["path"][1]()["x"],
        close_to(1, 1e-10),
        "The wall midpoint did not stay fixed",
    )


def test_a_detection_beyond_grid_bounds_cannot_validate_a_route() -> None:
    result, _ = predict(
        ((2, Point(5, 0)), (3, Point(6, 0))),
        _Corridor((10,))(),
        (7,),
        geometric=True,
    )
    assert_that(
        result()["forecasts"],
        empty(),
        "An out-of-bounds track was not rejected",
    )


def test_an_unknown_strip_cannot_be_crossed_between_two_free_regions() -> None:
    corridor = _Corridor((10,))()
    cells = list(corridor()["cells"])
    cells[31 * 51 : 32 * 51] = [-1] * 51
    result, _ = predict(
        ((2, Point(-1, 0)), (3, Point(0, 0))),
        Map(corridor()["grid"], tuple(cells)),
        (7,),
        geometric=True,
    )
    assert_that(
        result()["forecasts"],
        empty(),
        "The unknown interval was not respected",
    )


def test_a_reversed_path_cannot_end_on_the_occupied_cell_boundary() -> None:
    grid = Grid(Point(-1.5, -3.5), 110, 80, 0.1)
    cells = tuple(100 if i % 110 == 25 else 0 for i in range(8800))
    result, _ = predict(
        ((0, Point(2.2, 0)), (1, Point(1.2, 0))),
        Map(grid, cells),
        (1.1,),
        geometric=True,
    )
    assert_that(
        cell(grid, result()["path"][-1])[0],
        equal_to(26),
        "The endpoint did not stay inside the last free cell",
    )
