"""Protect the extensions of the masked two-bend route."""

import pytest
from hamcrest import assert_that, equal_to

from examples.predictive.extension import extension
from robocell_lite import contracts as c


@pytest.mark.parametrize(("count", "name"), ((3, "three"), (4, "four")))
def test_each_turn_loses_its_marker_one_second_early(count: int, name: str) -> None:
    inputs = extension(count)[name + "_lead1"]()
    assert_that(
        inputs["run"]()["experiment"]()["dropouts"],
        equal_to(tuple(c.Dropout(t - 1, t + 4) for t in (15, 31, 48, 64)[:count])),
        "An extension did not use independent five-second masks",
    )


@pytest.mark.parametrize(("count", "name"), ((3, "three"), (4, "four")))
def test_masks_cannot_change_the_private_route(count: int, name: str) -> None:
    cases = extension(count)
    assert_that(
        cases[name + "_lead1"]()["scene"],
        equal_to(cases[name + "_clear"]()["scene"]),
        "An extension did not preserve the control geometry",
    )
