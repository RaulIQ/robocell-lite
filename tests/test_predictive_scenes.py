"""Protect the pilot timing and the controlled changes to the inputs."""

from hamcrest import assert_that, equal_to

from examples.predictive.scenes import scenes
from robocell_lite import contracts as c


def test_the_slow_mask_ends_four_seconds_after_rotation_starts() -> None:
    run = scenes("dev")["w1.2_v0.20_lead1"]()["run"]()
    assert_that(
        run["experiment"]()["dropouts"],
        equal_to((c.Dropout(19, 24),)),
        "The mask did not preserve the agreed timing",
    )


def test_shifting_the_grid_cannot_change_the_physical_walls() -> None:
    cases = scenes("dev")
    assert_that(
        cases["w1.2_v0.20_lead0.5_plus"]()["scene"]()["walls"],
        equal_to(cases["w1.2_v0.20_clear"]()["scene"]()["walls"]),
        "The shifted grid did not preserve the walls",
    )


def test_the_late_bend_has_a_comparable_unmasked_run() -> None:
    cases = scenes("dev")
    assert_that(
        cases["late_lead1"]()["scene"],
        equal_to(cases["late_clear"]()["scene"]),
        "Late discovery did not preserve the unmasked geometry",
    )
