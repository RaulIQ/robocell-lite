"""Public observations drive tracking, search and safe motion."""

from hamcrest import assert_that, equal_to

from examples.predictive.control import Pursuit
from robocell_lite import contracts as c


def view(time: float, *ids: str, cell: int = 0, yaw: float = 0) -> c.Observation:
    pose = c.Pose(0, 0, yaw)
    frame = c.Frame(
        c.Stamp(time, time, pose),
        tuple(c.Detection(tag, c.Point(1 + time, 0)) for tag in ids),
    )
    grid = c.Grid(c.Point(-1, -1), 40, 20, 0.1)
    cells = [0] * 800
    cells[412] = cell
    return c.Observation(time, pose, c.Map(grid, tuple(cells)), c.Samples((frame,), ()))


def test_another_id_cannot_restart_following() -> None:
    policy = Pursuit("wait")
    policy.reset()
    policy.step(view(0, "blue"))
    decision = policy.step(view(0.1, "red"))
    assert_that(
        decision,
        equal_to(c.Action(c.Command(0, 0), c.Diagnostics("Wait", "blue"))),
        "Other ID restarted tracking",
    )


def test_no_delivery_does_not_trigger_loss() -> None:
    policy = Pursuit("predictive")
    policy.reset()
    first = view(0, "blue")
    policy.step(first)
    decision = policy.step(
        c.Observation(0.1, first()["pose"], first()["map"], c.Samples((), ()))
    )
    assert_that(
        decision()["diagnostics"]()["mode"], equal_to("Follow"), "No frame caused loss"
    )


def test_clearance_includes_the_braking_distance() -> None:
    policy = Pursuit("cv")
    policy.reset()
    action = policy.step(view(0.1, "blue", cell=100))
    assert_that(
        action()["command"]()["linear"], equal_to(0), "Motion approached the wall"
    )


def test_unknown_forward_cells_cannot_support_motion() -> None:
    policy = Pursuit("predictive")
    policy.reset()
    action = policy.step(view(0.1, "blue", cell=-1))
    assert_that(
        action()["command"]()["linear"], equal_to(0), "Motion entered unknown space"
    )


def test_wait_stops_until_reacquisition() -> None:
    policy = Pursuit("wait")
    policy.reset()
    commands = [
        policy.step(obs)()["command"]()["linear"]
        for obs in (view(0, "blue"), view(0.1, "blue"), view(0.2), view(0.3, "blue"))
    ]
    assert_that(
        commands, equal_to([0, 0.22, 0, 0.22]), "Waiting did not end on detection"
    )


def test_cv_does_not_turn_back_to_an_overtaken_sighting() -> None:
    policy = Pursuit("cv")
    policy.reset()
    policy.step(view(0, "blue"))
    policy.step(view(0.1, "blue"))
    observed = view(2)
    action = policy.step(
        c.Observation(2, c.Pose(1.8, 0, 0), observed()["map"], observed()["samples"])
    )
    assert_that(
        action()["command"]()["angular"], equal_to(0), "CV aimed behind the robot"
    )


def fork(variant: str) -> tuple[c.Action, ...]:
    policy = Pursuit(variant)
    policy.reset()
    policy.step(view(0, "blue"))
    policy.step(view(0.1, "blue"))
    grid = c.Map(
        c.Grid(c.Point(-0.95, -3.05), 51, 61, 0.1),
        tuple(
            100 if x == 20 or (abs(y) == 10 and x <= 0) else 0
            for y in range(-30, 31)
            for x in range(-20, 31)
        ),
    )
    missed = view(0.2)
    return tuple(
        policy.step(c.Observation(time, c.Pose(0, 0, yaw), grid, missed()["samples"]))
        for time, yaw in ((0.2, 0), (6.7, 6.3), (6.8, 6.3))
    ) + (policy.step(view(6.9, "blue")),)


def test_the_fork_scan_cannot_restart_without_a_new_loss() -> None:
    modes = [a()["diagnostics"]()["mode"] for a in fork("predictive")]
    assert_that(
        modes,
        equal_to(["Scan", "Wait", "Wait", "Follow"]),
        "The full revolution did not end the scan",
    )


def test_the_fork_stops_motion_but_keeps_cv_evidence() -> None:
    action = fork("cv")[0]()
    assert_that(
        (action["command"], len(action["diagnostics"]()["predictions"])),
        equal_to((c.Command(0, 1), 1)),
        "Fork response discarded CV or advanced",
    )
