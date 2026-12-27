"""Private fixture checks that do not depend on a controller's decisions."""

from dataclasses import replace

from . import clock, collision, motion
from .contracts import Command, Scenario


def clearance(scenario: Scenario) -> None:
    """Reject overlapping spawns and target paths intersecting static walls."""
    scene, run = scenario.scene, scenario.run
    target = scene.target
    pose = target.pose
    zero = Command(0, 0)
    robot = motion.Motion(scene.robot.pose, zero, zero)
    stationary = motion.Motion(pose, zero, zero)
    if collision.sweep(scene, robot, stationary, run.step).contacts:
        raise ValueError("Invalid robot spawn touching a wall or target")
    route = replace(
        scene,
        robot=replace(scene.robot, radius=target.radius),
        target=replace(target, radius=0),
    )
    for tick in clock.reset(run, scenario.camera).ticks:
        if tick.finished:
            break
        move = motion.script(target, pose, tick.time)
        result = collision.sweep(route, move, stationary, run.step)
        if result.contacts:
            raise ValueError(
                f"Invalid target path touching a wall at {tick.time + result.elapsed:g} s"
            )
        pose = result.world.robot
