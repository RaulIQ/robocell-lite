"""Gymnasium entry point for the headless recovery experiment."""

import gymnasium as gym
from robocell_bench.environment import Recovery as Task

from robocell_lite.recovery import Bend


def Recovery() -> Task:
    """Run the shared recovery task on the headless corner."""
    return Task(Bend())


gym.register(
    "RoboCellLite-Recovery-v0", entry_point="robocell_lite.environment:Recovery"
)
