"""Run the shared Recovery-v0 contract against Lite by default."""

import os
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING or pytest.importorskip("gymnasium"):
    from robocell_bench_checks.test_environment import TestRecovery

__all__ = ["TestRecovery"]


@pytest.fixture
def identifier() -> str:
    return os.environ.get(
        "RECOVERY_ID",
        "robocell_lite.environment:RoboCellLite-Recovery-v0",
    )
