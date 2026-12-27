"""Decision interface for independent Lite controllers."""

from typing import Protocol

from robocell_lite.v2.view import Report, View

Decision = tuple[float, float] | Report


class Policy(Protocol):
    """A velocity policy with optional v1 scientific diagnostics."""

    def reset(self) -> None:
        """Start a fresh trial."""
        ...

    def step(self, view: View) -> Decision:
        """Request a velocity from a single public observation."""
        ...
