"""Keep third-party conventions confined to the environment entry point."""

import ast
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import final, override

from hamcrest import assert_that, equal_to


@final
@dataclass(frozen=True)
class Imports(ast.NodeVisitor):
    """Report imports that would pull the Gymnasium API into the core."""

    _forbidden = frozenset(
        {
            "gymnasium",
            "environment",
            "robocell_bench",
            "robocell_algorithms",
            "robocell_sim",
        }
    )
    _report: Callable[[str], None]

    @override
    def visit_Import(self, node: ast.Import) -> None:
        for name in node.names:
            if self._forbidden.intersection(name.name.split(".")):
                self._report(name.name)

    @override
    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        if self._forbidden.intersection(module.split(".")):
            self._report(module)
        for name in node.names:
            if name.name == "environment":
                self._report(name.name)


def test_only_the_gymnasium_entry_point_can_skip_eo() -> None:
    root = Path(__file__).resolve().parents[1]
    settings = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))
    assert_that(
        settings["tool"]["eo"],
        equal_to(
            {
                "paths": ["src/robocell_lite"],
                "exclude": ["src/robocell_lite/environment.py"],
            },
        ),
        "The EO audit did not match the implementation package",
    )


def test_the_core_cannot_import_the_external_interface() -> None:
    root = Path(__file__).resolve().parents[1]
    forbidden: list[str] = []
    audit = Imports(forbidden.append)
    for path in (root / "src").rglob("*.py"):
        if path != root / "src/robocell_lite/environment.py":
            audit.visit(ast.parse(path.read_text("utf-8")))
    assert_that(forbidden, equal_to([]), "The core did not stay independent")


def test_the_gym_adapter_uses_the_shared_recovery_task() -> None:
    root = Path(__file__).resolve().parents[1]
    adapter = (root / "src/robocell_lite/environment.py").read_text("utf-8")
    imports = []
    for node in ast.parse(adapter).body:
        match node:
            case ast.ImportFrom(module="robocell_bench.environment", names=names):
                imports.extend(name.name for name in names)
    assert_that(
        imports,
        equal_to(["Recovery"]),
        "The Gym adapter did not import the shared Recovery task",
    )
