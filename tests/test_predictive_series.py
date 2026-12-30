import json
from hashlib import file_digest, sha256
from pathlib import Path

import robocell_core
from hamcrest import assert_that, calling, equal_to, raises

import robocell_lite
from examples.predictive.series import Batch, _Inputs


def test_a_batch_cannot_replace_existing_evidence(tmp_path: Path) -> None:
    assert_that(
        calling(Batch(tmp_path, "dev")),
        raises(FileExistsError),
        "A batch did not refuse an existing directory",
    )


def test_a_chain_preserves_the_second_observation_stream(tmp_path: Path) -> None:
    root = tmp_path / "chain"
    Batch(root, "chain")()
    assert_that(
        (root / "two_lead1" / "own" / "scenes.csv").exists(),
        equal_to(True),
        "The second loss did not have an independent replay",
    )


def test_a_trace_identifies_both_installed_simulator_packages(tmp_path: Path) -> None:
    sources = {}
    for package in (robocell_core, robocell_lite):
        root = Path(package.__file__).parent
        for path in root.glob("**/*.py"):
            with path.open("rb") as stream:
                name = f"{package.__name__}/{path.relative_to(root).as_posix()}"
                sources[name] = file_digest(stream, "sha256").hexdigest()
    assert_that(
        _Inputs(tmp_path)(())()["simulator"],
        equal_to(sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()),
        "The trace did not identify both installed simulator packages",
    )
