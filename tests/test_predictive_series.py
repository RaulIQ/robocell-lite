from pathlib import Path

from hamcrest import assert_that, calling, equal_to, raises

from examples.predictive.series import Batch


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
