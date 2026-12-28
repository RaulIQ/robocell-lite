"""Run paired forecasting and pursuit experiments in RoboCell Lite."""

from argparse import ArgumentParser
from pathlib import Path

from examples.predictive.series import Batch


def main() -> None:
    """Select a preregistered split and a new destination."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "split", choices=("dev", "holdout", "chain", "three", "four")
    )
    args = parser.parse_args()
    Batch(args.output, args.split)()


if __name__ == "__main__":
    main()
