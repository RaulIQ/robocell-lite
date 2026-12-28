"""Deterministic per-scene and per-issue results."""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import final

from examples.predictive.evaluation import Row


@final
@dataclass(frozen=True, slots=True)
class Table:
    """Keep sparse outcomes blank and refuse replacement."""

    _path: Path

    def __call__(self, rows: list[Row]) -> None:
        """Write one row per measurement."""
        columns = dict.fromkeys(key for row in rows for key in row)
        with self._path.open("x", encoding="utf-8", newline="") as stream:
            table = csv.DictWriter(stream, fieldnames=columns)
            table.writeheader()
            table.writerows(rows)
