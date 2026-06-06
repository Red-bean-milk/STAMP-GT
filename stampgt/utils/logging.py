"""Metric aggregation and filesystem helpers."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path


class MetricTracker:
    """Aggregate weighted scalar metrics."""

    def __init__(self) -> None:
        self.total = defaultdict(float)
        self.count = defaultdict(int)

    def update(self, name: str, value: float, n: int = 1) -> None:
        """Update."""

        self.total[name] += value * n
        self.count[name] += n

    def average(self, name: str) -> float:
        """Average."""

        if self.count[name] == 0:
            return 0.0
        return self.total[name] / self.count[name]

    def summary(self) -> dict[str, float]:
        """Summary."""

        return {name: self.average(name) for name in sorted(self.total)}


def ensure_dir(path: str | Path) -> Path:
    """Ensure dir."""

    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory
