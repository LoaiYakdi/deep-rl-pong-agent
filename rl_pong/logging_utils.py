from __future__ import annotations

import csv
import os
from typing import Dict, Iterable, Optional


class MetricLogger:
    """Persistent CSV-based metric logger with exponential smoothing."""

    def __init__(
        self,
        log_dir: str,
        csv_filename: str = "metrics.csv",
        smoothing: float = 0.95,
    ) -> None:
        if not (0.0 <= smoothing < 1.0):
            raise ValueError("smoothing must be in [0, 1)")

        self.log_dir = log_dir
        self.csv_path = os.path.join(log_dir, csv_filename)
        os.makedirs(log_dir, exist_ok=True)

        self.smoothing = smoothing
        self._smoothed: Dict[str, float] = {}

        self._file = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._writer: Optional[csv.DictWriter] = None

    def _ensure_writer(self, fieldnames: Iterable[str]) -> None:
        if self._writer is None:
            fieldnames = ["episode"] + list(fieldnames)
            self._writer = csv.DictWriter(self._file, fieldnames=fieldnames)
            self._writer.writeheader()

    def log(self, episode: int, metrics: Dict[str, float]) -> Dict[str, float]:
        """Log metrics for an episode and return their smoothed values."""

        self._ensure_writer(metrics.keys())
        row = {"episode": episode}
        for key, value in metrics.items():
            row[key] = value
            prev = self._smoothed.get(key, value)
            smoothed = self.smoothing * prev + (1 - self.smoothing) * value
            self._smoothed[key] = smoothed

        assert self._writer is not None
        self._writer.writerow(row)
        self._file.flush()

        return {key: self._smoothed[key] for key in metrics.keys()}

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()

    def __enter__(self) -> "MetricLogger":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
