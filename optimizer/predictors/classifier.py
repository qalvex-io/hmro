"""Workload classifier for predictor selection."""

import logging
from enum import Enum

import numpy as np

logger = logging.getLogger(__name__)


class WorkloadType(Enum):
    """Types of workload patterns."""

    STABLE = "stable"
    SPIKY = "spiky"
    TRENDING = "trending"
    SEASONAL = "seasonal"


class WorkloadClassifier:
    """Classifies workload patterns to select appropriate predictor."""

    def __init__(self, window_size: int = 20):
        self.window_size = window_size
        self._history: list[float] = []

    def add_sample(self, value: float) -> None:
        """Add a sample to history."""
        self._history.append(value)
        if len(self._history) > self.window_size * 2:
            self._history = self._history[-self.window_size * 2 :]

    def classify(self) -> WorkloadType:
        """Classify current workload pattern."""
        if len(self._history) < self.window_size:
            return WorkloadType.STABLE

        recent = np.array(self._history[-self.window_size :])
        std = np.std(recent)
        mean = np.mean(recent)

        # High variance = spiky
        cv = std / mean if mean > 0 else 0
        if cv > 0.3:
            return WorkloadType.SPIKY

        # Check for trend
        first_half = np.mean(recent[: len(recent) // 2])
        second_half = np.mean(recent[len(recent) // 2 :])
        if abs(second_half - first_half) > std:
            return WorkloadType.TRENDING

        return WorkloadType.STABLE

    def get_stats(self) -> dict:
        """Get current workload statistics."""
        if not self._history:
            return {"mean": 0, "std": 0, "samples": 0}

        recent = np.array(self._history[-self.window_size :])
        return {
            "mean": float(np.mean(recent)),
            "std": float(np.std(recent)),
            "samples": len(self._history),
            "type": self.classify().value,
        }


# Window size config per workload type
WINDOW_SIZE_CONFIG: dict[WorkloadType, dict[str, int]] = {
    WorkloadType.STABLE: {"min": 8, "default": 10, "max": 15},
    WorkloadType.SPIKY: {"min": 3, "default": 5, "max": 7},
    WorkloadType.TRENDING: {"min": 5, "default": 7, "max": 10},
    WorkloadType.SEASONAL: {"min": 10, "default": 15, "max": 20},
}


class DynamicWindowSelector:
    """Selects window size based on workload pattern."""

    def __init__(self, classifier_window: int = 20):
        self._classifier = WorkloadClassifier(window_size=classifier_window)
        self._current_window: int = 5

    def add_sample(self, value: float) -> None:
        """Add sample and update window size."""
        self._classifier.add_sample(value)
        self._update_window()

    def _update_window(self) -> None:
        """Update window based on workload type."""
        workload_type = self._classifier.classify()
        config = WINDOW_SIZE_CONFIG[workload_type]
        self._current_window = config["default"]

    def get_window_size(self) -> int:
        """Get current window size."""
        return self._current_window
