"""Anomaly detection for metrics."""

import logging
from dataclasses import dataclass
from enum import Enum

import numpy as np

logger = logging.getLogger(__name__)


class AnomalyType(Enum):
    """Type of detected anomaly."""

    SPIKE = "spike"
    DROP = "drop"
    SUSTAINED_HIGH = "sustained_high"
    SUSTAINED_LOW = "sustained_low"


@dataclass
class Anomaly:
    """Detected anomaly."""

    type: AnomalyType
    value: float
    threshold: float
    index: int


class AnomalyDetector:
    """Detect anomalies in metrics using statistical methods."""

    def __init__(self, std_threshold: float = 2.0, sustained_window: int = 5):
        """Initialize detector.

        Args:
            std_threshold: Number of std deviations for spike/drop detection.
            sustained_window: Window size for sustained anomaly detection.
        """
        self.std_threshold = std_threshold
        self.sustained_window = sustained_window

    def detect(self, values: list[float]) -> list[Anomaly]:
        """Detect anomalies in values."""
        if len(values) < 3:
            return []

        anomalies = []
        arr = np.array(values)
        mean = float(np.mean(arr))
        std = float(np.std(arr))

        if std < 0.001:
            return []

        upper = mean + self.std_threshold * std
        lower = mean - self.std_threshold * std

        # Detect spikes and drops
        for i, v in enumerate(values):
            if v > upper:
                anomalies.append(Anomaly(AnomalyType.SPIKE, v, upper, i))
            elif v < lower:
                anomalies.append(Anomaly(AnomalyType.DROP, v, lower, i))

        # Detect sustained high/low
        if len(values) >= self.sustained_window:
            anomalies.extend(self._detect_sustained(values, mean))

        return anomalies

    def _detect_sustained(self, values: list[float], mean: float) -> list[Anomaly]:
        """Detect sustained high or low periods."""
        anomalies = []
        high_threshold = mean * 1.3  # 30% above mean
        low_threshold = mean * 0.7  # 30% below mean

        for i in range(len(values) - self.sustained_window + 1):
            window = values[i : i + self.sustained_window]

            if all(v > high_threshold for v in window):
                anomalies.append(
                    Anomaly(AnomalyType.SUSTAINED_HIGH, float(np.mean(window)), high_threshold, i)
                )
            elif all(v < low_threshold for v in window):
                anomalies.append(
                    Anomaly(AnomalyType.SUSTAINED_LOW, float(np.mean(window)), low_threshold, i)
                )

        return anomalies
