"""Trend analysis for metrics."""

import logging
from dataclasses import dataclass
from enum import Enum

import numpy as np
from sklearn.linear_model import LinearRegression

logger = logging.getLogger(__name__)


class TrendDirection(Enum):
    """Direction of trend."""

    INCREASING = "increasing"
    DECREASING = "decreasing"
    STABLE = "stable"


@dataclass
class TrendResult:
    """Result of trend analysis."""

    direction: TrendDirection
    slope: float
    confidence: float
    predicted_next: float


class TrendAnalyzer:
    """Analyze trends in time series data."""

    def __init__(self, stability_threshold: float = 0.5):
        """Initialize analyzer.

        Args:
            stability_threshold: Slope threshold below which trend is stable.
        """
        self.stability_threshold = stability_threshold

    def analyze(self, values: list[float]) -> TrendResult | None:
        """Analyze trend in values."""
        if len(values) < 3:
            return None

        X = np.arange(len(values)).reshape(-1, 1)
        y = np.array(values)

        model = LinearRegression()
        model.fit(X, y)

        slope = float(model.coef_[0])
        score = float(model.score(X, y))
        predicted = float(model.predict([[len(values)]])[0])

        if abs(slope) < self.stability_threshold:
            direction = TrendDirection.STABLE
        elif slope > 0:
            direction = TrendDirection.INCREASING
        else:
            direction = TrendDirection.DECREASING

        return TrendResult(
            direction=direction,
            slope=slope,
            confidence=max(0.0, score),
            predicted_next=predicted,
        )

    def get_moving_average(self, values: list[float], window: int = 5) -> list[float]:
        """Calculate moving average."""
        if len(values) < window:
            return values

        result = []
        for i in range(len(values) - window + 1):
            avg = sum(values[i : i + window]) / window
            result.append(avg)

        return result
