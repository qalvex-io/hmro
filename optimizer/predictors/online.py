"""Online predictor with incremental learning."""

from abc import ABC, abstractmethod
from typing import Any


class OnlinePredictor(ABC):
    """Base class for online/incremental learning predictors.

    Unlike batch predictors, online predictors update their model
    with each new observation without retraining from scratch.
    """

    @abstractmethod
    def learn_one(self, x: dict[str, float], y: float) -> None:
        """Update model with a single observation.

        Args:
            x: Feature dictionary
            y: Target value
        """
        pass

    @abstractmethod
    def predict_one(self, x: dict[str, float]) -> float:
        """Predict for a single observation.

        Args:
            x: Feature dictionary

        Returns:
            Predicted value
        """
        pass

    def learn_many(self, X: list[dict[str, float]], y: list[float]) -> None:
        """Update model with multiple observations.

        Args:
            X: List of feature dictionaries
            y: List of target values
        """
        for xi, yi in zip(X, y):
            self.learn_one(xi, yi)

    @abstractmethod
    def get_params(self) -> dict[str, Any]:
        """Get model parameters."""
        pass


class RunningMeanPredictor(OnlinePredictor):
    """Simple predictor using exponential moving average.

    Good baseline for comparison with more complex online models.
    """

    def __init__(self, alpha: float = 0.3):
        """Initialize predictor.

        Args:
            alpha: Smoothing factor (0 < alpha <= 1).
                   Higher values give more weight to recent observations.
        """
        self.alpha = alpha
        self._mean: float | None = None
        self._count = 0

    def learn_one(self, x: dict[str, float], y: float) -> None:
        """Update running mean with new observation."""
        if self._mean is None:
            self._mean = y
        else:
            self._mean = self.alpha * y + (1 - self.alpha) * self._mean
        self._count += 1

    def predict_one(self, x: dict[str, float]) -> float:
        """Predict using current mean."""
        if self._mean is None:
            return 50.0  # Default to middle of range
        return self._mean

    def get_params(self) -> dict[str, Any]:
        """Get current parameters."""
        return {
            "alpha": self.alpha,
            "mean": self._mean,
            "count": self._count,
        }
