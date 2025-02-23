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
