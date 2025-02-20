"""Base predictor interface."""

from abc import ABC, abstractmethod

import numpy as np


class BasePredictor(ABC):
    """Abstract base class for load predictors."""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train the predictor."""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict values."""
        pass
