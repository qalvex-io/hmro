"""Linear regression predictor."""

import numpy as np
from sklearn.linear_model import LinearRegression

from .base import BasePredictor


class LinearPredictor(BasePredictor):
    """Linear regression for load prediction."""

    def __init__(self):
        self.model = LinearRegression()

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
