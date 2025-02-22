"""ML-based optimizer using load prediction."""

import logging
from typing import Any

import numpy as np

from optimizer.config import DEFAULT_WINDOW_SIZE, MIN_TRAINING_SAMPLES
from optimizer.predictors import RandomForestPredictor

from .base import BaseOptimizer

logger = logging.getLogger(__name__)


class MLOptimizer(BaseOptimizer):
    """Optimizer that uses ML to predict future load."""

    def __init__(
        self,
        predictor=None,
        window_size: int = DEFAULT_WINDOW_SIZE,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.predictor = predictor or RandomForestPredictor()
        self.window_size = window_size
        self._history: list[float] = []
        self._is_trained = False

    def update(self, cpu_usage: float) -> None:
        """Add new metric to history."""
        self._history.append(cpu_usage)

    def train(self) -> bool:
        """Train predictor on collected history."""
        if len(self._history) < self.window_size + MIN_TRAINING_SAMPLES:
            logger.warning("Not enough data for training")
            return False

        X, y = self._create_features()
        self.predictor.fit(X, y)
        self._is_trained = True
        return True

    def _create_features(self):
        """Create sliding window features."""
        X, y = [], []
        data = np.array(self._history)
        for i in range(self.window_size, len(data)):
            X.append(data[i - self.window_size:i])
            y.append(data[i])
        return np.array(X), np.array(y)

    def predict_next(self) -> float | None:
        """Predict next CPU value."""
        if not self._is_trained:
            logger.debug("Predictor not trained yet")
            return None
        if len(self._history) < self.window_size:
            logger.debug(f"Not enough history: {len(self._history)} < {self.window_size}")
            return None

        X = np.array(self._history[-self.window_size:]).reshape(1, -1)
        prediction = float(self.predictor.predict(X)[0])
        logger.debug(f"Predicted CPU: {prediction:.1f}%")
        return prediction

    def decide(self, current_replicas: int) -> dict[str, Any]:
        """Make scaling decision based on prediction."""
        predicted = self.predict_next()

        if predicted is None:
            return self._no_action(current_replicas)

        if predicted > self.cpu_upper:
            result = self._try_scale_up(current_replicas, "predicted_high")
            if result:
                result["predicted_cpu"] = predicted
                return result

        if predicted < self.cpu_lower:
            result = self._try_scale_down(current_replicas, "predicted_low")
            if result:
                result["predicted_cpu"] = predicted
                return result

        result = self._no_action(current_replicas)
        result["predicted_cpu"] = predicted
        return result
