"""ML-based optimizer using load prediction."""

import logging
from typing import Dict, Any, List, Optional
import numpy as np

from optimizer.config import (
    MIN_REPLICAS, MAX_REPLICAS,
    DEFAULT_CPU_UPPER, DEFAULT_CPU_LOWER,
    DEFAULT_WINDOW_SIZE, MIN_TRAINING_SAMPLES
)
from optimizer.predictors import RandomForestPredictor

logger = logging.getLogger(__name__)


class MLOptimizer:
    """Optimizer that uses ML to predict future load."""

    def __init__(
        self,
        predictor=None,
        cpu_upper: float = DEFAULT_CPU_UPPER,
        cpu_lower: float = DEFAULT_CPU_LOWER,
        min_replicas: int = MIN_REPLICAS,
        max_replicas: int = MAX_REPLICAS,
        window_size: int = DEFAULT_WINDOW_SIZE
    ):
        self.predictor = predictor or RandomForestPredictor()
        self.cpu_upper = cpu_upper
        self.cpu_lower = cpu_lower
        self.min_replicas = min_replicas
        self.max_replicas = max_replicas
        self.window_size = window_size
        self._history: List[float] = []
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

    def predict_next(self) -> Optional[float]:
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

    def decide(self, current_replicas: int) -> Dict[str, Any]:
        """Make scaling decision based on prediction."""
        predicted = self.predict_next()

        if predicted is None:
            return {"action": "no_action", "replicas": current_replicas}

        if predicted > self.cpu_upper:
            new = min(current_replicas + 1, self.max_replicas)
            if new > current_replicas:
                return {
                    "action": "scale_up",
                    "replicas": new,
                    "reason": "predicted_high",
                    "predicted_cpu": predicted
                }

        if predicted < self.cpu_lower:
            new = max(current_replicas - 1, self.min_replicas)
            if new < current_replicas:
                return {
                    "action": "scale_down",
                    "replicas": new,
                    "reason": "predicted_low",
                    "predicted_cpu": predicted
                }

        return {
            "action": "no_action",
            "replicas": current_replicas,
            "predicted_cpu": predicted
        }
