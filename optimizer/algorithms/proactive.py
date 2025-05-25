"""Proactive optimizer using time series forecasting."""

import logging
from typing import Any

import numpy as np

from optimizer.predictors.adaptive_ensemble import AdaptiveEnsemblePredictor
from optimizer.predictors.arima import ARIMAPredictor
from optimizer.predictors.base import BasePredictor

from .base import BaseOptimizer

logger = logging.getLogger(__name__)


class ProactiveOptimizer(BaseOptimizer):
    """Optimizer that scales based on predicted future load."""

    def __init__(
        self,
        predictor: BasePredictor | None = None,
        forecast_steps: int = 3,
        min_history: int = 15,
        adaptive: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.adaptive = adaptive
        if predictor is not None:
            self.predictor = predictor
        elif adaptive:
            self.predictor = AdaptiveEnsemblePredictor()
        else:
            self.predictor = ARIMAPredictor()
        self.forecast_steps = forecast_steps
        self.min_history = min_history
        self._history: list[float] = []
        self._trained = False

    def update(self, cpu_usage: float) -> None:
        """Add CPU measurement to history."""
        self._history.append(cpu_usage)
        self._trained = False
        # Update adaptive ensemble classifier
        if self.adaptive and hasattr(self.predictor, "update"):
            self.predictor.update(cpu_usage)

    def _train_predictor(self) -> bool:
        """Train predictor on collected history."""
        if len(self._history) < self.min_history:
            return False
        y = np.array(self._history)
        X = np.zeros((len(y), 1))
        self.predictor.fit(X, y)
        self._trained = True
        return True

    def decide(self, current_replicas: int) -> dict[str, Any]:
        """Make scaling decision based on forecast."""
        if len(self._history) < self.min_history:
            return self._no_action(current_replicas, "insufficient_data")

        if not self._trained:
            self._train_predictor()

        # Forecast future load
        forecast = self.predictor.forecast(steps=self.forecast_steps)
        max_predicted = float(np.max(forecast))

        if max_predicted > self.cpu_upper:
            result = self._try_scale_up(current_replicas, "predicted_high")
            if result:
                result["forecast"] = forecast.tolist()
                return result

        min_predicted = float(np.min(forecast))
        if min_predicted < self.cpu_lower:
            result = self._try_scale_down(current_replicas, "predicted_low")
            if result:
                result["forecast"] = forecast.tolist()
                return result

        return self._no_action(current_replicas)
