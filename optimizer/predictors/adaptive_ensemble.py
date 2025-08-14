"""Adaptive ensemble that adjusts weights based on workload pattern."""

from __future__ import annotations

import logging

import numpy as np

from optimizer.config import DEFAULT_RANDOM_STATE

from .base import BasePredictor
from .classifier import WorkloadClassifier, WorkloadType
from .ensemble import EnsemblePredictor

logger = logging.getLogger(__name__)

# Weight profiles for different workload types
WEIGHT_PROFILES: dict[WorkloadType, dict[str, float]] = {
    WorkloadType.STABLE: {
        "linear": 2.0,
        "rf": 1.5,
        "arima": 0.5,
        "lstm": 0.3,
    },
    WorkloadType.SPIKY: {
        "linear": 0.5,
        "rf": 2.0,
        "arima": 1.5,
        "lstm": 0.5,
    },
    WorkloadType.TRENDING: {
        "linear": 1.0,
        "rf": 1.0,
        "arima": 2.0,
        "lstm": 1.0,
    },
    WorkloadType.SEASONAL: {
        "linear": 0.5,
        "rf": 1.0,
        "arima": 2.0,
        "lstm": 1.5,
    },
}


class AdaptiveEnsemblePredictor(BasePredictor):
    """Ensemble that adapts predictor weights based on workload pattern.

    Uses WorkloadClassifier to detect pattern (stable, spiky)
    and adjusts weights accordingly.
    """

    def __init__(
        self,
        classifier_window: int = 20,
        random_state: int | None = DEFAULT_RANDOM_STATE,
    ):
        self._ensemble: EnsemblePredictor | None = None
        self._classifier = WorkloadClassifier(window_size=classifier_window)
        self._predictor_names: list[str] = []
        self._current_type: WorkloadType = WorkloadType.STABLE
        self._is_fitted = False
        self._random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train ensemble and initialize classifier with training data."""
        self._ensemble = EnsemblePredictor.create_default(random_state=self._random_state)
        self._ensemble.fit(X, y)

        # Get predictor names for weight mapping
        self._predictor_names = []
        for p in self._ensemble.predictors:
            name = type(p).__name__.lower().replace("predictor", "")
            self._predictor_names.append(name)

        # Initialize classifier with training data
        for val in y[-self._classifier.window_size :]:
            self._classifier.add_sample(float(val))

        self._is_fitted = True
        logger.debug(f"AdaptiveEnsemble fitted with {len(self._predictor_names)} predictors")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict with adaptive weights based on current workload type."""
        if not self._is_fitted or self._ensemble is None:
            return np.full(len(X), 50.0)

        # Classify current workload
        self._current_type = self._classifier.classify()

        # Get weight profile for this workload type
        profile = WEIGHT_PROFILES.get(self._current_type, WEIGHT_PROFILES[WorkloadType.STABLE])

        # Map weights to predictors
        new_weights = []
        for name in self._predictor_names:
            weight = profile.get(name, 1.0)
            new_weights.append(weight)

        # Update ensemble weights
        self._ensemble._weights = new_weights

        logger.debug(f"Workload: {self._current_type.value}, weights: {dict(zip(self._predictor_names, new_weights, strict=True))}")

        return self._ensemble.predict(X)

    def update(self, actual_value: float) -> None:
        """Update classifier with new observation."""
        self._classifier.add_sample(actual_value)

    def forecast(self, steps: int = 1) -> np.ndarray:
        """Forecast future values using predictors that support it."""
        if not self._is_fitted or self._ensemble is None:
            return np.full(steps, 50.0)

        # Classify current workload and update weights
        self._current_type = self._classifier.classify()
        profile = WEIGHT_PROFILES.get(self._current_type, WEIGHT_PROFILES[WorkloadType.STABLE])

        # Collect forecasts from predictors that have forecast method
        forecasts = []
        weights = []

        for i, predictor in enumerate(self._ensemble.predictors):
            if hasattr(predictor, "forecast"):
                try:
                    fc = predictor.forecast(steps=steps)
                    forecasts.append(fc)
                    name = self._predictor_names[i]
                    weights.append(profile.get(name, 1.0))
                except Exception:
                    pass

        if not forecasts:
            return np.full(steps, 50.0)

        # Weighted average of forecasts
        forecasts_arr = np.array(forecasts)
        weights_arr = np.array(weights)
        weights_arr = weights_arr / weights_arr.sum()

        return np.average(forecasts_arr, axis=0, weights=weights_arr)

    def get_current_profile(self) -> dict:
        """Get current workload type and weights."""
        if not self._is_fitted:
            return {"type": "unknown", "weights": {}}

        profile = WEIGHT_PROFILES.get(self._current_type, {})
        return {
            "type": self._current_type.value,
            "weights": dict(zip(self._predictor_names, self._ensemble._weights or [], strict=False)),
            "profile": profile,
        }
