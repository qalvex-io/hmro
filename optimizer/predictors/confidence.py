"""Confidence-aware predictor wrapper."""

from __future__ import annotations

import logging
from collections import deque

import numpy as np

from .base import BasePredictor

logger = logging.getLogger(__name__)

DEFAULT_CONFIDENCE_THRESHOLD = 0.3
DEFAULT_ERROR_HISTORY_SIZE = 20
DEFAULT_FALLBACK_VALUE = 50.0


class ConfidencePredictor(BasePredictor):
    """Wrapper that adds confidence scoring to any predictor.

    Tracks prediction errors and provides confidence score.
    Falls back to default value when confidence is too low.
    """

    def __init__(
        self,
        predictor: BasePredictor,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        error_history_size: int = DEFAULT_ERROR_HISTORY_SIZE,
        fallback_value: float = DEFAULT_FALLBACK_VALUE,
    ):
        self._predictor = predictor
        self._confidence_threshold = confidence_threshold
        self._error_history: deque[float] = deque(maxlen=error_history_size)
        self._fallback_value = fallback_value
        self._last_predictions: np.ndarray | None = None
        self._is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train underlying predictor."""
        self._predictor.fit(X, y)
        self._is_fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict with confidence check and fallback."""
        if not self._is_fitted:
            return np.full(len(X), self._fallback_value)

        confidence = self.get_confidence()

        if confidence < self._confidence_threshold:
            logger.debug(f"Low confidence ({confidence:.2f}), using fallback")
            return np.full(len(X), self._fallback_value)

        predictions = self._predictor.predict(X)
        self._last_predictions = predictions
        return predictions

    def update_error(self, actual: float) -> None:
        """Update error history with actual value."""
        if self._last_predictions is not None and len(self._last_predictions) > 0:
            error = abs(actual - self._last_predictions[0])
            self._error_history.append(error)

    def get_confidence(self) -> float:
        """Calculate confidence score based on recent errors."""
        mean_error = np.mean(list(self._error_history))
        max_error = 50.0
        confidence = 1.0 - (mean_error / max_error)
        return max(0.0, min(1.0, confidence))
