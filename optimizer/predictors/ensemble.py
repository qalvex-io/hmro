"""Ensemble predictor combining multiple models."""

from __future__ import annotations

import logging

import numpy as np

from optimizer.config import (
    DEFAULT_RANDOM_STATE,
    ENSEMBLE_WEIGHT_ARIMA,
    ENSEMBLE_WEIGHT_LINEAR,
    ENSEMBLE_WEIGHT_LSTM,
    ENSEMBLE_WEIGHT_RF,
)

from .base import BasePredictor

logger = logging.getLogger(__name__)


class EnsemblePredictor(BasePredictor):
    """Combines predictions from multiple models using weighted average."""

    def __init__(
        self,
        predictors: list[BasePredictor] | None = None,
        weights: list[float] | None = None,
    ):
        self.predictors = predictors or []
        self._weights = weights
        self._is_fitted = False

    def add_predictor(self, predictor: BasePredictor, weight: float = 1.0) -> None:
        """Add a predictor to the ensemble."""
        self.predictors.append(predictor)
        if self._weights is None:
            self._weights = []
        self._weights.append(weight)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train all predictors."""
        if not self.predictors:
            logger.warning("No predictors in ensemble")
            return

        for predictor in self.predictors:
            predictor.fit(X, y)

        # Default to equal weights
        if self._weights is None:
            self._weights = [1.0] * len(self.predictors)

        self._is_fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using weighted average."""
        if not self._is_fitted:
            return np.full(len(X), 50.0)

        preds = []
        for predictor in self.predictors:
            pred = predictor.predict(X)
            preds.append(pred)

        pred_array = np.array(preds)
        weights = np.array(self._weights)
        weights = weights / weights.sum()

        return np.average(pred_array, axis=0, weights=weights)

    @classmethod
    def create_default(
        cls, random_state: int | None = DEFAULT_RANDOM_STATE
    ) -> EnsemblePredictor:
        """Create ensemble with default predictors."""
        from .arima import ARIMAPredictor
        from .linear import LinearPredictor
        from .lstm import PYTORCH_AVAILABLE, LSTMPredictor
        from .random_forest import RandomForestPredictor

        ensemble = cls()
        ensemble.add_predictor(LinearPredictor(), weight=ENSEMBLE_WEIGHT_LINEAR)
        ensemble.add_predictor(
            RandomForestPredictor(random_state=random_state), weight=ENSEMBLE_WEIGHT_RF
        )
        ensemble.add_predictor(ARIMAPredictor(), weight=ENSEMBLE_WEIGHT_ARIMA)

        if PYTORCH_AVAILABLE:
            ensemble.add_predictor(
                LSTMPredictor(random_state=random_state), weight=ENSEMBLE_WEIGHT_LSTM
            )

        return ensemble
