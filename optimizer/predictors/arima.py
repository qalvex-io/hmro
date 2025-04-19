"""ARIMA time series predictor."""

import logging

import numpy as np
from statsmodels.tsa.arima.model import ARIMA

from .base import BasePredictor

logger = logging.getLogger(__name__)


class ARIMAPredictor(BasePredictor):
    """ARIMA predictor for time series forecasting.

    Uses statsmodels ARIMA(p,d,q) model for short-term load prediction.
    """

    def __init__(self, order: tuple[int, int, int] = (2, 1, 2)):
        """Initialize ARIMA predictor.

        Args:
            order: (p, d, q) parameters for ARIMA model.
                p = autoregressive terms
                d = differencing order
                q = moving average terms
        """
        self.order = order
        self._model = None
        self._fitted = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train ARIMA on time series data.

        Note: For ARIMA, we use y directly as a 1D time series.
        X is ignored since ARIMA only uses past values.
        """
        if len(y) < 10:
            logger.warning("Not enough data for ARIMA (need at least 10 points)")
            return

        try:
            self._model = ARIMA(y, order=self.order)
            self._fitted = self._model.fit()
        except Exception as e:
            logger.error(f"ARIMA fit failed: {e}")
            self._fitted = None

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Forecast next values.

        Args:
            X: Input array (shape determines how many steps to forecast)

        Returns:
            Array of predictions
        """
        if self._fitted is None:
            return np.full(len(X), 50.0)

        steps = len(X)
        forecast = self._fitted.forecast(steps=steps)
        return np.array(forecast)

    def forecast(self, steps: int = 1) -> np.ndarray:
        """Forecast specified number of steps ahead."""
        if self._fitted is None:
            return np.full(steps, 50.0)
        return np.array(self._fitted.forecast(steps=steps))
