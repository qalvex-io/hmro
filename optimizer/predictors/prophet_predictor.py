"""Prophet-based time series predictor."""

import logging

import numpy as np
import pandas as pd

from .base import BasePredictor

logger = logging.getLogger(__name__)

try:
    from prophet import Prophet

    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False


class ProphetPredictor(BasePredictor):
    """Prophet predictor for time series with seasonality."""

    def __init__(self, seasonality: str = "daily"):
        """Initialize Prophet predictor.

        Args:
            seasonality: Type of seasonality ('daily', 'weekly', 'none')
        """
        self.seasonality = seasonality
        self._model = None
        self._last_ds = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train Prophet on time series data."""
        if not PROPHET_AVAILABLE:
            logger.warning("Prophet not available")
            return

        if len(y) < 10:
            logger.warning("Not enough data for Prophet")
            return

        df = pd.DataFrame(
            {
                "ds": pd.date_range(start="2025-01-01", periods=len(y), freq="h"),
                "y": y,
            }
        )

        try:
            self._model = Prophet(
                daily_seasonality=(self.seasonality == "daily"),
                weekly_seasonality=(self.seasonality == "weekly"),
                yearly_seasonality=False,
            )
            self._model.fit(df)
            self._last_ds = df["ds"].iloc[-1]
        except Exception as e:
            logger.error(f"Prophet fit failed: {e}")
            self._model = None

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Forecast next values."""
        if self._model is None:
            return np.full(len(X), 50.0)

        steps = len(X)
        return self.forecast(steps)

    def forecast(self, steps: int = 1) -> np.ndarray:
        """Forecast specified number of steps ahead."""
        if self._model is None:
            return np.full(steps, 50.0)

        future = pd.DataFrame(
            {
                "ds": pd.date_range(
                    start=self._last_ds + pd.Timedelta(hours=1),
                    periods=steps,
                    freq="h",
                )
            }
        )

        forecast_df = self._model.predict(future)
        return np.array(forecast_df["yhat"].values)
