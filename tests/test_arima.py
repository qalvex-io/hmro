"""Tests for ARIMA predictor."""

import numpy as np

from optimizer.predictors.arima import ARIMAPredictor


class TestARIMAPredictor:
    """Test ARIMA time series predictor."""

    def test_init_default_order(self):
        """Should use default ARIMA(2,1,2) order."""
        predictor = ARIMAPredictor()
        assert predictor.order == (2, 1, 2)

    def test_init_custom_order(self):
        """Should accept custom order."""
        predictor = ARIMAPredictor(order=(1, 0, 1))
        assert predictor.order == (1, 0, 1)

    def test_fit_insufficient_data(self):
        """Should handle insufficient data gracefully."""
        predictor = ARIMAPredictor()
        X = np.array([[1, 2, 3]])
        y = np.array([1, 2, 3])
        predictor.fit(X, y)
        assert predictor._fitted is None

    def test_predict_before_fit(self):
        """Should return default value before fitting."""
        predictor = ARIMAPredictor()
        X = np.array([[1, 2, 3, 4, 5]])
        result = predictor.predict(X)
        assert len(result) == 1
        assert result[0] == 50.0

    def test_fit_and_predict(self):
        """Should fit and predict on time series."""
        predictor = ARIMAPredictor(order=(1, 1, 0))
        y = np.array([10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32])
        X = np.zeros((len(y), 1))  # X not used by ARIMA
        predictor.fit(X, y)

        result = predictor.predict(np.array([[0]]))
        assert len(result) == 1
        # Should predict something close to the trend
        assert 25 < result[0] < 40

    def test_forecast(self):
        """Should forecast multiple steps."""
        predictor = ARIMAPredictor(order=(1, 1, 0))
        y = np.linspace(10, 50, 20)
        predictor.fit(np.zeros((len(y), 1)), y)

        result = predictor.forecast(steps=3)
        assert len(result) == 3

    def test_forecast_before_fit(self):
        """Should return default values if not fitted."""
        predictor = ARIMAPredictor()
        result = predictor.forecast(steps=5)
        assert len(result) == 5
        assert all(v == 50.0 for v in result)
