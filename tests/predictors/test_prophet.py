"""Tests for Prophet predictor."""

import numpy as np
import pytest

from optimizer.predictors.prophet_predictor import PROPHET_AVAILABLE, ProphetPredictor


class TestProphetPredictor:
    """Test Prophet time series predictor."""

    def test_init_default_seasonality(self):
        """Should use daily seasonality by default."""
        predictor = ProphetPredictor()
        assert predictor.seasonality == "daily"

    def test_init_custom_seasonality(self):
        """Should accept custom seasonality."""
        predictor = ProphetPredictor(seasonality="weekly")
        assert predictor.seasonality == "weekly"

    def test_predict_before_fit(self):
        """Should return default value before fitting."""
        predictor = ProphetPredictor()
        X = np.array([[1, 2, 3, 4, 5]])
        result = predictor.predict(X)
        assert len(result) == 1
        assert result[0] == 50.0

    def test_forecast_before_fit(self):
        """Should return default values if not fitted."""
        predictor = ProphetPredictor()
        result = predictor.forecast(steps=5)
        assert len(result) == 5
        assert all(v == 50.0 for v in result)

    @pytest.mark.skipif(not PROPHET_AVAILABLE, reason="Prophet not installed")
    def test_fit_and_predict(self):
        """Should fit and predict with Prophet."""
        predictor = ProphetPredictor(seasonality="none")
        y = np.linspace(20, 60, 30)
        X = np.zeros((len(y), 1))
        predictor.fit(X, y)

        result = predictor.predict(np.array([[0]]))
        assert len(result) == 1

    @pytest.mark.skipif(not PROPHET_AVAILABLE, reason="Prophet not installed")
    def test_forecast_multiple_steps(self):
        """Should forecast multiple steps."""
        predictor = ProphetPredictor()
        y = np.linspace(20, 60, 30)
        predictor.fit(np.zeros((len(y), 1)), y)

        result = predictor.forecast(steps=3)
        assert len(result) == 3

    def test_fit_insufficient_data(self):
        """Should handle insufficient data."""
        predictor = ProphetPredictor()
        y = np.array([1, 2, 3])
        predictor.fit(np.zeros((3, 1)), y)
        assert predictor._model is None
