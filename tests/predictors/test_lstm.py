"""Tests for LSTM predictor."""

import numpy as np
import pytest

from optimizer.config import LSTM_EPOCHS, LSTM_HIDDEN_SIZE, LSTM_NUM_LAYERS
from optimizer.predictors.lstm import PYTORCH_AVAILABLE, LSTMPredictor


@pytest.mark.skipif(not PYTORCH_AVAILABLE, reason="PyTorch not installed")
class TestLSTMPredictor:
    """Test LSTM time series predictor."""

    def test_init_defaults(self):
        """Should use default parameters."""
        predictor = LSTMPredictor()
        assert predictor.hidden_size == LSTM_HIDDEN_SIZE
        assert predictor.num_layers == LSTM_NUM_LAYERS
        assert predictor.epochs == LSTM_EPOCHS

    def test_init_custom(self):
        """Should accept custom parameters."""
        predictor = LSTMPredictor(hidden_size=64, num_layers=2, epochs=100)
        assert predictor.hidden_size == 64
        assert predictor.num_layers == 2
        assert predictor.epochs == 100

    def test_predict_before_fit(self):
        """Should return default value before fitting."""
        predictor = LSTMPredictor()
        X = np.array([[1, 2, 3, 4, 5]])
        result = predictor.predict(X)
        assert len(result) == 1
        assert result[0] == 50.0

    def test_fit_insufficient_data(self):
        """Should handle insufficient data."""
        predictor = LSTMPredictor()
        X = np.array([[1, 2, 3]])
        y = np.array([4])
        predictor.fit(X, y)
        assert predictor._model is None

    def test_fit_and_predict(self):
        """Should fit and predict."""
        predictor = LSTMPredictor(epochs=20, patience=3)
        X = np.random.rand(15, 5) * 80 + 10
        y = np.random.rand(15) * 80 + 10

        predictor.fit(X, y)
        result = predictor.predict(X[:3])

        assert len(result) == 3
        # Results should be in reasonable range
        assert all(0 <= v <= 100 for v in result)

    def test_normalization(self):
        """Should normalize and denormalize correctly."""
        predictor = LSTMPredictor(epochs=10)
        X = np.array([[50, 60, 70, 80, 90]] * 15)
        y = np.array([55, 65, 75, 85, 95] * 3)

        predictor.fit(X, y)
        result = predictor.predict(X[:2])

        # Should return values in original scale
        assert all(40 <= v <= 100 for v in result)

    def test_forecast(self):
        """Should forecast multiple steps."""
        predictor = LSTMPredictor(epochs=15)
        X = np.random.rand(20, 5) * 80 + 10
        y = np.random.rand(20) * 80 + 10

        predictor.fit(X, y)
        result = predictor.forecast(steps=3)

        assert len(result) == 3

    def test_forecast_before_fit(self):
        """Should return default values if not fitted."""
        predictor = LSTMPredictor()
        result = predictor.forecast(steps=5)
        assert len(result) == 5
        assert all(v == 50.0 for v in result)

    def test_early_stopping(self):
        """Should stop early when loss stops improving."""
        predictor = LSTMPredictor(epochs=100, patience=2)
        X = np.random.rand(15, 5)
        y = np.random.rand(15)

        predictor.fit(X, y)
        # Model should be trained (early stopping doesn't prevent training)
        assert predictor._model is not None

    def test_reproducibility_with_seed(self):
        """Same seed should produce same results."""
        np.random.seed(42)
        X = np.random.rand(15, 5) * 80 + 10
        y = np.random.rand(15) * 80 + 10

        # Train two predictors with same seed
        p1 = LSTMPredictor(epochs=10, random_state=123)
        p2 = LSTMPredictor(epochs=10, random_state=123)

        p1.fit(X, y)
        p2.fit(X, y)

        r1 = p1.predict(X[:3])
        r2 = p2.predict(X[:3])

        np.testing.assert_array_almost_equal(r1, r2)
