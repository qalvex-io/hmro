"""Tests for Ensemble predictor."""

import numpy as np

from optimizer.predictors.base import BasePredictor
from optimizer.predictors.ensemble import EnsemblePredictor


class MockPredictor(BasePredictor):
    """Simple mock predictor for testing."""

    def __init__(self, value: float = 50.0):
        self.value = value
        self.fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.value)


class TestEnsemblePredictor:
    """Test ensemble predictor."""

    def test_init_empty(self):
        """Should initialize with empty predictors."""
        ensemble = EnsemblePredictor()
        assert len(ensemble.predictors) == 0

    def test_add_predictor(self):
        """Should add predictors with weights."""
        ensemble = EnsemblePredictor()
        ensemble.add_predictor(MockPredictor(30.0), weight=2.0)
        ensemble.add_predictor(MockPredictor(70.0), weight=1.0)
        assert len(ensemble.predictors) == 2

    def test_fit_all_predictors(self):
        """Should fit all predictors."""
        p1 = MockPredictor(30.0)
        p2 = MockPredictor(70.0)
        ensemble = EnsemblePredictor(predictors=[p1, p2])

        X = np.array([[1, 2], [3, 4]])
        y = np.array([10, 20])
        ensemble.fit(X, y)

        assert p1.fitted
        assert p2.fitted

    def test_weighted_average(self):
        """Should compute weighted average of predictions."""
        p1 = MockPredictor(30.0)
        p2 = MockPredictor(70.0)
        ensemble = EnsemblePredictor(predictors=[p1, p2], weights=[1.0, 1.0])

        ensemble.fit(np.zeros((2, 2)), np.zeros(2))

        result = ensemble.predict(np.array([[0]]))
        assert result[0] == 50.0
