"""Tests for Ensemble predictor."""

import numpy as np

from optimizer.predictors.ensemble import EnsemblePredictor
from tests.conftest import MockPredictor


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

    def test_create_default_with_random_state(self):
        """Same random_state should give same results."""
        np.random.seed(42)
        X = np.random.rand(20, 5) * 80 + 10
        y = np.random.rand(20) * 80 + 10

        # Two ensembles with same seed
        e1 = EnsemblePredictor.create_default(random_state=123)
        e2 = EnsemblePredictor.create_default(random_state=123)

        e1.fit(X, y)
        e2.fit(X, y)

        r1 = e1.predict(X[:3])
        r2 = e2.predict(X[:3])

        np.testing.assert_array_almost_equal(r1, r2)
