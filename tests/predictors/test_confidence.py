"""Tests for confidence-aware predictors."""

import numpy as np

from optimizer.predictors import ConfidenceEnsemble, ConfidencePredictor, LinearPredictor


class TestConfidencePredictor:
    """Tests for ConfidencePredictor."""

    def test_fit_and_predict(self):
        """Test basic fit and predict."""
        base = LinearPredictor()
        predictor = ConfidencePredictor(base)

        X = np.random.rand(50, 5) * 100
        y = np.random.rand(50) * 100

        predictor.fit(X, y)
        predictions = predictor.predict(X[:10])

        assert len(predictions) == 10

    def test_predict_without_fit_returns_fallback(self):
        """Test predict returns fallback without fit."""
        base = LinearPredictor()
        predictor = ConfidencePredictor(base, fallback_value=42.0)

        X = np.random.rand(5, 5)
        predictions = predictor.predict(X)

        assert len(predictions) == 5
        assert all(p == 42.0 for p in predictions)

    def test_confidence_with_errors(self):
        """Test confidence calculation with error history."""
        base = LinearPredictor()
        predictor = ConfidencePredictor(base)

        # Add some errors to history
        for _ in range(10):
            predictor._error_history.append(5.0)

        confidence = predictor.get_confidence()
        assert 0 <= confidence <= 1
        assert confidence > 0.8  # Low error = high confidence

    def test_confidence_decreases_with_high_errors(self):
        """Test confidence decreases with high errors."""
        base = LinearPredictor()
        predictor = ConfidencePredictor(base)

        # Simulate high errors
        for _ in range(10):
            predictor._error_history.append(40.0)

        confidence = predictor.get_confidence()
        assert confidence < 0.3

    def test_fallback_on_low_confidence(self):
        """Test fallback when confidence is low."""
        base = LinearPredictor()
        predictor = ConfidencePredictor(
            base, confidence_threshold=0.5, fallback_value=99.0
        )

        X = np.random.rand(50, 5) * 100
        y = np.random.rand(50) * 100
        predictor.fit(X, y)

        # Force low confidence
        for _ in range(20):
            predictor._error_history.append(45.0)

        predictions = predictor.predict(X[:5])
        assert all(p == 99.0 for p in predictions)

    def test_confidence_cold_start(self):
        """Test confidence when no error history exists."""
        base = LinearPredictor()
        predictor = ConfidencePredictor(base)

        # No errors added - cold start scenario
        confidence = predictor.get_confidence()

        # Should return neutral confidence
        assert confidence == 0.5


class TestConfidenceEnsemble:
    """Tests for ConfidenceEnsemble."""

    def test_add_predictor(self):
        """Test adding predictors."""
        ensemble = ConfidenceEnsemble()
        ensemble.add_predictor(LinearPredictor())

        assert len(ensemble._predictors) == 1

    def test_fit_and_predict(self):
        """Test basic fit and predict."""
        ensemble = ConfidenceEnsemble()
        ensemble.add_predictor(LinearPredictor())

        X = np.random.rand(50, 5) * 100
        y = np.random.rand(50) * 100

        ensemble.fit(X, y)
        predictions = ensemble.predict(X[:10])

        assert len(predictions) == 10

    def test_multiple_predictors(self):
        """Test ensemble with multiple predictors."""
        ensemble = ConfidenceEnsemble()
        ensemble.add_predictor(LinearPredictor())
        ensemble.add_predictor(LinearPredictor())

        X = np.random.rand(50, 5) * 100
        y = np.random.rand(50) * 100
        ensemble.fit(X, y)

        predictions = ensemble.predict(X[:5])
        assert len(predictions) == 5

    def test_empty_ensemble_fallback(self):
        """Test empty ensemble returns fallback."""
        ensemble = ConfidenceEnsemble()

        X = np.random.rand(5, 5)
        predictions = ensemble.predict(X)

        assert len(predictions) == 5
