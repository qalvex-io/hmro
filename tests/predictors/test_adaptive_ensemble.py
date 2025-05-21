"""Tests for AdaptiveEnsemblePredictor."""

import numpy as np

from optimizer.predictors import AdaptiveEnsemblePredictor, WorkloadType
from optimizer.predictors.adaptive_ensemble import WEIGHT_PROFILES


class TestAdaptiveEnsemblePredictor:
    """Tests for AdaptiveEnsemblePredictor."""

    def test_fit_and_predict(self):
        """Test basic fit and predict."""
        predictor = AdaptiveEnsemblePredictor()

        X = np.random.rand(50, 5) * 100
        y = np.random.rand(50) * 100

        predictor.fit(X, y)
        predictions = predictor.predict(X[:10])

        assert len(predictions) == 10
        assert all(p >= 0 for p in predictions)

    def test_predict_without_fit(self):
        """Test predict returns default without fit."""
        predictor = AdaptiveEnsemblePredictor()
        X = np.random.rand(5, 5)

        predictions = predictor.predict(X)

        assert len(predictions) == 5
        assert all(p == 50.0 for p in predictions)

    def test_update_classifier(self):
        """Test classifier updates with new values."""
        predictor = AdaptiveEnsemblePredictor(classifier_window=10)

        X = np.random.rand(30, 5) * 50
        y = np.random.rand(30) * 50

        predictor.fit(X, y)

        # Update with stable values
        for _ in range(15):
            predictor.update(50.0)

        # Should not raise
        predictor.predict(X[:1])

    def test_adapts_to_spiky_workload(self):
        """Test weights adapt to spiky pattern."""
        predictor = AdaptiveEnsemblePredictor(classifier_window=10)

        X = np.random.rand(30, 5) * 50
        y = np.random.rand(30) * 50

        predictor.fit(X, y)

        # Simulate spiky pattern (high variance)
        spiky_values = [10, 90, 20, 80, 15, 85, 25, 75, 10, 90, 20, 80]
        for val in spiky_values:
            predictor.update(val)

        # Should use spiky weights
        predictor.predict(X[:1])


class TestWeightProfiles:
    """Tests for weight profile configurations."""

    def test_stable_profile_exists(self):
        """Test stable profile exists."""
        assert WorkloadType.STABLE in WEIGHT_PROFILES
        profile = WEIGHT_PROFILES[WorkloadType.STABLE]
        assert "linear" in profile
        assert "rf" in profile
        assert "arima" in profile

    def test_spiky_profile_exists(self):
        """Test spiky profile exists."""
        assert WorkloadType.SPIKY in WEIGHT_PROFILES
        profile = WEIGHT_PROFILES[WorkloadType.SPIKY]
        assert "linear" in profile
        assert "rf" in profile

    def test_stable_favors_linear(self):
        """Stable workload should favor linear predictor."""
        profile = WEIGHT_PROFILES[WorkloadType.STABLE]
        assert profile["linear"] >= profile["arima"]
        assert profile["linear"] >= profile["lstm"]

    def test_spiky_favors_rf(self):
        """Spiky workload should favor RF predictor."""
        profile = WEIGHT_PROFILES[WorkloadType.SPIKY]
        assert profile["rf"] >= profile["linear"]

    def test_trending_profile_exists(self):
        """Test trending profile exists."""
        assert WorkloadType.TRENDING in WEIGHT_PROFILES
        profile = WEIGHT_PROFILES[WorkloadType.TRENDING]
        assert "linear" in profile
        assert "arima" in profile

    def test_seasonal_profile_exists(self):
        """Test seasonal profile exists."""
        assert WorkloadType.SEASONAL in WEIGHT_PROFILES
        profile = WEIGHT_PROFILES[WorkloadType.SEASONAL]
        assert "arima" in profile
        assert "lstm" in profile

    def test_trending_favors_arima(self):
        """Trending workload should favor ARIMA."""
        profile = WEIGHT_PROFILES[WorkloadType.TRENDING]
        assert profile["arima"] >= profile["linear"]
        assert profile["arima"] >= profile["rf"]

    def test_seasonal_favors_arima_lstm(self):
        """Seasonal workload should favor ARIMA and LSTM."""
        profile = WEIGHT_PROFILES[WorkloadType.SEASONAL]
        assert profile["arima"] >= profile["linear"]
        assert profile["lstm"] >= profile["linear"]


class TestGetCurrentProfile:
    """Tests for get_current_profile method."""

    def test_returns_unknown_when_not_fitted(self):
        """Should return unknown type when not fitted."""
        predictor = AdaptiveEnsemblePredictor()
        result = predictor.get_current_profile()

        assert result["type"] == "unknown"
        assert result["weights"] == {}

    def test_returns_profile_after_fit(self):
        """Should return profile info after fitting."""
        predictor = AdaptiveEnsemblePredictor()

        X = np.random.rand(30, 5) * 50
        y = np.random.rand(30) * 50

        predictor.fit(X, y)
        predictor.predict(X[:1])  # trigger classification

        result = predictor.get_current_profile()

        assert result["type"] in ["stable", "spiky", "trending", "seasonal"]
        assert "weights" in result
        assert "profile" in result
