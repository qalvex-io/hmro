"""Tests for online predictors."""

import numpy as np

from optimizer.predictors import HybridPredictor, RiverPredictor, RunningMeanPredictor


class TestRunningMeanPredictor:
    def test_learn_and_predict(self):
        predictor = RunningMeanPredictor(alpha=1.0)
        predictor.learn_one({"cpu": 50}, 80.0)

        result = predictor.predict_one({"cpu": 50})
        assert result == 80.0

    def test_exponential_smoothing(self):
        predictor = RunningMeanPredictor(alpha=0.5)
        predictor.learn_one({}, 100.0)
        predictor.learn_one({}, 0.0)

        # With alpha=0.5: new_mean = 0.5 * 0 + 0.5 * 100 = 50
        assert predictor.predict_one({}) == 50.0

    def test_default_prediction(self):
        predictor = RunningMeanPredictor()
        result = predictor.predict_one({})
        assert result == 50.0


class TestRiverPredictor:
    def test_learn_and_predict(self):
        predictor = RiverPredictor(learning_rate=0.001)

        for _ in range(50):
            predictor.learn_one({"cpu": 0.8}, 0.9)

        prediction = predictor.predict_one({"cpu": 0.8})
        assert prediction != 50.0  # Should have learned something

    def test_default_prediction(self):
        predictor = RiverPredictor()
        result = predictor.predict_one({"cpu": 50})
        assert result == 50.0

    def test_params(self):
        predictor = RiverPredictor(learning_rate=0.05)
        predictor.learn_one({"cpu": 50}, 60.0)

        params = predictor.get_params()
        assert params["learning_rate"] == 0.05
        assert params["count"] == 1


class MockPredictor:
    """Mock static predictor for testing."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), 50.0)


class TestHybridPredictor:
    def test_uses_base_predictor(self):
        base = MockPredictor()
        hybrid = HybridPredictor(base, correction_alpha=0.3)

        features = {f"t_{i}": 50.0 for i in range(5)}
        result = hybrid.predict_one(features)
        assert result == 50.0

    def test_learns_correction(self):
        base = MockPredictor()
        hybrid = HybridPredictor(base, correction_alpha=1.0)

        features = {f"t_{i}": 50.0 for i in range(5)}
        hybrid.learn_one(features, 60.0)  # Error = 60 - 50 = 10

        result = hybrid.predict_one(features)
        assert result == 60.0  # 50 + 10 correction

    def test_params(self):
        base = MockPredictor()
        hybrid = HybridPredictor(base, correction_alpha=0.5)
        hybrid.learn_one({f"t_{i}": 50.0 for i in range(5)}, 70.0)

        params = hybrid.get_params()
        assert params["count"] == 1
        assert params["last_error"] == 20.0
