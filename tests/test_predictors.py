"""Tests for ML predictors."""

import pytest
import numpy as np
from optimizer.predictors import LinearPredictor, RandomForestPredictor
from optimizer.predictors.metrics import mae, rmse


class TestLinearPredictor:
    def test_fit_predict(self):
        predictor = LinearPredictor()
        X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
        y = np.array([3, 5, 7, 9])

        predictor.fit(X, y)
        pred = predictor.predict(X)

        assert len(pred) == len(y)
        assert mae(y, pred) < 0.1


class TestRandomForestPredictor:
    def test_fit_predict(self):
        predictor = RandomForestPredictor(n_estimators=10)
        X = np.array([[1, 2], [2, 3], [3, 4], [4, 5], [5, 6]])
        y = np.array([3, 5, 7, 9, 11])

        predictor.fit(X, y)
        pred = predictor.predict(X)

        assert len(pred) == len(y)

    def test_caching(self):
        predictor = RandomForestPredictor(n_estimators=10, use_cache=True)
        X_train = np.array([[1, 2], [2, 3], [3, 4]])
        y_train = np.array([3, 5, 7])
        X_test = np.array([[4, 5]])

        predictor.fit(X_train, y_train)

        pred1 = predictor.predict(X_test)
        pred2 = predictor.predict(X_test)

        np.testing.assert_array_equal(pred1, pred2)

    def test_cache_cleared_on_refit(self):
        predictor = RandomForestPredictor(n_estimators=10, use_cache=True)
        X = np.array([[1, 2], [2, 3]])
        y1 = np.array([3, 5])
        y2 = np.array([10, 20])

        predictor.fit(X, y1)
        pred1 = predictor.predict(X)

        predictor.fit(X, y2)
        pred2 = predictor.predict(X)

        assert not np.allclose(pred1, pred2)


class TestMetrics:
    def test_mae(self):
        y_true = np.array([1, 2, 3])
        y_pred = np.array([1.5, 2.5, 2.5])
        assert mae(y_true, y_pred) == 0.5

    def test_rmse(self):
        y_true = np.array([1, 2, 3])
        y_pred = np.array([1, 2, 3])
        assert rmse(y_true, y_pred) == 0.0
