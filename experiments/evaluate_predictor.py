"""Evaluate ML predictor on different load patterns."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from optimizer.predictors import LinearPredictor, RandomForestPredictor
from optimizer.predictors.metrics import mae, rmse


def generate_spiky_load(n_samples=100):
    """Generate load with spikes."""
    base = 50 + np.random.randn(n_samples) * 5
    spikes = np.zeros(n_samples)
    spike_idx = np.random.choice(n_samples, size=n_samples // 10, replace=False)
    spikes[spike_idx] = np.random.uniform(30, 50, len(spike_idx))
    return base + spikes


def create_features(data, window=5):
    """Sliding window features."""
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i-window:i])
        y.append(data[i])
    return np.array(X), np.array(y)


def evaluate_predictor(predictor, X_train, y_train, X_test, y_test):
    """Train and evaluate a predictor."""
    predictor.fit(X_train, y_train)
    pred = predictor.predict(X_test)
    return {
        "mae": mae(y_test, pred),
        "rmse": rmse(y_test, pred)
    }


if __name__ == "__main__":
    np.random.seed(42)

    data = generate_spiky_load(500)
    X, y = create_features(data, window=10)

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    results = {}

    # Linear
    results["linear"] = evaluate_predictor(
        LinearPredictor(), X_train, y_train, X_test, y_test
    )

    # RandomForest
    results["rf"] = evaluate_predictor(
        RandomForestPredictor(n_estimators=100), X_train, y_train, X_test, y_test
    )

    print("Predictor Comparison:")
    print(f"{'Model':<15} {'MAE':>10} {'RMSE':>10}")
    print("-" * 35)
    for name, metrics in results.items():
        print(f"{name:<15} {metrics['mae']:>10.2f} {metrics['rmse']:>10.2f}")
