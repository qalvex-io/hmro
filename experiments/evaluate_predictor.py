"""Evaluate ML predictor on different load patterns."""

import sys
import os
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


if __name__ == "__main__":
    np.random.seed(42)

    data = generate_spiky_load(200)
    X, y = create_features(data)

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Linear
    linear = LinearPredictor()
    linear.fit(X_train, y_train)
    linear_pred = linear.predict(X_test)

    print(f"Linear Regression:")
    print(f"  MAE:  {mae(y_test, linear_pred):.2f}")
    print(f"  RMSE: {rmse(y_test, linear_pred):.2f}")

    # RandomForest
    rf = RandomForestPredictor()
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    print(f"\nRandomForest:")
    print(f"  MAE:  {mae(y_test, rf_pred):.2f}")
    print(f"  RMSE: {rmse(y_test, rf_pred):.2f}")
