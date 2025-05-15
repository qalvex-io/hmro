"""Compare predictor accuracy across load patterns.

Usage:
    python -m experiments.compare_predictors
"""

from datetime import datetime

import numpy as np

from optimizer.predictors import (
    PYTORCH_AVAILABLE,
    ARIMAPredictor,
    LinearPredictor,
    LSTMPredictor,
    RandomForestPredictor,
)

from .scenarios import generate_daily_pattern, generate_spiky_load, generate_stable_load
from .utils import save_experiment_results


def create_predictors():
    """Create predictor instances."""
    predictors = {
        "linear": LinearPredictor(),
        "rf": RandomForestPredictor(n_estimators=20),
        "arima": ARIMAPredictor(order=(1, 1, 0)),
    }
    if PYTORCH_AVAILABLE:
        predictors["lstm"] = LSTMPredictor(epochs=30, patience=5)
    return predictors


def evaluate_predictor(predictor, X_train, y_train, X_test, y_test):
    """Train and evaluate a predictor."""
    try:
        predictor.fit(X_train, y_train)
        preds = predictor.predict(X_test)
        mae = float(np.mean(np.abs(y_test - preds)))
        return mae
    except Exception:
        return float("inf")


def run_on_pattern(load, pattern_name):
    """Run all predictors on a load pattern."""
    load_arr = np.array(load)
    window = 5

    # Create sequences
    X = np.array([load_arr[i : i + window] for i in range(len(load_arr) - window - 1)])
    y = load_arr[window:-1]

    # Train/test split
    split = len(X) // 2
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    predictors = create_predictors()
    results = {}

    for name, pred in predictors.items():
        mae = evaluate_predictor(pred, X_train, y_train, X_test, y_test)
        results[name] = mae

    return results


def run_comparison():
    """Run comparison on all patterns."""
    patterns = [
        ("stable", generate_stable_load(200, base=50)),
        ("spiky", generate_spiky_load(200, spike_prob=0.1)),
        ("daily", generate_daily_pattern(200)),
    ]

    all_results = {}
    for name, load in patterns:
        all_results[name] = run_on_pattern(load, name)

    return all_results


def print_results(results):
    """Print comparison results."""
    print("\n" + "=" * 60)
    print("Predictor Comparison Results")
    print("=" * 60)

    for pattern, maes in results.items():
        print(f"\n{pattern.upper()}:")
        for pred, mae in sorted(maes.items(), key=lambda x: x[1]):
            marker = " <-- best" if mae == min(maes.values()) else ""
            print(f"  {pred:8s}: MAE = {mae:6.2f}{marker}")


def main():
    """Run predictor comparison."""
    start_time = datetime.now()
    print("Running predictor comparison...")

    results = run_comparison()
    print_results(results)

    end_time = datetime.now()
    save_experiment_results("predictor_comparison", results, start_time, end_time)


if __name__ == "__main__":
    main()
