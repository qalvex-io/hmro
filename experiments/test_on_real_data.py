"""Test predictors on real production data.

Usage:
    python -m experiments.test_on_real_data
"""

import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from optimizer.predictors import (
    PYTORCH_AVAILABLE,
    ARIMAPredictor,
    LinearPredictor,
    LSTMPredictor,
    RandomForestPredictor,
)

from .utils import save_experiment_results

DATA_DIR = Path(__file__).parent.parent / "data" / "samples" / "alibaba_v2022"


def load_node_data(filepath: Path) -> pd.DataFrame:
    """Load node metrics from CSV."""
    df = pd.read_csv(filepath)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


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
    """Train and evaluate predictor, return MAE."""
    try:
        predictor.fit(X_train, y_train)
        preds = predictor.predict(X_test)
        mae = float(np.mean(np.abs(y_test - preds)))
        return mae
    except Exception as e:
        print(f"  Error: {e}")
        return float("inf")


def run_on_timeseries(values: np.ndarray, name: str):
    """Run all predictors on a time series."""
    window = 5

    # Create sequences (sliding window)
    X = np.array([values[i : i + window] for i in range(len(values) - window - 1)])
    y = values[window:-1]

    # Train/test split (70/30)
    split = int(len(X) * 0.7)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"\n{name}:")
    print(f"  Data points: {len(values)}, Train: {len(X_train)}, Test: {len(X_test)}")

    predictors = create_predictors()
    results = {}

    for pred_name, pred in predictors.items():
        mae = evaluate_predictor(pred, X_train, y_train, X_test, y_test)
        results[pred_name] = mae
        marker = ""
        if mae != float("inf") and mae == min(v for v in results.values() if v != float("inf")):
            marker = " <-- best so far"
        print(f"  {pred_name:8s}: MAE = {mae:6.2f}{marker}")

    return results


def run_real_data_test():
    """Run predictors on real Alibaba data."""
    results = {}

    # List of sample files to test
    sample_files = [
        # 12h samples (~720 points)
        ("node_4530_sample.csv", "4530_12h"),
        ("node_45098_sample.csv", "45098_12h"),
        ("node_36420_sample.csv", "36420_12h"),
        # 36h samples (~2000 points)
        ("node_4530_36h.csv", "4530_36h"),
        ("node_45098_36h.csv", "45098_36h"),
        ("node_36420_36h.csv", "36420_36h"),
    ]

    for filename, label in sample_files:
        sample_file = DATA_DIR / filename
        if not sample_file.exists():
            print(f"Skipping {filename} - not found")
            continue

        df = load_node_data(sample_file)
        print(f"\nLoaded {len(df)} records from {filename}")

        # Test on CPU utilization
        cpu_values = df["cpu_utilization"].values
        results[f"{label}_cpu"] = run_on_timeseries(cpu_values, f"{label} CPU")

    return results


def print_summary(results):
    """Print summary with best predictor per dataset."""
    print("\n" + "=" * 60)
    print("Summary: Best Predictor per Dataset")
    print("=" * 60)

    for dataset, maes in results.items():
        valid_maes = {k: v for k, v in maes.items() if v != float("inf")}
        if valid_maes:
            best = min(valid_maes, key=valid_maes.get)
            print(f"  {dataset:20s}: {best} (MAE={valid_maes[best]:.2f})")


def main():
    """Run test on real data."""
    start_time = datetime.now()
    print("Testing predictors on real production data...")
    print("=" * 60)

    results = run_real_data_test()

    if results:
        print_summary(results)
        end_time = datetime.now()
        save_experiment_results("real_data_test", results, start_time, end_time)
    else:
        print("No results to save.")


if __name__ == "__main__":
    main()
