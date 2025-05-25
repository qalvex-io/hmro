"""Optimize ensemble predictor weights using grid search.

Usage:
    python -m experiments.optimize_ensemble_weights
"""

from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from optimizer.predictors import (
    PYTORCH_AVAILABLE,
    ARIMAPredictor,
    EnsemblePredictor,
    LinearPredictor,
    LSTMPredictor,
    RandomForestPredictor,
)

from .utils import save_experiment_results

DATA_DIR = Path(__file__).parent.parent / "data" / "samples" / "alibaba_v2022"


def load_data(filepath: Path) -> np.ndarray:
    """Load CPU values from CSV."""
    df = pd.read_csv(filepath)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df["cpu_utilization"].values


def create_sequences(values: np.ndarray, window: int = 5):
    """Create sliding window sequences."""
    X = np.array([values[i : i + window] for i in range(len(values) - window - 1)])
    y = values[window:-1]
    return X, y


def evaluate_weights(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    weights: dict[str, float],
) -> float:
    """Evaluate ensemble with specific weights, return MAE."""
    ensemble = EnsemblePredictor()

    ensemble.add_predictor(LinearPredictor(), weight=weights["linear"])
    ensemble.add_predictor(RandomForestPredictor(n_estimators=20), weight=weights["rf"])
    ensemble.add_predictor(ARIMAPredictor(order=(1, 1, 0)), weight=weights["arima"])

    if PYTORCH_AVAILABLE:
        ensemble.add_predictor(LSTMPredictor(epochs=30, patience=5), weight=weights["lstm"])

    try:
        ensemble.fit(X_train, y_train)
        preds = ensemble.predict(X_test)
        mae = float(np.mean(np.abs(y_test - preds)))
        return mae
    except Exception as e:
        print(f"  Error: {e}")
        return float("inf")


def grid_search_weights(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    name: str,
) -> dict:
    """Grid search over weight combinations."""
    print(f"\n{name}:")
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    # Weight options
    weight_options = [0.5, 1.0, 1.5, 2.0]

    results = {}
    best_mae = float("inf")
    best_weights = None

    # Grid search
    combinations = list(product(weight_options, repeat=4))
    print(f"  Testing {len(combinations)} weight combinations...")

    for i, (w_linear, w_rf, w_arima, w_lstm) in enumerate(combinations):
        weights = {
            "linear": w_linear,
            "rf": w_rf,
            "arima": w_arima,
            "lstm": w_lstm if PYTORCH_AVAILABLE else 0.0,
        }

        mae = evaluate_weights(X_train, y_train, X_test, y_test, weights)

        key = f"L{w_linear}_RF{w_rf}_A{w_arima}_LSTM{w_lstm}"
        results[key] = {"weights": weights, "mae": mae}

        if mae < best_mae:
            best_mae = mae
            best_weights = weights

        # Progress
        if (i + 1) % 50 == 0:
            print(f"  Progress: {i + 1}/{len(combinations)}, best MAE so far: {best_mae:.2f}")

    print(f"  Best: {best_weights}, MAE={best_mae:.2f}")
    return {"results": results, "best_weights": best_weights, "best_mae": best_mae}


def analyze_results(all_results: dict):
    """Find optimal weights across all datasets."""
    print("\n" + "=" * 70)
    print("Analysis: Optimal ensemble weights")
    print("=" * 70)

    # Collect best weights per dataset
    print("\nBest weights per dataset:")
    for name, data in all_results.items():
        print(f"  {name}: {data['best_weights']} (MAE={data['best_mae']:.2f})")

    # Find weights that work well across datasets
    weight_scores: dict[str, list[float]] = {}
    for _name, data in all_results.items():
        for key, result in data["results"].items():
            if result["mae"] != float("inf"):
                if key not in weight_scores:
                    weight_scores[key] = []
                weight_scores[key].append(result["mae"])

    # Average MAE across datasets
    print("\nTop 5 weight combinations (avg MAE across datasets):")
    avg_scores = [(k, np.mean(v)) for k, v in weight_scores.items() if len(v) == len(all_results)]
    avg_scores.sort(key=lambda x: x[1])

    for key, avg_mae in avg_scores[:5]:
        print(f"  {key}: avg MAE = {avg_mae:.2f}")

    if avg_scores:
        print(f"\nRecommended: {avg_scores[0][0]}")


def main():
    """Run weight optimization experiment."""
    start_time = datetime.now()
    print("Optimizing ensemble weights...")
    print("=" * 70)

    results = {}

    test_files = [
        ("node_36420_sample.csv", "node_36420_12h"),
        ("node_45098_sample.csv", "node_45098_12h"),
        ("node_4530_sample.csv", "node_4530_12h"),
    ]

    for filename, label in test_files:
        filepath = DATA_DIR / filename
        if not filepath.exists():
            print(f"Skipping {filename} - not found")
            continue

        values = load_data(filepath)
        X, y = create_sequences(values)

        # 70/30 split
        split = int(len(X) * 0.7)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        results[label] = grid_search_weights(X_train, y_train, X_test, y_test, label)

    if results:
        analyze_results(results)
        end_time = datetime.now()
        save_experiment_results("ensemble_weights", results, start_time, end_time)


if __name__ == "__main__":
    main()
