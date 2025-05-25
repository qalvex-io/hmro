"""Tune LSTM training parameters.

Usage:
    python -m experiments.tune_lstm_params
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from optimizer.predictors import PYTORCH_AVAILABLE

if not PYTORCH_AVAILABLE:
    print("PyTorch not available, skipping LSTM tests")
    exit(0)

from optimizer.predictors import LSTMPredictor

from .utils import save_experiment_results

DATA_DIR = Path(__file__).parent.parent / "data" / "samples" / "alibaba_v2022"


def load_data(filepath: Path) -> np.ndarray:
    """Load CPU values."""
    df = pd.read_csv(filepath)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df["cpu_utilization"].values


def create_sequences(values: np.ndarray, window: int = 10):
    """Create sliding window sequences."""
    X = np.array([values[i : i + window] for i in range(len(values) - window - 1)])
    y = values[window:-1]
    return X, y


def evaluate_lstm(X_train, y_train, X_test, y_test, epochs: int, patience: int) -> dict:
    """Train and evaluate LSTM with specific params."""
    try:
        pred = LSTMPredictor(epochs=epochs, patience=patience)
        pred.fit(X_train, y_train)
        preds = pred.predict(X_test)
        mae = float(np.mean(np.abs(y_test - preds)))
        return {"mae": mae, "status": "ok"}
    except Exception as e:
        return {"mae": float("inf"), "status": str(e)}


def test_lstm_params(values: np.ndarray, name: str) -> dict:
    """Test different LSTM configurations."""
    X, y = create_sequences(values)

    # 70/30 split
    split = int(len(X) * 0.7)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"\n{name}:")
    print(f"  Data: {len(values)} points, Train: {len(X_train)}, Test: {len(X_test)}")

    results = {}

    # Test different epochs
    for epochs in [20, 30, 50, 100]:
        for patience in [3, 5, 10]:
            key = f"e{epochs}_p{patience}"
            r = evaluate_lstm(X_train, y_train, X_test, y_test, epochs, patience)
            results[key] = r
            marker = ""
            valid_results = [v["mae"] for v in results.values() if v["mae"] != float("inf")]
            if valid_results and r["mae"] == min(valid_results):
                marker = " <-- best"
            print(f"  epochs={epochs:3d}, patience={patience:2d}: MAE={r['mae']:6.2f}{marker}")

    return results


def analyze_results(all_results: dict):
    """Find optimal LSTM parameters."""
    print("\n" + "=" * 70)
    print("Analysis: Optimal LSTM parameters")
    print("=" * 70)

    # Aggregate across all nodes
    param_scores = {}
    for _node, configs in all_results.items():
        for key, metrics in configs.items():
            if metrics["mae"] != float("inf"):
                if key not in param_scores:
                    param_scores[key] = []
                param_scores[key].append(metrics["mae"])

    print("\nAverage MAE across all nodes:")
    sorted_params = sorted(param_scores.items(), key=lambda x: np.mean(x[1]))
    for key, maes in sorted_params[:5]:
        print(f"  {key}: avg MAE = {np.mean(maes):.2f} (std={np.std(maes):.2f})")

    if sorted_params:
        best = sorted_params[0][0]
        print(f"\nRecommended: {best}")


def main():
    """Run LSTM parameter experiments."""
    start_time = datetime.now()
    print("Testing LSTM training parameters...")
    print("=" * 70)

    results = {}

    # Test on 12h samples (where LSTM previously performed well)
    test_files = [
        ("node_36420_sample.csv", "node_36420_12h"),
        ("node_45098_sample.csv", "node_45098_12h"),
        ("node_4530_sample.csv", "node_4530_12h"),
    ]

    for filename, label in test_files:
        filepath = DATA_DIR / filename
        if not filepath.exists():
            continue
        values = load_data(filepath)
        results[label] = test_lstm_params(values, label)

    if results:
        analyze_results(results)
        end_time = datetime.now()
        save_experiment_results("lstm_params", results, start_time, end_time)


if __name__ == "__main__":
    main()
