"""Study concept drift handling in predictors.

Usage:
    python -m experiments.study_concept_drift
"""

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


def load_node_data(filepath: Path) -> np.ndarray:
    """Load CPU values from node metrics."""
    df = pd.read_csv(filepath)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df["cpu_utilization"].values


def create_sequences(values: np.ndarray, window: int = 5):
    """Create sliding window sequences."""
    X = np.array([values[i : i + window] for i in range(len(values) - window - 1)])
    y = values[window:-1]
    return X, y


def evaluate(predictor, X_train, y_train, X_test, y_test) -> float:
    """Train and evaluate, return MAE."""
    try:
        predictor.fit(X_train, y_train)
        preds = predictor.predict(X_test)
        return float(np.mean(np.abs(y_test - preds)))
    except Exception:
        return float("inf")


def test_concept_drift(values: np.ndarray, name: str) -> dict:
    """Test concept drift by splitting data into segments."""
    # Split into 3 segments
    n = len(values)
    seg1 = values[: n // 3]          # First third
    seg2 = values[n // 3 : 2 * n // 3]  # Middle third
    seg3 = values[2 * n // 3 :]      # Last third

    X1, y1 = create_sequences(seg1)
    X2, y2 = create_sequences(seg2)
    X3, y3 = create_sequences(seg3)

    predictors = {
        "linear": lambda: LinearPredictor(),
        "rf": lambda: RandomForestPredictor(n_estimators=20),
        "arima": lambda: ARIMAPredictor(order=(1, 1, 0)),
    }
    if PYTORCH_AVAILABLE:
        predictors["lstm"] = lambda: LSTMPredictor()

    results = {}

    print(f"\n{name}:")
    print(f"  Segments: {len(seg1)}, {len(seg2)}, {len(seg3)} points")

    for pred_name, pred_factory in predictors.items():
        # Test 1: Train on seg1, test on seg1 (baseline - no drift)
        pred = pred_factory()
        mae_same = evaluate(pred, X1, y1, X1, y1)

        # Test 2: Train on seg1, test on seg2 (drift impact)
        pred = pred_factory()
        mae_drift = evaluate(pred, X1, y1, X2, y2)

        # Test 3: Train on seg1+seg2, test on seg3 (more data)
        X12 = np.vstack([X1, X2])
        y12 = np.concatenate([y1, y2])
        pred = pred_factory()
        mae_more = evaluate(pred, X12, y12, X3, y3)

        # Test 4: Train on seg2 only, test on seg3 (recent data only)
        pred = pred_factory()
        mae_recent = evaluate(pred, X2, y2, X3, y3)

        results[pred_name] = {
            "same_segment": mae_same,
            "drift_impact": mae_drift,
            "more_data": mae_more,
            "recent_only": mae_recent,
        }

        drift_ratio = mae_drift / mae_same if mae_same > 0 else float("inf")
        print(f"  {pred_name:8s}: same={mae_same:.2f}, drift={mae_drift:.2f} "
              f"(ratio={drift_ratio:.2f}x), more={mae_more:.2f}, recent={mae_recent:.2f}")

    return results


def analyze_results(all_results: dict):
    """Analyze which approach handles drift best."""
    print("\n" + "=" * 70)
    print("Analysis: How to handle concept drift?")
    print("=" * 70)

    for node, pred_results in all_results.items():
        print(f"\n{node}:")
        for pred_name, metrics in pred_results.items():
            best_approach = min(
                ["drift_impact", "more_data", "recent_only"],
                key=lambda k: metrics[k]
            )
            print(f"  {pred_name}: best approach = {best_approach} "
                  f"(MAE={metrics[best_approach]:.2f})")


def main():
    """Run concept drift experiments."""
    start_time = datetime.now()
    print("Testing concept drift handling...")
    print("=" * 70)

    results = {}

    # Test on nodes with known behavior changes
    test_files = [
        ("node_45098_36h.csv", "node_45098 (variable)"),
        ("node_36420_36h.csv", "node_36420 (spiky)"),
        ("node_4530_36h.csv", "node_4530 (stable)"),
    ]

    for filename, label in test_files:
        filepath = DATA_DIR / filename
        if not filepath.exists():
            print(f"Skipping {filename} - not found")
            continue
        values = load_node_data(filepath)
        results[label] = test_concept_drift(values, label)

    if results:
        analyze_results(results)
        end_time = datetime.now()
        save_experiment_results("concept_drift", results, start_time, end_time)


if __name__ == "__main__":
    main()
