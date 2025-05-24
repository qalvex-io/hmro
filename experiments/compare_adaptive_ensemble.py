"""Compare AdaptiveEnsemble vs fixed-weight Ensemble.

Usage:
    python -m experiments.compare_adaptive_ensemble
"""

from datetime import datetime

import numpy as np

from optimizer.predictors import AdaptiveEnsemblePredictor, EnsemblePredictor

from .scenarios import generate_daily_pattern, generate_spiky_load, generate_stable_load
from .utils import save_experiment_results


def generate_trending_load(n_points: int, start: float = 30.0, end: float = 80.0) -> list[float]:
    """Generate load with upward trend."""
    base = np.linspace(start, end, n_points)
    noise = np.random.normal(0, 3, n_points)
    return (base + noise).clip(0, 100).tolist()


def create_sequences(values: np.ndarray, window: int = 5):
    """Create sliding window sequences."""
    X = np.array([values[i : i + window] for i in range(len(values) - window - 1)])
    y = values[window:-1]
    return X, y


def evaluate_predictor(predictor, X_train, y_train, X_test, y_test):
    """Train and evaluate predictor, return MAE."""
    try:
        predictor.fit(X_train, y_train)
        preds = predictor.predict(X_test)
        mae = float(np.mean(np.abs(y_test - preds)))
        return mae
    except Exception:
        return float("inf")


def run_comparison_on_pattern(load, pattern_name):
    """Compare adaptive vs fixed on one pattern."""
    load_arr = np.array(load)
    X, y = create_sequences(load_arr)

    # 70/30 split
    split = int(len(X) * 0.7)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    results = {}

    # Fixed ensemble
    fixed = EnsemblePredictor.create_default()
    results["fixed"] = evaluate_predictor(fixed, X_train, y_train, X_test, y_test)

    # Adaptive ensemble
    adaptive = AdaptiveEnsemblePredictor()
    results["adaptive"] = evaluate_predictor(adaptive, X_train, y_train, X_test, y_test)

    return results


def run_comparison():
    """Run comparison on all patterns."""
    patterns = [
        ("stable", generate_stable_load(300, base=50)),
        ("spiky", generate_spiky_load(300, spike_prob=0.15)),
        ("daily", generate_daily_pattern(300)),
        ("trending", generate_trending_load(300)),
    ]

    all_results = {}
    for name, load in patterns:
        all_results[name] = run_comparison_on_pattern(load, name)

    return all_results


def print_results(results):
    """Print comparison table."""
    print("\n" + "=" * 60)
    print("Adaptive vs Fixed Ensemble Comparison")
    print("=" * 60)

    # Header
    print(f"\n{'Pattern':<12} {'Fixed MAE':>12} {'Adaptive MAE':>14} {'Diff':>10}")
    print("-" * 50)

    total_fixed = 0
    total_adaptive = 0

    for pattern, maes in results.items():
        fixed_mae = maes["fixed"]
        adaptive_mae = maes["adaptive"]
        diff = adaptive_mae - fixed_mae
        diff_str = f"{diff:+.2f}"

        winner = ""
        if adaptive_mae < fixed_mae:
            winner = " <--"

        print(f"{pattern:<12} {fixed_mae:>12.2f} {adaptive_mae:>14.2f} {diff_str:>10}{winner}")

        if fixed_mae != float("inf"):
            total_fixed += fixed_mae
        if adaptive_mae != float("inf"):
            total_adaptive += adaptive_mae

    print("-" * 50)
    avg_diff = (total_adaptive - total_fixed) / len(results)
    print(f"{'Average':<12} {total_fixed / len(results):>12.2f} {total_adaptive / len(results):>14.2f} {avg_diff:>+10.2f}")

    print("\nConclusion:", end=" ")
    if total_adaptive < total_fixed:
        improvement = (1 - total_adaptive / total_fixed) * 100
        print(f"Adaptive is {improvement:.1f}% better on average")
    else:
        print("Fixed ensemble performs better on this data")


def main():
    """Run adaptive vs fixed comparison."""
    np.random.seed(42)
    start_time = datetime.now()
    print("Comparing AdaptiveEnsemble vs fixed Ensemble...")

    results = run_comparison()
    print_results(results)

    end_time = datetime.now()
    save_experiment_results("adaptive_vs_fixed", results, start_time, end_time)


if __name__ == "__main__":
    main()
