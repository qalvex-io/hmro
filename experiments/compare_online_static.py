"""Compare online vs static predictors."""

from datetime import datetime

import numpy as np

from experiments.scenarios import (
    generate_daily_pattern,
    generate_spiky_load,
    generate_stable_load,
)
from experiments.utils import save_experiment_results
from optimizer.predictors import (
    HybridPredictor,
    RandomForestPredictor,
    RiverPredictor,
    RunningMeanPredictor,
)


def evaluate_on_pattern(load: list[float], name: str) -> dict:
    """Evaluate predictors on a load pattern."""
    load_arr = np.array(load)
    # Normalize to 0-1 for stable SGD training
    load_norm = load_arr / 100.0

    rf = RandomForestPredictor(n_estimators=20)
    river = RiverPredictor(learning_rate=0.01)
    ema = RunningMeanPredictor(alpha=0.3)

    window = 5
    train_size = len(load_arr) // 2

    # Train static predictor on first half (original scale)
    X_train = np.array([load_arr[i : i + window] for i in range(train_size - window)])
    y_train = load_arr[window:train_size]
    rf.fit(X_train, y_train)

    # Create hybrid predictor using trained RF
    hybrid = HybridPredictor(rf, correction_alpha=0.3)

    results = {"rf": [], "river": [], "ema": [], "hybrid": []}

    # Evaluate on second half
    for i in range(train_size, len(load_arr) - 1):
        actual = load_arr[i]

        # RF prediction (original scale)
        X_test = load_arr[i - window : i].reshape(1, -1)
        rf_pred = rf.predict(X_test)[0]
        results["rf"].append(abs(actual - rf_pred))

        # River prediction (normalized scale)
        features = {f"t_{j}": float(load_norm[i - window + j]) for j in range(window)}
        river_pred = river.predict_one(features) * 100.0
        results["river"].append(abs(actual - river_pred))
        river.learn_one(features, load_norm[i])

        # EMA prediction (original scale)
        ema_pred = ema.predict_one({})
        results["ema"].append(abs(actual - ema_pred))
        ema.learn_one({}, actual)

        # Hybrid prediction (original scale)
        hybrid_features = {f"t_{j}": float(load_arr[i - window + j]) for j in range(window)}
        hybrid_pred = hybrid.predict_one(hybrid_features)
        results["hybrid"].append(abs(actual - hybrid_pred))
        hybrid.learn_one(hybrid_features, actual)

    return {
        "pattern": name,
        "static_rf_mae": float(np.mean(results["rf"])),
        "online_river_mae": float(np.mean(results["river"])),
        "online_ema_mae": float(np.mean(results["ema"])),
        "hybrid_mae": float(np.mean(results["hybrid"])),
    }


def run_comparison() -> dict:
    """Run comparison on multiple scenarios."""
    scenarios = [
        ("stable", generate_stable_load(200, base=50)),
        ("spiky", generate_spiky_load(200, spike_prob=0.1)),
        ("daily", generate_daily_pattern(200)),
    ]

    results = []
    for name, load in scenarios:
        result = evaluate_on_pattern(load, name)
        results.append(result)
        print(f"{name}: RF={result['static_rf_mae']:.2f}, "
              f"River={result['online_river_mae']:.2f}, "
              f"EMA={result['online_ema_mae']:.2f}, "
              f"Hybrid={result['hybrid_mae']:.2f}")

    return {"scenarios": results}


if __name__ == "__main__":
    start_time = datetime.now()
    print("Online vs Static Predictor Comparison\n")
    results = run_comparison()
    end_time = datetime.now()

    print("\nSummary:")
    for r in results["scenarios"]:
        maes = {
            "RF": r["static_rf_mae"],
            "River": r["online_river_mae"],
            "EMA": r["online_ema_mae"],
            "Hybrid": r["hybrid_mae"],
        }
        best_name = min(maes, key=maes.get)
        print(f"  {r['pattern']}: best={best_name} (MAE={maes[best_name]:.2f})")

    save_experiment_results("online_vs_static", results, start_time, end_time)
