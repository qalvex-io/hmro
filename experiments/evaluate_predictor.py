"""Evaluate ML predictor on different load patterns."""

from datetime import datetime

import numpy as np

from optimizer.predictors import LinearPredictor, RandomForestPredictor
from optimizer.predictors.metrics import mae, rmse

from .scenarios import generate_spiky_load
from .utils import save_experiment_results


def create_features(data: np.ndarray, window: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Create sliding window features for prediction."""
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i - window:i])
        y.append(data[i])
    return np.array(X), np.array(y)


def evaluate_predictor(
    predictor,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Train and evaluate a predictor."""
    predictor.fit(X_train, y_train)
    pred = predictor.predict(X_test)
    return {
        "mae": float(mae(y_test, pred)),
        "rmse": float(rmse(y_test, pred)),
    }


def run_evaluation(n_samples: int = 500, window: int = 10, seed: int = 42) -> dict:
    """Run predictor evaluation experiment."""
    np.random.seed(seed)

    # Generate data and features
    data = np.array(generate_spiky_load(n_samples))
    X, y = create_features(data, window=window)

    # Train/test split
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Evaluate predictors
    results = {
        "linear": evaluate_predictor(
            LinearPredictor(), X_train, y_train, X_test, y_test
        ),
        "random_forest": evaluate_predictor(
            RandomForestPredictor(n_estimators=100), X_train, y_train, X_test, y_test
        ),
    }

    return results


def main():
    print("Running predictor evaluation...")

    start_time = datetime.now()
    results = run_evaluation()
    end_time = datetime.now()

    output_dir = save_experiment_results(
        "predictor_evaluation", results, start_time, end_time
    )

    print(f"\nResults saved to: {output_dir}")
    print(f"\n{'Model':<15} {'MAE':>10} {'RMSE':>10}")
    print("-" * 35)
    for name, metrics in results.items():
        print(f"{name:<15} {metrics['mae']:>10.2f} {metrics['rmse']:>10.2f}")


if __name__ == "__main__":
    main()
