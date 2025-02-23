"""Compare online vs static predictors."""

import numpy as np

from optimizer.predictors import RandomForestPredictor, RunningMeanPredictor


def run_comparison() -> dict:
    """Simple comparison of online vs static predictor."""
    # Generate simple load pattern
    np.random.seed(42)
    load = 50 + 20 * np.sin(np.linspace(0, 4 * np.pi, 100)) + np.random.normal(0, 5, 100)

    # Static predictor - train once on first half
    rf = RandomForestPredictor(n_estimators=20)
    window = 5
    X_train = np.array([load[i : i + window] for i in range(40)])
    y_train = load[window : window + 40]
    rf.fit(X_train, y_train)

    # Online predictor - learns continuously
    ema = RunningMeanPredictor(alpha=0.3)

    rf_errors = []
    ema_errors = []

    for i in range(50, 95):
        actual = load[i]

        # RF prediction
        X_test = load[i - window : i].reshape(1, -1)
        rf_pred = rf.predict(X_test)[0]
        rf_errors.append(abs(actual - rf_pred))

        # EMA prediction and learning
        ema_pred = ema.predict_one({})
        ema_errors.append(abs(actual - ema_pred))
        ema.learn_one({}, actual)

    return {
        "static_rf_mae": float(np.mean(rf_errors)),
        "online_ema_mae": float(np.mean(ema_errors)),
    }


if __name__ == "__main__":
    results = run_comparison()
    print("Online vs Static Comparison:")
    print(f"  Static RF MAE:  {results['static_rf_mae']:.2f}")
    print(f"  Online EMA MAE: {results['online_ema_mae']:.2f}")
