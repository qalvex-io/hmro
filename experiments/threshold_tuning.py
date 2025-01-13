"""Threshold tuning experiment for RuleBasedOptimizer.

Tests different CPU threshold combinations to find optimal settings.
"""

import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optimizer.algorithms import RuleBasedOptimizer


def run_experiment():
    """Run threshold tuning experiment."""

    # Experiment config
    config = {
        "experiment": "threshold_tuning",
        "description": "Find optimal CPU thresholds for scaling decisions",
        "parameters": {
            "upper_thresholds": [70, 75, 80, 85, 90],
            "lower_thresholds": [10, 15, 20, 25, 30],
            "initial_replicas": 2
        },
        "cpu_samples": [45, 55, 70, 85, 90, 75, 60, 40, 25, 15, 20, 35, 50]
    }

    start_time = datetime.now()
    results = []

    for upper in config["parameters"]["upper_thresholds"]:
        for lower in config["parameters"]["lower_thresholds"]:
            optimizer = RuleBasedOptimizer(cpu_upper=upper, cpu_lower=lower)

            replicas = config["parameters"]["initial_replicas"]
            scale_ups = 0
            scale_downs = 0
            no_actions = 0

            for cpu in config["cpu_samples"]:
                decision = optimizer.decide(cpu, None, replicas)

                if decision["action"] == "scale_up":
                    scale_ups += 1
                elif decision["action"] == "scale_down":
                    scale_downs += 1
                else:
                    no_actions += 1

                replicas = decision["replicas"]

            results.append({
                "upper_threshold": upper,
                "lower_threshold": lower,
                "scale_ups": scale_ups,
                "scale_downs": scale_downs,
                "no_actions": no_actions,
                "final_replicas": replicas
            })

    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    output = {
        "experiment": config["experiment"],
        "start_time": start_time.isoformat(),
        "end_time": end_time.isoformat(),
        "duration_seconds": duration,
        "results": results
    }

    return config, output


def save_results(config, results, base_dir="experiments/results"):
    """Save experiment results to dated folder."""
    now = datetime.now()
    date_folder = now.strftime("%Y-%m-%d")
    time_prefix = now.strftime("%H-%M-%S")
    exp_name = config["experiment"]

    folder = os.path.join(base_dir, date_folder, f"{time_prefix}_{exp_name}")
    os.makedirs(folder, exist_ok=True)

    config_path = os.path.join(folder, "config.json")
    results_path = os.path.join(folder, "results.json")

    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    return folder


if __name__ == "__main__":
    print("Running threshold tuning experiment...")
    config, results = run_experiment()

    # Get script directory to find experiments/results
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.join(script_dir, "results")

    folder = save_results(config, results, base_dir)
    print(f"Results saved to: {folder}")

    # Print summary
    print("\nSummary:")
    print(f"  Tested {len(results)} threshold combinations")
    print(f"  Duration: {results['duration_seconds']:.4f}s")

    # Find best config (least total scaling operations)
    best = min(results["results"], key=lambda x: x["scale_ups"] + x["scale_downs"])
    print(f"\nMost stable config:")
    print(f"  Upper: {best['upper_threshold']}%, Lower: {best['lower_threshold']}%")
    print(f"  Scale ups: {best['scale_ups']}, Scale downs: {best['scale_downs']}")
