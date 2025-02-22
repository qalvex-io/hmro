"""Threshold tuning experiment for RuleBasedOptimizer.

Tests different CPU threshold combinations to find optimal settings.
"""

from datetime import datetime

from optimizer.algorithms import RuleBasedOptimizer

from .utils import save_experiment_results


def run_experiment(
    upper_thresholds: list[int] | None = None,
    lower_thresholds: list[int] | None = None,
    cpu_samples: list[int] | None = None,
    initial_replicas: int = 2,
) -> list[dict]:
    """Run threshold tuning experiment."""
    if upper_thresholds is None:
        upper_thresholds = [70, 75, 80, 85, 90]
    if lower_thresholds is None:
        lower_thresholds = [10, 15, 20, 25, 30]
    if cpu_samples is None:
        cpu_samples = [45, 55, 70, 85, 90, 75, 60, 40, 25, 15, 20, 35, 50]

    results = []

    for upper in upper_thresholds:
        for lower in lower_thresholds:
            optimizer = RuleBasedOptimizer(cpu_upper=upper, cpu_lower=lower)

            replicas = initial_replicas
            scale_ups = 0
            scale_downs = 0

            for cpu in cpu_samples:
                decision = optimizer.decide(cpu, None, replicas)
                if decision["action"] == "scale_up":
                    scale_ups += 1
                elif decision["action"] == "scale_down":
                    scale_downs += 1
                replicas = decision["replicas"]

            results.append({
                "upper_threshold": upper,
                "lower_threshold": lower,
                "scale_ups": scale_ups,
                "scale_downs": scale_downs,
                "final_replicas": replicas,
            })

    return results


def find_optimal(results: list[dict]) -> dict:
    """Find configuration with least scaling operations."""
    return min(results, key=lambda x: x["scale_ups"] + x["scale_downs"])


def main():
    print("Running threshold tuning experiment...")

    start_time = datetime.now()
    results = run_experiment()
    end_time = datetime.now()

    output_dir = save_experiment_results(
        "threshold_tuning", results, start_time, end_time
    )

    # Summary
    print(f"\nResults saved to: {output_dir}")
    print(f"Tested {len(results)} threshold combinations")
    print(f"Duration: {(end_time - start_time).total_seconds():.4f}s")

    best = find_optimal(results)
    print("\nMost stable config:")
    print(f"  Upper: {best['upper_threshold']}%, Lower: {best['lower_threshold']}%")
    print(f"  Scale ups: {best['scale_ups']}, Scale downs: {best['scale_downs']}")


if __name__ == "__main__":
    main()
