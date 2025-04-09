"""Compare HPA baseline with HMRO optimizer."""

import random
from datetime import datetime

from optimizer.algorithms import HybridOptimizer
from optimizer.baselines.hpa import HPASimulator

from .scenarios import generate_spiky_load
from .utils import save_experiment_results


def run_comparison(load_pattern: list[float], duration_name: str = "test") -> dict:
    """Run HPA and HMRO on the same load pattern.

    Args:
        load_pattern: List of CPU usage values
        duration_name: Name for the experiment run

    Returns:
        Dict with comparison results
    """
    hpa = HPASimulator(target_cpu=50.0, scale_up_cooldown=0, scale_down_cooldown=0)
    hmro = HybridOptimizer()

    results = {
        "hpa": {"scale_ups": 0, "scale_downs": 0, "total_replicas": 0},
        "hmro": {"scale_ups": 0, "scale_downs": 0, "total_replicas": 0},
    }

    replicas = {"hpa": 2, "hmro": 2}

    for cpu in load_pattern:
        memory = random.uniform(15, 75)

        # HPA decision
        hpa_decision = hpa.decide(cpu, replicas["hpa"])
        if hpa_decision["action"] == "scale_up":
            results["hpa"]["scale_ups"] += 1
        elif hpa_decision["action"] == "scale_down":
            results["hpa"]["scale_downs"] += 1
        replicas["hpa"] = hpa_decision["desired_replicas"]
        results["hpa"]["total_replicas"] += replicas["hpa"]

        # HMRO decision
        hmro_decision = hmro.decide(cpu, memory, replicas["hmro"])
        if hmro_decision["action"] == "scale_up":
            results["hmro"]["scale_ups"] += 1
            replicas["hmro"] = min(10, replicas["hmro"] + 1)
        elif hmro_decision["action"] == "scale_down":
            results["hmro"]["scale_downs"] += 1
            replicas["hmro"] = max(1, replicas["hmro"] - 1)
        results["hmro"]["total_replicas"] += replicas["hmro"]

    # Calculate averages
    n = len(load_pattern)
    results["hpa"]["avg_replicas"] = results["hpa"]["total_replicas"] / n
    results["hmro"]["avg_replicas"] = results["hmro"]["total_replicas"] / n

    return results


def main():
    """Run HPA vs HMRO comparison experiment."""
    start_time = datetime.now()

    # Generate spiky load pattern
    load = generate_spiky_load(length=200)

    results = run_comparison(load, "spiky_200")

    end_time = datetime.now()

    print("HPA vs HMRO Comparison Results")
    print("=" * 40)
    print(f"Load pattern length: {len(load)}")
    print()
    print("HPA:")
    print(f"  Scale ups: {results['hpa']['scale_ups']}")
    print(f"  Scale downs: {results['hpa']['scale_downs']}")
    print(f"  Avg replicas: {results['hpa']['avg_replicas']:.2f}")
    print()
    print("HMRO:")
    print(f"  Scale ups: {results['hmro']['scale_ups']}")
    print(f"  Scale downs: {results['hmro']['scale_downs']}")
    print(f"  Avg replicas: {results['hmro']['avg_replicas']:.2f}")

    # Save results
    save_experiment_results(
        experiment_name="hpa_vs_hmro",
        results=results,
        start_time=start_time,
        end_time=end_time,
    )


if __name__ == "__main__":
    main()
