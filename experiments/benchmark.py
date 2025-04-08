"""Benchmark for comparing optimizers."""

import random

from optimizer.algorithms import HybridOptimizer
from optimizer.baselines import HPASimulator, ThresholdScaler

from .scenarios import generate_spiky_load


def run_benchmark():
    """Run benchmark on spiky load pattern."""
    load = generate_spiky_load(length=200)

    optimizers = {
        "hpa": HPASimulator(target_cpu=50.0, scale_up_cooldown=0, scale_down_cooldown=0),
        "threshold": ThresholdScaler(),
        "hmro": HybridOptimizer(),
    }

    results = {}

    for name, opt in optimizers.items():
        replicas = 2
        scale_ups = 0
        scale_downs = 0
        total_replicas = 0

        for cpu in load:
            if name == "hmro":
                memory = random.uniform(15, 75)
                decision = opt.decide(cpu, memory, replicas)
                if decision["action"] == "scale_up":
                    scale_ups += 1
                    replicas = min(10, replicas + 1)
                elif decision["action"] == "scale_down":
                    scale_downs += 1
                    replicas = max(1, replicas - 1)
            else:
                decision = opt.decide(cpu, replicas)
                if decision["action"] == "scale_up":
                    scale_ups += 1
                elif decision["action"] == "scale_down":
                    scale_downs += 1
                replicas = decision["desired_replicas"]

            total_replicas += replicas

        results[name] = {
            "scale_ups": scale_ups,
            "scale_downs": scale_downs,
            "avg_replicas": total_replicas / len(load),
        }

    return results


def main():
    """Run benchmark and print results."""
    print("Running benchmark...")
    results = run_benchmark()

    print("\nResults (spiky load, 200 samples):")
    print("-" * 50)
    for name, data in results.items():
        ops = data["scale_ups"] + data["scale_downs"]
        print(f"{name}: {ops} ops, avg {data['avg_replicas']:.2f} replicas")


if __name__ == "__main__":
    main()
