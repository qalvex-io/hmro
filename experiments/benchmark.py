"""Benchmark for comparing optimizers.

Usage:
    python -m experiments.benchmark
    python -m experiments.benchmark --scenarios spiky burst
    python -m experiments.benchmark --output results/benchmark.json
"""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

from optimizer.algorithms import HybridOptimizer
from optimizer.algorithms.proactive import ProactiveOptimizer
from optimizer.baselines import HPASimulator, KEDASimulator, ThresholdScaler

from .scenarios import (
    generate_burst_load,
    generate_daily_pattern,
    generate_ramp_load,
    generate_spiky_load,
    generate_stable_load,
)

SCENARIOS = {
    "stable": generate_stable_load,
    "spiky": generate_spiky_load,
    "daily": generate_daily_pattern,
    "burst": generate_burst_load,
    "ramp": generate_ramp_load,
}


def create_optimizers():
    """Create optimizer instances."""
    return {
        "hpa": HPASimulator(target_cpu=50.0, scale_up_cooldown=0, scale_down_cooldown=0),
        "keda": KEDASimulator(target_cpu=50.0, scale_up_cooldown=0, scale_down_cooldown=0),
        "threshold": ThresholdScaler(),
        "hmro": HybridOptimizer(),
        "proactive": ProactiveOptimizer(),
    }


def run_single(optimizer_name, optimizer, load):
    """Run single optimizer through load pattern."""
    replicas = 2
    scale_ups = 0
    scale_downs = 0
    total_replicas = 0

    for cpu in load:
        if optimizer_name == "hmro":
            memory = random.uniform(15, 75)
            decision = optimizer.decide(cpu, memory, replicas)
            if decision["action"] == "scale_up":
                scale_ups += 1
                replicas = min(10, replicas + 1)
            elif decision["action"] == "scale_down":
                scale_downs += 1
                replicas = max(1, replicas - 1)
        elif optimizer_name == "proactive":
            optimizer.update(cpu)
            decision = optimizer.decide(current_replicas=replicas)
            if decision["action"] == "scale_up":
                scale_ups += 1
                replicas = min(10, replicas + 1)
            elif decision["action"] == "scale_down":
                scale_downs += 1
                replicas = max(1, replicas - 1)
        else:
            decision = optimizer.decide(cpu, replicas)
            if decision["action"] == "scale_up":
                scale_ups += 1
            elif decision["action"] == "scale_down":
                scale_downs += 1
            replicas = decision["desired_replicas"]

        total_replicas += replicas

    return {
        "scale_ups": scale_ups,
        "scale_downs": scale_downs,
        "total_ops": scale_ups + scale_downs,
        "avg_replicas": total_replicas / len(load),
    }


def run_benchmark(scenarios=None):
    """Run benchmark across scenarios."""
    if scenarios is None:
        scenarios = list(SCENARIOS.keys())

    results = {}
    for scenario in scenarios:
        if scenario not in SCENARIOS:
            print(f"Unknown scenario: {scenario}")
            continue

        load = SCENARIOS[scenario](length=200)
        results[scenario] = {}

        optimizers = create_optimizers()
        for name, opt in optimizers.items():
            results[scenario][name] = run_single(name, opt, load)

    return results


def print_results(results):
    """Print benchmark results."""
    for scenario, data in results.items():
        print(f"\n{'=' * 60}")
        print(f"Scenario: {scenario.upper()}")
        print("=" * 60)
        print(f"{'Optimizer':<12} {'Ops':>8} {'Avg Replicas':>14}")
        print("-" * 60)
        for name, metrics in data.items():
            print(f"{name:<12} {metrics['total_ops']:>8} {metrics['avg_replicas']:>14.2f}")


def save_results(results, output_path):
    """Save results to JSON file."""
    data = {
        "timestamp": datetime.now().isoformat(),
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nResults saved to: {output_path}")


def main():
    """Run benchmark CLI."""
    parser = argparse.ArgumentParser(description="Benchmark optimizers")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=list(SCENARIOS.keys()),
        help="Scenarios to run (default: all)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Save results to JSON file",
    )
    args = parser.parse_args()

    print("Running benchmark suite...")
    results = run_benchmark(args.scenarios)
    print_results(results)

    if args.output:
        save_results(results, args.output)


if __name__ == "__main__":
    main()
