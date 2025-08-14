"""Run experiments with fixed seeds for reproducibility.

This script runs the full benchmark suite with fixed random seeds,
collects results with statistical analysis (p-values, CIs).

Usage:
    python -m experiments.reproducibility_runner
    python -m experiments.reproducibility_runner --runs 10 --seed 42
"""

import argparse
import random
from datetime import datetime

import numpy as np

from optimizer.algorithms import HybridOptimizer
from optimizer.baselines import HPASimulator, KEDASimulator
from optimizer.config import DEFAULT_RANDOM_STATE

from .scenarios import (
    generate_burst_load,
    generate_daily_pattern,
    generate_spiky_load,
    generate_stable_load,
)
from .stats import compare_methods, format_with_ci
from .utils import save_experiment_results

SCENARIOS = {
    "stable": generate_stable_load,
    "spiky": generate_spiky_load,
    "daily": generate_daily_pattern,
    "burst": generate_burst_load,
}


def set_global_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    np.random.seed(seed)
    random.seed(seed)


def run_single_optimizer(name: str, optimizer, load: list[float]) -> dict:
    """Run optimizer through load pattern, collect metrics."""
    replicas = 2
    scale_ups = 0
    scale_downs = 0
    violations = 0  # CPU > 80%
    over_provision = 0  # CPU < 30% with >1 replicas

    for cpu in load:
        # Check SLA violations before scaling
        if cpu > 80:
            violations += 1
        if cpu < 30 and replicas > 1:
            over_provision += 1

        if name == "hmro":
            memory = random.uniform(15, 75)
            decision = optimizer.decide(cpu, memory, replicas)
        else:
            decision = optimizer.decide(cpu, replicas)

        if decision["action"] == "scale_up":
            scale_ups += 1
            replicas = decision.get("desired_replicas", replicas + 1)
        elif decision["action"] == "scale_down":
            scale_downs += 1
            replicas = decision.get("desired_replicas", replicas - 1)

        replicas = max(1, min(10, replicas))

    return {
        "scale_ups": scale_ups,
        "scale_downs": scale_downs,
        "violations": violations,
        "over_provision": over_provision,
    }


def run_reproducible_experiment(
    scenario_name: str,
    runs: int = 5,
    length: int = 500,
    seed: int = DEFAULT_RANDOM_STATE,
) -> dict:
    """Run experiment multiple times with fixed seed."""
    if scenario_name not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario_name}")

    results = {
        "hpa": {"violations": [], "over_provision": [], "scale_events": []},
        "keda": {"violations": [], "over_provision": [], "scale_events": []},
        "hmro": {"violations": [], "over_provision": [], "scale_events": []},
    }

    for run_idx in range(runs):
        run_seed = seed + run_idx
        set_global_seed(run_seed)

        pattern = SCENARIOS[scenario_name](length)

        # Create fresh optimizers for each run
        optimizers = {
            "hpa": HPASimulator(
                target_cpu=50.0, scale_up_cooldown=0, scale_down_cooldown=0
            ),
            "keda": KEDASimulator(
                target_cpu=50.0, scale_up_cooldown=0, scale_down_cooldown=0
            ),
            "hmro": HybridOptimizer(),
        }

        for name, opt in optimizers.items():
            metrics = run_single_optimizer(name, opt, pattern)
            results[name]["violations"].append(metrics["violations"])
            results[name]["over_provision"].append(metrics["over_provision"])
            results[name]["scale_events"].append(
                metrics["scale_ups"] + metrics["scale_downs"]
            )

    return results


def analyze_results(results: dict) -> dict:
    """Add statistical analysis to results."""
    analysis = {}

    for scenario, data in results.items():
        analysis[scenario] = {}

        for metric in ["violations", "over_provision", "scale_events"]:
            hmro_vals = data["hmro"][metric]
            hpa_vals = data["hpa"][metric]
            keda_vals = data["keda"][metric]

            if len(hmro_vals) >= 2:
                vs_hpa = compare_methods(hpa_vals, hmro_vals)
                vs_keda = compare_methods(keda_vals, hmro_vals)

                analysis[scenario][metric] = {
                    "hmro": format_with_ci(hmro_vals),
                    "hpa": format_with_ci(hpa_vals),
                    "keda": format_with_ci(keda_vals),
                    "hmro_vs_hpa_pvalue": vs_hpa.p_value,
                    "hmro_vs_hpa_significant": vs_hpa.significant,
                    "hmro_vs_keda_pvalue": vs_keda.p_value,
                    "hmro_vs_keda_significant": vs_keda.significant,
                }

    return analysis


def print_results(analysis: dict) -> None:
    """Print formatted results."""
    print("\n" + "=" * 70)
    print("REPRODUCIBILITY EXPERIMENT RESULTS")
    print("=" * 70)

    for scenario, metrics in analysis.items():
        print(f"\n### {scenario.upper()} ###")

        for metric_name, data in metrics.items():
            print(f"\n{metric_name}:")
            print(f"  HMRO: {data['hmro']}")
            print(f"  HPA:  {data['hpa']}")
            print(f"  KEDA: {data['keda']}")

            sig_hpa = "***" if data["hmro_vs_hpa_significant"] else ""
            sig_keda = "***" if data["hmro_vs_keda_significant"] else ""
            print(f"  vs HPA:  p={data['hmro_vs_hpa_pvalue']:.4f} {sig_hpa}")
            print(f"  vs KEDA: p={data['hmro_vs_keda_pvalue']:.4f} {sig_keda}")


def main():
    parser = argparse.ArgumentParser(description="Run reproducible experiments")
    parser.add_argument(
        "--runs", type=int, default=5, help="Number of runs per scenario"
    )
    parser.add_argument("--length", type=int, default=500, help="Pattern length")
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_RANDOM_STATE, help="Base seed"
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(SCENARIOS.keys()),
        help="Scenarios to run",
    )
    args = parser.parse_args()

    print(f"Running {args.runs} runs per scenario with seed {args.seed}")
    print(f"Scenarios: {args.scenarios}")

    start_time = datetime.now()
    all_results = {}

    for scenario in args.scenarios:
        if scenario not in SCENARIOS:
            print(f"Unknown scenario: {scenario}")
            continue
        print(f"\nRunning {scenario}...")
        results = run_reproducible_experiment(
            scenario,
            runs=args.runs,
            length=args.length,
            seed=args.seed,
        )
        all_results[scenario] = results

    analysis = analyze_results(all_results)
    print_results(analysis)

    end_time = datetime.now()
    save_experiment_results(
        "reproducibility_test",
        {"raw": all_results, "analysis": analysis},
        start_time,
        end_time,
    )

    print(f"\nCompleted in {end_time - start_time}")


if __name__ == "__main__":
    main()
