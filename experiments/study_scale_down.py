"""Study scale-down behavior and over-provisioning.

Usage:
    python -m experiments.study_scale_down
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from optimizer.algorithms import HybridOptimizer
from optimizer.baselines import HPASimulator

from .utils import save_experiment_results

DATA_DIR = Path(__file__).parent.parent / "data" / "samples" / "alibaba_v2022"


def simulate_with_config(
    cpu_values: np.ndarray,
    ml_weight: float = 0.6,
    cpu_lower: float = 20.0,
) -> dict:
    """Run HMRO with specific configuration."""
    from optimizer.algorithms.ml_optimizer import MLOptimizer
    from optimizer.algorithms.rule_based import RuleBasedOptimizer

    # Custom optimizer with tuned thresholds
    rule_based = RuleBasedOptimizer(cpu_lower=cpu_lower)
    ml = MLOptimizer(cpu_lower=cpu_lower)

    replicas = 2
    scale_ops = 0
    scale_ups = 0
    scale_downs = 0
    total_replicas = 0
    sla_violations = 0

    hmro = HybridOptimizer(ml_weight=ml_weight, adaptive=True)
    # Replace internal optimizers with tuned ones
    hmro.rule_based = rule_based
    hmro.ml = ml

    for cpu in cpu_values:
        decision = hmro.decide(cpu, 50.0, replicas)
        if decision["action"] == "scale_up":
            scale_ops += 1
            scale_ups += 1
            replicas = min(10, replicas + 1)
        elif decision["action"] == "scale_down":
            scale_ops += 1
            scale_downs += 1
            replicas = max(1, replicas - 1)
        total_replicas += replicas
        if cpu > 80:
            sla_violations += 1

    return {
        "scale_ops": scale_ops,
        "scale_ups": scale_ups,
        "scale_downs": scale_downs,
        "avg_replicas": round(total_replicas / len(cpu_values), 2),
        "sla_violations": sla_violations,
        "sla_rate": round(100 * sla_violations / len(cpu_values), 2),
    }


def simulate_hpa(cpu_values: np.ndarray) -> dict:
    """Baseline HPA."""
    hpa = HPASimulator(target_cpu=50.0, scale_up_cooldown=0, scale_down_cooldown=0)
    replicas = 2
    scale_ops = 0
    total_replicas = 0
    sla_violations = 0

    for cpu in cpu_values:
        decision = hpa.decide(cpu, replicas)
        if decision["action"] in ("scale_up", "scale_down"):
            scale_ops += 1
        replicas = decision["desired_replicas"]
        total_replicas += replicas
        if cpu > 80:
            sla_violations += 1

    return {
        "scale_ops": scale_ops,
        "avg_replicas": round(total_replicas / len(cpu_values), 2),
        "sla_violations": sla_violations,
    }


def test_configurations(cpu_values: np.ndarray, name: str) -> dict:
    """Test different HMRO configurations."""
    print(f"\n{name}:")
    print(f"  Data: {len(cpu_values)} points, CPU {cpu_values.min():.1f}-{cpu_values.max():.1f}%")

    results = {}

    # Baseline HPA
    hpa = simulate_hpa(cpu_values)
    print(f"  HPA baseline: ops={hpa['scale_ops']}, avg_replicas={hpa['avg_replicas']}")
    results["hpa"] = hpa

    # Test different cpu_lower thresholds (affects when scale-down happens)
    for cpu_lower in [20.0, 25.0, 30.0, 35.0]:
        key = f"hmro_lower_{int(cpu_lower)}"
        r = simulate_with_config(cpu_values, cpu_lower=cpu_lower)
        over_prov = r["avg_replicas"] - hpa["avg_replicas"]
        print(f"  cpu_lower={cpu_lower}: ops={r['scale_ops']}, "
              f"avg_replicas={r['avg_replicas']} (over: {over_prov:+.2f}), "
              f"up/down={r['scale_ups']}/{r['scale_downs']}")
        results[key] = r

    return results


def analyze_results(all_results: dict):
    """Find optimal configuration."""
    print("\n" + "=" * 70)
    print("Analysis: Optimal cpu_lower threshold")
    print("=" * 70)

    for node, configs in all_results.items():
        hpa_replicas = configs["hpa"]["avg_replicas"]
        print(f"\n{node} (HPA baseline: {hpa_replicas} replicas):")

        # Find config closest to HPA with minimal ops
        best_config = None
        best_score = float("inf")

        for key, metrics in configs.items():
            if key == "hpa":
                continue
            over_prov = metrics["avg_replicas"] - hpa_replicas
            # Score: prefer less over-provisioning, but also fewer ops
            score = abs(over_prov) + metrics["scale_ops"] / 100
            if score < best_score:
                best_score = score
                best_config = key

        if best_config:
            m = configs[best_config]
            print(f"  Best: {best_config} (avg_replicas={m['avg_replicas']}, ops={m['scale_ops']})")


def main():
    """Run scale-down experiments."""
    start_time = datetime.now()
    print("Testing scale-down behavior...")
    print("=" * 70)

    results = {}

    test_files = [
        ("node_36420_36h.csv", "node_36420 (spiky)"),
        ("node_45098_36h.csv", "node_45098 (variable)"),
        ("node_4530_36h.csv", "node_4530 (stable)"),
    ]

    for filename, label in test_files:
        filepath = DATA_DIR / filename
        if not filepath.exists():
            continue
        df = pd.read_csv(filepath)
        df = df.sort_values("timestamp").reset_index(drop=True)
        cpu = df["cpu_utilization"].values
        results[label] = test_configurations(cpu, label)

    if results:
        analyze_results(results)
        end_time = datetime.now()
        save_experiment_results("scale_down", results, start_time, end_time)


if __name__ == "__main__":
    main()
