"""Simulate optimizers on real production traces.

Usage:
    python -m experiments.simulate_on_traces
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from optimizer.algorithms import HybridOptimizer
from optimizer.baselines import HPASimulator

from .utils import save_experiment_results

DATA_DIR = Path(__file__).parent.parent / "data" / "samples"


def simulate_hpa(cpu_values: np.ndarray) -> dict:
    """Run HPA on trace, collect metrics."""
    hpa = HPASimulator(target_cpu=50.0, scale_up_cooldown=0, scale_down_cooldown=0)
    replicas = 2
    scale_ops = 0
    sla_violations = 0
    total_replicas = 0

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
        "sla_rate": round(100 * sla_violations / len(cpu_values), 2),
    }


def simulate_hmro(cpu_values: np.ndarray) -> dict:
    """Run HMRO on trace."""
    hmro = HybridOptimizer(adaptive=True)
    replicas = 2
    scale_ops = 0
    sla_violations = 0
    total_replicas = 0

    for cpu in cpu_values:
        decision = hmro.decide(cpu, 50.0, replicas)
        if decision["action"] == "scale_up":
            scale_ops += 1
            replicas = min(10, replicas + 1)
        elif decision["action"] == "scale_down":
            scale_ops += 1
            replicas = max(1, replicas - 1)
        total_replicas += replicas
        if cpu > 80:
            sla_violations += 1

    return {
        "scale_ops": scale_ops,
        "avg_replicas": round(total_replicas / len(cpu_values), 2),
        "sla_violations": sla_violations,
        "sla_rate": round(100 * sla_violations / len(cpu_values), 2),
    }


# ProactiveOptimizer too slow for this - ARIMA retrains on every step
# TODO: add back with faster predictor (RF or Linear)


def run_on_trace(filepath: Path, label: str) -> dict:
    """Run all optimizers on single trace."""
    df = pd.read_csv(filepath)
    df = df.sort_values("timestamp").reset_index(drop=True)
    cpu = df["cpu_utilization"].values

    print(f"\n{label}: {len(cpu)} points, CPU {cpu.min():.1f}-{cpu.max():.1f}%")

    results = {
        "hpa": simulate_hpa(cpu),
        "hmro": simulate_hmro(cpu),
    }

    for name, m in results.items():
        print(f"  {name:12s}: ops={m['scale_ops']:3d}, sla={m['sla_rate']:.1f}%")

    return results


def main():
    """Run simulations."""
    start_time = datetime.now()
    print("Simulating optimizers on real traces...")
    print("=" * 60)

    all_results = {}

    # Alibaba
    alibaba = DATA_DIR / "alibaba_v2022"
    for f in ["node_4530_36h.csv", "node_45098_36h.csv", "node_36420_36h.csv"]:
        path = alibaba / f
        if path.exists():
            label = f.replace("node_", "alibaba_").replace("_36h.csv", "")
            all_results[label] = run_on_trace(path, label)

    # Google
    google = DATA_DIR / "google_2019"
    for f in ["machine_376470499483.csv", "machine_102738905313.csv"]:
        path = google / f
        if path.exists():
            label = "google_" + f.split("_")[1].split(".")[0][:6]
            all_results[label] = run_on_trace(path, label)

    # Summary
    print("\n" + "=" * 60)
    print("Average across traces:")
    for opt in ["hpa", "hmro"]:
        avg_ops = np.mean([r[opt]["scale_ops"] for r in all_results.values()])
        avg_sla = np.mean([r[opt]["sla_rate"] for r in all_results.values()])
        print(f"  {opt:12s}: ops={avg_ops:.0f}, sla={avg_sla:.1f}%")

    end_time = datetime.now()
    save_experiment_results("trace_simulation", all_results, start_time, end_time)


if __name__ == "__main__":
    main()
