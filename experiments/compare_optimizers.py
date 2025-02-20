"""Compare different optimizer strategies."""

import json
import random
from datetime import datetime
from pathlib import Path

from optimizer.algorithms import HybridOptimizer, MLOptimizer, RuleBasedOptimizer


def generate_load_pattern(length: int = 100) -> list[float]:
    """Generate synthetic CPU load pattern."""
    pattern = []
    base = 50.0
    for i in range(length):
        noise = random.gauss(0, 10)
        value = max(0, min(100, base + noise))
        pattern.append(value)
    return pattern


def run_comparison(load_pattern: list[float]) -> dict:
    """Run all optimizers on the same load pattern."""
    rule_based = RuleBasedOptimizer()
    ml = MLOptimizer()
    hybrid = HybridOptimizer()

    results = {
        "rule_based": {"scale_ups": 0, "scale_downs": 0},
        "ml": {"scale_ups": 0, "scale_downs": 0},
        "hybrid": {"scale_ups": 0, "scale_downs": 0},
    }

    replicas = {"rule_based": 2, "ml": 2, "hybrid": 2}

    for cpu in load_pattern:
        memory = random.uniform(30, 60)

        # Rule-based
        decision = rule_based.decide(cpu, memory, replicas["rule_based"])
        if decision["action"] == "scale_up":
            results["rule_based"]["scale_ups"] += 1
        elif decision["action"] == "scale_down":
            results["rule_based"]["scale_downs"] += 1
        replicas["rule_based"] = decision["replicas"]

        # ML
        ml.update(cpu)
        decision = ml.decide(replicas["ml"])
        if decision["action"] == "scale_up":
            results["ml"]["scale_ups"] += 1
            replicas["ml"] = min(10, replicas["ml"] + 1)
        elif decision["action"] == "scale_down":
            results["ml"]["scale_downs"] += 1
            replicas["ml"] = max(1, replicas["ml"] - 1)

        # Hybrid
        decision = hybrid.decide(cpu, memory, replicas["hybrid"])
        if decision["action"] == "scale_up":
            results["hybrid"]["scale_ups"] += 1
        elif decision["action"] == "scale_down":
            results["hybrid"]["scale_downs"] += 1
        replicas["hybrid"] = decision["replicas"]

    return results


def save_results(results: dict, start_time: datetime, end_time: datetime) -> Path:
    """Save comparison results to JSON."""
    date_str = start_time.strftime("%Y-%m-%d")
    time_str = start_time.strftime("%H-%M-%S")
    output_dir = Path(f"experiments/results/{date_str}/{time_str}_optimizer_comparison")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "results.json"

    duration = (end_time - start_time).total_seconds()

    data = {
        "experiment": "optimizer_comparison",
        "start_time": start_time.isoformat(),
        "end_time": end_time.isoformat(),
        "duration_seconds": duration,
        "results": results,
    }

    with open(output_file, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Results saved to {output_file}")
    return output_dir


def main():
    random.seed(42)
    pattern = generate_load_pattern(200)
    print(f"Running comparison with {len(pattern)} data points...")

    start_time = datetime.now()
    results = run_comparison(pattern)
    end_time = datetime.now()

    print("\nResults:")
    for name, data in results.items():
        total = data["scale_ups"] + data["scale_downs"]
        print(f"  {name}: {total} scaling events")

    save_results(results, start_time, end_time)


if __name__ == "__main__":
    main()
