"""Run multiple experiments in batch."""

from datetime import datetime
from pathlib import Path

from .scenarios import generate_stable_load, generate_spiky_load, generate_daily_pattern
from .compare_optimizers import run_comparison
from .utils import save_experiment_results


SCENARIOS = {
    "stable": generate_stable_load,
    "spiky": generate_spiky_load,
    "daily": generate_daily_pattern,
}


def run_batch(scenarios: list[str] = None, length: int = 200) -> dict:
    """Run comparison on multiple scenarios."""
    if scenarios is None:
        scenarios = list(SCENARIOS.keys())

    all_results = {}
    for name in scenarios:
        if name not in SCENARIOS:
            print(f"Unknown scenario: {name}")
            continue

        print(f"Running {name} scenario...")
        pattern = SCENARIOS[name](length)
        results = run_comparison(pattern)
        all_results[name] = results

    return all_results


def main():
    start_time = datetime.now()
    results = run_batch()
    end_time = datetime.now()

    print("\nBatch results:")
    for scenario, data in results.items():
        print(f"\n{scenario}:")
        for optimizer, metrics in data.items():
            total = metrics["scale_ups"] + metrics["scale_downs"]
            print(f"  {optimizer}: {total} events")

    save_experiment_results("batch_comparison", results, start_time, end_time)


if __name__ == "__main__":
    main()
