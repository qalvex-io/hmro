"""Visualization for benchmark results."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_benchmark(path: Path) -> dict:
    """Load benchmark results from JSON."""
    with open(path) as f:
        return json.load(f)


def plot_scaling_ops(results: dict, output_path: Path | None = None):
    """Plot scaling operations comparison."""
    scenarios = list(results["results"].keys())
    optimizers = ["hpa", "threshold", "hmro"]

    x = range(len(scenarios))
    width = 0.25

    _fig, ax = plt.subplots(figsize=(10, 6))

    for i, opt in enumerate(optimizers):
        ops = [results["results"][s][opt]["total_ops"] for s in scenarios]
        ax.bar([xi + i * width for xi in x], ops, width, label=opt.upper())

    ax.set_xlabel("Scenario")
    ax.set_ylabel("Scaling Operations")
    ax.set_title("Scaling Operations by Scenario")
    ax.set_xticks([xi + width for xi in x])
    ax.set_xticklabels([s.title() for s in scenarios])
    ax.legend()

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path)
        print(f"Saved: {output_path}")
    else:
        plt.show()


def plot_avg_replicas(results: dict, output_path: Path | None = None):
    """Plot average replicas comparison."""
    scenarios = list(results["results"].keys())
    optimizers = ["hpa", "threshold", "hmro"]

    x = range(len(scenarios))
    width = 0.25

    _fig, ax = plt.subplots(figsize=(10, 6))

    for i, opt in enumerate(optimizers):
        replicas = [results["results"][s][opt]["avg_replicas"] for s in scenarios]
        ax.bar([xi + i * width for xi in x], replicas, width, label=opt.upper())

    ax.set_xlabel("Scenario")
    ax.set_ylabel("Average Replicas")
    ax.set_title("Average Replicas by Scenario")
    ax.set_xticks([xi + width for xi in x])
    ax.set_xticklabels([s.title() for s in scenarios])
    ax.legend()

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path)
        print(f"Saved: {output_path}")
    else:
        plt.show()


def main():
    """Generate visualization from latest benchmark."""
    results_dir = Path(__file__).parent / "results"

    # Find latest benchmark file
    benchmark_files = list(results_dir.glob("*/benchmark*.json"))
    if not benchmark_files:
        print("No benchmark results found")
        return

    latest = max(benchmark_files, key=lambda p: p.stat().st_mtime)
    print(f"Loading: {latest}")

    results = load_benchmark(latest)

    output_dir = latest.parent
    plot_scaling_ops(results, output_dir / "scaling_ops.png")
    plot_avg_replicas(results, output_dir / "avg_replicas.png")


if __name__ == "__main__":
    main()
