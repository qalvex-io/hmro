"""Visualize experiment results."""

import json
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def load_results(results_file: Path) -> dict:
    """Load results from JSON file."""
    with open(results_file) as f:
        return json.load(f)


def plot_comparison(results: dict, output_file: Path | None = None) -> None:
    """Plot bar chart comparing optimizers."""
    if not HAS_MATPLOTLIB:
        print("matplotlib not installed, skipping plot")
        return

    optimizers = list(results["results"].keys())
    scale_ups = [results["results"][o]["scale_ups"] for o in optimizers]
    scale_downs = [results["results"][o]["scale_downs"] for o in optimizers]

    x = range(len(optimizers))
    width = 0.35

    _fig, ax = plt.subplots()
    ax.bar([i - width/2 for i in x], scale_ups, width, label="Scale Up")
    ax.bar([i + width/2 for i in x], scale_downs, width, label="Scale Down")

    ax.set_ylabel("Count")
    ax.set_title("Optimizer Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(optimizers)
    ax.legend()

    if output_file:
        plt.savefig(output_file)
        print(f"Plot saved to {output_file}")
    else:
        plt.show()


def main():
    results_dir = Path("experiments/results")
    # Find most recent results
    result_files = list(results_dir.glob("*/results.json"))
    if not result_files:
        print("No results found")
        return

    latest = max(result_files, key=lambda p: p.stat().st_mtime)
    print(f"Loading {latest}")

    results = load_results(latest)
    plot_comparison(results)


if __name__ == "__main__":
    main()
