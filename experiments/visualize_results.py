"""Visualize experiment results."""

from pathlib import Path

from .utils import _DEFAULT_RESULTS_DIR, load_experiment_results

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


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


def find_latest_results(base_dir: Path | None = None) -> Path | None:
    """Find the most recent experiment results directory."""
    if base_dir is None:
        base_dir = _DEFAULT_RESULTS_DIR
    result_dirs = [d for d in base_dir.glob("*/*") if d.is_dir()]
    if not result_dirs:
        return None
    return max(result_dirs, key=lambda d: d.stat().st_mtime)


def main():
    latest_dir = find_latest_results()
    if not latest_dir:
        print("No results found")
        return

    print(f"Loading {latest_dir}")
    results = load_experiment_results(latest_dir)
    plot_comparison(results)


if __name__ == "__main__":
    main()
