"""Common utilities for experiments."""

import json
from datetime import datetime
from pathlib import Path


def save_experiment_results(
    experiment_name: str,
    results: dict,
    start_time: datetime,
    end_time: datetime,
    base_dir: Path = Path("experiments/results"),
) -> Path:
    """Save experiment results to JSON file."""
    date_str = start_time.strftime("%Y-%m-%d")
    time_str = start_time.strftime("%H-%M-%S")
    output_dir = base_dir / date_str / f"{time_str}_{experiment_name}"
    output_dir.mkdir(parents=True, exist_ok=True)

    duration = (end_time - start_time).total_seconds()

    data = {
        "experiment": experiment_name,
        "start_time": start_time.isoformat(),
        "end_time": end_time.isoformat(),
        "duration_seconds": duration,
        "results": results,
    }

    output_file = output_dir / "results.json"
    with open(output_file, "w") as f:
        json.dump(data, f, indent=2)

    return output_dir


def load_experiment_results(results_dir: Path) -> dict:
    """Load experiment results from directory."""
    results_file = results_dir / "results.json"
    with open(results_file) as f:
        return json.load(f)


def aggregate_results(base_dir: Path = Path("experiments/results")) -> list[dict]:
    """Load all experiment results from base directory."""
    all_results = []
    for results_file in base_dir.glob("*/*/results.json"):
        with open(results_file) as f:
            data = json.load(f)
            data["_path"] = str(results_file.parent)
            all_results.append(data)
    return sorted(all_results, key=lambda x: x["start_time"])
