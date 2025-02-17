# Experiments

Scripts and utilities for running optimizer experiments.

## Structure

- `compare_optimizers.py` - Compare rule-based, ML, and hybrid optimizers
- `visualize_results.py` - Generate plots from experiment results
- `scenarios.py` - Load pattern generators (stable, spiky, daily)
- `utils.py` - Common utilities for saving/loading results
- `results/` - Saved experiment results

## Running Experiments

```bash
# Run optimizer comparison
python experiments/compare_optimizers.py

# Visualize results
python experiments/visualize_results.py
```

## Results Format

Results are saved in `results/YYYY-MM-DD/HH-MM-SS_experiment_name/results.json`
