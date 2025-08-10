# Experiments

Scripts and utilities for running optimizer experiments.

## Structure

- `compare_optimizers.py` - Compare rule-based, ML, and hybrid optimizers
- `reproducibility_runner.py` - Reproducible experiments with statistical analysis
- `benchmark.py` - Benchmark across multiple scenarios
- `stats.py` - Statistical functions (p-values, confidence intervals)
- `visualize_results.py` - Generate plots from experiment results
- `scenarios.py` - Load pattern generators (stable, spiky, daily, burst)
- `utils.py` - Common utilities for saving/loading results
- `results/` - Saved experiment results

## Running Experiments

```bash
# Run optimizer comparison
python -m experiments.compare_optimizers

# Run reproducible benchmark with stats
python -m experiments.reproducibility_runner --runs 10

# Run benchmark
python -m experiments.benchmark

# Visualize results
python -m experiments.visualize_results
```

## Reproducibility

All experiments use fixed random seeds (default: 42).
Key components:

- `DEFAULT_RANDOM_STATE` in config.py
- `random_state` parameter in ML predictors (RF, LSTM)
- `set_global_seed()` in reproducibility_runner.py

To reproduce:
```bash
python -m experiments.reproducibility_runner --seed 42 --runs 10
```

## Statistical Analysis

The `stats.py` module provides:

- `compare_methods(baseline, method)` - Paired t-test with CI
- `confidence_interval(data)` - 95% confidence interval
- `format_with_ci(values)` - Format as "mean [low, high]"

## Results Format

Results are saved in `results/YYYY-MM-DD/HH-MM-SS_experiment_name/results.json`
