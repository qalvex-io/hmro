# Experiment Methodology

## Overview

Methodology for reproducible experiments comparing HMRO with baseline autoscalers.

## Experimental Setup

### Optimizers Under Test

1. **HMRO** (Hybrid Microservice Resource Optimizer)
   - Proactive scaling with ML predictions
   - AdaptiveEnsemblePredictor for workload-aware weights

2. **HPA** (Horizontal Pod Autoscaler)
   - Reactive scaling based on current metrics
   - Standard Kubernetes autoscaler behavior

3. **KEDA** (Kubernetes Event-driven Autoscaling)
   - Event-driven reactive scaling
   - Faster cooldowns than HPA

### Load Scenarios

| Scenario | Description | Duration |
|----------|-------------|----------|
| stable | Low variance, steady load | 200 points |
| spiky | Random bursts, high variance | 200 points |
| daily | Sine wave pattern (day/night cycle) | 200 points |
| burst | Sudden spike then return to baseline | 200 points |

### Metrics

- **SLA Violations**: Points where CPU > threshold and replicas insufficient
- **Over-provisioning**: Points where replicas exceed actual need
- **Scaling Operations**: Number of scale up/down events

## Statistical Analysis

### Reproducibility

All experiments use fixed random seeds:
- Default seed: 42
- Set via `--seed` parameter in reproducibility_runner.py
- Applied to: numpy, LSTM, RandomForest, ensemble creation

### Statistical Tests

**Paired t-test** for comparing HMRO vs baselines:
- Null hypothesis: No difference between methods
- Significance level: α = 0.05
- Applied per-metric, per-scenario

**95% Confidence Intervals** for all reported means:
```
CI = mean ± t_{0.975} * (std / sqrt(n))
```

### Multiple Runs

Default: 5 runs per configuration
- Reduces variance from random initialization
- Enables meaningful statistical comparison

## Running Experiments

```bash
# Basic run with default seed
python -m experiments.reproducibility_runner

# Custom parameters
python -m experiments.reproducibility_runner --seed 42 --runs 10

# Specific scenarios
python -m experiments.reproducibility_runner --scenarios spiky,daily
```

## Output Format

Results saved to `experiments/results/YYYY-MM-DD/HH-MM-SS_experiment_name/`:

```json
{
  "experiment": "reproducibility_test",
  "results": {
    "raw": { ... },
    "analysis": { ... }
  }
}
```

## Interpreting Results

- **p < 0.05**: Statistically significant difference
- **CI not overlapping zero**: Effect is reliable
- Compare scaling_operations for operational cost
- Compare violations for reliability
