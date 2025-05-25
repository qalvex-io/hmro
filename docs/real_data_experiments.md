# Testing Predictors on Real Production Data

## Background

All our benchmarks so far used synthetic patterns - stable, spiky, daily cycles. Good for quick iteration, but doesn't tell us much about real-world performance.

Decided to grab some public cloud traces and see what happens.

## Data Source

Using **Alibaba Cluster Trace - Microservices v2022**:
https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2022

This is actual production data from Alibaba's cluster. 13 days, around 40k nodes. The full dataset is about 2TB which is way too much, so I downloaded first 36 hours (3 files, ~4.8GB uncompressed).

### NodeMetrics Structure

| Column | Description |
|--------|-------------|
| timestamp | Milliseconds since start, 60 sec intervals |
| nodeid | Node identifier (NODE_XXXX) |
| cpu_utilization | 0-100, normalized |
| memory_utilization | 0-100, normalized |

Download:
```bash
curl -L "https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2022MicroservicesTraces/NodeMetrics/NodeMetrics_0.tar.gz" -o NodeMetrics_0.tar.gz
tar -xzf NodeMetrics_0.tar.gz
```

## Test Setup

From ~40k nodes picked 3 with different behavior patterns:

| Node | Pattern | CPU Range | Notes |
|------|---------|-----------|-------|
| NODE_4530 | Stable | 12-17% | Almost flat line, memory ~93% constant |
| NODE_45098 | Variable | 30-68% | Clear dynamics, interesting swings |
| NODE_36420 | Spiky | 34-57% | Lots of noise, rapid changes |

Extracted with grep into separate CSVs, see `data/samples/alibaba_v2022/`.

Raw data goes to `data/raw/` (gitignored), samples go to `data/samples/` (committed).

Two sample sizes tested:
- **12h samples**: ~720 points per node (train: 500, test: 214)
- **36h samples**: ~2000 points per node (train: 1380, test: 592)

Run: `python -m experiments.test_on_real_data`

## Results

### 12h Samples (~720 points)

| Predictor | 4530 (stable) | 45098 (variable) | 36420 (spiky) |
|-----------|---------------|------------------|---------------|
| Linear | **1.96** | 3.51 | 2.47 |
| RandomForest | 2.24 | 4.28 | 2.53 |
| ARIMA | 2.43 | **3.39** | 2.58 |
| LSTM | 2.63 | 6.97 | **2.09** |

### 36h Samples (~2000 points)

| Predictor | 4530 (stable) | 45098 (variable) | 36420 (spiky) |
|-----------|---------------|------------------|---------------|
| Linear | 1.48 | 6.39 | **2.45** |
| RandomForest | **1.44** | **6.32** | 2.66 |
| ARIMA | 2.16 | 8.89 | 6.88 |
| LSTM | 2.40 | 27.19 | 13.82 |

### Observations

**12h data:**
- Linear wins on stable pattern - simple model for simple data
- ARIMA wins on variable pattern - good at catching dynamics
- LSTM wins on spiky! MAE 2.09 vs Linear's 2.47. Didn't expect that

**36h data:**
- RandomForest takes the lead on stable and variable patterns
- Linear still best on spiky
- LSTM completely failed - 27.19 on variable, 13.82 on spiky
- NODE_45098 changed behavior in later hours (MAE jumped from 3.39 to 6.32 for everyone)

### Summary

| Predictor | 12h Wins | 36h Wins | Notes |
|-----------|----------|----------|-------|
| Linear | 1 | 1 | Reliable baseline |
| RandomForest | 0 | 2 | Gets better with more data |
| ARIMA | 1 | 0 | Good for short-term dynamics |
| LSTM | 1 | 0 | Unpredictable - best or worst |

## What I Learned

**No universal winner.** Each predictor has its niche:
- Linear - reliable baseline, wins when data is stable or noisy
- RandomForest - improves with more data, good all-rounder
- ARIMA - catches short-term dynamics well
- LSTM - unpredictable, sometimes best sometimes worst

**More data doesn't always help.** Expected LSTM to improve with 2000 points vs 700, but it got worse. RandomForest was the one that actually benefited from more data.

**Workload patterns change over time.** NODE_45098 had different behavior in hours 12-36 vs 0-12. This breaks models trained on early data. Need to handle concept drift.

**For ensemble:** Current weights (Linear 1.0, RF 1.5, ARIMA 1.5, LSTM 1.0) seem reasonable. Maybe should add adaptive weight selection based on recent prediction accuracy.

**Next steps:** ~~Try Google Cluster Data for comparison.~~ Done, see below. Also worth testing the full HybridOptimizer pipeline, not just predictors in isolation.

---

## Cross-Provider Comparison: Google Data

Added **Google Cluster Data 2019** for cross-provider validation:
https://github.com/google/cluster-data

Downloaded `instance_usage` from Google Cloud Storage (~500MB compressed). Different format - JSON with nested fields. Converted to CSV matching our Alibaba structure.

### Google Samples

| Machine ID | Points | CPU Range | Notes |
|------------|--------|-----------|-------|
| 376470499483 | ~2000 | 2-8% | Low utilization, some variance |
| 102738905313 | ~1800 | 0.5-3% | Very stable, near-idle |

### Results

| Predictor | Machine 1 | Machine 2 |
|-----------|-----------|-----------|
| Linear | 1.08 | 0.30 |
| RandomForest | 0.97 | **0.25** |
| ARIMA | **0.69** | 0.30 |
| LSTM | 1.26 | 0.67 |

### Cross-Provider Observations

Different providers = different optimal predictors:
- **Alibaba (high utilization, dynamic)**: RF and Linear dominate
- **Google (low utilization, stable)**: ARIMA wins on Machine 1, RF on Machine 2

The lower MAE values on Google data reflect the narrower CPU range (0-8% vs 12-68% on Alibaba). Percentage-wise, errors are similar.

LSTM consistently underperforms across both providers. Current ensemble weights (LSTM at 1.0) seem appropriate - it contributes but doesn't dominate.

---

## Full Pipeline: HMRO vs HPA

Finally tested the whole thing - running HybridOptimizer and HPA on real traces.

Run: `python -m experiments.simulate_on_traces`

### Results

| Trace | Optimizer | Scaling Ops | Avg Replicas | SLA Violations |
|-------|-----------|-------------|--------------|----------------|
| alibaba_4530 (stable) | HPA | 1 | 1.0 | 0 |
| | HMRO | 1 | 1.01 | 0 |
| alibaba_45098 (dynamic) | HPA | 198 | 9.47 | 2 |
| | HMRO | 2 | 3.69 | 2 |
| alibaba_36420 (spiky) | HPA | 3 | 1.24 | 0 |
| | HMRO | 0 | 2.0 | 0 |

Google traces similar - both stable on low-utilization workloads.

### Takeaway

On alibaba_45098: HPA goes crazy with 198 scaling ops. HMRO does 2. Same SLA violations, but HMRO uses way less replicas (3.69 vs 9.47).

This is what HMRO was built for - no reactive thrashing.
