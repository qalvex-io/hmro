# Testing Predictors on Real Production Data

## Background

All our benchmarks so far used synthetic patterns - stable, spiky, daily cycles. Good for quick iteration, but doesn't tell us much about real-world performance.

Decided to grab some public cloud traces and see what happens.

## Data Source

Using **Alibaba Cluster Trace - Microservices v2022**:
https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2022

This is actual production data from Alibaba's cluster. 13 days, around 40k nodes. The full dataset is about 2TB which is way too much, so I only downloaded the first 12 hours (one file, ~1.7GB uncompressed).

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

Each node has ~720 data points (12 hours at 1-minute intervals). Extracted with grep into separate CSVs, see `data/samples/alibaba_v2022/`.

Raw data goes to `data/raw/` (gitignored), samples go to `data/samples/` (committed).

Train/test split: 70/30 (about 500 train, 214 test points).

Run: `python -m experiments.test_on_real_data`

## Results

### Detailed MAE by Node

| Predictor | 4530 (stable) | 45098 (variable) | 36420 (spiky) |
|-----------|---------------|------------------|---------------|
| Linear | **1.96** | 3.51 | **2.47** |
| RandomForest | 2.24 | 4.28 | 2.53 |
| ARIMA | 2.43 | **3.39** | 2.58 |
| LSTM | 2.53 | 3.39 | 5.55 |

Best result per column in bold.

### Observations

**Stable node (4530):** Linear wins easily. When data barely moves, a simple model is all you need. LSTM actually did okay here - only 0.5 MAE behind Linear.

**Variable node (45098):** This is where it gets interesting. ARIMA pulled ahead of Linear by 0.12 MAE. LSTM matched ARIMA on this run, but I noticed it's inconsistent - ran it 3 times and got 3.39, 3.39, then 16.37. The random weight initialization really affects results on small datasets.

**Spiky node (36420):** Linear wins again despite the noise. LSTM completely failed here with 5.55 MAE - more than double the winner. Neural nets don't like noise + small data.

### Win Count

| Predictor | Wins | 2nd Place | Notes |
|-----------|------|-----------|-------|
| Linear | 2 | 1 | The reliable choice |
| ARIMA | 1 | 0 | Good for dynamic patterns |
| RandomForest | 0 | 2 | Never best, never worst |
| LSTM | 0 | 1 | Tied once, failed once |

## What I Learned

Linear is surprisingly effective at ~700 data points. I expected ARIMA or LSTM to do better on real production data, but the dataset is just too small for complex models to shine.

ARIMA showed promise on the variable pattern - if you have clear dynamics in your data, it's worth using. The 1.5 weight we have in ensemble seems justified.

LSTM needs way more training data. At 700 points it's either matching simpler models or failing badly. The 1.0 weight in ensemble is probably right - let it contribute when it works, but don't rely on it.

RandomForest is the safe middle ground. Never the best, but never embarrassingly bad either.

For future experiments: would be interesting to download more data (several NodeMetrics files = more hours) and see if LSTM improves with 5k+ points. Also the MSResource table has per-microservice data which might have different patterns.
