# HMRO - Hybrid Microservice Resource Optimizer

Research project exploring hybrid approaches to microservice resource optimization.

## Idea

Combine rule-based and ML-based methods for making scaling decisions:
- Rule-based: fast, predictable, but reactive
- ML-based: can predict load, but needs training data
- Hybrid: best of both worlds?

## Goals

- Compare different optimization approaches
- Find optimal balance between reactivity and prediction
- Measure actual improvements in resource utilization

## Requirements

- Python 3.12+
- Kubernetes cluster (minikube for local dev)
- Prometheus for metrics

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Start Kubernetes cluster
minikube start

# Deploy test microservice and Prometheus
kubectl apply -f kubernetes/base/
kubectl apply -f kubernetes/prometheus/
```

## Status

Work in progress.
