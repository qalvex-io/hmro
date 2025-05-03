"""Test data factories."""

from datetime import datetime, timedelta

import numpy as np


def make_time_series(
    length: int = 20,
    base: float = 50.0,
    noise: float = 0.0,
    trend: float = 0.0,
) -> np.ndarray:
    """Generate time series with optional noise and trend."""
    values = np.full(length, base)
    if trend != 0:
        values = values + np.arange(length) * trend
    if noise > 0:
        values = values + np.random.normal(0, noise, length)
    return values


def make_spike_series(
    length: int = 20,
    base: float = 50.0,
    spike_value: float = 90.0,
    spike_position: int = -3,
) -> np.ndarray:
    """Generate series with a spike near the end."""
    values = np.full(length, base)
    values[spike_position] = spike_value
    return values


def make_metrics_history(
    count: int = 10,
    start: datetime | None = None,
    interval_minutes: int = 1,
    cpu_base: float = 50.0,
    memory_base: float = 60.0,
) -> list[dict]:
    """Generate list of metrics data points."""
    if start is None:
        start = datetime(2025, 1, 1, 10, 0, 0)

    return [
        {
            "timestamp": start + timedelta(minutes=i * interval_minutes),
            "cpu": cpu_base + i,
            "memory": memory_base,
            "replicas": 2,
        }
        for i in range(count)
    ]


def make_prometheus_response(value: float = 45.5, timestamp: int = 1704931200) -> dict:
    """Generate Prometheus API response structure."""
    return {
        "status": "success",
        "data": {
            "resultType": "vector",
            "result": [{"metric": {}, "value": [timestamp, str(value)]}],
        },
    }
