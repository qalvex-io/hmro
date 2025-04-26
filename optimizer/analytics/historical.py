"""Historical metrics analyzer."""

import logging
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class MetricPoint:
    """Single metric measurement."""

    timestamp: datetime
    cpu: float
    memory: float
    replicas: int


@dataclass
class PeriodStats:
    """Statistics for a time period."""

    start: datetime
    end: datetime
    cpu_mean: float
    cpu_std: float
    cpu_min: float
    cpu_max: float
    memory_mean: float
    memory_std: float
    total_points: int


class HistoricalAnalyzer:
    """Analyze historical metrics data."""

    def __init__(self):
        self._data: list[MetricPoint] = []

    def add_point(self, timestamp: datetime, cpu: float, memory: float, replicas: int) -> None:
        """Add metric point to history."""
        point = MetricPoint(timestamp=timestamp, cpu=cpu, memory=memory, replicas=replicas)
        self._data.append(point)

    def add_points(self, points: list[dict]) -> None:
        """Add multiple points from dict format."""
        for p in points:
            self.add_point(
                timestamp=p["timestamp"],
                cpu=p["cpu"],
                memory=p["memory"],
                replicas=p.get("replicas", 1),
            )

    def get_period_stats(self, start: datetime, end: datetime) -> PeriodStats | None:
        """Calculate statistics for time period."""
        filtered = [p for p in self._data if start <= p.timestamp <= end]

        if not filtered:
            return None

        cpu_values = [p.cpu for p in filtered]
        memory_values = [p.memory for p in filtered]

        return PeriodStats(
            start=start,
            end=end,
            cpu_mean=float(np.mean(cpu_values)),
            cpu_std=float(np.std(cpu_values)),
            cpu_min=float(np.min(cpu_values)),
            cpu_max=float(np.max(cpu_values)),
            memory_mean=float(np.mean(memory_values)),
            memory_std=float(np.std(memory_values)),
            total_points=len(filtered),
        )

    def clear(self) -> None:
        """Clear all stored data."""
        self._data = []

    @property
    def size(self) -> int:
        """Number of stored points."""
        return len(self._data)

    def get_hourly_pattern(self) -> dict[int, float]:
        """Get average CPU by hour of day."""
        hourly: dict[int, list[float]] = {h: [] for h in range(24)}

        for point in self._data:
            hourly[point.timestamp.hour].append(point.cpu)

        return {h: float(np.mean(values)) if values else 0.0 for h, values in hourly.items()}

    def get_daily_pattern(self) -> dict[int, float]:
        """Get average CPU by day of week (0=Monday)."""
        daily: dict[int, list[float]] = {d: [] for d in range(7)}

        for point in self._data:
            daily[point.timestamp.weekday()].append(point.cpu)

        return {d: float(np.mean(values)) if values else 0.0 for d, values in daily.items()}
