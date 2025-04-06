"""Comparison metrics for optimizer benchmarking."""

from dataclasses import dataclass


@dataclass
class ComparisonMetrics:
    """Metrics collected during optimizer comparison."""

    total_scaling_ops: int
    scale_ups: int
    scale_downs: int
    avg_replicas: float
    slo_violations: int
    over_provisioned_samples: int
    under_provisioned_samples: int
    total_samples: int

    @property
    def slo_violation_rate(self) -> float:
        """Percentage of samples with SLO violations."""
        if self.total_samples == 0:
            return 0.0
        return (self.slo_violations / self.total_samples) * 100

    @property
    def over_provisioning_rate(self) -> float:
        """Percentage of samples that were over-provisioned."""
        if self.total_samples == 0:
            return 0.0
        return (self.over_provisioned_samples / self.total_samples) * 100


def calculate_slo_violations(
    cpu_history: list[float],
    threshold: float = 90.0,
) -> int:
    """Count samples where CPU exceeded SLO threshold."""
    return sum(1 for cpu in cpu_history if cpu > threshold)


def calculate_ideal_replicas(
    cpu_usage: float,
    current_replicas: int,
    target_cpu: float = 50.0,
) -> int:
    """Calculate ideal replica count for given CPU usage."""
    if current_replicas == 0:
        return 1
    # Total CPU load distributed across replicas
    total_load = cpu_usage * current_replicas
    # Replicas needed to achieve target CPU
    ideal = total_load / target_cpu
    return max(1, round(ideal))


def calculate_provisioning_scores(
    cpu_history: list[float],
    replica_history: list[int],
    target_cpu: float = 50.0,
) -> tuple[int, int]:
    """Calculate over and under provisioning counts.

    Returns:
        Tuple of (over_provisioned_count, under_provisioned_count)
    """
    over = 0
    under = 0

    for cpu, replicas in zip(cpu_history, replica_history, strict=True):
        ideal = calculate_ideal_replicas(cpu, replicas, target_cpu)
        if replicas > ideal:
            over += 1
        elif replicas < ideal:
            under += 1

    return over, under


def estimate_cost(
    replica_history: list[int],
    interval_seconds: float = 1.0,
    cost_per_replica_hour: float = 0.05,
) -> float:
    """Estimate cost based on replica usage over time.

    Args:
        replica_history: List of replica counts at each interval
        interval_seconds: Time between samples in seconds
        cost_per_replica_hour: Cost per replica per hour

    Returns:
        Total estimated cost
    """
    total_replica_seconds = sum(replica_history) * interval_seconds
    replica_hours = total_replica_seconds / 3600
    return replica_hours * cost_per_replica_hour
