"""Kubernetes HPA (Horizontal Pod Autoscaler) simulator."""

import logging
import math

logger = logging.getLogger(__name__)


class HPASimulator:
    """Simulates Kubernetes HPA behavior for baseline comparison.

    HPA scales based on the ratio of current metric value to target value:
        desiredReplicas = ceil(currentReplicas * (currentValue / targetValue))
    """

    def __init__(
        self,
        target_cpu: float = 50.0,
        min_replicas: int = 1,
        max_replicas: int = 10,
        tolerance: float = 0.1,
    ):
        self.target_cpu = target_cpu
        self.min_replicas = min_replicas
        self.max_replicas = max_replicas
        self.tolerance = tolerance

    def decide(self, cpu_usage: float, current_replicas: int) -> dict:
        """Calculate scaling decision based on CPU usage.

        Args:
            cpu_usage: Current CPU utilization percentage
            current_replicas: Current number of replicas

        Returns:
            Dict with action and replica counts
        """
        # Calculate ratio
        ratio = cpu_usage / self.target_cpu

        # Check if within tolerance band (prevent oscillation)
        if abs(ratio - 1.0) <= self.tolerance:
            return {
                "action": "no_action",
                "current_replicas": current_replicas,
                "desired_replicas": current_replicas,
                "reason": f"Within tolerance ({cpu_usage:.1f}% ~ {self.target_cpu}%)",
            }

        # Calculate desired replicas
        desired = math.ceil(current_replicas * ratio)

        # Apply bounds
        desired = max(self.min_replicas, min(self.max_replicas, desired))

        if desired > current_replicas:
            action = "scale_up"
            reason = f"CPU {cpu_usage:.1f}% > target {self.target_cpu}%"
        elif desired < current_replicas:
            action = "scale_down"
            reason = f"CPU {cpu_usage:.1f}% < target {self.target_cpu}%"
        else:
            action = "no_action"
            reason = "At replica bounds"

        return {
            "action": action,
            "current_replicas": current_replicas,
            "desired_replicas": desired,
            "reason": reason,
        }
