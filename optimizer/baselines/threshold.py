"""Simple threshold-based scaler without cooldowns."""

import logging

logger = logging.getLogger(__name__)


class ThresholdScaler:
    """Minimal threshold scaler for baseline comparison.

    Unlike HPA, this scaler:
    - Has no tolerance band (reacts to any deviation)
    - Has no cooldown (can scale every cycle)
    - Scales by fixed step (not proportional)
    """

    def __init__(
        self,
        upper_threshold: float = 70.0,
        lower_threshold: float = 30.0,
        min_replicas: int = 1,
        max_replicas: int = 10,
        scale_step: int = 1,
    ):
        self.upper_threshold = upper_threshold
        self.lower_threshold = lower_threshold
        self.min_replicas = min_replicas
        self.max_replicas = max_replicas
        self.scale_step = scale_step

    def decide(self, cpu_usage: float, current_replicas: int) -> dict:
        """Make scaling decision based on CPU threshold.

        Args:
            cpu_usage: Current CPU utilization percentage
            current_replicas: Current number of replicas

        Returns:
            Dict with action and replica counts
        """
        if cpu_usage > self.upper_threshold:
            desired = min(self.max_replicas, current_replicas + self.scale_step)
            if desired > current_replicas:
                return {
                    "action": "scale_up",
                    "current_replicas": current_replicas,
                    "desired_replicas": desired,
                    "reason": f"CPU {cpu_usage:.1f}% > {self.upper_threshold}%",
                }

        if cpu_usage < self.lower_threshold:
            desired = max(self.min_replicas, current_replicas - self.scale_step)
            if desired < current_replicas:
                return {
                    "action": "scale_down",
                    "current_replicas": current_replicas,
                    "desired_replicas": desired,
                    "reason": f"CPU {cpu_usage:.1f}% < {self.lower_threshold}%",
                }

        return {
            "action": "no_action",
            "current_replicas": current_replicas,
            "desired_replicas": current_replicas,
            "reason": "Within thresholds",
        }
