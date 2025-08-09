"""KEDA (Kubernetes Event-driven Autoscaling) simulator."""

import logging
import math
import time

logger = logging.getLogger(__name__)


class KEDASimulator:
    """Simulates KEDA behavior for baseline comparison.

    KEDA differs from HPA:
    - More aggressive scaling (shorter cooldowns)
    - Can scale to zero (optional)
    - Supports multiple scaling policies
    """

    def __init__(
        self,
        target_cpu: float = 50.0,
        min_replicas: int = 1,
        max_replicas: int = 10,
        scale_up_cooldown: int = 15,  # KEDA is faster than HPA
        scale_down_cooldown: int = 120,
        polling_interval: int = 30,
        scaling_policy: str = "gradual",  # gradual, aggressive, or cautious
    ):
        self.target_cpu = target_cpu
        self.min_replicas = min_replicas
        self.max_replicas = max_replicas
        self.scale_up_cooldown = scale_up_cooldown
        self.scale_down_cooldown = scale_down_cooldown
        self.polling_interval = polling_interval
        self.scaling_policy = scaling_policy
        self._last_scale_up: float = 0
        self._last_scale_down: float = 0
        self._history: list[float] = []  # for stabilization

    def _calculate_desired(self, cpu_usage: float, current_replicas: int) -> int:
        """Calculate desired replicas based on policy."""
        ratio = cpu_usage / self.target_cpu

        if self.scaling_policy == "aggressive":
            # Scale faster: add 50% buffer on scale-up
            if ratio > 1.0:
                ratio = ratio * 1.5
            desired = math.ceil(current_replicas * ratio)

        elif self.scaling_policy == "cautious":
            # Scale slower: use moving average
            self._history.append(cpu_usage)
            if len(self._history) > 5:
                self._history.pop(0)
            avg_cpu = sum(self._history) / len(self._history)
            ratio = avg_cpu / self.target_cpu
            desired = math.ceil(current_replicas * ratio)

        else:  # gradual (default)
            # Similar to HPA but with smaller tolerance
            desired = math.ceil(current_replicas * ratio)

        return max(self.min_replicas, min(self.max_replicas, desired))

    def decide(self, cpu_usage: float, current_replicas: int) -> dict:
        """Calculate scaling decision.

        Args:
            cpu_usage: Current CPU utilization percentage
            current_replicas: Current number of replicas

        Returns:
            Dict with action and replica counts
        """
        desired = self._calculate_desired(cpu_usage, current_replicas)
        now = time.time()

        # Within 5% tolerance - no action
        ratio = cpu_usage / self.target_cpu
        if abs(ratio - 1.0) <= 0.05:
            return {
                "action": "no_action",
                "current_replicas": current_replicas,
                "desired_replicas": current_replicas,
                "reason": f"Within tolerance ({cpu_usage:.1f}%)",
            }

        if desired > current_replicas:
            if now - self._last_scale_up < self.scale_up_cooldown:
                return {
                    "action": "no_action",
                    "current_replicas": current_replicas,
                    "desired_replicas": current_replicas,
                    "reason": "Scale up cooldown",
                }
            self._last_scale_up = now
            return {
                "action": "scale_up",
                "current_replicas": current_replicas,
                "desired_replicas": desired,
                "reason": f"CPU {cpu_usage:.1f}% > target",
            }

        elif desired < current_replicas:
            if now - self._last_scale_down < self.scale_down_cooldown:
                return {
                    "action": "no_action",
                    "current_replicas": current_replicas,
                    "desired_replicas": current_replicas,
                    "reason": "Scale down cooldown",
                }
            self._last_scale_down = now
            return {
                "action": "scale_down",
                "current_replicas": current_replicas,
                "desired_replicas": desired,
                "reason": f"CPU {cpu_usage:.1f}% < target",
            }

        return {
            "action": "no_action",
            "current_replicas": current_replicas,
            "desired_replicas": desired,
            "reason": "Optimal",
        }

    def reset(self) -> None:
        """Reset internal state."""
        self._last_scale_up = 0
        self._last_scale_down = 0
        self._history.clear()
