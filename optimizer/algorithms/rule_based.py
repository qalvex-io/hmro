import logging
from typing import Optional, Dict, Any

from optimizer.config import (
    DEFAULT_CPU_UPPER, DEFAULT_CPU_LOWER,
    DEFAULT_MEMORY_UPPER, DEFAULT_MEMORY_LOWER,
    MIN_REPLICAS, MAX_REPLICAS
)

logger = logging.getLogger(__name__)


class RuleBasedOptimizer:
    """Simple threshold-based optimizer.

    Scale up when:
      - CPU > cpu_upper% OR memory > mem_upper%
    Scale down when:
      - CPU < cpu_lower% AND memory < mem_lower%

    Respects min/max replica limits.
    """

    def __init__(
        self,
        cpu_upper: float = DEFAULT_CPU_UPPER,
        cpu_lower: float = DEFAULT_CPU_LOWER,
        mem_upper: float = DEFAULT_MEMORY_UPPER,
        mem_lower: float = DEFAULT_MEMORY_LOWER,
        min_replicas: int = MIN_REPLICAS,
        max_replicas: int = MAX_REPLICAS
    ):
        self.cpu_upper = cpu_upper
        self.cpu_lower = cpu_lower
        self.mem_upper = mem_upper
        self.mem_lower = mem_lower
        self.min_replicas = min_replicas
        self.max_replicas = max_replicas

    def decide(
        self,
        cpu_usage: Optional[float],
        memory_usage: Optional[float],
        current_replicas: int
    ) -> Dict[str, Any]:
        """Make scaling decision based on CPU and memory usage.

        Returns:
            Dict with 'action', 'replicas', and optionally 'reason'.
        """
        # Handle zero or below-minimum replicas
        if current_replicas < self.min_replicas:
            logger.warning(f"Replicas {current_replicas} below min, scaling to {self.min_replicas}")
            return {
                "action": "scale_up",
                "replicas": self.min_replicas,
                "reason": "below_minimum"
            }

        if cpu_usage is None:
            logger.warning("CPU usage is None, no action")
            return {"action": "no_action", "replicas": current_replicas}

        # Scale up if either CPU or memory is high
        if cpu_usage > self.cpu_upper:
            new_replicas = min(current_replicas + 1, self.max_replicas)
            if new_replicas > current_replicas:
                logger.info(f"CPU {cpu_usage:.1f}% > {self.cpu_upper}%, scaling up to {new_replicas}")
                return {"action": "scale_up", "replicas": new_replicas, "reason": "high_cpu"}
            logger.warning(f"Cannot scale up: already at max ({self.max_replicas})")
            return {"action": "no_action", "replicas": current_replicas, "reason": "at_max"}

        if memory_usage is not None and memory_usage > self.mem_upper:
            new_replicas = min(current_replicas + 1, self.max_replicas)
            if new_replicas > current_replicas:
                logger.info(f"Memory {memory_usage:.1f}% > {self.mem_upper}%, scaling up to {new_replicas}")
                return {"action": "scale_up", "replicas": new_replicas, "reason": "high_memory"}
            return {"action": "no_action", "replicas": current_replicas, "reason": "at_max"}

        # Scale down only if both CPU and memory are low
        if cpu_usage < self.cpu_lower:
            if memory_usage is None or memory_usage < self.mem_lower:
                new_replicas = max(self.min_replicas, current_replicas - 1)
                if new_replicas < current_replicas:
                    logger.info(f"Low load (CPU {cpu_usage:.1f}%), scaling down to {new_replicas}")
                    return {"action": "scale_down", "replicas": new_replicas, "reason": "low_load"}
                return {"action": "no_action", "replicas": current_replicas, "reason": "at_min"}

        return {"action": "no_action", "replicas": current_replicas}
