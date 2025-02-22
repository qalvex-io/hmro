import logging
from typing import Any

from optimizer.config import DEFAULT_MEMORY_LOWER, DEFAULT_MEMORY_UPPER

from .base import BaseOptimizer

logger = logging.getLogger(__name__)


class RuleBasedOptimizer(BaseOptimizer):
    """Simple threshold-based optimizer.

    Scale up when:
      - CPU > cpu_upper% OR memory > mem_upper%
    Scale down when:
      - CPU < cpu_lower% AND memory < mem_lower%

    Respects min/max replica limits.
    """

    def __init__(
        self,
        mem_upper: float = DEFAULT_MEMORY_UPPER,
        mem_lower: float = DEFAULT_MEMORY_LOWER,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.mem_upper = mem_upper
        self.mem_lower = mem_lower
        self._decision_history: list[dict[str, Any]] = []

    def _record_decision(self, decision: dict[str, Any], cpu: float | None, memory: float | None) -> None:
        """Record decision to history."""
        import time
        record = {
            "timestamp": time.time(),
            "cpu_usage": cpu,
            "memory_usage": memory,
            **decision
        }
        self._decision_history.append(record)

    def get_history(self, limit: int = 100) -> list[dict[str, Any]]:
        """Get recent decision history."""
        return self._decision_history[-limit:]

    def decide(
        self,
        cpu_usage: float | None,
        memory_usage: float | None,
        current_replicas: int
    ) -> dict[str, Any]:
        """Make scaling decision based on CPU and memory usage.

        Returns:
            Dict with 'action', 'replicas', and optionally 'reason'.
        """
        decision = self._make_decision(cpu_usage, memory_usage, current_replicas)
        self._record_decision(decision, cpu_usage, memory_usage)
        return decision

    def _make_decision(
        self,
        cpu_usage: float | None,
        memory_usage: float | None,
        current_replicas: int
    ) -> dict[str, Any]:
        """Internal decision logic.

        Args:
            cpu_usage: Current CPU usage percentage (0-100) or None.
            memory_usage: Current memory usage percentage (0-100) or None.
            current_replicas: Current number of replicas.

        Returns:
            Decision dict with action, replicas, and optional reason.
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
            return self._no_action(current_replicas)

        # Scale up if either CPU or memory is high
        if cpu_usage > self.cpu_upper:
            result = self._try_scale_up(current_replicas, "high_cpu")
            if result:
                logger.info(f"CPU {cpu_usage:.1f}% > {self.cpu_upper}%, scaling up")
                return result
            logger.warning(f"Cannot scale up: already at max ({self.max_replicas})")
            return self._no_action(current_replicas, "at_max")

        if memory_usage is not None and memory_usage > self.mem_upper:
            result = self._try_scale_up(current_replicas, "high_memory")
            if result:
                logger.info(f"Memory {memory_usage:.1f}% > {self.mem_upper}%, scaling up")
                return result
            return self._no_action(current_replicas, "at_max")

        # Scale down only if both CPU and memory are low
        if cpu_usage < self.cpu_lower:
            if memory_usage is None or memory_usage < self.mem_lower:
                result = self._try_scale_down(current_replicas, "low_load")
                if result:
                    logger.info(f"Low load (CPU {cpu_usage:.1f}%), scaling down")
                    return result
                return self._no_action(current_replicas, "at_min")

        return self._no_action(current_replicas)
