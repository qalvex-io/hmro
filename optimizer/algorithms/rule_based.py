import logging
from typing import Optional, Dict, Any, List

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
        self._decision_history: List[Dict[str, Any]] = []

    def _try_scale_up(self, current: int, reason: str) -> Optional[Dict[str, Any]]:
        """Try to scale up, return result or None if at max."""
        new = min(current + 1, self.max_replicas)
        if new > current:
            return {"action": "scale_up", "replicas": new, "reason": reason}
        return None

    def _try_scale_down(self, current: int, reason: str) -> Optional[Dict[str, Any]]:
        """Try to scale down, return result or None if at min."""
        new = max(current - 1, self.min_replicas)
        if new < current:
            return {"action": "scale_down", "replicas": new, "reason": reason}
        return None

    def _record_decision(self, decision: Dict[str, Any], cpu: Optional[float], memory: Optional[float]) -> None:
        """Record decision to history."""
        import time
        record = {
            "timestamp": time.time(),
            "cpu_usage": cpu,
            "memory_usage": memory,
            **decision
        }
        self._decision_history.append(record)

    def get_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get recent decision history."""
        return self._decision_history[-limit:]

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
        decision = self._make_decision(cpu_usage, memory_usage, current_replicas)
        self._record_decision(decision, cpu_usage, memory_usage)
        return decision

    def _make_decision(
        self,
        cpu_usage: Optional[float],
        memory_usage: Optional[float],
        current_replicas: int
    ) -> Dict[str, Any]:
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
            return {"action": "no_action", "replicas": current_replicas}

        # Scale up if either CPU or memory is high
        if cpu_usage > self.cpu_upper:
            result = self._try_scale_up(current_replicas, "high_cpu")
            if result:
                logger.info(f"CPU {cpu_usage:.1f}% > {self.cpu_upper}%, scaling up")
                return result
            logger.warning(f"Cannot scale up: already at max ({self.max_replicas})")
            return {"action": "no_action", "replicas": current_replicas, "reason": "at_max"}

        if memory_usage is not None and memory_usage > self.mem_upper:
            result = self._try_scale_up(current_replicas, "high_memory")
            if result:
                logger.info(f"Memory {memory_usage:.1f}% > {self.mem_upper}%, scaling up")
                return result
            return {"action": "no_action", "replicas": current_replicas, "reason": "at_max"}

        # Scale down only if both CPU and memory are low
        if cpu_usage < self.cpu_lower:
            if memory_usage is None or memory_usage < self.mem_lower:
                result = self._try_scale_down(current_replicas, "low_load")
                if result:
                    logger.info(f"Low load (CPU {cpu_usage:.1f}%), scaling down")
                    return result
                return {"action": "no_action", "replicas": current_replicas, "reason": "at_min"}

        return {"action": "no_action", "replicas": current_replicas}
