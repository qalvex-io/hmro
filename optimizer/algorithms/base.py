"""Base optimizer with common scaling logic."""

import logging
from abc import ABC, abstractmethod
from typing import Any

from optimizer.config import (
    DEFAULT_CPU_LOWER,
    DEFAULT_CPU_UPPER,
    MAX_REPLICAS,
    MIN_REPLICAS,
)

logger = logging.getLogger(__name__)


class BaseOptimizer(ABC):
    """Abstract base class for optimizers.

    Provides common scaling logic and threshold parameters.
    """

    def __init__(
        self,
        cpu_upper: float = DEFAULT_CPU_UPPER,
        cpu_lower: float = DEFAULT_CPU_LOWER,
        min_replicas: int = MIN_REPLICAS,
        max_replicas: int = MAX_REPLICAS,
    ):
        self.cpu_upper = cpu_upper
        self.cpu_lower = cpu_lower
        self.min_replicas = min_replicas
        self.max_replicas = max_replicas

    def _try_scale_up(self, current: int, reason: str) -> dict[str, Any] | None:
        """Try to scale up, return decision or None if at max."""
        new = min(current + 1, self.max_replicas)
        if new > current:
            return {"action": "scale_up", "replicas": new, "reason": reason}
        return None

    def _try_scale_down(self, current: int, reason: str) -> dict[str, Any] | None:
        """Try to scale down, return decision or None if at min."""
        new = max(current - 1, self.min_replicas)
        if new < current:
            return {"action": "scale_down", "replicas": new, "reason": reason}
        return None

    def _no_action(self, current: int, reason: str | None = None) -> dict[str, Any]:
        """Return no-action decision."""
        result: dict[str, Any] = {"action": "no_action", "replicas": current}
        if reason:
            result["reason"] = reason
        return result

    @abstractmethod
    def decide(self, *args, **kwargs) -> dict[str, Any]:
        """Make scaling decision. Signature varies by optimizer type."""
        pass
