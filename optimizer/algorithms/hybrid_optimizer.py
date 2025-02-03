"""Hybrid optimizer combining rule-based and ML approaches."""

import logging
from typing import Dict, Any

from .rule_based import RuleBasedOptimizer
from .ml_optimizer import MLOptimizer

logger = logging.getLogger(__name__)


class HybridOptimizer:
    """Combines rule-based and ML optimizers."""

    def __init__(self, ml_weight: float = 0.5):
        self.rule_based = RuleBasedOptimizer()
        self.ml = MLOptimizer()
        self.ml_weight = ml_weight

    def decide(self, cpu_usage: float, memory_usage: float, current_replicas: int) -> Dict[str, Any]:
        """Make scaling decision."""
        # For now, just use rule-based
        return self.rule_based.decide(cpu_usage, memory_usage, current_replicas)
