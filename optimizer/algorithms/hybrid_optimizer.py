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
        """Make scaling decision combining both approaches."""
        # Update ML optimizer with current CPU
        self.ml.update(cpu_usage)

        # Get decisions from both
        rule_decision = self.rule_based.decide(cpu_usage, memory_usage, current_replicas)
        ml_decision = self.ml.decide(current_replicas)

        # Combine decisions based on weight
        return self._combine_decisions(rule_decision, ml_decision, current_replicas)

    def _combine_decisions(
        self,
        rule_decision: Dict[str, Any],
        ml_decision: Dict[str, Any],
        current_replicas: int
    ) -> Dict[str, Any]:
        """Combine rule-based and ML decisions."""
        # Fallback to rule-based if ML not ready
        if not self.ml._is_trained:
            logger.debug("ML not trained, using rule-based only")
            return rule_decision

        # If both agree, use that decision
        if rule_decision["action"] == ml_decision["action"]:
            return rule_decision

        # If ML suggests action and rule-based doesn't (or vice versa)
        # Use weight to decide
        if ml_decision["action"] != "no_action" and self.ml_weight > 0.5:
            return ml_decision

        return rule_decision
