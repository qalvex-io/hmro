"""Hybrid optimizer combining rule-based and ML approaches."""

import logging
from typing import Any

from optimizer.config import (
    ADAPTIVE_ERROR_WINDOW,
    ADAPTIVE_HIGH_ERROR_THRESHOLD,
    ADAPTIVE_LOW_ERROR_THRESHOLD,
    ADAPTIVE_WEIGHT_MAX,
    ADAPTIVE_WEIGHT_MIN,
    ADAPTIVE_WEIGHT_STEP,
    DEFAULT_ML_WEIGHT,
)

from .ml_optimizer import MLOptimizer
from .rule_based import RuleBasedOptimizer

logger = logging.getLogger(__name__)


class HybridOptimizer:
    """Combines rule-based and ML optimizers."""

    def __init__(self, ml_weight: float = DEFAULT_ML_WEIGHT, adaptive: bool = False):
        self.rule_based = RuleBasedOptimizer()
        self.ml = MLOptimizer()
        self._initial_weight = ml_weight
        self.ml_weight = ml_weight
        self.adaptive = adaptive
        self._prediction_errors: list[float] = []
        self._last_prediction: float | None = None

    def reset_stats(self) -> None:
        """Reset adaptive statistics and restore initial weight."""
        self._prediction_errors = []
        self._last_prediction = None
        self.ml_weight = self._initial_weight

    def decide(self, cpu_usage: float, memory_usage: float, current_replicas: int) -> dict[str, Any]:
        """Make scaling decision combining both approaches."""
        # Track prediction error if we have a previous prediction
        if self._last_prediction is not None:
            error = abs(cpu_usage - self._last_prediction)
            self._prediction_errors.append(error)

        # Update ML optimizer with current CPU
        self.ml.update(cpu_usage)

        # Train ML if not trained and enough data
        if not self.ml._is_trained:
            self.ml.train()

        # Store current prediction for next iteration
        self._last_prediction = self.ml.predict_next()

        # Adjust weight in adaptive mode
        if self.adaptive and len(self._prediction_errors) >= ADAPTIVE_ERROR_WINDOW:
            self._adjust_weight()

        # Get decisions from both
        rule_decision = self.rule_based.decide(cpu_usage, memory_usage, current_replicas)
        ml_decision = self.ml.decide(current_replicas)

        # Combine decisions based on weight
        return self._combine_decisions(rule_decision, ml_decision, current_replicas)

    def _combine_decisions(
        self,
        rule_decision: dict[str, Any],
        ml_decision: dict[str, Any],
        current_replicas: int
    ) -> dict[str, Any]:
        """Combine rule-based and ML decisions."""
        # Fallback to rule-based if ML not ready
        if not self.ml._is_trained:
            logger.debug("ML not trained, using rule-based only")
            return rule_decision

        # If both agree, use that decision
        if rule_decision["action"] == ml_decision["action"]:
            return rule_decision

        # If ML suggests action and rule-based doesn't
        if ml_decision["action"] != "no_action" and rule_decision["action"] == "no_action":
            if self.ml_weight >= 0.5:
                return ml_decision

        # If rule-based suggests action and ML doesn't
        if rule_decision["action"] != "no_action" and ml_decision["action"] == "no_action":
            if self.ml_weight <= 0.5:
                return rule_decision

        # Conflicting actions - prefer rule-based for safety
        return rule_decision

    def _adjust_weight(self) -> None:
        """Adjust ml_weight based on recent prediction errors."""
        recent_errors = self._prediction_errors[-ADAPTIVE_ERROR_WINDOW:]
        avg_error = sum(recent_errors) / len(recent_errors)

        # If error is high, reduce ML weight
        if avg_error > ADAPTIVE_HIGH_ERROR_THRESHOLD:
            self.ml_weight = max(ADAPTIVE_WEIGHT_MIN, self.ml_weight - ADAPTIVE_WEIGHT_STEP)
            logger.debug(f"High error ({avg_error:.1f}), reducing ML weight to {self.ml_weight}")
        # If error is low, increase ML weight
        elif avg_error < ADAPTIVE_LOW_ERROR_THRESHOLD:
            self.ml_weight = min(ADAPTIVE_WEIGHT_MAX, self.ml_weight + ADAPTIVE_WEIGHT_STEP)
            logger.debug(f"Low error ({avg_error:.1f}), increasing ML weight to {self.ml_weight}")
