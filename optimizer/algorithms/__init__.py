"""Scaling algorithms for the optimizer.

Available algorithms:
    RuleBasedOptimizer: Simple threshold-based scaling.
    MLOptimizer: ML-based scaling using load prediction.
"""

from .rule_based import RuleBasedOptimizer
from .ml_optimizer import MLOptimizer

__all__ = ["RuleBasedOptimizer", "MLOptimizer"]
