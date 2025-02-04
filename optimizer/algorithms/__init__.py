"""Scaling algorithms for the optimizer.

Available algorithms:
    RuleBasedOptimizer: Simple threshold-based scaling.
    MLOptimizer: ML-based scaling using load prediction.
    HybridOptimizer: Combines rule-based and ML approaches.
"""

from .rule_based import RuleBasedOptimizer
from .ml_optimizer import MLOptimizer
from .hybrid_optimizer import HybridOptimizer

__all__ = ["RuleBasedOptimizer", "MLOptimizer", "HybridOptimizer"]
