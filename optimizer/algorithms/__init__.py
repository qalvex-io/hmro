"""Scaling algorithms for the optimizer.

Available algorithms:
    RuleBasedOptimizer: Simple threshold-based scaling.
    MLOptimizer: ML-based scaling using load prediction.
    HybridOptimizer: Combines rule-based and ML approaches.
"""

from .hybrid_optimizer import HybridOptimizer
from .ml_optimizer import MLOptimizer
from .rule_based import RuleBasedOptimizer

__all__ = ["HybridOptimizer", "MLOptimizer", "RuleBasedOptimizer"]
