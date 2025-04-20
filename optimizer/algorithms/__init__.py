"""Scaling algorithms for the optimizer.

Available algorithms:
    BaseOptimizer: Abstract base class with common scaling logic.
    RuleBasedOptimizer: Simple threshold-based scaling.
    MLOptimizer: ML-based scaling using load prediction.
    HybridOptimizer: Combines rule-based and ML approaches.
    ProactiveOptimizer: Forecast-based proactive scaling.
"""

from .base import BaseOptimizer
from .hybrid_optimizer import HybridOptimizer
from .ml_optimizer import MLOptimizer
from .proactive import ProactiveOptimizer
from .rule_based import RuleBasedOptimizer

__all__ = [
    "BaseOptimizer",
    "HybridOptimizer",
    "MLOptimizer",
    "ProactiveOptimizer",
    "RuleBasedOptimizer",
]
