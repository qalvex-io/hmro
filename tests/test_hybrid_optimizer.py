"""Tests for HybridOptimizer."""

import pytest
from optimizer.algorithms import HybridOptimizer


class TestHybridOptimizer:
    def test_init_default_weight(self):
        optimizer = HybridOptimizer()
        assert optimizer.ml_weight == 0.5

    def test_init_custom_weight(self):
        optimizer = HybridOptimizer(ml_weight=0.7)
        assert optimizer.ml_weight == 0.7

    def test_fallback_to_rule_based_when_ml_not_trained(self):
        optimizer = HybridOptimizer()
        # ML is not trained, should use rule-based
        result = optimizer.decide(cpu_usage=85, memory_usage=50, current_replicas=2)
        assert result["action"] == "scale_up"

    def test_uses_rule_based_for_high_cpu(self):
        optimizer = HybridOptimizer()
        result = optimizer.decide(cpu_usage=90, memory_usage=50, current_replicas=2)
        assert result["action"] == "scale_up"
        assert result["replicas"] == 3

    def test_no_action_normal_load(self):
        optimizer = HybridOptimizer()
        result = optimizer.decide(cpu_usage=50, memory_usage=50, current_replicas=2)
        assert result["action"] == "no_action"
